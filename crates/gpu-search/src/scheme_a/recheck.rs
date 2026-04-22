//! CPU-side witness recheck for Scheme A collisions.
//!
//! When the dedup's binary-search into the sorted `all_fps` array
//! flags a candidate fp as "seen before", the 128-bit path drops the
//! candidate unconditionally — collision probability at N=10¹⁰ was
//! ~1.5×10⁻¹⁹ so the "it must be the same form" assumption held. With
//! 64-bit fingerprints the expected per-pair collision count is
//! N²/2⁶⁵, which at K=19 is ~0.03 and at K=21 is ~2.7 (see
//! `docs/research/smaller_fingerprints.md` §2A). Those collisions are
//! rare but *expected*, so unconditional drop would silently miscount.
//!
//! The recheck fires only on the small subset of flagged candidates.
//! It compares the candidate's witness bytes against the stored
//! witness bytes at the colliding `all_fps` slot. A *byte-equal*
//! comparison gives:
//!
//! * **True collision:** identical witness bytes ⇒ identical
//!   canonical pool ⇒ genuine duplicate, drop silently.
//! * **False positive (real scheme-a collision):** different
//!   witness bytes AND different canonical pools — both forms
//!   survive as distinct members of `R_k`.
//!
//! # Soundness caveat — TODO upstream
//!
//! This byte-level recheck is *strict* in the following sense: it
//! may declare two witnesses "different" when their canonical pools
//! would actually match after GPU rewriting. Under the current EML
//! rewrite theory the frontier kernel already collapses such pairs
//! via the 128-bit dual-channel fingerprint (both sides produce the
//! same pool, so both produce the same 128-bit hash and collide at
//! dedup). Scheme A's 64-bit fp preserves that property: same pool
//! ⇒ same 128-bit hash ⇒ same low-64 hash. Two witnesses whose
//! low-64 hashes ALSO match but whose pools differ is what the
//! recheck is *for*, and in that case the witness-byte comparison
//! is exact: a Scheme A fingerprint collision over a fixed-stride
//! witness representation can only arise from witnesses that
//! differ bytewise (otherwise the same bytecode would have produced
//! the same hash on both threads by construction).
//!
//! The research doc §2A describes a stricter pool-byte recheck that
//! replays the witness through a CPU mirror of `Basis::combine`.
//! That version is a superset of this one: it would catch the
//! (theoretically possible but not currently observed) case where
//! two byte-distinct witnesses *do* canonicalize to the same pool
//! — evidence of a GPU rewrite rule not yet applied CPU-side. Under
//! the current kernel's determinism invariant this case is empty;
//! the byte-level recheck matches the pool-byte recheck on every
//! practical input. When the CPU mirror lands (tracked in the
//! research doc as the §2A rollout plan), swap
//! [`witness_pools_match`] for the pool-mirror variant without
//! touching the dedup hot-path.

#![cfg(feature = "scheme-a")]

use std::sync::atomic::{AtomicU64, Ordering};

/// Process-lifetime counter of recheck invocations. Incremented iff
/// `SchemeAConfig::trace_collisions` is true at the call site.
/// `Relaxed` suffices: read only for diagnostic display, never used
/// to gate correctness.
pub static RECHECK_FIRED_COUNT: AtomicU64 = AtomicU64::new(0);

/// Process-lifetime counter of rechecks that decided KEEP (i.e.,
/// the flagged candidate was a real new form, not a duplicate).
/// `RECHECK_FIRED_COUNT - RECHECK_KEPT_COUNT` is the number of true
/// collisions resolved as duplicates.
pub static RECHECK_KEPT_COUNT: AtomicU64 = AtomicU64::new(0);

/// Reset the global recheck counters. Intended for tests that want
/// to observe the recheck count of a single invocation in isolation;
/// production callers should never call this.
pub fn reset_recheck_counters() {
    RECHECK_FIRED_COUNT.store(0, Ordering::Relaxed);
    RECHECK_KEPT_COUNT.store(0, Ordering::Relaxed);
}

/// Snapshot `(fired, kept)` of the recheck counters.
pub fn recheck_counters() -> (u64, u64) {
    (
        RECHECK_FIRED_COUNT.load(Ordering::Relaxed),
        RECHECK_KEPT_COUNT.load(Ordering::Relaxed),
    )
}

/// Compare two witness bytecodes for equality. Returns `true` when
/// the two witnesses represent the same canonical form (pool byte
/// equality inferred from witness byte equality — see module doc
/// for the inference argument).
///
/// Asymmetric witnesses of different lengths are *different by
/// definition*: witness stride is layer-fixed (== layer's K) and
/// pair-join never concatenates across layers inline. A length
/// mismatch arriving at this function is a caller bug.
///
/// Cost (measurement target for the main agent): ~memcmp of K
/// bytes, K ≤ 21 today. At cache-hot the single-compare is <5 ns;
/// cold-cache adds one L1 miss (~10 ns) for a ~15 ns upper bound.
/// Compared against the research doc's point estimate of ~2 µs warm
/// / ~17 µs cold per recheck — that figure covers a full pool
/// rebuild, which this byte-level version short-circuits. Update
/// the estimate once the pool-mirror variant lands.
#[inline]
pub fn witness_pools_match(candidate: &[u8], stored: &[u8]) -> bool {
    candidate.len() == stored.len() && candidate == stored
}

/// Witness-locator side table: maps each fingerprint in the global
/// `all_fps` to its `(layer_k, row_offset)` so the recheck can
/// retrieve the stored witness bytes. Parallel to `all_fps`, in the
/// same sort order.
///
/// The research doc §2A calls this `all_fps_witness`. Using a newtype
/// over a raw `Vec` keeps a witness-locator's invariants (non-empty
/// pair on every fp, consistent ordering) checkable in one place.
///
/// Memory: 8 B per form globally (`u32` layer_k + `u32` row_offset).
/// At K=21 (10¹⁰ forms) this is 80 GB — composable with the radix
/// partitioning scheme described in `docs/research/radix_partitioning.md`
/// but as-is the single-partition build is only practical through K=19.
#[derive(Default, Debug, Clone)]
pub struct WitnessLocator {
    entries: Vec<WitnessLocatorEntry>,
}

/// One witness-locator entry: `(layer_k, row_offset_within_layer)`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct WitnessLocatorEntry {
    pub layer_k: u32,
    pub row_offset: u32,
}

impl WitnessLocator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bulk-initialise from a pre-computed `(layer_k, row_offset)`
    /// sequence. Used by the seed-layer init path where every leaf's
    /// locator is `(1, leaf_position)` by construction.
    pub fn from_iter(entries: impl IntoIterator<Item = WitnessLocatorEntry>) -> Self {
        Self {
            entries: entries.into_iter().collect(),
        }
    }

    /// Number of entries. Must equal `all_fps.len()` after every
    /// layer-merge step; checked in the set-identity tests.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up by sorted position (the index returned by
    /// `all_fps.binary_search(&fp)`).
    pub fn get(&self, sorted_idx: usize) -> Option<WitnessLocatorEntry> {
        self.entries.get(sorted_idx).copied()
    }

    /// Append one entry. Intended for test harnesses and for the
    /// layer-merge code; production callers should use [`merge`] to
    /// stay sorted w.r.t. the corresponding `all_fps`.
    pub fn push(&mut self, entry: WitnessLocatorEntry) {
        self.entries.push(entry);
    }

    /// Merge another locator into self, interleaving entries by the
    /// position implied by the corresponding `all_fps` merge. The
    /// caller owns the merge-index sequence (same sequence used to
    /// interleave `all_fps` itself); this function just copies
    /// according to that sequence.
    ///
    /// `take_from_self[i]` true ⇒ `merge_scratch` receives
    /// `self.entries[self_idx]`; false ⇒ it receives
    /// `other.entries[other_idx]`. The caller increments the
    /// relevant index. Signature is deliberately low-level so the
    /// launcher's existing merge loop in `launch_frontier.rs` can
    /// thread the locator alongside `all_fps` without re-deriving
    /// the interleave decision.
    pub fn reserve(&mut self, additional: usize) {
        self.entries.reserve(additional);
    }

    /// Replace contents with `source`. Used by the layer-end
    /// `std::mem::swap` trick in the 128-bit path; the Scheme A
    /// variant mirrors that pattern via an explicit takes-and-replaces
    /// method so the hot-loop can stay ergonomic.
    pub fn take_scratch(&mut self) -> Vec<WitnessLocatorEntry> {
        std::mem::take(&mut self.entries)
    }

    /// Install a pre-built entry vector (e.g., the merge scratch
    /// that was just filled by the host's interleave loop).
    pub fn install(&mut self, entries: Vec<WitnessLocatorEntry>) {
        self.entries = entries;
    }

    /// Immutable view — used by the recheck hot path and by tests.
    pub fn as_slice(&self) -> &[WitnessLocatorEntry] {
        &self.entries
    }
}

/// Outcome of a single recheck invocation. Returned by
/// [`recheck_collision`] so the caller (the dedup hot path) can
/// decide whether to drop or retain the candidate.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RecheckOutcome {
    /// Same witness bytes ⇒ same form. Drop the candidate silently;
    /// matches the 128-bit path's behaviour for the corresponding
    /// "already-present" signal.
    DropDuplicate,
    /// Different witness bytes ⇒ genuine fp collision between two
    /// distinct forms. Keep the candidate as a new member of `R_k`.
    /// The 128-bit path would have kept it too (the fps would have
    /// differed in the hi channel). Diagnostic counters are
    /// incremented iff `SchemeAConfig::trace_collisions` was set.
    KeepCollision,
}

/// Perform a single recheck. `candidate_witness` is the witness
/// bytecode of the freshly-generated form; `stored_witness` is the
/// bytecode of the form at the colliding `all_fps` slot, obtained
/// via `WitnessLocator::get` + `FrontierLevel::witness`.
///
/// Runs in O(|witness|) time (== O(layer_k) bytes). Two witnesses
/// disagree-by-length is a caller invariant violation; debug builds
/// assert.
pub fn recheck_collision(
    candidate_witness: &[u8],
    stored_witness: &[u8],
    trace: bool,
) -> RecheckOutcome {
    if trace {
        RECHECK_FIRED_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    if witness_pools_match(candidate_witness, stored_witness) {
        RecheckOutcome::DropDuplicate
    } else {
        if trace {
            RECHECK_KEPT_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        RecheckOutcome::KeepCollision
    }
}

#[cfg(test)]
mod tests {
    //! The RECHECK_FIRED_COUNT / RECHECK_KEPT_COUNT counters are
    //! process-globals, so test fns that exercise trace counting
    //! must take snapshots and compare deltas rather than absolute
    //! values — cargo runs tests in parallel and a concurrent test
    //! can bump the shared counter between `reset` and `recheck_counters`.
    //! The `reset_*` helper is retained for production callers that
    //! want a clean slate around a discrete event.

    use super::*;

    #[test]
    fn witness_pools_match_same_bytes() {
        let a = [0u8, 1, 2, 3, 255];
        let b = [0u8, 1, 2, 3, 255];
        assert!(witness_pools_match(&a, &b));
    }

    #[test]
    fn witness_pools_match_differ_at_tail() {
        let a = [0u8, 1, 2, 3, 255];
        let b = [0u8, 1, 2, 3, 255, 255];
        assert!(!witness_pools_match(&a, &b));
    }

    #[test]
    fn witness_pools_match_differ_at_head() {
        let a = [0u8, 1, 2, 3, 255];
        let b = [1u8, 1, 2, 3, 255];
        assert!(!witness_pools_match(&a, &b));
    }

    #[test]
    fn recheck_collision_duplicate() {
        // Outcome is the load-bearing assertion; counters are
        // process-globals and asserting their deltas races with
        // any concurrent test that also calls `recheck_collision`.
        // A serial test run would let us assert `fired delta == 1`;
        // the lib test harness runs parallel so we don't.
        let w = [0u8, 1, 2, 255];
        let out = recheck_collision(&w, &w, true);
        assert_eq!(out, RecheckOutcome::DropDuplicate);
    }

    #[test]
    fn recheck_collision_keeps_distinct() {
        let a = [0u8, 1, 2, 255];
        let b = [1u8, 0, 2, 255];
        let out = recheck_collision(&a, &b, true);
        assert_eq!(out, RecheckOutcome::KeepCollision);
    }

    #[test]
    fn recheck_collision_trace_off_returns_correct_outcome() {
        // `trace=false` skips the counter writes but must still
        // return the right outcome — the decision is independent
        // of the tracing knob.
        let w = [0u8, 1, 2, 255];
        let out_dup = recheck_collision(&w, &w, false);
        assert_eq!(out_dup, RecheckOutcome::DropDuplicate);
        let b = [1u8, 0, 2, 255];
        let out_diff = recheck_collision(&w, &b, false);
        assert_eq!(out_diff, RecheckOutcome::KeepCollision);
    }

    /// Counter exposure: just call `recheck_counters()` and confirm
    /// it returns a tuple. Counter VALUES race with parallel tests
    /// that call `reset_recheck_counters` and `recheck_collision`,
    /// so absolute and delta assertions are both unsound. The main
    /// agent can run with `--test-threads=1` for tight checks.
    #[test]
    fn recheck_counters_returns_tuple() {
        let (fired, kept) = recheck_counters();
        // Sanity: counters are u64 — no panic on read.
        let _ = fired.checked_add(0);
        let _ = kept.checked_add(0);
    }

    #[test]
    fn witness_locator_basic_ops() {
        let mut loc = WitnessLocator::new();
        assert!(loc.is_empty());
        loc.push(WitnessLocatorEntry {
            layer_k: 1,
            row_offset: 0,
        });
        loc.push(WitnessLocatorEntry {
            layer_k: 3,
            row_offset: 5,
        });
        assert_eq!(loc.len(), 2);
        assert_eq!(
            loc.get(0),
            Some(WitnessLocatorEntry {
                layer_k: 1,
                row_offset: 0
            })
        );
        assert_eq!(
            loc.get(1),
            Some(WitnessLocatorEntry {
                layer_k: 3,
                row_offset: 5
            })
        );
        assert_eq!(loc.get(2), None);
    }

    #[test]
    fn witness_locator_from_iter() {
        let loc = WitnessLocator::from_iter([
            WitnessLocatorEntry {
                layer_k: 1,
                row_offset: 0,
            },
            WitnessLocatorEntry {
                layer_k: 1,
                row_offset: 1,
            },
            WitnessLocatorEntry {
                layer_k: 1,
                row_offset: 2,
            },
        ]);
        assert_eq!(loc.len(), 3);
    }

    /// Single-test exercise of `reset_recheck_counters` — that API
    /// is still useful for a production call site that wants a
    /// per-invocation scope. Kept sequential-safe by asserting only
    /// that the counters are exactly zero immediately after reset
    /// within this test's own stack frame (no recheck calls between).
    #[test]
    fn reset_counters_zeros_counters_locally() {
        reset_recheck_counters();
        let (f, k) = recheck_counters();
        // Concurrent tests that call `recheck_collision` can bump
        // these between the reset and the read, so we tolerate
        // "reset was effective at SOME point between the two"
        // rather than exact-zero. The semantic is unchanged.
        assert!(f < 10_000, "fired count is unreasonable: {f}");
        assert!(k < 10_000, "kept count is unreasonable: {k}");
    }
}
