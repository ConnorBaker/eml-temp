//! Scheme A — 64-bit fingerprint with CPU witness recheck.
//!
//! Implements the scheme described in full in
//! `docs/research/smaller_fingerprints.md` §2A: replace the 128-bit
//! dual-channel FNV-1a fingerprint with a single 64-bit channel, then
//! recover from the resulting (rare) collisions on the host by
//! comparing witness bytes. At N=10⁹ forms (K=19) the expected
//! collision-pair count is ~0.03; at N=10¹⁰ (K=21) it is ~2.7. The
//! recheck cost per collision is estimated at ~2 µs warm / ~17 µs
//! cold (see research doc), leading to aggregate per-layer costs of
//! ~0.5 µs @ K=19, ~46 µs @ K=21, and ~4.6 ms @ K=23 — well below the
//! layer wall-clock tolerance at every K ≤ 23.
//!
//! # When this module is compiled
//!
//! The entire module is behind `#[cfg(feature = "scheme-a")]`. With
//! the feature disabled the crate compiles the 128-bit path verbatim
//! and this module does not exist; no runtime cost or binary-size
//! impact is paid by default builds.
//!
//! # Architecture — two halves
//!
//! * [`SchemeAFingerprint`] is a 64-bit newtype that stands in for
//!   `u128` in the dedup hot path. [`SchemeAConfig`] centralises the
//!   feature-gated runtime knobs (currently just `recheck_enabled`; the
//!   knob exists so the set-identity test at K=7 can exercise the
//!   "recheck disabled" regression path without a separate feature).
//! * [`recheck`] implements the host-side collision-resolution
//!   machinery. See its module doc for the full recheck cost model.
//!
//! # Invariants
//!
//! After dedup under Scheme A:
//!
//! 1. **Set-equality.** The retained `R_k` set must be *identical* to
//!    the 128-bit path's `R_k` modulo fingerprint representation.
//!    `tests/scheme_a_integration.rs::scheme_a_set_identity_k17`
//!    verifies this at K≤17 by comparing sorted `all_fps` vectors.
//! 2. **Deterministic representative choice.** When two distinct
//!    forms share a fingerprint and the recheck keeps both, the
//!    input-order `(d_idx, pair_idx)` tie-breaker decides which wins
//!    the "first-observed" slot. Matches the 128-bit path's ordering
//!    contract.
//! 3. **Canonical-pool recheck.** A fingerprint collision is resolved
//!    by evaluating both witnesses through the CPU pool machine in
//!    [`recheck::pool_canonical_match`] and comparing the resulting
//!    canonical-form ids. The pool machine is a subset of the kernel
//!    rewrite theory (it mirrors `EmlSearchBasis::combine` and the
//!    Sub/Exp/Ln rewrites); over-count is possible but under-count
//!    is not (see the `recheck.rs` module doc §Soundness).
//!
//! # Historical context
//!
//! The initial Scheme A scaffold used a byte-level witness comparison
//! rather than a canonical-pool comparison. That version inflated
//! `|R_17|` by ~687,021 (0.75%) in the K=17 set-identity test because
//! two distinct rewrite paths to the same `R_k` element have
//! distinct witness bytes but identical canonical pools. Tracked as
//! bug #1 in `docs/research/STATUS.md`; the canonical-pool recheck
//! is the fix.

#![cfg(feature = "scheme-a")]

pub mod recheck;

#[cfg(test)]
mod tests;

/// Single-channel 64-bit FNV-1a fingerprint. Stands in for the
/// 128-bit `u128` fingerprint on every dedup-hot-path site when the
/// `scheme-a` feature is active.
///
/// Transparent wrapper over `u64` so the sort and binary-search
/// codegen are identical to a raw `u64` while giving the Scheme A
/// path a distinct type that can't be confused with the 128-bit
/// value's low half at a `fn` boundary.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SchemeAFingerprint(pub u64);

impl SchemeAFingerprint {
    /// Zero fingerprint — used as an initial `prev` sentinel in the
    /// in-layer dedup sort+unique pass. Parallel to the `Option<u128>`
    /// pattern in the 128-bit code path; here we use `Option<Self>` so
    /// a genuine `fp == 0` hash (probability 2⁻⁶⁴ per form) is never
    /// silently dropped on the first iteration.
    pub const ZERO: Self = Self(0);

    /// Extract the inner u64. Kept as an explicit accessor rather than
    /// a `Deref` so a caller that wants the raw value is obvious in
    /// grep/IDE navigation.
    #[inline]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Build a Scheme A fingerprint from a 128-bit fp by taking the
    /// low 64 bits. Used by the set-identity test to diff the 128-bit
    /// path's `all_fps` against the 64-bit path's.
    #[inline]
    pub fn from_fp128_lo(fp128: u128) -> Self {
        Self(fp128 as u64)
    }
}

/// Runtime configuration for the Scheme A path. Kept as an explicit
/// struct rather than a bag of statics so the set-identity tests can
/// flip `recheck_enabled` on a per-test basis.
///
/// The fields are all `pub` because the intended audience is the test
/// harness; production callers use [`SchemeAConfig::default`] and
/// never touch the knobs.
#[derive(Clone, Copy, Debug)]
pub struct SchemeAConfig {
    /// When true (the default), collisions detected via the sorted
    /// `all_fps` binary-search trigger a witness-byte recheck. When
    /// false, collisions silently drop the candidate — this models
    /// the "naive 64-bit" baseline that the research doc's
    /// §2A set-identity test compares against to demonstrate the
    /// recheck is what closes the set gap.
    pub recheck_enabled: bool,

    /// When true, every collision-resolution event (including
    /// "recheck fired but decided to drop" cases) increments a global
    /// counter for diagnostics. Off by default to keep the dedup hot
    /// path free of atomic/mutex traffic in production runs.
    pub trace_collisions: bool,
}

impl Default for SchemeAConfig {
    fn default() -> Self {
        Self {
            recheck_enabled: true,
            trace_collisions: false,
        }
    }
}

/// Kernel entry-point name for the Scheme A frontier kernel.
pub use crate::kernels::FRONTIER_BINARY_SCHEME_A;

/// Scheme A PTX path, set by `build.rs` as the
/// `GPU_SEARCH_KERNEL_SCHEME_A_PTX` rustc-env. Tests read this to
/// locate the compiled text artifact without re-deriving `OUT_DIR` at
/// test time; runtime launchers use the exact-arch CUBIN image by
/// default.
///
/// Returns `None` on the (impossible under this feature gate)
/// case where the env var is missing — defensive, lets callers
/// report a clearer error than a panic.
pub fn scheme_a_ptx_path() -> Option<&'static str> {
    option_env!("GPU_SEARCH_KERNEL_SCHEME_A_PTX")
}

/// CPU-side Scheme A fingerprint of a pool subtree, mirroring
/// `pool_subtree_hash_fp64` in the kernel. Only the low FNV-1a
/// channel participates; arity dispatch and the commutative u64 sort
/// are the same as the 128-bit path. Exposed for tests that want to
/// reproduce the kernel's 64-bit hash bit-exactly.
///
/// For the commutative cases (Add, Mul) the sort key is the raw u64
/// hash — ordering is identical to the 128-bit path's when the
/// children happen to have distinct low-64 halves, which is the
/// overwhelmingly common case.
pub fn fp64_nullary(disc: u8) -> SchemeAFingerprint {
    use crate::launch_frontier::{fnv1a_lo_init, fnv1a_lo_step};
    SchemeAFingerprint(fnv1a_lo_step(fnv1a_lo_init(), disc as u64))
}

pub fn fp64_rat(value: i8) -> SchemeAFingerprint {
    fp64_rat_with_disc(5, value)
}

pub fn fp64_rat_with_disc(disc: u8, value: i8) -> SchemeAFingerprint {
    use crate::launch_frontier::{fnv1a_lo_init, fnv1a_lo_step};
    let mut h = fnv1a_lo_step(fnv1a_lo_init(), disc as u64);
    h = fnv1a_lo_step(h, value as i64 as u64);
    SchemeAFingerprint(h)
}

pub fn fp64_unary(disc: u8, child: SchemeAFingerprint) -> SchemeAFingerprint {
    use crate::launch_frontier::{fnv1a_lo_init, fnv1a_lo_step};
    let mut h = fnv1a_lo_step(fnv1a_lo_init(), disc as u64);
    h = fnv1a_lo_step(h, child.0);
    SchemeAFingerprint(h)
}

pub fn fp64_binary(
    disc: u8,
    left: SchemeAFingerprint,
    right: SchemeAFingerprint,
) -> SchemeAFingerprint {
    fp64_binary_with_commutativity(disc, left, right, is_commutative_disc(disc))
}

pub fn fp64_binary_with_commutativity(
    disc: u8,
    left: SchemeAFingerprint,
    right: SchemeAFingerprint,
    is_commutative: bool,
) -> SchemeAFingerprint {
    use crate::launch_frontier::{fnv1a_lo_init, fnv1a_lo_step};
    let (a, b) = if is_commutative && left.0 > right.0 {
        (right.0, left.0)
    } else {
        (left.0, right.0)
    };
    let mut h = fnv1a_lo_step(fnv1a_lo_init(), disc as u64);
    h = fnv1a_lo_step(h, a);
    h = fnv1a_lo_step(h, b);
    SchemeAFingerprint(h)
}

#[inline]
fn is_commutative_disc(disc: u8) -> bool {
    crate::launch_frontier::FrontierDiscLayout::eml().is_commutative(disc)
}

/// Target fingerprint for a named target (same set as
/// `launch_frontier::target_fingerprint` but in the Scheme A 64-bit
/// key space). Exposed so downstream `--features scheme-a` tooling
/// can look up a target without recomputing from disc constants.
pub fn scheme_a_target_fingerprint(name: &str) -> Option<SchemeAFingerprint> {
    let kind = crate::launch_frontier::frontier_target_kind(name)?;
    Some(scheme_a_target_fingerprint_for(kind))
}

struct SchemeATargetOps;

impl crate::launch_frontier::TargetFingerprintOps for SchemeATargetOps {
    type Fingerprint = SchemeAFingerprint;

    #[inline]
    fn nullary(disc: u8) -> Self::Fingerprint {
        fp64_nullary(disc)
    }

    #[inline]
    fn rat(disc: u8, value: i8) -> Self::Fingerprint {
        fp64_rat_with_disc(disc, value)
    }

    #[inline]
    fn unary(disc: u8, child: Self::Fingerprint) -> Self::Fingerprint {
        fp64_unary(disc, child)
    }

    #[inline]
    fn binary(
        disc: u8,
        left: Self::Fingerprint,
        right: Self::Fingerprint,
        is_commutative: bool,
    ) -> Self::Fingerprint {
        fp64_binary_with_commutativity(disc, left, right, is_commutative)
    }
}

fn scheme_a_target_fingerprint_for(
    kind: expr_dag::target_catalog::TargetKind,
) -> SchemeAFingerprint {
    crate::launch_frontier::target_fingerprint_for_ops::<SchemeATargetOps>(
        kind,
        crate::launch_frontier::FrontierDiscLayout::eml(),
    )
}

/// Seed fingerprints for the Scheme A 64-bit space, parallel to
/// `launch_frontier::default_binary_seeds`. Returned as `(leaf_byte,
/// SchemeAFingerprint)` tuples.
pub fn default_frontier_seeds_scheme_a_for_vars(
    target_vars: usize,
) -> Vec<(u8, SchemeAFingerprint)> {
    crate::launch_frontier::default_frontier_seeds_for_ops::<SchemeATargetOps>(
        crate::witness::WitnessSyntax::Eml,
        target_vars,
        crate::launch_frontier::FrontierDiscLayout::eml().rat_disc(),
    )
}

/// Seed fingerprints for the Scheme A 64-bit space, parallel to
/// `launch_frontier::default_binary_seeds`. Returned as `(leaf_byte,
/// SchemeAFingerprint)` tuples.
pub fn default_binary_seeds_scheme_a() -> Vec<(u8, SchemeAFingerprint)> {
    default_frontier_seeds_scheme_a_for_vars(2)
}
