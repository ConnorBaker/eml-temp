//! Frontier-DP search driver.
//!
//! Builds the set of canonical forms R_k layer by layer. For a basis
//! with arity `m`, valid sizes satisfy `K = m*n + 1`; EML uses binary
//! joins over `(a, b)` while TT uses ternary joins over `(a, b, c)`.
//! At each size k we compute every ordered decomposition of prior
//! layers, canonicalize the basis combine on GPU, and subtract
//! everything already seen at sizes < k. Each new canonical form is
//! remembered by its 128-bit structural fingerprint and by a *witness
//! bytecode* — one bytecode that evaluates to the form through the
//! kernel's canonicalization rules. The witness, not the canonical
//! form itself, is what later joins consume.
//!
//! The witness bytecode encoding is *concrete-leaf*: each leaf byte is
//! the basis-local leaf kind (`crate::witness` is the single source for
//! those bytes), and 255 is the basis combine opcode.
//! This differs from `crate::bytecode`'s position-indexed encoding used
//! by the Fuss-Catalan shape-enumeration search kernel; a single witness byte
//! sequence is reconstructable on its own without an assignment vector.
//!
//! ### Dedup architecture
//!
//! Host-side dedup is the dominant cost of the driver — ncu showed the
//! kernel only takes ~100 ms at K=17 for 100M pairs. To avoid the 91M
//! individual `Vec<u8>` allocations and hashmap inserts that a naïve
//! implementation would do, each layer keeps its witnesses in a flat
//! `Vec<u8>` arena (fixed stride = layer's K bytes). Dedup uses
//! parallel sort-unique against a sorted global fingerprint registry;
//! the final arena fill is parallel too.
//!
//! ### Validity side-channel
//!
//! The frontier kernel always emits three required parallel output
//! buffers per launch: `fingerprints_lo_out: [u64; N]`,
//! `fingerprints_hi_out: [u64; N]`, and `valid_out: [u8; N]`. It can
//! also emit an optional `form_class_out: [u8; N]` side channel when the
//! caller enables filtering or asks to dump class metadata. A slot's
//! 128-bit fingerprint is formed as `(hi[i] << 64) | lo[i]` and is
//! meaningful only when `valid[i] == 1`; `valid[i] == 0` means the
//! thread produced Undef or overflowed its per-thread pool. Host dedup
//! filters by the validity byte, not by any magic fingerprint value. This
//! replaces an earlier magic-sentinel scheme whose 2⁻⁶⁴ collision
//! probability per form dropped any real form whose FNV-1a hash
//! happened to equal 0.
//!
//! **Load-bearing invariant:** the output buffers are allocated
//! via `alloc_zeros`, so any slot NOT written by a kernel thread
//! stays as `valid = 0`. The kernel's contract is that every
//! thread with `global_id < total` writes both buffers exactly
//! once (either valid=1 with a hash, or valid=0 with zeros).
//! Threads with `global_id >= total` early-return without writing
//! — but those slots don't exist (buffers are sized `total`). If
//! either invariant breaks, silent data corruption can result;
//! the `fp.len() == valid.len()` assertion in the dedup loop is
//! the closest defensive check.
//!
//! ### Fingerprint width
//!
//! Fingerprints are 128-bit (two independent FNV-1a channels with
//! distinct init/prime constants). Expected collisions under
//! ideal-independence hashing at N forms is ~N² / 2¹²⁹:
//!
//! | Forms N | 64-bit single | 128-bit dual |
//! |---------|---------------|--------------|
//! | 10⁸     | ~0.03%        | ~1.5 × 10⁻²³ |
//! | 10⁹ (K=19) | ~2.7%      | ~1.5 × 10⁻²¹ |
//! | 10¹⁰ (K=21) | essentially certain | ~1.5 × 10⁻¹⁹ |
//!
//! FNV-1a is not a cryptographic hash and the dual channels are
//! not rigorously proven independent, so treat these as
//! ideal-case upper bounds on the collision rate.
//!
//! Costs that came with the width doubling (post-change ncu
//! measurements at K=17 on RTX 4090, sm_89):
//!
//! | Kernel           | Duration  | Compute % | Mem %   | Mem GB/s |
//! |------------------|-----------|-----------|---------|----------|
//! | search baseline  | 80 ms     | 81%       | 72%     | 80       |
//! | pilot (new 128-bit) | 188 ms | 34%       | 62%     | **608**  |
//! | pilot (old 64-bit)  | 97 ms  | 65%       | 83%     | 600      |
//! | frontier (new)    | 64 ms    | 76%       | 72%     | 326      |
//! | frontier (old)    | 50 ms    | 78%       | 70%     | 192      |
//!
//! Summary: **pilot ~2× slower; frontier ~28% slower**; search
//! unchanged (doesn't use fingerprints). The pilot kernel is now
//! firmly memory-bound — its compute SM throughput halved (65% →
//! 34%) because the doubled local-memory footprint stalls SMs
//! waiting on L2/DRAM. Frontier uses the hash only once per thread
//! (after the main combine work), so the slowdown is smaller.
//!
//! Other costs:
//!
//! * **Output memory roughly doubled**: from 9 B per thread (8 B fp +
//!   1 B valid, single-channel) to 17 B per thread after the 128-bit
//!   hash. The optional `form_class` side channel adds another 1 B when
//!   enabled. At K=19 (~1.17 B pairs in the largest decomp) the required
//!   output buffer is ~20 GB (~21 GB with classes); combined with ~19 GB
//!   of R_17 witnesses on-device, K=19 is near or over a 24 GB card's
//!   budget — must be processed layer-at-a-time with the witness arena
//!   on host, not simultaneously resident.
//! * **Host memory doubled**: `fps: Vec<u128>` is 16 B/entry vs
//!   8 B. `all_fps` at K=19 reaches ~16 GB host RAM.
//! * **Binary search is ~2× slower**: u128 comparisons compile to
//!   two `cmpq` instructions on x86_64 vs one for u64. The Phase-1
//!   dedup (N log N compares into the global fp registry) roughly
//!   doubles in CPU time.
//! * **Kernel local memory doubled**: `Fp128 h[POOL_SIZE]` is
//!   2 KiB/thread (was 1 KiB). With 4 blocks/SM × 256 threads
//!   that's 2 MiB per SM vs the L1's 100 KiB — heavy L2 traffic,
//!   reflected in the 608 GB/s memory throughput of the pilot
//!   kernel (60% of 4090's 1008 GB/s peak).
//!
//! These costs are deemed acceptable vs the collision risk the
//! 64-bit version had at K=19+. For K≤17 the 64-bit version was
//! fine empirically; the 128-bit version is forward-looking.

use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use expr_dag::kernel_syntax::KernelBasis;
use expr_dag::target_catalog::{
    KernelTargetBinaryOp, KernelTargetExprFolder, KernelTargetUnaryOp, TargetKind,
};
use rayon::prelude::*;
use std::marker::PhantomData;

#[cfg(feature = "scheme-a")]
use crate::module_image::SCHEME_A;
use crate::module_image::{KernelModuleSpec, frontier_module_for_base, load_kernel_module};
pub use crate::witness::{
    LEAF_NEGINF, LEAF_ONE, LEAF_TT_NEGINF, LEAF_TT_VAR2, LEAF_VAR0, LEAF_VAR1, OP_BASIS_WITNESS,
    OP_EML_WITNESS, OP_TT_WITNESS,
};
use crate::witness::{WitnessLeaf, WitnessSyntax};

/// Decomposition index inside a layer's `(ka, kb)` list.
pub type DecompIndex = u16;
/// Row-major pair index inside one decomposition: `i * num_b + j`.
/// K=21+ decompositions can exceed `u32::MAX` pairs, so every host-side
/// witness payload stores this as 64-bit even though the current CUDA
/// kernel still receives each side's length as `u32`.
pub type JoinIndex = u64;
pub type PairIndex = JoinIndex;
pub(crate) type Decomposition = (u32, u32);
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct JoinDecomposition {
    parts: [u32; MAX_FRONTIER_ARITY],
    arity: usize,
}
pub(crate) const MAX_FRONTIER_ARITY: usize = 3;
pub(crate) type PackedFilteredLevels = std::collections::HashMap<u32, (Vec<u8>, u64)>;

const PACKED_CANDIDATE_CLASS_BITS: u32 = 3;
const PACKED_CANDIDATE_DECOMP_BITS: u32 = 8;
const PACKED_CANDIDATE_PAIR_BITS: u32 =
    64 - PACKED_CANDIDATE_CLASS_BITS - PACKED_CANDIDATE_DECOMP_BITS;
const PACKED_CANDIDATE_PAIR_MASK: u64 = (1u64 << PACKED_CANDIDATE_PAIR_BITS) - 1;
const PACKED_CANDIDATE_DECOMP_MASK: u64 = (1u64 << PACKED_CANDIDATE_DECOMP_BITS) - 1;
const PACKED_CANDIDATE_CLASS_MASK: u64 = (1u64 << PACKED_CANDIDATE_CLASS_BITS) - 1;

#[inline]
pub(crate) fn ensure_packable_candidate_meta(
    d_idx: DecompIndex,
    pair_count: u64,
) -> Result<(), String> {
    if d_idx as u64 > PACKED_CANDIDATE_DECOMP_MASK {
        return Err(format!(
            "decomp index {d_idx} exceeds packed candidate limit {PACKED_CANDIDATE_DECOMP_MASK}"
        ));
    }
    if pair_count > 0 && pair_count - 1 > PACKED_CANDIDATE_PAIR_MASK {
        return Err(format!(
            "pair count {pair_count} exceeds packed candidate limit {}",
            PACKED_CANDIDATE_PAIR_MASK + 1
        ));
    }
    Ok(())
}

#[inline]
pub(crate) fn pack_candidate_meta(d_idx: DecompIndex, pair_idx: PairIndex, form_class: u8) -> u64 {
    debug_assert!((d_idx as u64) <= PACKED_CANDIDATE_DECOMP_MASK);
    debug_assert!(pair_idx <= PACKED_CANDIDATE_PAIR_MASK);
    debug_assert!((form_class as u64) <= PACKED_CANDIDATE_CLASS_MASK);
    pair_idx
        | ((d_idx as u64) << PACKED_CANDIDATE_PAIR_BITS)
        | ((form_class as u64) << (PACKED_CANDIDATE_PAIR_BITS + PACKED_CANDIDATE_DECOMP_BITS))
}

#[inline]
pub(crate) fn unpack_candidate_meta(meta: u64) -> (DecompIndex, PairIndex, u8) {
    let pair_idx = meta & PACKED_CANDIDATE_PAIR_MASK;
    let d_idx =
        ((meta >> PACKED_CANDIDATE_PAIR_BITS) & PACKED_CANDIDATE_DECOMP_MASK) as DecompIndex;
    let form_class = ((meta >> (PACKED_CANDIDATE_PAIR_BITS + PACKED_CANDIDATE_DECOMP_BITS))
        & PACKED_CANDIDATE_CLASS_MASK) as u8;
    (d_idx, pair_idx, form_class)
}

#[inline]
fn candidate_input_order(meta: u64) -> u64 {
    let pair_idx = meta & PACKED_CANDIDATE_PAIR_MASK;
    let d_idx = (meta >> PACKED_CANDIDATE_PAIR_BITS) & PACKED_CANDIDATE_DECOMP_MASK;
    (d_idx << PACKED_CANDIDATE_PAIR_BITS) | pair_idx
}

/// Host-side 128-bit frontier candidate. Keep this at 24 bytes:
/// two u64 fingerprint channels plus one packed metadata word. A
/// `(u128, u16, u64, u8)` tuple pads to 32 bytes on x86_64, which
/// makes the K=17 sort move ~0.7 GiB more data than necessary.
#[derive(Copy, Clone)]
pub(crate) struct Candidate128 {
    fp_lo: u64,
    fp_hi: u64,
    meta: u64,
}

impl Candidate128 {
    #[inline]
    fn new(fp_lo: u64, fp_hi: u64, meta: u64) -> Self {
        Self { fp_lo, fp_hi, meta }
    }

    #[inline]
    fn fp(self) -> u128 {
        fp128(self.fp_lo, self.fp_hi)
    }
}

fn uninit_slots<T>(len: usize) -> Vec<std::mem::MaybeUninit<T>> {
    let mut v = Vec::with_capacity(len);
    // SAFETY: `MaybeUninit<T>` may be uninitialized. Callers convert
    // with `assume_init_slots` only after writing every slot.
    unsafe {
        v.set_len(len);
    }
    v
}

unsafe fn assume_init_slots<T>(mut v: Vec<std::mem::MaybeUninit<T>>) -> Vec<T> {
    let ptr = v.as_mut_ptr() as *mut T;
    let len = v.len();
    let cap = v.capacity();
    std::mem::forget(v);
    // SAFETY: the caller guarantees all MaybeUninit<T> slots have
    // been written and `MaybeUninit<T>` has the same layout as T.
    unsafe { Vec::from_raw_parts(ptr, len, cap) }
}

#[inline]
pub fn split_pair_index(pair_idx: PairIndex, num_b: u64) -> (usize, usize) {
    debug_assert!(num_b > 0, "split_pair_index requires num_b > 0");
    ((pair_idx / num_b) as usize, (pair_idx % num_b) as usize)
}

#[inline]
pub(crate) fn split_join_index_fixed(
    mut join_idx: JoinIndex,
    counts: &[u64; MAX_FRONTIER_ARITY],
    arity: usize,
) -> [usize; MAX_FRONTIER_ARITY] {
    debug_assert!((2..=MAX_FRONTIER_ARITY).contains(&arity));
    let mut out = [0usize; MAX_FRONTIER_ARITY];
    for pos in (0..arity).rev() {
        let count = counts[pos];
        debug_assert!(count > 0, "split_join_index requires nonempty inputs");
        out[pos] = (join_idx % count) as usize;
        join_idx /= count;
    }
    out
}

impl JoinDecomposition {
    fn from_parts(parts: &[u32]) -> Self {
        assert!((2..=MAX_FRONTIER_ARITY).contains(&parts.len()));
        let mut out = [0u32; MAX_FRONTIER_ARITY];
        out[..parts.len()].copy_from_slice(parts);
        Self {
            parts: out,
            arity: parts.len(),
        }
    }

    fn binary(a: u32, b: u32) -> Self {
        Self::from_parts(&[a, b])
    }

    #[allow(dead_code)]
    fn ternary(a: u32, b: u32, c: u32) -> Self {
        Self::from_parts(&[a, b, c])
    }

    pub(crate) fn parts(&self) -> &[u32] {
        &self.parts[..self.arity]
    }
}

#[allow(dead_code)]
pub(crate) fn frontier_decompositions(k: u32) -> Vec<Decomposition> {
    frontier_decompositions_for_arity(k, 2)
        .expect("arity 2 is supported")
        .into_iter()
        .map(|decomp| (decomp.parts[0], decomp.parts[1]))
        .collect()
}

pub(crate) fn frontier_decompositions_for_arity(
    k: u32,
    arity: usize,
) -> Result<Vec<JoinDecomposition>, String> {
    if !(2..=MAX_FRONTIER_ARITY).contains(&arity) {
        return Err(format!(
            "frontier driver supports arity 2..={MAX_FRONTIER_ARITY}, got arity {arity}"
        ));
    }

    let mut decomps = Vec::new();
    let mut parts = [0u32; MAX_FRONTIER_ARITY];
    enumerate_frontier_decompositions(arity, 0, k.saturating_sub(1), &mut parts, &mut decomps);
    Ok(decomps)
}

fn enumerate_frontier_decompositions(
    arity: usize,
    pos: usize,
    remaining: u32,
    parts: &mut [u32; MAX_FRONTIER_ARITY],
    out: &mut Vec<JoinDecomposition>,
) {
    if pos == arity {
        if remaining == 0 {
            out.push(JoinDecomposition::from_parts(&parts[..arity]));
        }
        return;
    }

    let slots_left_after_this = arity - pos - 1;
    let min_rest = slots_left_after_this as u32;
    if remaining < min_rest {
        return;
    }

    let max_size = remaining - min_rest;
    let step = arity as u32;
    let mut size = 1u32;
    while size <= max_size {
        parts[pos] = size;
        enumerate_frontier_decompositions(arity, pos + 1, remaining - size, parts, out);
        size += step;
    }
}

#[inline]
#[allow(dead_code)]
pub(crate) fn skipped_pairs_from_filter(num_a: usize, num_b: usize, kept_b: u64) -> u64 {
    (num_a as u64).saturating_mul((num_b as u64).saturating_sub(kept_b))
}

// ---------- Form-class byte ----------
//
// Six-bucket classification of a retained frontier form's root. Kept
// in lockstep with the `FORM_CLASS_*` macros in `kernel_frontier.cuh`
// — they are the single source of truth for `BasisFrontierHooks` and
// the Implementation-0 histogram.
//
// `COMPOUND` covers any non-nullary root (Mul / Sub / Add / Ln / Exp
// / Recip in EML); that's the common case. The three Rat sub-buckets
// distinguish sign because `ln(Rat)` is Undef for non-positive inputs
// — a distinction the right-child filter (Implementation 3) uses.
pub const FORM_CLASS_COMPOUND: u8 = 0;
pub const FORM_CLASS_POS_RAT: u8 = 1;
pub const FORM_CLASS_ZERO: u8 = 2;
pub const FORM_CLASS_NEG_RAT: u8 = 3;
pub const FORM_CLASS_NEGINF: u8 = 4;
pub const FORM_CLASS_POSINF: u8 = 5;
pub const NUM_FORM_CLASSES: usize = 6;

/// Human-readable names for the six form-class buckets, indexed by the
/// class byte. Used by the histogram emitter and any debug/report
/// tooling that wants stable textual output.
pub const FORM_CLASS_NAMES: [&str; NUM_FORM_CLASSES] =
    ["compound", "pos_rat", "zero", "neg_rat", "neginf", "posinf"];

/// Canonical forms discovered at a single size k. Witnesses are packed
/// into `arena` with fixed `stride` bytes per entry; `fps[i]` is the
/// fingerprint of the witness at arena offset `i * stride`. The `fps`
/// array is sorted in ascending order so the layer's registry can be
/// merged into the global sorted array via an O(n + m) merge pass.
///
/// **Witness-representative contract.** Each witness is *a* form
/// with the stored fingerprint — it is NOT guaranteed to be the
/// shortest, cheapest, or structurally canonical representative of
/// its equivalence class. When several pairs at this layer produce
/// the same fingerprint, the dedup keeps the FIRST surviving
/// `(decomp_idx, pair_idx)` entry according to the fingerprint sort's
/// explicit input-order tie-breaker, which is reproducible across runs
/// but not meaningful beyond "a valid witness was available." Callers
/// that need a canonical
/// representative should post-process via the audit pipeline.
#[derive(Default)]
pub struct FrontierLevel {
    /// Flat storage: `num_forms * stride` bytes.
    pub arena: Vec<u8>,
    /// Bytes per witness (== k for layer k).
    pub stride: u32,
    /// Fingerprints parallel to arena rows, sorted ascending.
    /// 128-bit: expected-collision at K=19 (10⁹ forms) drops from
    /// ~2.7% (single 64-bit FNV) to ~1.5×10⁻²¹ (dual 64-bit FNVs
    /// treated as ideal-independent, N²/2¹²⁹).
    pub fps: Vec<u128>,
    /// Per-form root classification byte, parallel to `fps`. Populated
    /// by the frontier kernel; consumed by the histogram emitter and
    /// by the `BasisFrontierHooks::is_undef_as_child_at` filter. See
    /// `FORM_CLASS_*` constants for the bucket definitions. Empty
    /// (zero-length) for seed layers that don't run through the
    /// kernel — those leaves are classified host-side at seed time.
    pub form_classes: Vec<u8>,
}

impl FrontierLevel {
    pub fn num_forms(&self) -> usize {
        if !self.fps.is_empty() {
            return self.fps.len();
        }
        let stride = self.stride as usize;
        if stride == 0 {
            0
        } else {
            self.arena.len() / stride
        }
    }

    /// Slice view into witness `i`.
    pub fn witness(&self, i: usize) -> &[u8] {
        let s = self.stride as usize;
        &self.arena[i * s..i * s + s]
    }

    /// Histogram of form classes in this layer. `counts[c]` is the
    /// number of forms whose root classifies to bucket `c`. Returns an
    /// all-zero array if `form_classes` is empty (e.g., a legacy layer
    /// constructed before the instrumentation landed).
    ///
    /// Out-of-range bytes are a bug — the kernel should only ever emit
    /// bytes in `[0, NUM_FORM_CLASSES)`. Debug builds assert; release
    /// builds clamp to `NUM_FORM_CLASSES - 1` (POSINF bucket) to avoid
    /// an index-out-of-bounds panic while loudly mis-attributing so
    /// the drift is noticeable in the histogram output.
    pub fn form_class_histogram(&self) -> [u64; NUM_FORM_CLASSES] {
        let mut h = [0u64; NUM_FORM_CLASSES];
        for &c in &self.form_classes {
            debug_assert!(
                (c as usize) < NUM_FORM_CLASSES,
                "form_class byte {c} out of range [0, {NUM_FORM_CLASSES}); \
                 GPU kernel emitted a bad bucket"
            );
            let idx = (c as usize).min(NUM_FORM_CLASSES - 1);
            h[idx] += 1;
        }
        h
    }

    fn release_fingerprints(&mut self) {
        self.fps = Vec::new();
    }
}

/// Search state across layers. The sorted global `all_fps` array is
/// the single source of truth for "have we seen this fingerprint";
/// binary search into it gates whether a candidate is emitted into the
/// current layer.
pub struct FrontierIndex {
    /// Sorted union of all fingerprints observed so far. Binary search
    /// here is O(log |R|). |R| at K=17 is ~100M → 27 compares per probe.
    pub all_fps: Vec<u128>,
    /// Per-layer storage. Keyed by basis-valid k.
    pub levels: std::collections::HashMap<u32, FrontierLevel>,
    /// Reusable scratch buffer for the layer-end sorted merge into
    /// `all_fps`. At K=19 the merged output is ~16 GB (10⁹ × 16);
    /// reallocating per layer was a significant source of host-side
    /// churn. Held across layers and `std::mem::swap`'d on merge.
    merge_scratch: Vec<u128>,
}

impl Default for FrontierIndex {
    fn default() -> Self {
        Self {
            all_fps: Vec::new(),
            levels: std::collections::HashMap::new(),
            merge_scratch: Vec::new(),
        }
    }
}

impl FrontierIndex {
    /// Seed R_1 with the basis's leaves, using EML's leaf→class
    /// mapping. Callers with a non-EML basis should use
    /// [`seed_from_leaves_classified`] and supply the per-leaf class
    /// bytes directly, which avoids the EML-specific `LEAF_*`
    /// constants here.
    pub fn seed_from_leaves(&mut self, leaves: &[(u8, u128)]) {
        // Map EML leaf-byte → form class inline. Kept explicit so the
        // EML-specific dispatch is isolated to this one entry point;
        // `seed_from_leaves_classified` below is the basis-neutral
        // version. If this loop ever handles a basis with a different
        // leaf alphabet, it will silently misclassify — prefer
        // `seed_from_leaves_classified` for non-EML callers.
        let classified: Vec<(u8, u128, u8)> = leaves
            .iter()
            .map(|&(leaf, fp)| (leaf, fp, classify_eml_seed_leaf(leaf)))
            .collect();
        self.seed_from_leaves_classified(&classified);
    }

    /// Basis-neutral seed: each leaf carries its own form-class byte,
    /// so the frontier driver doesn't have to know the basis's leaf
    /// alphabet. Use this for non-EML bases.
    ///
    /// `classified` is `(leaf_byte, fingerprint, form_class)` per
    /// leaf. The seed layer is built in fingerprint-sorted order.
    pub fn seed_from_leaves_classified(&mut self, classified: &[(u8, u128, u8)]) {
        let mut entries: Vec<(u128, u8, u8)> = classified
            .iter()
            .map(|&(leaf, fp, class)| (fp, leaf, class))
            .collect();
        entries.sort_unstable_by_key(|(fp, _, _)| *fp);
        let arena: Vec<u8> = entries.iter().map(|(_, leaf, _)| *leaf).collect();
        let fps: Vec<u128> = entries.iter().map(|(fp, _, _)| *fp).collect();
        let form_classes: Vec<u8> = entries.iter().map(|(_, _, class)| *class).collect();
        self.all_fps = fps.clone();
        self.levels.insert(
            1,
            FrontierLevel {
                arena,
                stride: 1,
                fps,
                form_classes,
            },
        );
    }

    pub fn level(&self, k: u32) -> Option<&FrontierLevel> {
        self.levels.get(&k)
    }
}

/// Reusable device-side output buffers for the frontier join
/// kernel. Sized to the largest layer the caller has seen; grown
/// on demand.
///
/// Exposed as public + part of [`FrontierWorkspace`] so callers
/// running multiple `run_frontier_search_with` invocations can
/// amortize allocations across them. Single-shot callers using
/// [`run_frontier_search`] get a fresh workspace implicitly.
///
/// Safety: slots in these buffers are written unconditionally by
/// in-bounds kernel threads (see module doc's "Load-bearing
/// invariant"), so stale data from a previous call in unwritten
/// slots can't be read by host code as long as we bound reads to
/// the current call's `total` elements.
pub struct JoinOutputs {
    fp_lo: Option<CudaSlice<u64>>,
    fp_hi: Option<CudaSlice<u64>>,
    valid: Option<CudaSlice<u8>>,
    /// Per-pair form-class byte, parallel to `valid`. Populated by the
    /// frontier kernel at the same emission point as the fingerprint;
    /// meaningful only when `valid == 1`.
    form_class: Option<CudaSlice<u8>>,
    capacity: usize,
}

impl JoinOutputs {
    pub fn new() -> Self {
        Self {
            fp_lo: None,
            fp_hi: None,
            valid: None,
            form_class: None,
            capacity: 0,
        }
    }
}

/// Reusable state for the frontier DP driver. Owns the device
/// allocator state (currently the `JoinOutputs` pool) that an
/// outer loop wants to keep warm across successive
/// `run_frontier_search_with` calls. Use
/// [`FrontierWorkspace::default()`] to construct.
pub struct FrontierWorkspace {
    pub outputs: JoinOutputs,
    /// If false, the Implementation 3 child-position Undef filter is
    /// bypassed even when the basis's `BasisFrontierHooks` declares
    /// filter positions. Used by the filter-invariance tests in
    /// `tests/frontier_filter_invariance.rs` to verify that enabling
    /// the filter does not change the retained `R_k` set (only the
    /// work done to produce it). Default: false because current K=17
    /// measurements show the class side channel costs more than the
    /// skipped-pair savings.
    pub filter_enabled: bool,
    /// If true, keep the per-form class labels in each generated
    /// `FrontierLevel` even when `filter_enabled` is false. The filter
    /// implies collection automatically; this separate knob exists for
    /// diagnostics and invariance tests without paying the filter's
    /// witness-packing cost.
    pub collect_form_classes: bool,
    /// If true, the driver reclaims per-layer fingerprint vectors as
    /// soon as the global `all_fps` registry has absorbed them, and it
    /// drops full child levels after their final consumer layer. This
    /// is an opt-in bounded-retention mode for large-K measurement
    /// runs; default false preserves the historical "full index kept in
    /// memory" behavior for audit/debug callers.
    pub drop_after_last_use: bool,
    /// Levels to keep fully materialized even when
    /// `drop_after_last_use` is enabled. Use this when a benchmark or
    /// dump harness still needs the final per-level `fps` / arena
    /// artifacts after the run completes.
    pub retained_levels: std::collections::BTreeSet<u32>,
}

impl Default for FrontierWorkspace {
    fn default() -> Self {
        Self {
            outputs: JoinOutputs::new(),
            filter_enabled: false,
            collect_form_classes: false,
            drop_after_last_use: false,
            retained_levels: std::collections::BTreeSet::new(),
        }
    }
}

fn should_retain_level(retained_levels: &std::collections::BTreeSet<u32>, k: u32) -> bool {
    retained_levels.contains(&k)
}

fn frontier_last_use_layers(
    arity: usize,
    max_k: u32,
) -> Result<std::collections::HashMap<u32, u32>, String> {
    let mut last_use = std::collections::HashMap::new();
    let step = arity as u32;
    let first_join_k = step + 1;
    for k in (first_join_k..=max_k).step_by(step as usize) {
        let decomps = frontier_decompositions_for_arity(k, arity)?;
        for decomp in &decomps {
            for &child_k in decomp.parts() {
                last_use.insert(child_k, k);
            }
        }
    }
    Ok(last_use)
}

fn trim_level_fingerprints_if_unretained(
    index: &mut FrontierIndex,
    drop_after_last_use: bool,
    retained_levels: &std::collections::BTreeSet<u32>,
    k: u32,
) {
    if !drop_after_last_use || should_retain_level(retained_levels, k) {
        return;
    }
    if let Some(level) = index.levels.get_mut(&k) {
        level.release_fingerprints();
    }
}

fn drop_fully_consumed_levels(
    index: &mut FrontierIndex,
    drop_after_last_use: bool,
    retained_levels: &std::collections::BTreeSet<u32>,
    last_use_layers: &std::collections::HashMap<u32, u32>,
    completed_k: u32,
) {
    if !drop_after_last_use {
        return;
    }
    index.levels.retain(|&child_k, _| {
        if should_retain_level(retained_levels, child_k) {
            return true;
        }
        last_use_layers
            .get(&child_k)
            .map(|&last_k| last_k > completed_k)
            .unwrap_or(true)
    });
}

impl JoinOutputs {
    /// Grow the output buffers to at least `needed` elements.
    /// If already ≥ `needed`, does nothing.
    ///
    /// Allocation is transactional: new buffers are allocated in
    /// local temporaries first; only if all required buffers succeed
    /// do we install them into `self` (replacing + freeing the old ones).
    /// If any alloc fails, `self` remains at its previous valid
    /// state and the error propagates up. This replaces an earlier
    /// drop-then-alloc pattern that left `self` in an empty state
    /// on failure.
    ///
    /// `alloc_zeros` is used (vs uninitialized `alloc`) for safety:
    /// the kernel's contract is that every in-bounds thread writes
    /// every output slot, so uninitialized memory *should* be
    /// equivalent. The cost of zeroing is ~1 ms per GB, small vs
    /// kernel runtime. Kept as a belt for a suspenders-and-belt
    /// setup — a future kernel bug that skips writes would surface
    /// as valid=0 slots rather than garbage.
    fn ensure_capacity(
        &mut self,
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        needed: usize,
        collect_form_class: bool,
    ) -> Result<(), String> {
        if self.capacity >= needed && self.fp_lo.is_some() {
            if collect_form_class && self.form_class.is_none() {
                self.form_class = Some(
                    stream
                        .alloc_zeros::<u8>(self.capacity)
                        .map_err(|e| format!("JoinOutputs form_class alloc: {e}"))?,
                );
            }
            return Ok(());
        }
        // Allocate into temporaries first. If any allocation fails,
        // `self` stays at its current valid state — the previous
        // buffers aren't dropped until the swap succeeds.
        let new_fp_lo = stream
            .alloc_zeros::<u64>(needed)
            .map_err(|e| format!("JoinOutputs fp_lo alloc: {e}"))?;
        let new_fp_hi = stream
            .alloc_zeros::<u64>(needed)
            .map_err(|e| format!("JoinOutputs fp_hi alloc: {e}"))?;
        let new_valid = stream
            .alloc_zeros::<u8>(needed)
            .map_err(|e| format!("JoinOutputs valid alloc: {e}"))?;
        let new_form_class = if collect_form_class {
            Some(
                stream
                    .alloc_zeros::<u8>(needed)
                    .map_err(|e| format!("JoinOutputs form_class alloc: {e}"))?,
            )
        } else {
            None
        };
        // All required buffers succeeded — install. The old Option<CudaSlice>s
        // drop at the end of this block, implicitly freeing their
        // device memory.
        self.fp_lo = Some(new_fp_lo);
        self.fp_hi = Some(new_fp_hi);
        self.valid = Some(new_valid);
        self.form_class = new_form_class;
        self.capacity = needed;
        Ok(())
    }
}

/// Invoke the join kernel for a single (k_a, k_b) decomposition.
/// Returns `(fp_lo, fp_hi, valid, form_class, overflow_count)`: a
/// form's 128-bit fingerprint is `(fp_hi[i] << 64) | fp_lo[i]`,
/// meaningful iff `valid[i] == 1`.
///
/// `outputs` is a reusable device-buffer pool; pass the same
/// reference across all decompositions of a layer to amortize the
/// largest alloc. Each returned Vec reads only the first `total`
/// elements of the pool's backing buffer, so stale data in larger
/// buffers from earlier calls can't leak into the result.
pub(crate) fn launch_frontier_join(
    ctx: &std::sync::Arc<CudaContext>,
    func: &cudarc::driver::CudaFunction,
    outputs: &mut JoinOutputs,
    witnesses_a: &[u8],
    witness_len_a: u32,
    num_a_full: u64,
    witnesses_b: &[u8],
    witness_len_b: u32,
    num_b_full: u64,
    collect_form_class: bool,
) -> Result<(Vec<u64>, Vec<u64>, Vec<u8>, Vec<u8>, u32), String> {
    // Guard at the lowest level: if num_a or num_b exceeds u32 the
    // kernel would silently truncate, producing wrong indices. Every
    // caller of this function benefits from the check.
    if num_a_full > u32::MAX as u64 {
        return Err(format!(
            "launch_frontier_join: num_a={num_a_full} exceeds u32::MAX; \
             switch to u64 indexing before attempting larger K."
        ));
    }
    if num_b_full > u32::MAX as u64 {
        return Err(format!(
            "launch_frontier_join: num_b={num_b_full} exceeds u32::MAX."
        ));
    }
    let num_a = num_a_full as u32;
    let num_b = num_b_full as u32;
    let stream = ctx.default_stream();
    let total = num_a as u64 * num_b as u64;
    if total == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0));
    }

    // Same-layer optimization: when ka == kb the two witness slices
    // share a backing Vec, and uploading them twice wastes PCIe
    // bandwidth (non-trivial at K=19 where each upload is ~20 GB).
    // Detect via pointer+length equality and rebind both kernel
    // args to a single device buffer when possible.
    let same_buffer = std::ptr::eq(witnesses_a.as_ptr(), witnesses_b.as_ptr())
        && witnesses_a.len() == witnesses_b.len()
        && witness_len_a == witness_len_b;
    let d_witnesses_a = stream
        .memcpy_stod(witnesses_a)
        .map_err(|e| format!("witnesses_a upload: {e}"))?;
    let d_witnesses_b_owned: Option<CudaSlice<u8>> = if same_buffer {
        None
    } else {
        Some(
            stream
                .memcpy_stod(witnesses_b)
                .map_err(|e| format!("witnesses_b upload: {e}"))?,
        )
    };
    let d_witnesses_b_ref: &CudaSlice<u8> = if let Some(ref b) = d_witnesses_b_owned {
        b
    } else {
        &d_witnesses_a
    };

    // Reuse pooled output buffers, growing to fit if needed.
    outputs.ensure_capacity(&stream, total as usize, collect_form_class)?;
    let d_fp_lo = outputs
        .fp_lo
        .as_mut()
        .expect("ensure_capacity post-invariant");
    let d_fp_hi = outputs
        .fp_hi
        .as_mut()
        .expect("ensure_capacity post-invariant");
    let d_valid = outputs
        .valid
        .as_mut()
        .expect("ensure_capacity post-invariant");
    let mut d_overflow: CudaSlice<u32> = stream
        .alloc_zeros(1)
        .map_err(|e| format!("overflow counter alloc: {e}"))?;

    let block_size = 256u32;
    let grid = (total + block_size as u64 - 1) / block_size as u64;
    if grid > u32::MAX as u64 {
        return Err(format!("grid {grid} > u32::MAX"));
    }
    let cfg = LaunchConfig {
        grid_dim: (grid as u32, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };

    // `&mut *d_fp_lo` is a reborrow: `d_fp_lo` is
    // `&mut CudaSlice<u64>` (from `outputs.fp_lo.as_mut()`), and
    // cudarc's `.arg()` takes `&mut CudaSlice` *by value*, which
    // would consume `d_fp_lo` on the first call and break the
    // subsequent `.slice(..total_usize)` reads below. The reborrow
    // creates a fresh short-lived `&mut` that `.arg()` consumes
    // without moving the original. Same applies to the other output
    // slices. The optional form-class pointer is passed as null when
    // the caller does not need the filter side channel; the kernel
    // branches around classification in that case.
    let null_form_class: cudarc::driver::sys::CUdeviceptr = 0;
    unsafe {
        let mut builder = stream.launch_builder(func);
        builder
            .arg(&d_witnesses_a)
            .arg(&witness_len_a)
            .arg(&num_a)
            .arg(d_witnesses_b_ref)
            .arg(&witness_len_b)
            .arg(&num_b)
            .arg(&mut *d_fp_lo)
            .arg(&mut *d_fp_hi)
            .arg(&mut *d_valid);
        if collect_form_class {
            let d_form_class = outputs
                .form_class
                .as_mut()
                .expect("ensure_capacity post-invariant");
            builder.arg(&mut *d_form_class);
        } else {
            builder.arg(&null_form_class);
        }
        builder.arg(&mut d_overflow);
        builder
            .launch(cfg)
            .map_err(|e| format!("frontier_join launch: {e}"))?;
    }

    // Read only the current call's `total` elements even if the
    // pool buffer is larger from a previous call. cudarc's
    // `memcpy_dtov` reads the full slice, so slice down first.
    let total_usize = total as usize;
    let fp_lo_view = d_fp_lo.slice(..total_usize);
    let fp_hi_view = d_fp_hi.slice(..total_usize);
    let valid_view = d_valid.slice(..total_usize);
    let fp_lo = stream
        .memcpy_dtov(&fp_lo_view)
        .map_err(|e| format!("fp_lo D→H: {e}"))?;
    let fp_hi = stream
        .memcpy_dtov(&fp_hi_view)
        .map_err(|e| format!("fp_hi D→H: {e}"))?;
    let valid = stream
        .memcpy_dtov(&valid_view)
        .map_err(|e| format!("valid D→H: {e}"))?;
    let form_class = if collect_form_class {
        let d_form_class = outputs
            .form_class
            .as_ref()
            .expect("ensure_capacity post-invariant");
        let form_class_view = d_form_class.slice(..total_usize);
        stream
            .memcpy_dtov(&form_class_view)
            .map_err(|e| format!("form_class D→H: {e}"))?
    } else {
        Vec::new()
    };
    let overflow = stream
        .memcpy_dtov(&d_overflow)
        .map_err(|e| format!("overflow D→H: {e}"))?;
    Ok((fp_lo, fp_hi, valid, form_class, overflow[0]))
}

/// Invoke the ternary TT frontier join kernel for one `(k_a, k_b, k_c)`
/// decomposition. Mirrors [`launch_frontier_join`] but passes three
/// witness inputs to the arity-3 CUDA entry point.
pub(crate) fn launch_frontier_join_ternary(
    ctx: &std::sync::Arc<CudaContext>,
    func: &cudarc::driver::CudaFunction,
    outputs: &mut JoinOutputs,
    witnesses_a: &[u8],
    witness_len_a: u32,
    num_a_full: u64,
    witnesses_b: &[u8],
    witness_len_b: u32,
    num_b_full: u64,
    witnesses_c: &[u8],
    witness_len_c: u32,
    num_c_full: u64,
    collect_form_class: bool,
) -> Result<(Vec<u64>, Vec<u64>, Vec<u8>, Vec<u8>, u32), String> {
    for (name, n) in [
        ("num_a", num_a_full),
        ("num_b", num_b_full),
        ("num_c", num_c_full),
    ] {
        if n > u32::MAX as u64 {
            return Err(format!(
                "launch_frontier_join_ternary: {name}={n} exceeds u32::MAX"
            ));
        }
    }
    let num_a = num_a_full as u32;
    let num_b = num_b_full as u32;
    let num_c = num_c_full as u32;
    let total = num_a_full
        .checked_mul(num_b_full)
        .and_then(|x| x.checked_mul(num_c_full))
        .ok_or_else(|| "launch_frontier_join_ternary: tuple count overflow".to_string())?;
    if total == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0));
    }
    let total_usize =
        usize::try_from(total).map_err(|_| format!("tuple count {total} exceeds usize"))?;

    let stream = ctx.default_stream();
    let d_witnesses_a = stream
        .memcpy_stod(witnesses_a)
        .map_err(|e| format!("witnesses_a upload: {e}"))?;
    let same_ab = std::ptr::eq(witnesses_a.as_ptr(), witnesses_b.as_ptr())
        && witnesses_a.len() == witnesses_b.len()
        && witness_len_a == witness_len_b;
    let same_ac = std::ptr::eq(witnesses_a.as_ptr(), witnesses_c.as_ptr())
        && witnesses_a.len() == witnesses_c.len()
        && witness_len_a == witness_len_c;
    let same_bc = std::ptr::eq(witnesses_b.as_ptr(), witnesses_c.as_ptr())
        && witnesses_b.len() == witnesses_c.len()
        && witness_len_b == witness_len_c;
    let d_witnesses_b_owned: Option<CudaSlice<u8>> = if same_ab {
        None
    } else {
        Some(
            stream
                .memcpy_stod(witnesses_b)
                .map_err(|e| format!("witnesses_b upload: {e}"))?,
        )
    };
    let d_witnesses_c_owned: Option<CudaSlice<u8>> = if same_ac || same_bc {
        None
    } else {
        Some(
            stream
                .memcpy_stod(witnesses_c)
                .map_err(|e| format!("witnesses_c upload: {e}"))?,
        )
    };
    let d_witnesses_b_ref: &CudaSlice<u8> = d_witnesses_b_owned.as_ref().unwrap_or(&d_witnesses_a);
    let d_witnesses_c_ref: &CudaSlice<u8> = if same_ac {
        &d_witnesses_a
    } else if same_bc {
        d_witnesses_b_ref
    } else {
        d_witnesses_c_owned
            .as_ref()
            .expect("C uploaded when not aliased")
    };

    outputs.ensure_capacity(&stream, total_usize, collect_form_class)?;
    let d_fp_lo = outputs
        .fp_lo
        .as_mut()
        .expect("ensure_capacity post-invariant");
    let d_fp_hi = outputs
        .fp_hi
        .as_mut()
        .expect("ensure_capacity post-invariant");
    let d_valid = outputs
        .valid
        .as_mut()
        .expect("ensure_capacity post-invariant");
    let mut d_overflow: CudaSlice<u32> = stream
        .alloc_zeros(1)
        .map_err(|e| format!("overflow counter alloc: {e}"))?;

    let block_size = 256u32;
    let grid = (total + block_size as u64 - 1) / block_size as u64;
    if grid > u32::MAX as u64 {
        return Err(format!("grid {grid} > u32::MAX"));
    }
    let cfg = LaunchConfig {
        grid_dim: (grid as u32, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };

    let null_form_class: cudarc::driver::sys::CUdeviceptr = 0;
    unsafe {
        let mut builder = stream.launch_builder(func);
        builder
            .arg(&d_witnesses_a)
            .arg(&witness_len_a)
            .arg(&num_a)
            .arg(d_witnesses_b_ref)
            .arg(&witness_len_b)
            .arg(&num_b)
            .arg(d_witnesses_c_ref)
            .arg(&witness_len_c)
            .arg(&num_c)
            .arg(&mut *d_fp_lo)
            .arg(&mut *d_fp_hi)
            .arg(&mut *d_valid);
        if collect_form_class {
            let d_form_class = outputs
                .form_class
                .as_mut()
                .expect("ensure_capacity post-invariant");
            builder.arg(&mut *d_form_class);
        } else {
            builder.arg(&null_form_class);
        }
        builder.arg(&mut d_overflow);
        builder
            .launch(cfg)
            .map_err(|e| format!("frontier_join_ternary launch: {e}"))?;
    }

    let fp_lo = stream
        .memcpy_dtov(&d_fp_lo.slice(..total_usize))
        .map_err(|e| format!("fp_lo D->H: {e}"))?;
    let fp_hi = stream
        .memcpy_dtov(&d_fp_hi.slice(..total_usize))
        .map_err(|e| format!("fp_hi D->H: {e}"))?;
    let valid = stream
        .memcpy_dtov(&d_valid.slice(..total_usize))
        .map_err(|e| format!("valid D->H: {e}"))?;
    let form_class = if collect_form_class {
        let d_form_class = outputs
            .form_class
            .as_ref()
            .expect("ensure_capacity post-invariant");
        stream
            .memcpy_dtov(&d_form_class.slice(..total_usize))
            .map_err(|e| format!("form_class D->H: {e}"))?
    } else {
        Vec::new()
    };
    let overflow = stream
        .memcpy_dtov(&d_overflow)
        .map_err(|e| format!("overflow D->H: {e}"))?;
    Ok((fp_lo, fp_hi, valid, form_class, overflow[0]))
}

// ---------- CPU-side 128-bit fingerprint computation ----------
//
// Mirrors the device `pool_subtree_hash` exactly. Two independent
// 64-bit FNV channels produce a 128-bit fingerprint used everywhere
// downstream. Constants must match `kernel_pilot_fingerprint.cuh`
// (fnv1a_{lo,hi}_init / _step). Any drift is caught by the
// kernel-round-trip test in `tests/kernel_hash_crosscheck.rs`.
//
// ### Constant selection
//
// Low channel: the original FNV-1a 64-bit constants from Noll's
// paper — offset basis 0xcbf29ce484222325, prime 0x100000001b3.
// Well-studied avalanche properties.
//
// High channel: a second FNV instance with constants chosen so the
// two channels' outputs are (practically) statistically independent:
//   - init = (golden-ratio const ^ π-approx const)
//       0x176646e000000000 ^ 0x9e3779b97f4a7c15
//     The π-derivation (176646e0… ≈ π·2⁶¹) and golden-ratio constant
//     share no factors; XORing produces a "nothing-up-my-sleeve"
//     value distant from the low channel's init in Hamming distance.
//   - prime = 0xc6bc279692b5c323, a large 64-bit prime recommended
//     by the xxHash literature as unrelated to FNV's 0x100000001b3.
//
// Independence is not rigorously proven — FNV is not a cryptographic
// hash. Under the ideal-independence assumption, collision rate at
// K=19 (10⁹ forms) is ~(10⁹)² / 2¹²⁹ ≈ 1.5×10⁻²¹; at K=21 (10¹⁰
// forms) ~1.5×10⁻¹⁹. The kernel-hash cross-check test verifies
// bit-exact agreement between CPU and GPU implementations of these
// constants; hash quality under adversarial inputs is a separate
// question that would require measurement.
//
// Endianness: the `fp128(lo, hi)` packing is
// `((hi as u128) << 64) | (lo as u128)`. This is
// endianness-neutral on a little-endian host (every CUDA host in
// practice); on big-endian hosts the bit pattern differs but the
// u128 ordering semantics are preserved. The static assert below
// fails the build on big-endian hosts to keep the invariant
// explicit.

const FNV_LO_INIT: u64 = 0xcbf29ce484222325;
const FNV_LO_PRIME: u64 = 0x100000001b3;
const FNV_HI_INIT: u64 = 0x176646e000000000 ^ 0x9e3779b97f4a7c15;
const FNV_HI_PRIME: u64 = 0xc6bc279692b5c323;

// Little-endian host assumption: Rust's u128 layout and cudarc's
// device-to-host memcpy both assume little-endian, and the
// `fp128()` packing formula is only meaningful under that
// assumption. Every platform cudarc supports today is LE, but
// enforce explicitly so a future port to BE fails loudly.
const _: () = assert!(
    cfg!(target_endian = "little"),
    "gpu-search requires a little-endian host for fp128 packing"
);

#[inline]
pub fn fnv1a_lo_step(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(FNV_LO_PRIME)
}
#[inline]
pub fn fnv1a_hi_step(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(FNV_HI_PRIME)
}

/// Initial state of the low hash channel. Exposed for tests that
/// want to reproduce the kernel's hash bit-exactly.
pub const fn fnv1a_lo_init() -> u64 {
    FNV_LO_INIT
}
/// Initial state of the high hash channel.
pub const fn fnv1a_hi_init() -> u64 {
    FNV_HI_INIT
}

/// Combine two 64-bit halves into the 128-bit fingerprint used
/// host-side. Matches the kernel's `(hi << 64) | lo` layout.
#[inline]
pub fn fp128(lo: u64, hi: u64) -> u128 {
    ((hi as u128) << 64) | (lo as u128)
}

/// Nullary leaf fingerprint: disc alone determines the hash.
/// Exposed `pub(crate)` so the kernel-hash cross-check test can
/// use a single source of truth.
pub fn nullary_fingerprint(disc: u8) -> u128 {
    let lo = fnv1a_lo_step(FNV_LO_INIT, disc as u64);
    let hi = fnv1a_hi_step(FNV_HI_INIT, disc as u64);
    fp128(lo, hi)
}

/// Unary compound-node fingerprint: disc + child's fingerprint.
pub fn unary_fp(disc: u8, child: u128) -> u128 {
    let (c_lo, c_hi) = (child as u64, (child >> 64) as u64);
    let mut lo = fnv1a_lo_step(FNV_LO_INIT, disc as u64);
    let mut hi = fnv1a_hi_step(FNV_HI_INIT, disc as u64);
    lo = fnv1a_lo_step(lo, c_lo);
    hi = fnv1a_hi_step(hi, c_hi);
    fp128(lo, hi)
}

/// Binary compound-node fingerprint: disc + left + right.
///
/// For commutative discs (Add=10, Mul=11), children are sorted
/// lexicographically by (hi, lo) before folding so the fingerprint
/// is invariant under intern order. This mirrors the kernel-side
/// sort in `pool_subtree_hash`; the two algorithms must stay in
/// lockstep or the kernel/CPU cross-check will fail.
pub fn binary_fp_with_commutativity(
    disc: u8,
    left: u128,
    right: u128,
    is_commutative: bool,
) -> u128 {
    let (l_lo, l_hi) = (left as u64, (left >> 64) as u64);
    let (r_lo, r_hi) = (right as u64, (right >> 64) as u64);
    let ((a_lo, a_hi), (b_lo, b_hi)) = if is_commutative && (l_hi, l_lo) > (r_hi, r_lo) {
        ((r_lo, r_hi), (l_lo, l_hi))
    } else {
        ((l_lo, l_hi), (r_lo, r_hi))
    };
    let mut lo = fnv1a_lo_step(FNV_LO_INIT, disc as u64);
    let mut hi = fnv1a_hi_step(FNV_HI_INIT, disc as u64);
    lo = fnv1a_lo_step(lo, a_lo);
    lo = fnv1a_lo_step(lo, b_lo);
    hi = fnv1a_hi_step(hi, a_hi);
    hi = fnv1a_hi_step(hi, b_hi);
    fp128(lo, hi)
}

pub fn binary_fp(disc: u8, left: u128, right: u128) -> u128 {
    binary_fp_with_commutativity(
        disc,
        left,
        right,
        FrontierDiscLayout::eml().is_commutative(disc),
    )
}

/// Rat literal fingerprint: (disc=Rat, value). Exposed `pub(crate)`
/// so tests can reach it without re-declaring constants.
pub fn rat_fingerprint(value: i8) -> u128 {
    rat_fingerprint_with_disc(5, value)
}

pub fn rat_fingerprint_with_disc(disc: u8, value: i8) -> u128 {
    let mut lo = fnv1a_lo_step(FNV_LO_INIT, disc as u64);
    let mut hi = fnv1a_hi_step(FNV_HI_INIT, disc as u64);
    lo = fnv1a_lo_step(lo, value as i64 as u64);
    hi = fnv1a_hi_step(hi, value as i64 as u64);
    fp128(lo, hi)
}

pub(crate) fn default_frontier_seeds_for_ops<O: TargetFingerprintOps>(
    syntax: WitnessSyntax,
    target_vars: usize,
    rat_disc: u8,
) -> Vec<(u8, O::Fingerprint)> {
    let alphabet = syntax.alphabet();
    assert!(
        target_vars <= alphabet.var_count as usize,
        "{} frontier seed target_vars={} exceeds witness var_count={}",
        alphabet.op_name,
        target_vars,
        alphabet.var_count
    );
    let mut seeds = Vec::with_capacity(target_vars + 2);
    seeds.push((LEAF_ONE, O::rat(rat_disc, 1)));
    for idx in 0..target_vars {
        let leaf = syntax
            .var_to_leaf(idx as u32)
            .unwrap_or_else(|| unreachable!("target_vars was checked against witness var_count"));
        seeds.push((leaf, O::nullary(3 + idx as u8)));
    }
    seeds.push((syntax.neginf_leaf(), O::nullary(1)));
    seeds
}

pub fn default_frontier_seeds_for_vars(target_vars: usize) -> Vec<(u8, u128)> {
    default_frontier_seeds_for_basis(KernelBasis::Eml, target_vars)
}

pub fn default_frontier_seeds_tt_for_vars(target_vars: usize) -> Vec<(u8, u128)> {
    default_frontier_seeds_for_basis(KernelBasis::Tt, target_vars)
}

pub fn default_frontier_seeds_for_basis(basis: KernelBasis, target_vars: usize) -> Vec<(u8, u128)> {
    default_frontier_seeds_for_ops::<Fp128TargetOps>(
        WitnessSyntax::for_basis(basis),
        target_vars,
        FrontierDiscLayout::for_basis(basis).rat_disc(),
    )
}

pub fn default_binary_seeds() -> Vec<(u8, u128)> {
    default_frontier_seeds_for_vars(2)
}

pub fn default_binary_seeds_tt() -> Vec<(u8, u128)> {
    default_frontier_seeds_tt_for_vars(2)
}

pub(crate) fn frontier_target_kind(name: &str) -> Option<TargetKind> {
    let target = expr_dag::target_catalog::get(name)?;
    target.gpu_supported().then_some(target)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct FrontierDiscLayout {
    rat: u8,
    exp: u8,
    ln: u8,
    recip: u8,
    sub: u8,
    add: u8,
    mul: u8,
}

impl FrontierDiscLayout {
    pub(crate) fn for_basis(basis: KernelBasis) -> Self {
        let rat = 3u8
            .checked_add(
                u8::try_from(basis.max_vars())
                    .expect("basis max_vars must fit witness disc layout"),
            )
            .expect("basis max_vars overflowed witness disc layout");
        let exp = rat
            .checked_add(1)
            .expect("basis max_vars overflowed witness disc layout");
        let ln = rat
            .checked_add(2)
            .expect("basis max_vars overflowed witness disc layout");
        let recip = rat
            .checked_add(3)
            .expect("basis max_vars overflowed witness disc layout");
        let sub = rat
            .checked_add(4)
            .expect("basis max_vars overflowed witness disc layout");
        let add = rat
            .checked_add(5)
            .expect("basis max_vars overflowed witness disc layout");
        let mul = rat
            .checked_add(6)
            .expect("basis max_vars overflowed witness disc layout");
        Self {
            rat,
            exp,
            ln,
            recip,
            sub,
            add,
            mul,
        }
    }

    pub(crate) const fn eml() -> Self {
        Self {
            rat: 5,
            exp: 6,
            ln: 7,
            recip: 8,
            sub: 9,
            add: 10,
            mul: 11,
        }
    }

    pub(crate) const fn rat_disc(self) -> u8 {
        self.rat
    }

    pub(crate) const fn unary_disc(self, op: KernelTargetUnaryOp) -> u8 {
        match op {
            KernelTargetUnaryOp::Exp => self.exp,
            KernelTargetUnaryOp::Ln => self.ln,
            KernelTargetUnaryOp::Recip => self.recip,
        }
    }

    pub(crate) const fn binary_disc(self, op: KernelTargetBinaryOp) -> u8 {
        match op {
            KernelTargetBinaryOp::Sub => self.sub,
            KernelTargetBinaryOp::Add => self.add,
            KernelTargetBinaryOp::Mul => self.mul,
        }
    }

    #[inline]
    pub(crate) fn is_commutative(self, disc: u8) -> bool {
        disc == self.add || disc == self.mul
    }
}

pub(crate) trait TargetFingerprintOps {
    type Fingerprint: Copy;

    fn nullary(disc: u8) -> Self::Fingerprint;
    fn rat(disc: u8, value: i8) -> Self::Fingerprint;
    fn unary(disc: u8, child: Self::Fingerprint) -> Self::Fingerprint;
    fn binary(
        disc: u8,
        left: Self::Fingerprint,
        right: Self::Fingerprint,
        is_commutative: bool,
    ) -> Self::Fingerprint;
}

struct Fp128TargetOps;

impl TargetFingerprintOps for Fp128TargetOps {
    type Fingerprint = u128;

    #[inline]
    fn nullary(disc: u8) -> Self::Fingerprint {
        nullary_fingerprint(disc)
    }

    #[inline]
    fn rat(disc: u8, value: i8) -> Self::Fingerprint {
        rat_fingerprint_with_disc(disc, value)
    }

    #[inline]
    fn unary(disc: u8, child: Self::Fingerprint) -> Self::Fingerprint {
        unary_fp(disc, child)
    }

    #[inline]
    fn binary(
        disc: u8,
        left: Self::Fingerprint,
        right: Self::Fingerprint,
        is_commutative: bool,
    ) -> Self::Fingerprint {
        binary_fp_with_commutativity(disc, left, right, is_commutative)
    }
}

struct TargetExprFingerprintFolder<O: TargetFingerprintOps> {
    layout: FrontierDiscLayout,
    _ops: PhantomData<O>,
}

impl<O: TargetFingerprintOps> TargetExprFingerprintFolder<O> {
    fn new(layout: FrontierDiscLayout) -> Self {
        Self {
            layout,
            _ops: PhantomData,
        }
    }
}

impl<O: TargetFingerprintOps> KernelTargetExprFolder for TargetExprFingerprintFolder<O> {
    type Output = O::Fingerprint;

    fn var(&mut self, idx: u8) -> Self::Output {
        O::nullary(3 + idx)
    }

    fn rat(&mut self, value: i8) -> Self::Output {
        O::rat(self.layout.rat_disc(), value)
    }

    fn unary(&mut self, op: KernelTargetUnaryOp, child: Self::Output) -> Self::Output {
        O::unary(self.layout.unary_disc(op), child)
    }

    fn binary(
        &mut self,
        op: KernelTargetBinaryOp,
        left: Self::Output,
        right: Self::Output,
    ) -> Self::Output {
        let disc = self.layout.binary_disc(op);
        O::binary(disc, left, right, op.is_commutative())
    }
}

pub(crate) fn target_fingerprint_for_ops<O: TargetFingerprintOps>(
    kind: TargetKind,
    layout: FrontierDiscLayout,
) -> O::Fingerprint {
    let expr = kind
        .kernel_expr()
        .unwrap_or_else(|| panic!("GPU target {} missing kernel expression", kind.name()));
    expr.fold(&mut TargetExprFingerprintFolder::<O>::new(layout))
}

pub fn target_fingerprint(name: &str) -> Option<u128> {
    target_fingerprint_for_basis(KernelBasis::Eml, name)
}

pub fn tt_target_fingerprint(name: &str) -> Option<u128> {
    target_fingerprint_for_basis(KernelBasis::Tt, name)
}

pub fn target_fingerprint_for_basis(basis: KernelBasis, name: &str) -> Option<u128> {
    frontier_target_kind(name).map(|kind| {
        target_fingerprint_for_ops::<Fp128TargetOps>(kind, FrontierDiscLayout::for_basis(basis))
    })
}

pub struct FrontierSearchResult {
    pub per_level_sizes: Vec<(u32, u64)>,
    pub per_layer_timing: Vec<LayerTiming>,
    /// First K at which `target_fingerprint` (if provided) was observed.
    pub target_k: Option<u32>,
    /// Witness bytecode at the first observed target hit, if any.
    /// `None` when no target was supplied or the target wasn't reached
    /// within `max_k`.
    pub target_witness: Option<Vec<u8>>,
    pub total_pairs: u64,
    pub total_overflow: u64,
    /// Frontier index. In the default workspace mode this is the full
    /// per-layer structure; in bounded-retention mode some prior levels
    /// may have had their `fps` vectors released or been dropped after
    /// their final consumer layer.
    pub index: FrontierIndex,
}

pub struct LayerTiming {
    pub k: u32,
    pub pairs: u64,
    pub kernel_ms: u64,
    pub dedup_ms: u64,
    pub arena_ms: u64,
    pub merge_ms: u64,
    pub new_forms: u64,
    /// Per-bucket count of this layer's surviving forms, indexed by
    /// the `FORM_CLASS_*` constants. Computed from the kernel's
    /// per-pair form-class byte after dedup, so it reflects only
    /// retained (valid, unique) forms. Parallel to
    /// `FORM_CLASS_NAMES` for readable display.
    pub form_class_histogram: [u64; NUM_FORM_CLASSES],
}

#[derive(Clone, Copy)]
pub(crate) struct FrontierBasisSpec {
    pub(crate) name: &'static str,
    pub(crate) arity: usize,
    pub(crate) op_byte: u8,
    pub(crate) syntax: WitnessSyntax,
    pub(crate) module: &'static KernelModuleSpec,
    pub(crate) kernel_name: &'static str,
}

impl FrontierBasisSpec {
    pub(crate) fn for_basis(basis: KernelBasis) -> Result<Self, String> {
        let (module, kernel_name) = frontier_module_for_base(basis.as_str()).ok_or_else(|| {
            format!(
                "frontier has no AOT kernel image for base '{}' with arity {}",
                basis.as_str(),
                basis.arity()
            )
        })?;
        Ok(Self {
            name: basis.as_str(),
            arity: basis.arity() as usize,
            op_byte: OP_BASIS_WITNESS,
            syntax: WitnessSyntax::for_basis(basis),
            module,
            kernel_name,
        })
    }
}

pub(crate) fn classify_seed_leaf(syntax: WitnessSyntax, leaf: u8) -> u8 {
    match syntax.decode_leaf(leaf) {
        Some(WitnessLeaf::One) => FORM_CLASS_POS_RAT,
        Some(WitnessLeaf::NegInf) => FORM_CLASS_NEGINF,
        Some(WitnessLeaf::Var(_)) | None => FORM_CLASS_COMPOUND,
    }
}

pub(crate) fn classify_eml_seed_leaf(leaf: u8) -> u8 {
    classify_seed_leaf(WitnessSyntax::Eml, leaf)
}

fn classify_seed_leaves(seed_leaves: &[(u8, u128)], syntax: WitnessSyntax) -> Vec<(u8, u128, u8)> {
    seed_leaves
        .iter()
        .map(|&(leaf, fp)| (leaf, fp, classify_seed_leaf(syntax, leaf)))
        .collect()
}

struct JoinDecompSrc<'a> {
    witnesses: [&'a [u8]; MAX_FRONTIER_ARITY],
    strides: [usize; MAX_FRONTIER_ARITY],
    counts: [u64; MAX_FRONTIER_ARITY],
    arity: usize,
}

impl<'a> JoinDecompSrc<'a> {
    fn empty(arity: usize) -> Self {
        Self {
            witnesses: [&[][..], &[][..], &[][..]],
            strides: [0; MAX_FRONTIER_ARITY],
            counts: [0; MAX_FRONTIER_ARITY],
            arity,
        }
    }

    fn row(&self, pos: usize, index: usize) -> &'a [u8] {
        let stride = self.strides[pos];
        let start = index * stride;
        &self.witnesses[pos][start..start + stride]
    }

    fn witness_len(&self) -> usize {
        self.strides[..self.arity].iter().sum::<usize>() + 1
    }
}

fn build_join_witness(src: &JoinDecompSrc<'_>, join_idx: JoinIndex, op_byte: u8) -> Vec<u8> {
    let indices = split_join_index_fixed(join_idx, &src.counts, src.arity);
    let mut out = Vec::with_capacity(src.witness_len());
    for (pos, &idx) in indices.iter().enumerate().take(src.arity) {
        out.extend_from_slice(src.row(pos, idx));
    }
    out.push(op_byte);
    out
}

unsafe fn write_join_witness(
    src: &JoinDecompSrc<'_>,
    join_idx: JoinIndex,
    op_byte: u8,
    dst: *mut u8,
) {
    let indices = split_join_index_fixed(join_idx, &src.counts, src.arity);
    let mut offset = 0usize;
    for (pos, &idx) in indices.iter().enumerate().take(src.arity) {
        let w = src.row(pos, idx);
        // SAFETY: caller provides a disjoint row with exactly
        // `src.witness_len()` bytes. This loop writes each child
        // witness contiguously and advances by its stride.
        unsafe {
            std::ptr::copy_nonoverlapping(w.as_ptr(), dst.add(offset), w.len());
        }
        offset += w.len();
    }
    unsafe {
        dst.add(offset).write(op_byte);
    }
}

/// Drive the frontier DP up to `max_k` with a fresh workspace.
/// For single-shot callers this is all you need.
pub fn run_frontier_search(
    seed_leaves: &[(u8, u128)],
    target_fingerprint: Option<u128>,
    max_k: u32,
) -> Result<FrontierSearchResult, String> {
    run_frontier_search_for_basis(KernelBasis::Eml, seed_leaves, target_fingerprint, max_k)
}

/// Drive TT's ternary frontier DP up to `max_k` with a fresh workspace.
pub fn run_frontier_search_tt(
    seed_leaves: &[(u8, u128)],
    target_fingerprint: Option<u128>,
    max_k: u32,
) -> Result<FrontierSearchResult, String> {
    run_frontier_search_for_basis(KernelBasis::Tt, seed_leaves, target_fingerprint, max_k)
}

pub fn run_frontier_search_for_basis(
    basis: KernelBasis,
    seed_leaves: &[(u8, u128)],
    target_fingerprint: Option<u128>,
    max_k: u32,
) -> Result<FrontierSearchResult, String> {
    let mut workspace = FrontierWorkspace::default();
    run_frontier_search_for_basis_with(
        basis,
        seed_leaves,
        target_fingerprint,
        max_k,
        &mut workspace,
    )
}

/// Drive the frontier DP up to `max_k`, reusing the given workspace
/// for device buffer allocations. If `target_fingerprint` is
/// `Some(fp)`, the search records the first layer at which that fp
/// appears in `target_k` (but does not early-terminate — we always
/// build every layer up to `max_k` so `index` is fully populated for
/// downstream tools).
///
/// Across repeated calls, the workspace keeps its largest-allocated
/// device buffers, so subsequent searches at similar scales avoid
/// re-alloc. Callers running many searches (e.g., a sweep over
/// different targets or `max_k` values) should construct a single
/// `FrontierWorkspace::default()` and thread it through.
pub fn run_frontier_search_with(
    seed_leaves: &[(u8, u128)],
    target_fingerprint: Option<u128>,
    max_k: u32,
    workspace: &mut FrontierWorkspace,
) -> Result<FrontierSearchResult, String> {
    run_frontier_search_for_basis_with(
        KernelBasis::Eml,
        seed_leaves,
        target_fingerprint,
        max_k,
        workspace,
    )
}

/// Drive TT's ternary frontier DP up to `max_k`, reusing a workspace.
pub fn run_frontier_search_tt_with(
    seed_leaves: &[(u8, u128)],
    target_fingerprint: Option<u128>,
    max_k: u32,
    workspace: &mut FrontierWorkspace,
) -> Result<FrontierSearchResult, String> {
    run_frontier_search_for_basis_with(
        KernelBasis::Tt,
        seed_leaves,
        target_fingerprint,
        max_k,
        workspace,
    )
}

pub fn run_frontier_search_for_basis_with(
    basis: KernelBasis,
    seed_leaves: &[(u8, u128)],
    target_fingerprint: Option<u128>,
    max_k: u32,
    workspace: &mut FrontierWorkspace,
) -> Result<FrontierSearchResult, String> {
    let spec = FrontierBasisSpec::for_basis(basis)?;
    if basis == KernelBasis::Eml {
        return run_frontier_search_basis_with::<EmlFrontierHooks>(
            spec,
            seed_leaves,
            target_fingerprint,
            max_k,
            workspace,
        );
    }
    if basis == KernelBasis::Tt {
        return run_frontier_search_basis_with::<TtFrontierHooks>(
            spec,
            seed_leaves,
            target_fingerprint,
            max_k,
            workspace,
        );
    }
    match basis.arity() {
        2 => run_frontier_search_basis_with::<NoFilterFrontierHooks<2>>(
            spec,
            seed_leaves,
            target_fingerprint,
            max_k,
            workspace,
        ),
        3 => run_frontier_search_basis_with::<NoFilterFrontierHooks<3>>(
            spec,
            seed_leaves,
            target_fingerprint,
            max_k,
            workspace,
        ),
        other => Err(format!(
            "frontier host driver currently supports generated arity 2 or 3 kernels, got arity {other} for base '{}'",
            basis.as_str()
        )),
    }
}

fn run_frontier_search_basis_with<H: BasisFrontierHooks>(
    spec: FrontierBasisSpec,
    seed_leaves: &[(u8, u128)],
    target_fingerprint: Option<u128>,
    max_k: u32,
    workspace: &mut FrontierWorkspace,
) -> Result<FrontierSearchResult, String> {
    if spec.arity != H::ARITY as usize {
        return Err(format!(
            "frontier spec/hook arity drift for {}: spec={} hooks={}",
            spec.name,
            spec.arity,
            H::ARITY
        ));
    }
    let step = spec.arity as u32;
    let first_join_k = step + 1;
    if max_k < first_join_k || (max_k - 1) % step != 0 {
        return Err(format!(
            "max_k must be >= {first_join_k} and satisfy K = {step}*n + 1 \
             for base '{}', got {max_k}",
            spec.name
        ));
    }
    let ctx = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {e}"))?;

    unsafe {
        use cudarc::driver::sys::{CUlimit::CU_LIMIT_STACK_SIZE, cuCtxSetLimit};
        let result = cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1536);
        if result != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
            return Err(format!("set stack size failed: {result:?}"));
        }
    }

    let module = load_kernel_module(&ctx, spec.module)?;
    let func = module
        .load_function(spec.kernel_name)
        .map_err(|e| format!("{} not found: {e}", spec.kernel_name))?;
    let filter_enabled = workspace.filter_enabled;
    let collect_form_classes_requested = workspace.collect_form_classes;
    let drop_after_last_use = workspace.drop_after_last_use;
    let retained_levels = workspace.retained_levels.clone();

    let mut index = FrontierIndex::default();
    let seed_leaves_classified = classify_seed_leaves(seed_leaves, spec.syntax);
    index.seed_from_leaves_classified(&seed_leaves_classified);
    let last_use_layers = if drop_after_last_use {
        frontier_last_use_layers(spec.arity, max_k)?
    } else {
        std::collections::HashMap::new()
    };
    trim_level_fingerprints_if_unretained(&mut index, drop_after_last_use, &retained_levels, 1);

    // Reusable device-side output pool for the join kernel. Grows
    // to fit the largest decomposition; reused across every launch
    // in the lifetime of this search AND across repeated calls
    // that share the workspace.
    let outputs = &mut workspace.outputs;

    let mut per_level_sizes = vec![(1, seed_leaves.len() as u64)];
    let mut per_layer_timing = Vec::new();
    let mut target_k = None;
    let mut target_witness: Option<Vec<u8>> = None;
    let mut total_pairs = 0u64;
    let mut total_overflow = 0u64;

    // Seed target_k if already in the initial registry.
    if let Some(fp) = target_fingerprint {
        if index.all_fps.binary_search(&fp).is_ok() {
            target_k = Some(1);
            // Find the seed leaf with this fp to record as witness.
            for (leaf, leaf_fp) in seed_leaves {
                if *leaf_fp == fp {
                    target_witness = Some(vec![*leaf]);
                    break;
                }
            }
        }
    }

    for k in (first_join_k..=max_k).step_by(step as usize) {
        let layer_start = std::time::Instant::now();
        let mut layer_pairs = 0u64;
        let mut layer_overflow = 0u64;
        let mut kernel_ms = 0u64;
        let mut dedup_ms = 0u64;
        let mut arena_ms = 0u64;

        // Accumulate candidates (fp, decomp_idx, join_idx, form_class)
        // from every decomposition at this layer. Stored compactly so
        // the later arena fill can parallelize across the full set.
        // decomp_idx indexes into the decomps[] array below.
        let decomps = frontier_decompositions_for_arity(k, spec.arity)?;
        let mut sources: Vec<JoinDecompSrc<'_>> = Vec::with_capacity(decomps.len());

        // Implementation 3: pre-compute packed witness arenas for each
        // unique child layer at each filterable child position. Missing
        // map entries mean the unfiltered level arena should be used.
        let mut layer_pairs_skipped = 0u64;
        let collect_form_class = filter_enabled || collect_form_classes_requested;
        let packed_by_pos: Vec<PackedFilteredLevels> = (0..spec.arity)
            .map(|pos| {
                packed_filtered_levels_at_pos::<H>(&index, &decomps, pos as u8, filter_enabled)
            })
            .collect();

        let mut candidate_capacity_hint = 0usize;
        for decomp in &decomps {
            let mut pairs = 1u64;
            let mut missing = false;
            for (pos, &child_k) in decomp.parts().iter().enumerate() {
                let Some(level) = index.level(child_k) else {
                    missing = true;
                    break;
                };
                let count = packed_by_pos[pos]
                    .get(&child_k)
                    .map(|(_, kept_n)| *kept_n)
                    .unwrap_or(level.num_forms() as u64);
                pairs = pairs
                    .checked_mul(count)
                    .ok_or_else(|| format!("candidate capacity overflow at K={k}"))?;
            }
            if missing {
                continue;
            }
            let pairs_usize = usize::try_from(pairs)
                .map_err(|_| format!("candidate capacity {pairs} exceeds usize"))?;
            candidate_capacity_hint = candidate_capacity_hint
                .checked_add(pairs_usize)
                .ok_or_else(|| format!("candidate capacity overflow at K={k}"))?;
        }

        // (fp128, decomp_idx, pair_idx, form_class)
        let mut candidates: Vec<Candidate128> = Vec::new();

        for (d_idx, decomp) in decomps.iter().enumerate() {
            debug_assert_eq!(sources.len(), d_idx);
            // Explicit u16 conversion on decomp index — `as u16`
            // would silently truncate if `decomps.len()` ever grew
            // past 65535. At K=19 the count is ~10; keep the check
            // so a future refactor that inflates the list doesn't
            // corrupt the pair-index reconstruction below.
            let d_idx_u16: DecompIndex = DecompIndex::try_from(d_idx).map_err(|_| {
                format!(
                    "decomp index {d_idx} exceeds u16 — refactor \
                     (fp, DecompIndex, PairIndex) tuple to widen the decomp field."
                )
            })?;

            let mut witnesses = [&[][..], &[][..], &[][..]];
            let mut strides = [0usize; MAX_FRONTIER_ARITY];
            let mut counts = [1u64; MAX_FRONTIER_ARITY];
            let mut original_pairs = 1u64;
            let mut filtered_pairs = 1u64;
            let mut missing_or_empty = false;

            for (pos, &child_k) in decomp.parts().iter().enumerate() {
                let Some(level) = index.level(child_k) else {
                    missing_or_empty = true;
                    break;
                };
                let original_count = level.num_forms() as u64;
                if original_count == 0 {
                    missing_or_empty = true;
                    break;
                }
                original_pairs = original_pairs
                    .checked_mul(original_count)
                    .ok_or_else(|| format!("pair count overflow at K={k}"))?;

                if let Some((packed, kept_n)) = packed_by_pos[pos].get(&child_k) {
                    witnesses[pos] = packed.as_slice();
                    counts[pos] = *kept_n;
                } else {
                    witnesses[pos] = &level.arena;
                    counts[pos] = original_count;
                }
                if counts[pos] > u32::MAX as u64 {
                    return Err(format!(
                        "R_{child_k} has {} forms at child position {pos}, exceeds u32::MAX",
                        counts[pos]
                    ));
                }
                filtered_pairs = filtered_pairs
                    .checked_mul(counts[pos])
                    .ok_or_else(|| format!("pair count overflow at K={k}"))?;
                strides[pos] = level.stride as usize;
            }

            if missing_or_empty || filtered_pairs == 0 {
                sources.push(JoinDecompSrc::empty(spec.arity));
                continue;
            }

            layer_pairs_skipped += original_pairs.saturating_sub(filtered_pairs);
            sources.push(JoinDecompSrc {
                witnesses,
                strides,
                counts,
                arity: spec.arity,
            });
            let pairs = filtered_pairs;
            ensure_packable_candidate_meta(d_idx_u16, pairs)?;
            layer_pairs += pairs;

            // Packed arenas (or unpacked ra.arena) laid out at the
            // right stride for the kernel's contiguous reads.
            let kernel_start = std::time::Instant::now();
            let src = sources.last().expect("source just pushed");
            let (fp_lo, fp_hi, valid, form_class, overflow) = match spec.arity {
                2 => launch_frontier_join(
                    &ctx,
                    &func,
                    outputs,
                    src.witnesses[0],
                    src.strides[0] as u32,
                    src.counts[0],
                    src.witnesses[1],
                    src.strides[1] as u32,
                    src.counts[1],
                    collect_form_class,
                )?,
                3 => launch_frontier_join_ternary(
                    &ctx,
                    &func,
                    outputs,
                    src.witnesses[0],
                    src.strides[0] as u32,
                    src.counts[0],
                    src.witnesses[1],
                    src.strides[1] as u32,
                    src.counts[1],
                    src.witnesses[2],
                    src.strides[2] as u32,
                    src.counts[2],
                    collect_form_class,
                )?,
                _ => unreachable!("validated frontier arity"),
            };
            kernel_ms += kernel_start.elapsed().as_millis() as u64;
            layer_overflow += overflow as u64;

            // Defense-in-depth: all four parallel output buffers
            // must agree in length; the host dedup's .zip() would
            // otherwise silently truncate to the shortest one.
            assert_eq!(fp_lo.len(), fp_hi.len());
            assert_eq!(fp_lo.len(), valid.len());
            if collect_form_class {
                assert_eq!(fp_lo.len(), form_class.len());
            } else {
                assert!(form_class.is_empty());
            }

            let dedup_start = std::time::Instant::now();
            // Phase 1: collect every valid candidate. Cross-layer
            // filtering against `index.all_fps` is delayed until
            // after sorting below: one sequential merge-style pass is
            // cheaper than ~100M binary searches into the global
            // registry at K=17. The explicit valid array removes
            // sentinel-collision risk; the 128-bit fp makes
            // form-to-form collisions astronomically unlikely at
            // scale (~1.5e-21 at K=19 under ideal-independence).
            let mut new_candidates: Vec<Candidate128> = (0..fp_lo.len())
                .into_par_iter()
                .filter_map(|idx| {
                    if valid[idx] == 0 {
                        return None;
                    }
                    let class = if collect_form_class {
                        form_class[idx]
                    } else {
                        FORM_CLASS_COMPOUND
                    };
                    let meta = pack_candidate_meta(d_idx_u16, idx as PairIndex, class);
                    Some(Candidate128::new(fp_lo[idx], fp_hi[idx], meta))
                })
                .collect();
            dedup_ms += dedup_start.elapsed().as_millis() as u64;

            if candidates.is_empty() {
                candidates = new_candidates;
                candidates.reserve(candidate_capacity_hint.saturating_sub(candidates.len()));
            } else {
                candidates.append(&mut new_candidates);
            }
        }

        // After all decompositions for this layer are processed,
        // sort candidates, drop fingerprints already present in the
        // global registry, and dedup within this layer. `prev` is
        // Option<(hi, lo)> so a real fingerprint equal to any sentinel
        // value is never silently dropped on the first iteration.
        //
        // Unstable in-place sort avoids Rayon stable-sort's merge
        // traffic. The explicit metadata tie-breaker preserves the
        // old deterministic "first input order" representative when
        // multiple pairs share a fingerprint.
        let dedup_start = std::time::Instant::now();
        candidates.par_sort_unstable_by(|a, b| {
            a.fp_hi
                .cmp(&b.fp_hi)
                .then_with(|| a.fp_lo.cmp(&b.fp_lo))
                .then_with(|| candidate_input_order(a.meta).cmp(&candidate_input_order(b.meta)))
        });
        let mut write = 0usize;
        let mut prev: Option<(u64, u64)> = None;
        let mut i_old = 0usize;
        let old_fps = &index.all_fps;
        for read in 0..candidates.len() {
            let c = candidates[read];
            let fp_key = (c.fp_hi, c.fp_lo);
            if prev == Some(fp_key) {
                continue;
            }
            let fp = c.fp();
            while i_old < old_fps.len() && old_fps[i_old] < fp {
                i_old += 1;
            }
            prev = Some(fp_key);
            if i_old < old_fps.len() && old_fps[i_old] == fp {
                continue;
            }
            candidates[write] = c;
            write += 1;
        }
        candidates.truncate(write);
        dedup_ms += dedup_start.elapsed().as_millis() as u64;

        // Target hit check.
        if let Some(target_fp) = target_fingerprint {
            if target_k.is_none() {
                let target_lo = target_fp as u64;
                let target_hi = (target_fp >> 64) as u64;
                if let Some(candidate) = candidates
                    .iter()
                    .find(|c| c.fp_lo == target_lo && c.fp_hi == target_hi)
                {
                    target_k = Some(k);
                    let (d_idx, pair_idx, _) = unpack_candidate_meta(candidate.meta);
                    let src = &sources[d_idx as usize];
                    target_witness = Some(build_join_witness(src, pair_idx, spec.op_byte));
                }
            }
        }

        // Phase 3: build the layer's flat arena in parallel. One
        // allocation for all new witnesses; each row is
        //   witness_0 ++ ... ++ witness_{arity-1} ++ OP
        // of length k (stride = k).
        let arena_start = std::time::Instant::now();
        let stride = k as usize;
        let n_new = candidates.len();
        let mut arena_slots = uninit_slots::<u8>(n_new * stride);
        // Parallel fill — each row is a disjoint slice, so
        // split_mut suffices.
        arena_slots
            .par_chunks_mut(stride)
            .enumerate()
            .for_each(|(out_idx, out_slice)| {
                let (d_idx, pair_idx, _) = unpack_candidate_meta(candidates[out_idx].meta);
                let src = &sources[d_idx as usize];
                let dst = out_slice.as_mut_ptr() as *mut u8;
                debug_assert_eq!(src.witness_len(), stride);
                // SAFETY: each parallel chunk is a disjoint row with
                // exactly `stride` bytes, and `write_join_witness`
                // initializes every byte in that row.
                unsafe {
                    write_join_witness(src, pair_idx, spec.op_byte, dst);
                }
            });
        // SAFETY: every row is fully written by the loop above.
        let arena: Vec<u8> = unsafe { assume_init_slots(arena_slots) };
        arena_ms += arena_start.elapsed().as_millis() as u64;

        // Phase 4: extract sorted fingerprint list for this layer and
        // merge into the global sorted registry. The merge output is
        // written into `index.merge_scratch` (reused across layers)
        // and then swapped into `all_fps`. At K=19 the merged buffer
        // is ~10 GB; reallocating every layer was measurable host
        // churn.
        let merge_start = std::time::Instant::now();
        let mut fps_slots = uninit_slots::<u128>(candidates.len());
        fps_slots
            .par_iter_mut()
            .zip(candidates.par_iter())
            .for_each(|(out, c)| {
                out.write(c.fp());
            });
        // SAFETY: the parallel projection writes every output slot.
        let fps_sorted: Vec<u128> = unsafe { assume_init_slots(fps_slots) };
        // Form classes travel with their fps in the same sort order.
        // Populated in lockstep with the witness arena so `fps[i]`,
        // `form_classes[i]`, and the i-th witness row all describe
        // the same retained form.
        let form_classes_sorted: Vec<u8> = if collect_form_class {
            let mut class_slots = uninit_slots::<u8>(candidates.len());
            class_slots
                .par_iter_mut()
                .zip(candidates.par_iter())
                .for_each(|(out, c)| {
                    out.write(unpack_candidate_meta(c.meta).2);
                });
            // SAFETY: the parallel projection writes every output slot.
            unsafe { assume_init_slots(class_slots) }
        } else {
            Vec::new()
        };
        let need = index.all_fps.len() + fps_sorted.len();
        index.merge_scratch.clear();
        index.merge_scratch.reserve(need);
        let (mut i_glob, mut i_new) = (0usize, 0usize);
        let glob = &index.all_fps;
        while i_glob < glob.len() && i_new < fps_sorted.len() {
            if glob[i_glob] <= fps_sorted[i_new] {
                index.merge_scratch.push(glob[i_glob]);
                i_glob += 1;
            } else {
                index.merge_scratch.push(fps_sorted[i_new]);
                i_new += 1;
            }
        }
        while i_glob < glob.len() {
            index.merge_scratch.push(glob[i_glob]);
            i_glob += 1;
        }
        while i_new < fps_sorted.len() {
            index.merge_scratch.push(fps_sorted[i_new]);
            i_new += 1;
        }
        // Swap: now `all_fps` holds the new merged sequence and
        // `merge_scratch` holds the old `all_fps` capacity. Next
        // layer's merge starts with the old all_fps's capacity as
        // scratch — a natural reuse.
        std::mem::swap(&mut index.all_fps, &mut index.merge_scratch);
        let merge_ms = merge_start.elapsed().as_millis() as u64;

        index.levels.insert(
            k,
            FrontierLevel {
                arena,
                stride: k,
                fps: fps_sorted,
                form_classes: form_classes_sorted,
            },
        );
        trim_level_fingerprints_if_unretained(&mut index, drop_after_last_use, &retained_levels, k);

        // Form-class histogram — computed directly from the layer's
        // `form_classes` vector. Always available on the result; also
        // surfaced in the per-layer log so a terminal-watching user
        // sees the distribution live.
        let form_class_histogram: [u64; NUM_FORM_CLASSES] = index
            .levels
            .get(&k)
            .map(|level| level.form_class_histogram())
            .unwrap_or([0; NUM_FORM_CLASSES]);

        per_level_sizes.push((k, n_new as u64));
        per_layer_timing.push(LayerTiming {
            k,
            pairs: layer_pairs,
            kernel_ms,
            dedup_ms,
            arena_ms,
            merge_ms,
            new_forms: n_new as u64,
            form_class_histogram,
        });
        total_pairs += layer_pairs;
        total_overflow += layer_overflow;

        let layer_elapsed = layer_start.elapsed();
        eprintln!(
            "  frontier K={k}: {} pairs → {} new forms \
             (kernel {}ms, dedup {}ms, arena {}ms, merge {}ms, total {}ms, \
              overflow {}, skipped-by-filter {})",
            layer_pairs,
            n_new,
            kernel_ms,
            dedup_ms,
            arena_ms,
            merge_ms,
            layer_elapsed.as_millis(),
            layer_overflow,
            layer_pairs_skipped,
        );

        // Kind-class line alongside the timing — always on, since the
        // data is already computed and it's six numbers. Downstream
        // tools read the same histogram from
        // `LayerTiming::form_class_histogram` if they want to
        // consume it programmatically.
        let total_forms: u64 = form_class_histogram.iter().sum();
        if total_forms > 0 {
            let mut line = format!("    class k={k} total={total_forms}");
            for (i, &c) in form_class_histogram.iter().enumerate() {
                line.push_str(&format!(" {}={}", FORM_CLASS_NAMES[i], c));
            }
            eprintln!("{line}");
        }

        drop_fully_consumed_levels(
            &mut index,
            drop_after_last_use,
            &retained_levels,
            &last_use_layers,
            k,
        );
    }

    Ok(FrontierSearchResult {
        per_level_sizes,
        per_layer_timing,
        target_k,
        target_witness,
        total_pairs,
        total_overflow,
        index,
    })
}

// ============================================================
// Implementation 3: child-position Undef annotation
// ============================================================
//
// Per-basis hook declaring which (position, form_class) pairs are
// guaranteed to produce Undef under the basis combine function. The
// frontier driver consults this at each join decomposition to
// skip child witnesses that would trivially produce Undef, saving both
// kernel-launch cycles and downstream dedup work.
//
// For EML: combine(x, y) = exp(x) - ln(y). `ln(y)` is Undef when y is
// NegInf, Zero, or a negative rational; `exp(x)` is Undef only when
// x is Undef (which never appears in R_k by construction, since the
// frontier already filters Undef results during layer build).
//
// Gating: this module is a no-op until Implementation 0's histogram
// shows enough Undef-producing roots to justify the filter (threshold
// ≥3% at K=15). Running with the filter disabled is always correct
// — it just skips the optimization.

/// Per-basis predicate: does placing a form with the given root class
/// at child position `pos` of the basis combine function guarantee the
/// combine's output is Undef?
pub trait BasisFrontierHooks {
    /// Combine-function arity. 2 for EML; 3 for TT; N for an N-ary
    /// basis. Used to bound `pos`.
    const ARITY: u8;

    /// Returns true iff `classify_form(form) == form_class` and using
    /// that form as the `pos`-th child of the combine guarantees Undef.
    fn is_undef_as_child_at(pos: u8, form_class: u8) -> bool;

    /// Positions where pre-filtering actually saves work. A position
    /// where `is_undef_as_child_at` always returns false (i.e., no
    /// valid form-class trips the combine to Undef) is not worth
    /// iterating over host-side. EML returns `&[1]` (only the right
    /// child matters — `exp(x)` is non-Undef for every valid form).
    fn filter_positions() -> &'static [u8];

    /// Sum of a histogram's counts over the classes that `is_undef_as_child_at`
    /// rejects at `pos`. Zero means the filter would reject nothing; the
    /// caller can skip mask construction entirely. Default: iterate every
    /// class byte via `is_undef_as_child_at`. Impls can override for a
    /// constant-time variant if their filter set is small.
    fn undef_count_in_histogram(pos: u8, histogram: &[u64; NUM_FORM_CLASSES]) -> u64 {
        (0..NUM_FORM_CLASSES as u8)
            .filter(|&c| Self::is_undef_as_child_at(pos, c))
            .map(|c| histogram[c as usize])
            .sum()
    }
}

pub struct NoFilterFrontierHooks<const ARITY_VALUE: u8>;

impl<const ARITY_VALUE: u8> BasisFrontierHooks for NoFilterFrontierHooks<ARITY_VALUE> {
    const ARITY: u8 = ARITY_VALUE;

    fn is_undef_as_child_at(_pos: u8, _form_class: u8) -> bool {
        false
    }

    fn filter_positions() -> &'static [u8] {
        &[]
    }
}

/// EML's frontier hook. `eml(x, y) = exp(x) - ln(y)`:
///   pos 0 (x): `exp(x)` is Undef only on Undef inputs, which never
///              appear as retained forms in `R_k` by construction.
///              No form class filters out.
///   pos 1 (y): `ln(y)` is Undef only on NegInf and on strictly
///              negative rationals. `ln(Zero)` → NegInf (NOT Undef)
///              per rule `ln_zero`; the outer Sub then rewrites
///              `Sub(Exp(x), NegInf)` → PosInf via `sub_x_neginf`,
///              which is a valid non-Undef form. Including Zero in
///              the rejected set was a bug — it dropped the
///              PosInf-rooted forms reached via eml(_, Zero). The
///              filter-invariance test at `tests/frontier_filter_invariance.rs`
///              is specifically designed to catch this class of
///              regression.
///
/// The filter is a pure function of the pre-computed form_class byte —
/// no additional pool walks at filter time.
pub struct EmlFrontierHooks;

impl BasisFrontierHooks for EmlFrontierHooks {
    const ARITY: u8 = 2;

    fn is_undef_as_child_at(pos: u8, form_class: u8) -> bool {
        if pos != 1 {
            return false;
        }
        // Only NegInf and strictly-negative Rat trip Ln to Undef.
        // Zero maps to NegInf (propagates to PosInf outer), so it's
        // NOT in this set — see doc comment above.
        matches!(form_class, FORM_CLASS_NEGINF | FORM_CLASS_NEG_RAT)
    }

    fn filter_positions() -> &'static [u8] {
        &[1]
    }

    /// Constant-time specialization: for EML, pos=1 rejects exactly
    /// two classes (NegInf, NegRat). The default impl would iterate
    /// every class and branch; this direct sum is O(1).
    fn undef_count_in_histogram(pos: u8, histogram: &[u64; NUM_FORM_CLASSES]) -> u64 {
        if pos != 1 {
            return 0;
        }
        histogram[FORM_CLASS_NEGINF as usize] + histogram[FORM_CLASS_NEG_RAT as usize]
    }
}

/// TT's frontier hook for
/// `T(x,y,z) = exp(x) * ln(z) * recip(ln(x)) * recip(exp(y))`.
///
/// Minimal class-level safe filters:
///   pos 0 (`x`): reject NegInf and negative rationals because `ln(x)`
///                is Undef. Do not reject Zero: `ln(0) -> NegInf`,
///                then `recip(NegInf)` is valid.
///   pos 1 (`y`): reject NegInf because `exp(NegInf)` is Undef.
///   pos 2 (`z`): reject NegInf and negative rationals because `ln(z)`
///                is Undef. Do not reject Zero: `ln(0) -> NegInf` is
///                a valid non-Undef factor.
pub struct TtFrontierHooks;

impl BasisFrontierHooks for TtFrontierHooks {
    const ARITY: u8 = 3;

    fn is_undef_as_child_at(pos: u8, form_class: u8) -> bool {
        match pos {
            0 | 2 => matches!(form_class, FORM_CLASS_NEGINF | FORM_CLASS_NEG_RAT),
            1 => form_class == FORM_CLASS_NEGINF,
            _ => false,
        }
    }

    fn filter_positions() -> &'static [u8] {
        &[0, 1, 2]
    }

    fn undef_count_in_histogram(pos: u8, histogram: &[u64; NUM_FORM_CLASSES]) -> u64 {
        match pos {
            0 | 2 => histogram[FORM_CLASS_NEGINF as usize] + histogram[FORM_CLASS_NEG_RAT as usize],
            1 => histogram[FORM_CLASS_NEGINF as usize],
            _ => 0,
        }
    }
}

/// Apply a basis's filter to a `FrontierLevel`, producing a Boolean
/// keep-mask parallel to the level's forms. `keep[i]` is true iff form
/// `i` is safe to use as the `pos`-th child.
///
/// Exposed primarily for tests. Hot-path callers should prefer
/// [`pack_filtered_level_fused`], which fuses mask construction with
/// arena packing and avoids the intermediate 1-bit-per-form `Vec<bool>`
/// (at K=19 that vector would be ~1 GB).
pub fn compute_filter_mask<H: BasisFrontierHooks>(level: &FrontierLevel, pos: u8) -> Vec<bool> {
    level
        .form_classes
        .iter()
        .map(|&c| !H::is_undef_as_child_at(pos, c))
        .collect()
}

/// Given a keep-mask, return the packed witness arena containing only
/// the retained rows plus a mapping from packed-index back to the
/// original level-index. Exposed for tests; prefer
/// [`pack_filtered_level_fused`] in hot paths.
pub fn pack_filtered_level(level: &FrontierLevel, keep: &[bool]) -> (Vec<u8>, Vec<usize>) {
    assert_eq!(level.num_forms(), keep.len());
    let stride = level.stride as usize;
    let kept: Vec<usize> = keep
        .iter()
        .enumerate()
        .filter_map(|(i, &k)| if k { Some(i) } else { None })
        .collect();
    let mut arena = Vec::with_capacity(kept.len() * stride);
    for &i in &kept {
        let off = i * stride;
        arena.extend_from_slice(&level.arena[off..off + stride]);
    }
    (arena, kept)
}

/// Fused mask + pack — walks `level.form_classes` once, directly
/// emitting the packed arena without an intermediate `Vec<bool>` keep
/// mask. Returns `(packed_arena, num_kept, num_skipped)`.
///
/// The caller short-circuits the call entirely when the layer's
/// histogram reports zero Undef-producing forms at `pos` via
/// [`BasisFrontierHooks::undef_count_in_histogram`]; this function
/// still runs safely in that case (num_skipped == 0, packed is a
/// byte-for-byte copy of `level.arena`) but the skip saves ~one pass
/// over `form_classes` at K=19's 10⁹ entries.
pub fn pack_filtered_level_fused<H: BasisFrontierHooks>(
    level: &FrontierLevel,
    pos: u8,
) -> (Vec<u8>, u64, u64) {
    let stride = level.stride as usize;
    let classes = &level.form_classes;
    // Upper-bound the packed arena at the unfiltered size to skip
    // reallocation. Over-allocation is shrunk at end via `shrink_to_fit`
    // only if skips > 0.
    let mut arena = Vec::with_capacity(classes.len() * stride);
    let mut num_kept: u64 = 0;
    let mut num_skipped: u64 = 0;
    for (i, &c) in classes.iter().enumerate() {
        if H::is_undef_as_child_at(pos, c) {
            num_skipped += 1;
            continue;
        }
        let off = i * stride;
        arena.extend_from_slice(&level.arena[off..off + stride]);
        num_kept += 1;
    }
    // Only shrink when the excess is material. At K=19 with ~5%
    // skips, `shrink_to_fit` would memcpy ~950 MB for a ~50 MB
    // "savings" on a buffer that's consumed by `memcpy_stod` and
    // dropped seconds later. The 50% threshold avoids that copy in
    // the common case; at >50% skip, the copy is a net win because
    // the buffer is about to be uploaded over PCIe.
    if num_skipped > 0 && num_kept > 0 && num_skipped > num_kept {
        arena.shrink_to_fit();
    }
    (arena, num_kept, num_skipped)
}

/// Return a packed child arena when the basis filter is enabled and
/// the layer actually contains forms rejected at `pos`.
pub fn maybe_pack_filtered_level<H: BasisFrontierHooks>(
    level: &FrontierLevel,
    pos: u8,
    filter_enabled: bool,
) -> Option<(Vec<u8>, u64, u64)> {
    if !filter_enabled || level.form_classes.is_empty() || !H::filter_positions().contains(&pos) {
        return None;
    }
    let hist = level.form_class_histogram();
    if H::undef_count_in_histogram(pos, &hist) == 0 {
        return None;
    }
    Some(pack_filtered_level_fused::<H>(level, pos))
}

/// Pre-pack every unique child layer referenced at `pos` by `decomps`
/// when the basis filter is enabled and useful. Missing map entries
/// mean the caller should use the original level arena.
pub(crate) fn packed_filtered_levels_at_pos<H: BasisFrontierHooks>(
    index: &FrontierIndex,
    decomps: &[JoinDecomposition],
    pos: u8,
    filter_enabled: bool,
) -> PackedFilteredLevels {
    let mut out = PackedFilteredLevels::new();
    let pos_usize = pos as usize;
    if pos_usize >= H::ARITY as usize {
        return out;
    }
    for decomp in decomps {
        let Some(&child_k) = decomp.parts().get(pos_usize) else {
            continue;
        };
        if out.contains_key(&child_k) {
            continue;
        }
        let Some(level) = index.level(child_k) else {
            continue;
        };
        if level.num_forms() == 0 {
            continue;
        }
        if let Some((packed, num_kept, _skip)) =
            maybe_pack_filtered_level::<H>(level, pos, filter_enabled)
        {
            out.insert(child_k, (packed, num_kept));
        }
    }
    out
}

/// Binary EML compatibility wrapper used by Candidate-Ext and older
/// tests. New arity-aware callers should use
/// [`packed_filtered_levels_at_pos`].
#[allow(dead_code)]
pub(crate) fn packed_filtered_right_levels<H: BasisFrontierHooks>(
    index: &FrontierIndex,
    decomps: &[Decomposition],
    pos: u8,
    filter_enabled: bool,
) -> PackedFilteredLevels {
    let generic: Vec<JoinDecomposition> = decomps
        .iter()
        .map(|&(a, b)| JoinDecomposition::binary(a, b))
        .collect();
    packed_filtered_levels_at_pos::<H>(index, &generic, pos, filter_enabled)
}

#[cfg(test)]
mod hook_tests {
    use super::*;

    #[test]
    fn eml_hook_rejects_negative_right() {
        // Rejects NegInf and negative rationals (ln gives Undef).
        assert!(EmlFrontierHooks::is_undef_as_child_at(1, FORM_CLASS_NEGINF));
        assert!(EmlFrontierHooks::is_undef_as_child_at(
            1,
            FORM_CLASS_NEG_RAT
        ));
        // NOT Zero: ln(Zero) → NegInf, Sub(Exp(x), NegInf) → PosInf.
        // Including Zero would drop valid PosInf-rooted forms.
        assert!(!EmlFrontierHooks::is_undef_as_child_at(1, FORM_CLASS_ZERO));
        assert!(!EmlFrontierHooks::is_undef_as_child_at(
            1,
            FORM_CLASS_POS_RAT
        ));
        assert!(!EmlFrontierHooks::is_undef_as_child_at(
            1,
            FORM_CLASS_POSINF
        ));
        assert!(!EmlFrontierHooks::is_undef_as_child_at(
            1,
            FORM_CLASS_COMPOUND
        ));
    }

    #[test]
    fn eml_hook_never_rejects_left() {
        for c in 0..NUM_FORM_CLASSES as u8 {
            assert!(!EmlFrontierHooks::is_undef_as_child_at(0, c));
        }
    }

    #[test]
    fn eml_filter_positions_is_right_only() {
        assert_eq!(EmlFrontierHooks::filter_positions(), &[1]);
    }

    #[test]
    fn eml_histogram_short_circuit() {
        // If the histogram shows zero NegInf/NegRat (Zero does NOT
        // filter — see doc comment on EmlFrontierHooks), the hook's
        // undef_count_in_histogram returns 0 and the main pipeline
        // skips mask construction.
        let empty_hist: [u64; NUM_FORM_CLASSES] = [100, 50, 10, 0, 0, 0];
        assert_eq!(
            EmlFrontierHooks::undef_count_in_histogram(1, &empty_hist),
            0,
            "Zero-bucket count should not trigger the filter"
        );
        // With NegInf + NegRat, the count matches (Zero's 5 is NOT added).
        let hist: [u64; NUM_FORM_CLASSES] = [100, 50, 5, 7, 3, 0];
        assert_eq!(
            EmlFrontierHooks::undef_count_in_histogram(1, &hist),
            7 + 3,
            "Only NegInf + NegRat buckets contribute"
        );
        // At pos 0, always zero — EML's left child never filters.
        assert_eq!(EmlFrontierHooks::undef_count_in_histogram(0, &hist), 0);
    }

    #[test]
    fn pack_filtered_level_fused_matches_separate() {
        // Fused path must produce byte-identical output to the
        // mask + pack path.
        let level = FrontierLevel {
            arena: vec![10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42],
            stride: 3,
            fps: vec![100, 200, 300, 400],
            form_classes: vec![
                FORM_CLASS_POS_RAT,  // keep
                FORM_CLASS_NEG_RAT,  // drop
                FORM_CLASS_NEGINF,   // drop
                FORM_CLASS_COMPOUND, // keep
            ],
        };
        let mask = compute_filter_mask::<EmlFrontierHooks>(&level, 1);
        let (sep_packed, sep_kept_idx) = pack_filtered_level(&level, &mask);
        let (fused_packed, fused_kept, fused_skip) =
            pack_filtered_level_fused::<EmlFrontierHooks>(&level, 1);
        assert_eq!(sep_packed, fused_packed);
        assert_eq!(sep_kept_idx.len() as u64, fused_kept);
        assert_eq!((level.num_forms() - sep_kept_idx.len()) as u64, fused_skip);
    }

    #[test]
    fn seed_from_leaves_classified_basis_neutral() {
        // Explicit classification per leaf — the caller knows its
        // basis's leaf alphabet. Proves the basis-neutral entry
        // point stores fps + classes in matching order after
        // fp-sort.
        let mut index = FrontierIndex::default();
        let classified = vec![
            (LEAF_VAR0, 0x55u128, FORM_CLASS_COMPOUND),
            (LEAF_ONE, 0x10u128, FORM_CLASS_POS_RAT),
            (LEAF_NEGINF, 0x99u128, FORM_CLASS_NEGINF),
        ];
        index.seed_from_leaves_classified(&classified);
        let level = index.level(1).unwrap();
        // Sorted ascending by fp.
        assert_eq!(level.fps, vec![0x10, 0x55, 0x99]);
        assert_eq!(
            level.form_classes,
            vec![FORM_CLASS_POS_RAT, FORM_CLASS_COMPOUND, FORM_CLASS_NEGINF]
        );
        assert_eq!(level.arena, vec![LEAF_ONE, LEAF_VAR0, LEAF_NEGINF]);
    }

    #[test]
    fn tt_binary_seeds_use_tt_neginf_byte_and_disc() {
        let seeds = default_binary_seeds_tt();
        let leaves: Vec<u8> = seeds.iter().map(|(leaf, _)| *leaf).collect();
        assert_eq!(leaves, vec![LEAF_ONE, LEAF_VAR0, LEAF_VAR1, LEAF_TT_NEGINF]);
        assert_eq!(seeds[0].1, rat_fingerprint_with_disc(6, 1));
        assert_eq!(
            classify_seed_leaf(WitnessSyntax::Tt, LEAF_TT_NEGINF),
            FORM_CLASS_NEGINF
        );
        assert_eq!(
            classify_seed_leaf(WitnessSyntax::Tt, LEAF_TT_VAR2),
            FORM_CLASS_COMPOUND
        );
    }

    #[test]
    fn frontier_seeds_are_target_var_driven() {
        let eml_unary = default_frontier_seeds_for_vars(1);
        assert_eq!(
            eml_unary.iter().map(|(leaf, _)| *leaf).collect::<Vec<_>>(),
            vec![LEAF_ONE, LEAF_VAR0, LEAF_NEGINF]
        );
        let tt_three_vars = default_frontier_seeds_tt_for_vars(3);
        assert_eq!(
            tt_three_vars
                .iter()
                .map(|(leaf, _)| *leaf)
                .collect::<Vec<_>>(),
            vec![LEAF_ONE, LEAF_VAR0, LEAF_VAR1, LEAF_TT_VAR2, LEAF_TT_NEGINF]
        );
        assert_eq!(tt_three_vars[0].1, rat_fingerprint_with_disc(6, 1));
        assert_eq!(tt_three_vars[3].1, nullary_fingerprint(5));
    }

    #[test]
    fn tt_target_fingerprint_uses_tt_discs_and_commutativity() {
        let h_var0 = nullary_fingerprint(3);
        let h_var1 = nullary_fingerprint(4);
        assert_eq!(
            tt_target_fingerprint("mul"),
            Some(binary_fp_with_commutativity(12, h_var0, h_var1, true))
        );
        assert_eq!(
            tt_target_fingerprint("sub"),
            Some(binary_fp_with_commutativity(10, h_var0, h_var1, false))
        );
        assert_ne!(
            tt_target_fingerprint("sub"),
            Some(binary_fp_with_commutativity(10, h_var1, h_var0, false)),
            "TT Sub disc 10 must not be treated as commutative"
        );
    }

    #[test]
    fn eml_target_fingerprint_uses_kernel_expr_ops() {
        let h_var0 = nullary_fingerprint(3);
        let h_var1 = nullary_fingerprint(4);
        assert_eq!(
            target_fingerprint("add"),
            Some(binary_fp_with_commutativity(10, h_var0, h_var1, true))
        );
        assert_eq!(
            target_fingerprint("div"),
            Some(binary_fp_with_commutativity(
                11,
                h_var0,
                unary_fp(8, h_var1),
                true
            ))
        );
        assert_ne!(
            target_fingerprint("sub"),
            Some(binary_fp_with_commutativity(9, h_var1, h_var0, false)),
            "EML Sub disc 9 must not be treated as commutative"
        );
    }

    #[test]
    fn frontier_target_fingerprints_cover_gpu_target_catalog() {
        for target in expr_dag::target_catalog::gpu_rewrite_targets() {
            assert!(
                target_fingerprint(target.name()).is_some(),
                "EML frontier target fingerprint missing catalog target {}",
                target.name()
            );
            assert!(
                tt_target_fingerprint(target.name()).is_some(),
                "TT frontier target fingerprint missing catalog target {}",
                target.name()
            );
        }
        assert!(target_fingerprint("half").is_none());
        assert!(target_fingerprint("sqrt").is_none());
        assert!(tt_target_fingerprint("half").is_none());
        assert!(tt_target_fingerprint("sqrt").is_none());
    }

    #[test]
    fn ternary_frontier_decompositions_are_ordered_valid_tt_sizes() {
        assert_eq!(
            frontier_decompositions_for_arity(4, 3).unwrap(),
            vec![JoinDecomposition::ternary(1, 1, 1)]
        );
        assert_eq!(
            frontier_decompositions_for_arity(7, 3).unwrap(),
            vec![
                JoinDecomposition::ternary(1, 1, 4),
                JoinDecomposition::ternary(1, 4, 1),
                JoinDecomposition::ternary(4, 1, 1),
            ]
        );
        assert!(frontier_decompositions_for_arity(5, 3).unwrap().is_empty());
    }

    #[test]
    fn split_join_index_handles_ternary_row_major_order() {
        let counts = [2, 3, 5];
        assert_eq!(split_join_index_fixed(0, &counts, 3), [0, 0, 0]);
        assert_eq!(split_join_index_fixed(4, &counts, 3), [0, 0, 4]);
        assert_eq!(split_join_index_fixed(5, &counts, 3), [0, 1, 0]);
        assert_eq!(split_join_index_fixed(29, &counts, 3), [1, 2, 4]);
    }

    #[test]
    fn tt_hook_rejects_only_safe_class_position_pairs() {
        assert!(TtFrontierHooks::is_undef_as_child_at(0, FORM_CLASS_NEGINF));
        assert!(TtFrontierHooks::is_undef_as_child_at(0, FORM_CLASS_NEG_RAT));
        assert!(!TtFrontierHooks::is_undef_as_child_at(0, FORM_CLASS_ZERO));
        assert!(TtFrontierHooks::is_undef_as_child_at(1, FORM_CLASS_NEGINF));
        assert!(!TtFrontierHooks::is_undef_as_child_at(
            1,
            FORM_CLASS_NEG_RAT
        ));
        assert!(TtFrontierHooks::is_undef_as_child_at(2, FORM_CLASS_NEGINF));
        assert!(TtFrontierHooks::is_undef_as_child_at(2, FORM_CLASS_NEG_RAT));
        assert_eq!(TtFrontierHooks::filter_positions(), &[0, 1, 2]);
    }

    #[test]
    fn pack_filtered_level_preserves_witnesses() {
        // Use NEG_RAT as the filtered class — Zero is no longer
        // filtered since `eml(_, Zero) → PosInf` is a valid form.
        let level = FrontierLevel {
            arena: vec![10, 11, 12, 20, 21, 22, 30, 31, 32],
            stride: 3,
            fps: vec![100, 200, 300],
            form_classes: vec![
                FORM_CLASS_POS_RAT,  // keep
                FORM_CLASS_NEG_RAT,  // drop (Ln(neg) → Undef)
                FORM_CLASS_COMPOUND, // keep
            ],
        };
        let keep = compute_filter_mask::<EmlFrontierHooks>(&level, 1);
        assert_eq!(keep, vec![true, false, true]);
        let (packed, kept_idx) = pack_filtered_level(&level, &keep);
        assert_eq!(packed, vec![10, 11, 12, 30, 31, 32]);
        assert_eq!(kept_idx, vec![0, 2]);
    }
}

// ============================================================
// Scheme A — 64-bit fingerprint path
// ============================================================
//
// Guarded on the `scheme-a` feature. Everything below mirrors the
// 128-bit `run_frontier_search_with` structurally but (a) uses a
// single-channel u64 fingerprint throughout and (b) invokes the
// Scheme A CPU recheck on every `all_fps` probe hit, retaining
// genuine collisions as distinct forms rather than dropping them.
//
// The two code paths coexist so the set-identity integration test
// can run both on the same input and diff the retained `R_k`.

#[cfg(feature = "scheme-a")]
pub use scheme_a_impl::*;

#[cfg(feature = "scheme-a")]
mod scheme_a_impl {
    use super::*;
    use crate::scheme_a::recheck::{
        RecheckOutcome, WitnessLocator, WitnessLocatorEntry, recheck_collision,
    };
    use crate::scheme_a::{SchemeAConfig, SchemeAFingerprint, default_binary_seeds_scheme_a};

    /// Frontier level specialised to Scheme A's 64-bit fingerprint
    /// space. Parallel to [`super::FrontierLevel`] modulo the fp
    /// type; the witness arena + stride semantics are identical so
    /// downstream tools that walk witnesses (e.g., the recheck)
    /// don't need to branch on the path.
    #[derive(Default)]
    pub struct FrontierLevelSchemeA {
        pub arena: Vec<u8>,
        pub stride: u32,
        pub fps: Vec<SchemeAFingerprint>,
        pub form_classes: Vec<u8>,
    }

    impl FrontierLevelSchemeA {
        pub fn num_forms(&self) -> usize {
            self.fps.len()
        }

        pub fn witness(&self, i: usize) -> &[u8] {
            let s = self.stride as usize;
            &self.arena[i * s..i * s + s]
        }

        pub fn form_class_histogram(&self) -> [u64; NUM_FORM_CLASSES] {
            let mut h = [0u64; NUM_FORM_CLASSES];
            for &c in &self.form_classes {
                debug_assert!(
                    (c as usize) < NUM_FORM_CLASSES,
                    "form_class byte {c} out of range [0, {NUM_FORM_CLASSES}); \
                     GPU kernel emitted a bad bucket"
                );
                let idx = (c as usize).min(NUM_FORM_CLASSES - 1);
                h[idx] += 1;
            }
            h
        }
    }

    /// Scheme A frontier index. Parallel to [`super::FrontierIndex`]
    /// but carrying both the 64-bit registry and a witness locator
    /// (the latter maps each sorted-fp position back to its originating
    /// `(layer_k, row_offset)` pair so the recheck can retrieve the
    /// stored witness bytes).
    pub struct FrontierIndexSchemeA {
        pub all_fps: Vec<SchemeAFingerprint>,
        pub all_fps_witness: WitnessLocator,
        pub levels: std::collections::HashMap<u32, FrontierLevelSchemeA>,
        merge_scratch: Vec<SchemeAFingerprint>,
        merge_scratch_witness: Vec<WitnessLocatorEntry>,
    }

    impl Default for FrontierIndexSchemeA {
        fn default() -> Self {
            Self {
                all_fps: Vec::new(),
                all_fps_witness: WitnessLocator::new(),
                levels: std::collections::HashMap::new(),
                merge_scratch: Vec::new(),
                merge_scratch_witness: Vec::new(),
            }
        }
    }

    impl FrontierIndexSchemeA {
        pub fn seed_from_leaves(&mut self, leaves: &[(u8, SchemeAFingerprint)]) {
            let mut entries: Vec<(SchemeAFingerprint, u8)> =
                leaves.iter().map(|&(leaf, fp)| (fp, leaf)).collect();
            entries.sort_unstable_by_key(|(fp, _)| *fp);
            let arena: Vec<u8> = entries.iter().map(|(_, leaf)| *leaf).collect();
            let fps: Vec<SchemeAFingerprint> = entries.iter().map(|(fp, _)| *fp).collect();
            self.all_fps = fps.clone();
            // Seed-layer locators: every leaf lives at layer 1 in
            // row-offset position 0..N.
            let locator_entries: Vec<WitnessLocatorEntry> = (0..entries.len() as u64)
                .map(|row| WitnessLocatorEntry::new(1, row))
                .collect();
            self.all_fps_witness = WitnessLocator::from_iter(locator_entries);
            self.levels.insert(
                1,
                FrontierLevelSchemeA {
                    arena,
                    stride: 1,
                    fps,
                    form_classes: vec![],
                },
            );
        }

        pub fn level(&self, k: u32) -> Option<&FrontierLevelSchemeA> {
            self.levels.get(&k)
        }

        /// Retrieve a witness by locator. Returns `None` when the
        /// locator points at a layer that no longer exists (layer
        /// eviction is not currently implemented, so this is
        /// defensive).
        pub fn witness_at(&self, loc: WitnessLocatorEntry) -> Option<&[u8]> {
            self.levels.get(&loc.layer_k()).and_then(|lvl| {
                let row = loc.row_offset() as usize;
                if row < lvl.num_forms() {
                    Some(lvl.witness(row))
                } else {
                    None
                }
            })
        }
    }

    /// Scheme A join-kernel output pool. Differs from the 128-bit
    /// [`super::JoinOutputs`] in having a single fingerprint buffer
    /// rather than a (lo, hi) pair — exactly the 50% output-memory
    /// reduction Scheme A targets on the kernel side.
    pub struct JoinOutputsSchemeA {
        fp: Option<CudaSlice<u64>>,
        valid: Option<CudaSlice<u8>>,
        form_class: Option<CudaSlice<u8>>,
        capacity: usize,
    }

    impl JoinOutputsSchemeA {
        pub fn new() -> Self {
            Self {
                fp: None,
                valid: None,
                form_class: None,
                capacity: 0,
            }
        }

        fn ensure_capacity(
            &mut self,
            stream: &std::sync::Arc<cudarc::driver::CudaStream>,
            needed: usize,
            collect_form_class: bool,
        ) -> Result<(), String> {
            if self.capacity >= needed && self.fp.is_some() {
                if collect_form_class && self.form_class.is_none() {
                    self.form_class = Some(
                        stream
                            .alloc_zeros::<u8>(self.capacity)
                            .map_err(|e| format!("JoinOutputsSchemeA form_class alloc: {e}"))?,
                    );
                }
                return Ok(());
            }
            let new_fp = stream
                .alloc_zeros::<u64>(needed)
                .map_err(|e| format!("JoinOutputsSchemeA fp alloc: {e}"))?;
            let new_valid = stream
                .alloc_zeros::<u8>(needed)
                .map_err(|e| format!("JoinOutputsSchemeA valid alloc: {e}"))?;
            let new_form_class = if collect_form_class {
                Some(
                    stream
                        .alloc_zeros::<u8>(needed)
                        .map_err(|e| format!("JoinOutputsSchemeA form_class alloc: {e}"))?,
                )
            } else {
                None
            };
            self.fp = Some(new_fp);
            self.valid = Some(new_valid);
            self.form_class = new_form_class;
            self.capacity = needed;
            Ok(())
        }
    }

    impl Default for JoinOutputsSchemeA {
        fn default() -> Self {
            Self::new()
        }
    }

    /// Scheme A workspace. Analogue of [`FrontierWorkspace`] with the
    /// additional `SchemeAConfig` knob set (defaults to
    /// recheck-enabled, trace-off — production-ready).
    pub struct FrontierWorkspaceSchemeA {
        pub outputs: JoinOutputsSchemeA,
        pub config: SchemeAConfig,
        /// Keep form-class labels in the generated levels for diagnostics.
        /// The production Scheme A path does not need them, so default false.
        pub collect_form_classes: bool,
    }

    impl Default for FrontierWorkspaceSchemeA {
        fn default() -> Self {
            Self {
                outputs: JoinOutputsSchemeA::new(),
                config: SchemeAConfig::default(),
                collect_form_classes: false,
            }
        }
    }

    /// Scheme A result structure. Parallel to
    /// [`FrontierSearchResult`] but carries the 64-bit
    /// [`FrontierIndexSchemeA`] instead of the 128-bit index.
    pub struct FrontierSearchResultSchemeA {
        pub per_level_sizes: Vec<(u32, u64)>,
        pub per_layer_timing: Vec<LayerTiming>,
        pub target_k: Option<u32>,
        pub target_witness: Option<Vec<u8>>,
        pub total_pairs: u64,
        pub total_overflow: u64,
        pub index: FrontierIndexSchemeA,
        /// Total number of recheck invocations across the whole run.
        /// Non-zero only when `config.trace_collisions == true`.
        pub total_rechecks: u64,
        /// Rechecks that decided to keep the candidate (i.e., genuine
        /// 64-bit collisions between distinct forms).
        pub total_kept_collisions: u64,
    }

    /// Default seeds for a Scheme A binary EML run — Var0/Var1/One/NegInf
    /// under the 64-bit fp space.
    pub fn default_binary_seeds_sa() -> Vec<(u8, SchemeAFingerprint)> {
        default_binary_seeds_scheme_a()
    }

    /// Drive the frontier DP under Scheme A with a fresh workspace.
    /// For single-shot callers this is all you need.
    pub fn run_frontier_search_scheme_a(
        seed_leaves: &[(u8, SchemeAFingerprint)],
        target_fingerprint: Option<SchemeAFingerprint>,
        max_k: u32,
    ) -> Result<FrontierSearchResultSchemeA, String> {
        let mut workspace = FrontierWorkspaceSchemeA::default();
        run_frontier_search_scheme_a_with(seed_leaves, target_fingerprint, max_k, &mut workspace)
    }

    /// Drive the frontier DP up to `max_k` under Scheme A, reusing the
    /// given workspace. Mirrors [`run_frontier_search_with`] — see
    /// that function's doc for the dedup-phase semantics; the only
    /// difference is the fingerprint width and the recheck step on
    /// probe-hits.
    pub fn run_frontier_search_scheme_a_with(
        seed_leaves: &[(u8, SchemeAFingerprint)],
        target_fingerprint: Option<SchemeAFingerprint>,
        max_k: u32,
        workspace: &mut FrontierWorkspaceSchemeA,
    ) -> Result<FrontierSearchResultSchemeA, String> {
        if max_k < 3 || max_k % 2 != 1 {
            return Err(format!("max_k must be odd and ≥ 3, got {max_k}"));
        }
        let ctx = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {e}"))?;

        unsafe {
            use cudarc::driver::sys::{CUlimit::CU_LIMIT_STACK_SIZE, cuCtxSetLimit};
            let result = cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1536);
            if result != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                return Err(format!("set stack size failed: {result:?}"));
            }
        }

        let module = load_kernel_module(&ctx, &SCHEME_A)?;
        let func = module
            .load_function(crate::kernels::FRONTIER_BINARY_SCHEME_A)
            .map_err(|e| {
                format!(
                    "{} not found: {e}",
                    crate::kernels::FRONTIER_BINARY_SCHEME_A
                )
            })?;

        let mut index = FrontierIndexSchemeA::default();
        index.seed_from_leaves(seed_leaves);

        let config = workspace.config;
        let collect_form_class = workspace.collect_form_classes;
        let outputs = &mut workspace.outputs;

        let mut per_level_sizes = vec![(1, seed_leaves.len() as u64)];
        let mut per_layer_timing = Vec::new();
        let mut target_k = None;
        let mut target_witness: Option<Vec<u8>> = None;
        let mut total_pairs = 0u64;
        let mut total_overflow = 0u64;
        let mut total_rechecks = 0u64;
        let mut total_kept_collisions = 0u64;

        if let Some(fp) = target_fingerprint {
            if index.all_fps.binary_search(&fp).is_ok() {
                target_k = Some(1);
                for (leaf, leaf_fp) in seed_leaves {
                    if *leaf_fp == fp {
                        target_witness = Some(vec![*leaf]);
                        break;
                    }
                }
            }
        }

        for k in (3..=max_k).step_by(2) {
            let layer_start = std::time::Instant::now();
            let mut layer_pairs = 0u64;
            let mut layer_overflow = 0u64;
            let mut kernel_ms = 0u64;
            let mut dedup_ms = 0u64;
            let mut arena_ms = 0u64;

            let decomps = frontier_decompositions(k);

            struct DecompSrc<'a> {
                witnesses_a: &'a [u8],
                stride_a: usize,
                witnesses_b: &'a [u8],
                stride_b: usize,
                num_b: u64,
            }
            let mut sources: Vec<DecompSrc> = Vec::with_capacity(decomps.len());
            let empty_source = || DecompSrc {
                witnesses_a: &[],
                stride_a: 0,
                witnesses_b: &[],
                stride_b: 0,
                num_b: 0,
            };

            // Keep Scheme A candidates at 16 bytes: `fp` plus a
            // packed `(decomp_idx, pair_idx, form_class)` payload.
            // The unpacked tuple is 24 bytes and K=17 sorts ~91M of
            // them, which is enough to erase much of Scheme A's
            // intended host-side bandwidth win.
            #[derive(Copy, Clone)]
            struct SchemeACandidate {
                fp: SchemeAFingerprint,
                meta: u64,
            }

            let mut candidate_capacity_hint = 0usize;
            for &(ka, kb) in &decomps {
                let Some(ra) = index.level(ka) else {
                    continue;
                };
                let Some(rb) = index.level(kb) else {
                    continue;
                };
                let pairs = (ra.num_forms() as u64)
                    .checked_mul(rb.num_forms() as u64)
                    .ok_or_else(|| format!("candidate capacity overflow at K={k}"))?;
                let pairs_usize = usize::try_from(pairs)
                    .map_err(|_| format!("candidate capacity {pairs} exceeds usize"))?;
                candidate_capacity_hint = candidate_capacity_hint
                    .checked_add(pairs_usize)
                    .ok_or_else(|| format!("candidate capacity overflow at K={k}"))?;
            }

            let mut candidates: Vec<SchemeACandidate> = Vec::new();

            for (d_idx, &(ka, kb)) in decomps.iter().enumerate() {
                debug_assert_eq!(sources.len(), d_idx);
                let d_idx_u16: DecompIndex = DecompIndex::try_from(d_idx)
                    .map_err(|_| format!("decomp index {d_idx} exceeds u16"))?;
                let Some(ra) = index.level(ka) else {
                    sources.push(empty_source());
                    continue;
                };
                let Some(rb) = index.level(kb) else {
                    sources.push(empty_source());
                    continue;
                };
                if ra.num_forms() == 0 || rb.num_forms() == 0 {
                    sources.push(empty_source());
                    continue;
                }
                let num_a_u64 = ra.num_forms() as u64;
                let num_b_u64 = rb.num_forms() as u64;
                if num_b_u64 > u32::MAX as u64 {
                    return Err(format!("R_{kb} has {num_b_u64} forms, exceeds u32::MAX"));
                }

                sources.push(DecompSrc {
                    witnesses_a: &ra.arena,
                    stride_a: ra.stride as usize,
                    witnesses_b: &rb.arena,
                    stride_b: rb.stride as usize,
                    num_b: num_b_u64,
                });
                let pairs = num_a_u64 * num_b_u64;
                ensure_packable_candidate_meta(d_idx_u16, pairs)?;
                layer_pairs += pairs;

                let kernel_start = std::time::Instant::now();
                let (fp, valid, form_class, overflow) = launch_frontier_join_scheme_a(
                    &ctx,
                    &func,
                    outputs,
                    &ra.arena,
                    ra.stride,
                    num_a_u64,
                    &rb.arena,
                    rb.stride,
                    num_b_u64,
                    collect_form_class,
                )?;
                kernel_ms += kernel_start.elapsed().as_millis() as u64;
                layer_overflow += overflow as u64;

                assert_eq!(fp.len(), valid.len());
                if collect_form_class {
                    assert_eq!(fp.len(), form_class.len());
                } else {
                    assert!(form_class.is_empty());
                }

                let dedup_start = std::time::Instant::now();
                // Rayon-parallel filter. The 128-bit path filters with
                // `par_iter().filter_map()` for a 20–30× throughput
                // win on a 24-core host; the Scheme A filter needs to
                // match that, because at K=17 the ~100 M binary-search
                // probes at ~100 ns each cost ~10 s single-threaded
                // vs ~0.3 s parallel. Earlier drafts did this serially
                // ("future pass can project a `witnesses_view` snapshot
                // and re-parallelise") and end-to-end measured 2×
                // slower than the 128-bit baseline; see
                // `docs/research/smaller_fingerprints.md` §7 Exp 3
                // MEASURED and STATUS.md bug 5 for the diagnosis.
                //
                // All reads inside the closure go through `&` borrows
                // on `index` (for `all_fps` + `all_fps_witness` +
                // `witness_at`) and the captured `sources[d_idx]`
                // (immutable slices); the recheck itself builds its
                // pool in a per-closure local allocator, so there is
                // no cross-thread shared mutable state. The two
                // atomic counters (`rechecks_delta`, `kept_delta`) are
                // updated via `AtomicU64::fetch_add(_, Relaxed)` —
                // contention is negligible because we add at most
                // once per loop iteration and the atomics are
                // `Relaxed` (no memory ordering beyond atomicity).
                let src = &sources[d_idx];
                let rechecks_delta = std::sync::atomic::AtomicU64::new(0);
                let kept_delta = std::sync::atomic::AtomicU64::new(0);
                let mut new_candidates: Vec<SchemeACandidate> = (0..fp.len())
                    .into_par_iter()
                    .filter_map(|idx| {
                        if valid[idx] == 0 {
                            return None;
                        }
                        let fp_val = SchemeAFingerprint(fp[idx]);
                        let class = if collect_form_class {
                            form_class[idx]
                        } else {
                            FORM_CLASS_COMPOUND
                        };
                        let meta = pack_candidate_meta(d_idx_u16, idx as PairIndex, class);
                        match index.all_fps.binary_search(&fp_val) {
                            Err(_) => Some(SchemeACandidate { fp: fp_val, meta }),
                            Ok(pos) => {
                                if !config.recheck_enabled {
                                    return None;
                                }
                                let (i, j) = split_pair_index(idx as PairIndex, src.num_b);
                                let wa = &src.witnesses_a[i * src.stride_a..(i + 1) * src.stride_a];
                                let wb = &src.witnesses_b[j * src.stride_b..(j + 1) * src.stride_b];
                                let mut candidate_w = Vec::with_capacity(wa.len() + wb.len() + 1);
                                candidate_w.extend_from_slice(wa);
                                candidate_w.extend_from_slice(wb);
                                candidate_w.push(OP_EML_WITNESS);

                                // Scan the equal-fp range around `pos`.
                                // `binary_search` returns any position
                                // in the tie range; expected run length
                                // is 1 pre-K=21 and ≥ 2 only on genuine
                                // 64-bit collisions (see bug 4 fix).
                                let mut lo = pos;
                                while lo > 0 && index.all_fps[lo - 1] == fp_val {
                                    lo -= 1;
                                }
                                let mut hi = pos + 1;
                                while hi < index.all_fps.len() && index.all_fps[hi] == fp_val {
                                    hi += 1;
                                }
                                let mut is_duplicate = false;
                                for p in lo..hi {
                                    let Some(loc) = index.all_fps_witness.get(p) else {
                                        continue;
                                    };
                                    let Some(stored_w) = index.witness_at(loc) else {
                                        continue;
                                    };
                                    rechecks_delta
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if recheck_collision(
                                        &candidate_w,
                                        stored_w,
                                        config.trace_collisions,
                                    ) == RecheckOutcome::DropDuplicate
                                    {
                                        is_duplicate = true;
                                        break;
                                    }
                                }
                                if is_duplicate {
                                    None
                                } else {
                                    kept_delta.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    Some(SchemeACandidate { fp: fp_val, meta })
                                }
                            }
                        }
                    })
                    .collect();
                total_rechecks += rechecks_delta.load(std::sync::atomic::Ordering::Relaxed);
                total_kept_collisions += kept_delta.load(std::sync::atomic::Ordering::Relaxed);
                dedup_ms += dedup_start.elapsed().as_millis() as u64;

                if candidates.is_empty() {
                    candidates = new_candidates;
                    candidates.reserve(candidate_capacity_hint.saturating_sub(candidates.len()));
                } else {
                    candidates.append(&mut new_candidates);
                }
            }

            let dedup_start = std::time::Instant::now();
            candidates.par_sort_unstable_by(|a, b| {
                a.fp.cmp(&b.fp)
                    .then_with(|| candidate_input_order(a.meta).cmp(&candidate_input_order(b.meta)))
            });
            // Within-layer dedup: keep one representative per fp64.
            // When two candidates share a fp64 we rerun the
            // canonical-pool recheck (same function as the
            // cross-layer path above) to decide DROP vs KEEP. At
            // K≤19 the expected same-layer collision count is
            // O(10⁻⁴); at K=21 it rises to ~2.7 pairs per the
            // birthday bound (see
            // `docs/research/smaller_fingerprints.md` §2A). Not
            // routing through the recheck here would silently drop
            // real Scheme A collisions the moment K=21 fires — that
            // was bug #2 in `docs/research/STATUS.md`.
            //
            // The recheck needs both candidates' witness bytes. The
            // two candidates carry `(decomp_idx, pair_idx)` into the
            // current layer's `sources`, which still holds borrows
            // to the input levels' witness arenas.
            let mut write = 0usize;
            // `kept_same_fp`: representatives already admitted under
            // the current `prev_fp` — we compare each new same-fp
            // candidate against every already-kept rep, matching the
            // cross-layer path's "keep iff distinct from every prior
            // entry with the same fp" contract.
            let mut kept_same_fp: Vec<(DecompIndex, PairIndex)> = Vec::new();
            let mut prev: Option<SchemeAFingerprint> = None;
            for read in 0..candidates.len() {
                let c = candidates[read];
                let cfp = c.fp;
                let (cd, cp, _) = unpack_candidate_meta(c.meta);
                let reconstruct_witness = |d_idx: DecompIndex, pair_idx: PairIndex| -> Vec<u8> {
                    let src = &sources[d_idx as usize];
                    let (i, j) = split_pair_index(pair_idx, src.num_b);
                    let wa = &src.witnesses_a[i * src.stride_a..(i + 1) * src.stride_a];
                    let wb = &src.witnesses_b[j * src.stride_b..(j + 1) * src.stride_b];
                    let mut w = Vec::with_capacity(wa.len() + wb.len() + 1);
                    w.extend_from_slice(wa);
                    w.extend_from_slice(wb);
                    w.push(OP_EML_WITNESS);
                    w
                };
                if prev != Some(cfp) {
                    // Fresh fp — always admit. Reset the "kept under
                    // this fp" list and seed it with this candidate.
                    candidates[write] = c;
                    write += 1;
                    kept_same_fp.clear();
                    kept_same_fp.push((cd, cp));
                    prev = Some(cfp);
                    continue;
                }
                // Same fp as the previous candidate — run the
                // canonical-pool recheck against every prior rep
                // already admitted under this fp. If any prior rep
                // canonicalizes to the same form, drop; otherwise
                // admit and add to the kept-list.
                if !config.recheck_enabled {
                    // Match the cross-layer path's behaviour under
                    // the "naive 64-bit" baseline: drop silently.
                    continue;
                }
                let cand_w = reconstruct_witness(cd, cp);
                let mut is_duplicate = false;
                for &(pd, pp) in &kept_same_fp {
                    let prior_w = reconstruct_witness(pd, pp);
                    let outcome = recheck_collision(&cand_w, &prior_w, config.trace_collisions);
                    total_rechecks += 1;
                    if outcome == RecheckOutcome::DropDuplicate {
                        is_duplicate = true;
                        break;
                    }
                }
                if !is_duplicate {
                    candidates[write] = c;
                    write += 1;
                    kept_same_fp.push((cd, cp));
                    total_kept_collisions += 1;
                }
            }
            candidates.truncate(write);
            dedup_ms += dedup_start.elapsed().as_millis() as u64;

            if let Some(target_fp) = target_fingerprint {
                if target_k.is_none() {
                    if let Some(candidate) = candidates.iter().find(|c| c.fp == target_fp) {
                        target_k = Some(k);
                        let (d_idx, pair_idx, _) = unpack_candidate_meta(candidate.meta);
                        let src = &sources[d_idx as usize];
                        let (i, j) = split_pair_index(pair_idx, src.num_b);
                        let wa = &src.witnesses_a[i * src.stride_a..(i + 1) * src.stride_a];
                        let wb = &src.witnesses_b[j * src.stride_b..(j + 1) * src.stride_b];
                        let mut w = Vec::with_capacity(wa.len() + wb.len() + 1);
                        w.extend_from_slice(wa);
                        w.extend_from_slice(wb);
                        w.push(OP_EML_WITNESS);
                        target_witness = Some(w);
                    }
                }
            }

            let arena_start = std::time::Instant::now();
            let stride = k as usize;
            let n_new = candidates.len();
            let mut arena_slots = uninit_slots::<u8>(n_new * stride);
            arena_slots
                .par_chunks_mut(stride)
                .enumerate()
                .for_each(|(out_idx, out_slice)| {
                    let (d_idx, pair_idx, _) = unpack_candidate_meta(candidates[out_idx].meta);
                    let src = &sources[d_idx as usize];
                    let (i, j) = split_pair_index(pair_idx, src.num_b);
                    let wa = &src.witnesses_a[i * src.stride_a..(i + 1) * src.stride_a];
                    let wb = &src.witnesses_b[j * src.stride_b..(j + 1) * src.stride_b];
                    let dst = out_slice.as_mut_ptr() as *mut u8;
                    // SAFETY: same row-fill invariant as the 128-bit path:
                    // each output row is fully initialized exactly once.
                    unsafe {
                        std::ptr::copy_nonoverlapping(wa.as_ptr(), dst, wa.len());
                        std::ptr::copy_nonoverlapping(wb.as_ptr(), dst.add(wa.len()), wb.len());
                        dst.add(wa.len() + wb.len()).write(OP_EML_WITNESS);
                    }
                });
            // SAFETY: every row is fully written by the loop above.
            let arena: Vec<u8> = unsafe { assume_init_slots(arena_slots) };
            arena_ms += arena_start.elapsed().as_millis() as u64;

            // Merge sorted fps AND their locators into the global
            // registries. Locators for the new forms all point at
            // this layer's row within `arena`.
            let merge_start = std::time::Instant::now();
            let mut fps_slots = uninit_slots::<SchemeAFingerprint>(candidates.len());
            fps_slots
                .par_iter_mut()
                .zip(candidates.par_iter())
                .for_each(|(out, c)| {
                    out.write(c.fp);
                });
            // SAFETY: the parallel projection writes every output slot.
            let fps_sorted: Vec<SchemeAFingerprint> = unsafe { assume_init_slots(fps_slots) };
            let form_classes_sorted: Vec<u8> = if collect_form_class {
                let mut class_slots = uninit_slots::<u8>(candidates.len());
                class_slots
                    .par_iter_mut()
                    .zip(candidates.par_iter())
                    .for_each(|(out, c)| {
                        out.write(unpack_candidate_meta(c.meta).2);
                    });
                // SAFETY: the parallel projection writes every output slot.
                unsafe { assume_init_slots(class_slots) }
            } else {
                Vec::new()
            };
            let need = index.all_fps.len() + fps_sorted.len();
            index.merge_scratch.clear();
            index.merge_scratch.reserve(need);
            index.merge_scratch_witness.clear();
            index.merge_scratch_witness.reserve(need);
            let (mut i_glob, mut i_new) = (0usize, 0usize);
            let glob = &index.all_fps;
            let glob_w = index.all_fps_witness.as_slice();
            while i_glob < glob.len() && i_new < fps_sorted.len() {
                if glob[i_glob] <= fps_sorted[i_new] {
                    index.merge_scratch.push(glob[i_glob]);
                    index.merge_scratch_witness.push(glob_w[i_glob]);
                    i_glob += 1;
                } else {
                    index.merge_scratch.push(fps_sorted[i_new]);
                    index
                        .merge_scratch_witness
                        .push(WitnessLocatorEntry::new(k, i_new as u64));
                    i_new += 1;
                }
            }
            while i_glob < glob.len() {
                index.merge_scratch.push(glob[i_glob]);
                index.merge_scratch_witness.push(glob_w[i_glob]);
                i_glob += 1;
            }
            while i_new < fps_sorted.len() {
                index.merge_scratch.push(fps_sorted[i_new]);
                index
                    .merge_scratch_witness
                    .push(WitnessLocatorEntry::new(k, i_new as u64));
                i_new += 1;
            }
            std::mem::swap(&mut index.all_fps, &mut index.merge_scratch);
            let new_locator_vec = std::mem::take(&mut index.merge_scratch_witness);
            index.all_fps_witness.install(new_locator_vec);
            let merge_ms = merge_start.elapsed().as_millis() as u64;

            index.levels.insert(
                k,
                FrontierLevelSchemeA {
                    arena,
                    stride: k,
                    fps: fps_sorted,
                    form_classes: form_classes_sorted,
                },
            );

            let form_class_histogram = index
                .levels
                .get(&k)
                .map(|level| level.form_class_histogram())
                .unwrap_or([0u64; NUM_FORM_CLASSES]);

            per_level_sizes.push((k, n_new as u64));
            per_layer_timing.push(LayerTiming {
                k,
                pairs: layer_pairs,
                kernel_ms,
                dedup_ms,
                arena_ms,
                merge_ms,
                new_forms: n_new as u64,
                form_class_histogram,
            });
            total_pairs += layer_pairs;
            total_overflow += layer_overflow;

            let layer_elapsed = layer_start.elapsed();
            eprintln!(
                "  frontier-A K={k}: {} pairs → {} new forms \
                 (kernel {}ms, dedup {}ms, arena {}ms, merge {}ms, total {}ms, \
                  overflow {}, rechecks {}/{})",
                layer_pairs,
                n_new,
                kernel_ms,
                dedup_ms,
                arena_ms,
                merge_ms,
                layer_elapsed.as_millis(),
                layer_overflow,
                total_kept_collisions,
                total_rechecks,
            );
        }

        Ok(FrontierSearchResultSchemeA {
            per_level_sizes,
            per_layer_timing,
            target_k,
            target_witness,
            total_pairs,
            total_overflow,
            index,
            total_rechecks,
            total_kept_collisions,
        })
    }

    /// Scheme A kernel launch — single fp buffer, no hi channel.
    fn launch_frontier_join_scheme_a(
        ctx: &std::sync::Arc<CudaContext>,
        func: &cudarc::driver::CudaFunction,
        outputs: &mut JoinOutputsSchemeA,
        witnesses_a: &[u8],
        witness_len_a: u32,
        num_a_full: u64,
        witnesses_b: &[u8],
        witness_len_b: u32,
        num_b_full: u64,
        collect_form_class: bool,
    ) -> Result<(Vec<u64>, Vec<u8>, Vec<u8>, u32), String> {
        if num_a_full > u32::MAX as u64 || num_b_full > u32::MAX as u64 {
            return Err("scheme-a launch: num exceeds u32".into());
        }
        let num_a = num_a_full as u32;
        let num_b = num_b_full as u32;
        let stream = ctx.default_stream();
        let total = num_a as u64 * num_b as u64;
        if total == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new(), 0));
        }

        let same_buffer = std::ptr::eq(witnesses_a.as_ptr(), witnesses_b.as_ptr())
            && witnesses_a.len() == witnesses_b.len()
            && witness_len_a == witness_len_b;
        let d_witnesses_a = stream
            .memcpy_stod(witnesses_a)
            .map_err(|e| format!("witnesses_a upload: {e}"))?;
        let d_witnesses_b_owned: Option<CudaSlice<u8>> = if same_buffer {
            None
        } else {
            Some(
                stream
                    .memcpy_stod(witnesses_b)
                    .map_err(|e| format!("witnesses_b upload: {e}"))?,
            )
        };
        let d_witnesses_b_ref: &CudaSlice<u8> = if let Some(ref b) = d_witnesses_b_owned {
            b
        } else {
            &d_witnesses_a
        };

        outputs.ensure_capacity(&stream, total as usize, collect_form_class)?;
        let d_fp = outputs.fp.as_mut().expect("ensure_capacity post-invariant");
        let d_valid = outputs
            .valid
            .as_mut()
            .expect("ensure_capacity post-invariant");
        let mut d_overflow: CudaSlice<u32> = stream
            .alloc_zeros(1)
            .map_err(|e| format!("overflow counter alloc: {e}"))?;

        let block_size = 256u32;
        let grid = (total + block_size as u64 - 1) / block_size as u64;
        if grid > u32::MAX as u64 {
            return Err(format!("grid {grid} > u32::MAX"));
        }
        let cfg = LaunchConfig {
            grid_dim: (grid as u32, 1, 1),
            block_dim: (block_size, 1, 1),
            shared_mem_bytes: 0,
        };

        let null_form_class: cudarc::driver::sys::CUdeviceptr = 0;
        unsafe {
            let mut builder = stream.launch_builder(func);
            builder
                .arg(&d_witnesses_a)
                .arg(&witness_len_a)
                .arg(&num_a)
                .arg(d_witnesses_b_ref)
                .arg(&witness_len_b)
                .arg(&num_b)
                .arg(&mut *d_fp)
                .arg(&mut *d_valid);
            if collect_form_class {
                let d_form_class = outputs
                    .form_class
                    .as_mut()
                    .expect("ensure_capacity post-invariant");
                builder.arg(&mut *d_form_class);
            } else {
                builder.arg(&null_form_class);
            }
            builder
                .arg(&mut d_overflow)
                .launch(cfg)
                .map_err(|e| format!("scheme-a join launch: {e}"))?;
        }

        let total_usize = total as usize;
        let fp_view = d_fp.slice(..total_usize);
        let valid_view = d_valid.slice(..total_usize);
        let fp = stream
            .memcpy_dtov(&fp_view)
            .map_err(|e| format!("fp D→H: {e}"))?;
        let valid = stream
            .memcpy_dtov(&valid_view)
            .map_err(|e| format!("valid D→H: {e}"))?;
        let form_class = if collect_form_class {
            let d_form_class = outputs
                .form_class
                .as_ref()
                .expect("ensure_capacity post-invariant");
            let form_class_view = d_form_class.slice(..total_usize);
            stream
                .memcpy_dtov(&form_class_view)
                .map_err(|e| format!("form_class D→H: {e}"))?
        } else {
            Vec::new()
        };
        let overflow = stream
            .memcpy_dtov(&d_overflow)
            .map_err(|e| format!("overflow D→H: {e}"))?;
        Ok((fp, valid, form_class, overflow[0]))
    }
}

#[cfg(test)]
mod fp_tests {
    use super::*;

    /// Commutative discs must produce an order-invariant fingerprint;
    /// non-commutative discs must not. If `binary_fp` stops sorting
    /// (or starts sorting for Sub), every downstream pilot / frontier
    /// result becomes pool-layout-dependent — the kind of drift that's
    /// almost invisible until `|R_k|` inflates mysteriously.
    #[test]
    fn binary_fp_commutative_is_order_invariant() {
        let a = nullary_fingerprint(3);
        let b = nullary_fingerprint(4);
        assert_ne!(a, b);

        // Add (disc 10) and Mul (disc 11) are commutative.
        for disc in [10u8, 11u8] {
            assert_eq!(
                binary_fp(disc, a, b),
                binary_fp(disc, b, a),
                "disc {disc} (commutative) must be order-invariant"
            );
        }

        // Sub (disc 9) is not commutative — swapping children MUST
        // change the fingerprint.
        assert_ne!(
            binary_fp(9, a, b),
            binary_fp(9, b, a),
            "Sub must not collapse asymmetric children"
        );
    }

    /// Ensure the commutative sort doesn't accidentally collide Add
    /// and Mul at the same children — their disc still enters the hash.
    #[test]
    fn binary_fp_disc_distinguishes_commutative_ops() {
        let a = nullary_fingerprint(3);
        let b = nullary_fingerprint(4);
        assert_ne!(binary_fp(10, a, b), binary_fp(11, a, b));
    }
}
