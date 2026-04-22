//! Scatter launcher for radix partitioning — Rust host for the three
//! scatter kernels in `kernel_scatter_ep.cu`, plus the `validate_*`
//! helpers used by experiment E5.
//!
//! ## Role
//!
//! `docs/research/radix_partitioning.md` §4 proposes binning every
//! per-pair fingerprint emitted by the frontier kernel into one of
//! P = 256 partitions keyed on `(fp_hi >> 56) & 0xff`. Three strategies
//! are compared (§10 E2):
//!
//! 1. **Naive per-thread atomicAdd** — every valid lane does its own
//!    `atomicAdd(&bin_count_out[p], 1)`. Simplest; bounded below by
//!    per-L2-line atomic throughput.
//! 2. **Warp-aggregated atomics** — lanes with the same `p` agree on
//!    a leader via `__match_any_sync`, leader issues one
//!    `atomicAdd(&bin_count_out[p], group_size)` per distinct `p`.
//!    Expected winner under uniform P=256 hashing (7%) and under
//!    skew (multi-×).
//! 3. **CUB-style two-pass** — `scatter_kernel_count_only` builds
//!    the histogram, host exclusive-scans the counts to offsets, then
//!    `scatter_kernel_scatter_offsets` writes into a dense output
//!    buffer. Fewer atomics but two input passes.
//!
//! `ScatterStrategy::WarpAggregated` is the default (marked the
//! "expected E2 winner" per §4). `Naive` and `CubHistogram` variants
//! are also exposed for side-by-side benchmarking.
//!
//! ## Output layout
//!
//! Two layouts, selectable via `ScatterStrategy`:
//!
//! | Layout        | `fp_lo_out.len()`             | Slot of fp i in partition p |
//! |---------------|-------------------------------|-----------------------------|
//! | Fixed-stride  | `NUM_PARTITIONS * bin_cap`    | `p * bin_cap + slot[i]`    |
//! | Dense         | `count_valid`                 | `bin_offsets[p] + slot[i]`  |
//!
//! `Naive` and `WarpAggregated` emit fixed-stride. `CubHistogram`
//! emits dense. The validator [`validate_partition_assignment`]
//! accepts both.
//!
//! ## Validation (E5 invariants)
//!
//! Three invariants checked after scatter:
//!   - (a) sum of `bin_count_out[p]` equals the original valid count.
//!   - (b) every fingerprint written to partition p hashes to p under
//!     the Rust mirror of the kernel's `partition_of`.
//!   - (c) no valid input fingerprint is lost — the multiset of output
//!     fingerprints equals the multiset of valid input fingerprints.
//!
//! (c) is the strongest check and the one that would catch a kernel
//! bug missed by (a) + (b) (e.g., a lane claiming a slot but
//! forgetting to write it would leave stale data at that slot — but
//! because we zero-init the bin buffer, the stale value is 0, which
//! fails (b) only probabilistically).
//!
//! Not suitable for production use — intended for the E2 / E5 bench
//! harness in `tests/bench_scatter.rs`.

use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

/// Partition count committed by the radix doc. Kept in lockstep with
/// the `#define NUM_PARTITIONS 256` in `kernel_scatter_ep.cu`.
pub const NUM_PARTITIONS: usize = 256;

/// Kernel entry-point names. One source of truth shared by every
/// launcher invocation that needs `load_function` by name.
pub mod kernels {
    pub const SCATTER_NAIVE: &str = "scatter_kernel_naive";
    pub const SCATTER_WARP_AGGREGATED: &str = "scatter_kernel_warp_aggregated";
    pub const SCATTER_COUNT_ONLY: &str = "scatter_kernel_count_only";
    pub const SCATTER_SCATTER_OFFSETS: &str = "scatter_kernel_scatter_offsets";
}

/// Partition key: top 8 bits of `fp_hi`. CPU mirror of the kernel's
/// `partition_of`. Any drift between this and the kernel breaks the
/// validator's invariant (b); the `#[test] fn partition_of_cpu_mirror`
/// unit test below pins the formula.
#[inline]
pub fn partition_of_fp(fp: u128) -> u8 {
    ((fp >> 120) & 0xff) as u8
}

/// One of three scatter-kernel implementations. The default
/// ([`ScatterStrategy::WarpAggregated`]) is the expected E2 winner per
/// `docs/research/radix_partitioning.md` §4. Benchmarks in
/// `tests/bench_scatter.rs` compare all three on identical input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScatterStrategy {
    /// Per-thread atomicAdd. Baseline.
    Naive,
    /// Warp-aggregated: one atomicAdd per peer group per warp.
    /// Projected fastest but MEASURED slowest (2.26× wall-clock
    /// of CUB histogram at 10⁸ keys, P=256) — see
    /// `docs/research/radix_partitioning.md` §10 E2. Retained as
    /// a baseline comparator; not the default.
    WarpAggregated,
    /// CUB-style two-pass: count-kernel + host exclusive scan +
    /// dense-output scatter-kernel. Simpler to reason about;
    /// MEASURED winner at 10⁸ keys (782 ms wall-clock vs 1221 ms
    /// naive / 1765 ms warp-aggregated). Wins on D→H transfer
    /// size (dense output) even though its kernel-only time is
    /// slower (27 ms vs 15 ms for the others).
    CubHistogram,
}

impl Default for ScatterStrategy {
    fn default() -> Self {
        // Committed to CubHistogram per the measured E2 result.
        // See `docs/research/radix_partitioning.md` §10 E2.
        Self::CubHistogram
    }
}

/// Output of a scatter run. Layout depends on `strategy`:
/// fixed-stride `(p * bin_capacity + slot)` for `Naive` /
/// `WarpAggregated`; dense `(bin_offsets[p] + slot)` for
/// `CubHistogram`.
pub struct ScatterOutput {
    /// Strategy that produced this output.
    pub strategy: ScatterStrategy,
    /// Number of entries emitted into each partition. Sums to the
    /// count of valid input fingerprints (invariant a).
    pub bin_counts: Vec<u32>,
    /// Exclusive-scan offsets for the dense layout. `Some` only for
    /// `CubHistogram`. `bin_offsets[p]` is the starting dense-array
    /// index of partition p.
    pub bin_offsets: Option<Vec<u32>>,
    /// Fixed stride per partition (fixed-stride layout). `Some` only
    /// for `Naive` / `WarpAggregated`.
    pub bin_capacity: Option<u32>,
    /// Scattered fp_lo channel.
    pub fp_lo: Vec<u64>,
    /// Scattered fp_hi channel.
    pub fp_hi: Vec<u64>,
    /// Number of lanes that would have written past `bin_capacity`
    /// (fixed-stride layout only). Zero for `CubHistogram`, which
    /// sizes the dense buffer from the count pass and so cannot
    /// overflow.
    pub overflow_count: u64,
}

/// Scatter `(fp_lo, fp_hi, valid)` into partition bins via `strategy`.
///
/// Pre-conditions:
/// - `fp_lo.len() == fp_hi.len() == valid.len()`.
/// - `bin_capacity` (fixed-stride strategies) is large enough that no
///   partition overflows. The caller should size via the §3 Chernoff
///   slack formula; empirically ~1.10× N/P is safe for uniform keys.
///
/// Returns [`ScatterOutput`] with strategy-specific layout; see that
/// type's documentation.
pub fn scatter(
    fp_lo: &[u64],
    fp_hi: &[u64],
    valid: &[u8],
    strategy: ScatterStrategy,
    bin_capacity: u32,
) -> Result<ScatterOutput, String> {
    assert_eq!(
        fp_lo.len(),
        fp_hi.len(),
        "scatter: fp_lo/fp_hi length mismatch"
    );
    assert_eq!(
        fp_lo.len(),
        valid.len(),
        "scatter: fp_lo/valid length mismatch"
    );
    let total = fp_lo.len() as u64;

    let ctx = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {e}"))?;
    let stream = ctx.default_stream();

    // Launcher-specific PTX override.
    let ptx = if let Ok(path) = std::env::var("KERNEL_PTX_SCATTER") {
        let src = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read KERNEL_PTX_SCATTER={path}: {e}"))?;
        Ptx::from_src(src)
    } else {
        Ptx::from_src(include_str!(concat!(
            env!("OUT_DIR"),
            "/kernel_scatter.ptx"
        )))
    };
    let module = ctx
        .load_module(ptx)
        .map_err(|e| format!("PTX load failed: {e}"))?;

    // Upload inputs once; every strategy consumes the same three.
    let d_fp_lo_in = stream
        .memcpy_stod(fp_lo)
        .map_err(|e| format!("fp_lo H→D: {e}"))?;
    let d_fp_hi_in = stream
        .memcpy_stod(fp_hi)
        .map_err(|e| format!("fp_hi H→D: {e}"))?;
    let d_valid_in = stream
        .memcpy_stod(valid)
        .map_err(|e| format!("valid H→D: {e}"))?;

    let block_size = 256u32;
    let grid = if total == 0 {
        1u32
    } else {
        let g = (total + block_size as u64 - 1) / block_size as u64;
        if g > u32::MAX as u64 {
            return Err(format!("grid {g} > u32::MAX"));
        }
        g as u32
    };
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };

    match strategy {
        ScatterStrategy::Naive | ScatterStrategy::WarpAggregated => {
            let name = match strategy {
                ScatterStrategy::Naive => kernels::SCATTER_NAIVE,
                ScatterStrategy::WarpAggregated => kernels::SCATTER_WARP_AGGREGATED,
                _ => unreachable!(),
            };
            let func = module
                .load_function(name)
                .map_err(|e| format!("kernel '{name}' not found: {e}"))?;
            let bin_total = NUM_PARTITIONS as u64 * bin_capacity as u64;
            let mut d_bin_fp_lo: CudaSlice<u64> = stream
                .alloc_zeros(bin_total as usize)
                .map_err(|e| format!("bin_fp_lo alloc: {e}"))?;
            let mut d_bin_fp_hi: CudaSlice<u64> = stream
                .alloc_zeros(bin_total as usize)
                .map_err(|e| format!("bin_fp_hi alloc: {e}"))?;
            let mut d_bin_count: CudaSlice<u32> = stream
                .alloc_zeros(NUM_PARTITIONS)
                .map_err(|e| format!("bin_count alloc: {e}"))?;

            unsafe {
                stream
                    .launch_builder(&func)
                    .arg(&d_fp_lo_in)
                    .arg(&d_fp_hi_in)
                    .arg(&d_valid_in)
                    .arg(&total)
                    .arg(&mut d_bin_fp_lo)
                    .arg(&mut d_bin_fp_hi)
                    .arg(&mut d_bin_count)
                    .arg(&bin_capacity)
                    .launch(cfg)
                    .map_err(|e| format!("scatter launch: {e}"))?;
            }

            let bin_counts = stream
                .memcpy_dtov(&d_bin_count)
                .map_err(|e| format!("bin_count D→H: {e}"))?;
            let fp_lo_out = stream
                .memcpy_dtov(&d_bin_fp_lo)
                .map_err(|e| format!("bin_fp_lo D→H: {e}"))?;
            let fp_hi_out = stream
                .memcpy_dtov(&d_bin_fp_hi)
                .map_err(|e| format!("bin_fp_hi D→H: {e}"))?;

            // Any partition whose claimed count exceeds capacity
            // leaves some lanes unwritten — track the overflow for
            // caller visibility. `claimed - capacity` is the count
            // of over-the-top slot claims, which equals the count
            // of missed writes.
            let mut overflow = 0u64;
            for &c in &bin_counts {
                if c > bin_capacity {
                    overflow += (c - bin_capacity) as u64;
                }
            }

            Ok(ScatterOutput {
                strategy,
                bin_counts,
                bin_offsets: None,
                bin_capacity: Some(bin_capacity),
                fp_lo: fp_lo_out,
                fp_hi: fp_hi_out,
                overflow_count: overflow,
            })
        }
        ScatterStrategy::CubHistogram => {
            // Two-pass:
            //   (1) count_only kernel → bin_counts.
            //   (2) host exclusive-scan → bin_offsets + dense buffer
            //       sized to sum(bin_counts).
            //   (3) scatter_offsets kernel → dense_fp_{lo,hi}_out.
            let count_func = module
                .load_function(kernels::SCATTER_COUNT_ONLY)
                .map_err(|e| format!("count kernel not found: {e}"))?;
            let mut d_bin_count: CudaSlice<u32> = stream
                .alloc_zeros(NUM_PARTITIONS)
                .map_err(|e| format!("bin_count alloc: {e}"))?;

            unsafe {
                stream
                    .launch_builder(&count_func)
                    .arg(&d_fp_hi_in)
                    .arg(&d_valid_in)
                    .arg(&total)
                    .arg(&mut d_bin_count)
                    .launch(cfg)
                    .map_err(|e| format!("count kernel launch: {e}"))?;
            }

            let bin_counts = stream
                .memcpy_dtov(&d_bin_count)
                .map_err(|e| format!("bin_count D→H: {e}"))?;

            // Host exclusive scan → offsets. P=256 is tiny; the scan
            // is ~sub-µs on host and saves a CUB device scan launch.
            let mut bin_offsets = vec![0u32; NUM_PARTITIONS];
            let mut running: u64 = 0;
            for (i, &c) in bin_counts.iter().enumerate() {
                let c_u64 = c as u64;
                if running + c_u64 > u32::MAX as u64 {
                    return Err(format!(
                        "CubHistogram: offset overflow at partition {i} \
                         (cumulative {}) — switch dense buffer to u64 \
                         indexing for this dataset",
                        running + c_u64
                    ));
                }
                bin_offsets[i] = running as u32;
                running += c_u64;
            }
            let dense_total = running as usize;

            let d_bin_offsets = stream
                .memcpy_stod(&bin_offsets)
                .map_err(|e| format!("bin_offsets H→D: {e}"))?;
            let mut d_bin_cursor: CudaSlice<u32> = stream
                .alloc_zeros(NUM_PARTITIONS)
                .map_err(|e| format!("bin_cursor alloc: {e}"))?;
            let mut d_dense_fp_lo: CudaSlice<u64> = stream
                .alloc_zeros(dense_total)
                .map_err(|e| format!("dense_fp_lo alloc: {e}"))?;
            let mut d_dense_fp_hi: CudaSlice<u64> = stream
                .alloc_zeros(dense_total)
                .map_err(|e| format!("dense_fp_hi alloc: {e}"))?;

            let scatter_func = module
                .load_function(kernels::SCATTER_SCATTER_OFFSETS)
                .map_err(|e| format!("scatter kernel not found: {e}"))?;
            unsafe {
                stream
                    .launch_builder(&scatter_func)
                    .arg(&d_fp_lo_in)
                    .arg(&d_fp_hi_in)
                    .arg(&d_valid_in)
                    .arg(&total)
                    .arg(&d_bin_offsets)
                    .arg(&mut d_bin_cursor)
                    .arg(&mut d_dense_fp_lo)
                    .arg(&mut d_dense_fp_hi)
                    .launch(cfg)
                    .map_err(|e| format!("scatter kernel launch: {e}"))?;
            }

            let fp_lo_out = stream
                .memcpy_dtov(&d_dense_fp_lo)
                .map_err(|e| format!("dense_fp_lo D→H: {e}"))?;
            let fp_hi_out = stream
                .memcpy_dtov(&d_dense_fp_hi)
                .map_err(|e| format!("dense_fp_hi D→H: {e}"))?;

            Ok(ScatterOutput {
                strategy,
                bin_counts,
                bin_offsets: Some(bin_offsets),
                bin_capacity: None,
                fp_lo: fp_lo_out,
                fp_hi: fp_hi_out,
                overflow_count: 0,
            })
        }
    }
}

/// Validate scatter output against the E5 invariants:
///   (a) `bin_counts` sums to the count of valid input fingerprints.
///   (b) every emitted fp has `partition_of_fp(fp) == p` for its bin.
///   (c) the multiset of emitted fps equals the multiset of valid
///       input fps (no valid fp is lost or duplicated).
///
/// Returns `Ok(())` on PASS, `Err(msg)` on FAIL. Messages prefix with
/// the invariant that failed for easy triage.
///
/// `fp_lo` / `fp_hi` / `valid` — the ORIGINAL inputs to `scatter`.
/// `out` — the `ScatterOutput` returned by `scatter`.
///
/// O((NUM_PARTITIONS × bin_capacity) + N log N) host time; at E5
/// scale (10⁷ pairs) this is < 1 s and negligible vs the scatter
/// kernel.
pub fn validate_partition_assignment(
    fp_lo: &[u64],
    fp_hi: &[u64],
    valid: &[u8],
    out: &ScatterOutput,
) -> Result<(), String> {
    assert_eq!(fp_lo.len(), fp_hi.len());
    assert_eq!(fp_lo.len(), valid.len());

    // Invariant (a): sum of bin counts == valid-input count.
    let valid_count: u64 = valid.iter().map(|&v| (v != 0) as u64).sum();
    let total_binned: u64 = out.bin_counts.iter().map(|&c| c as u64).sum();
    if total_binned != valid_count {
        return Err(format!(
            "(a) bin_counts sum {total_binned} != valid input count {valid_count}"
        ));
    }
    if out.overflow_count != 0 {
        return Err(format!(
            "(a/overflow) overflow_count {} != 0 — bin_capacity was too small",
            out.overflow_count
        ));
    }

    // Invariant (b): every emitted fp has partition_of == p.
    // Walk each partition's slice of the output and check.
    let mut emitted: Vec<u128> = Vec::with_capacity(total_binned as usize);
    for p in 0..NUM_PARTITIONS {
        let count = out.bin_counts[p] as usize;
        let base: usize = match (&out.bin_offsets, out.bin_capacity) {
            (Some(offsets), None) => offsets[p] as usize,
            (None, Some(cap)) => p * cap as usize,
            _ => {
                return Err("(b) ScatterOutput has inconsistent offsets/capacity state".to_string());
            }
        };
        for slot in 0..count {
            let idx = base + slot;
            if idx >= out.fp_lo.len() {
                return Err(format!(
                    "(b) partition {p} slot {slot} index {idx} out of bounds \
                     (fp_lo.len = {})",
                    out.fp_lo.len()
                ));
            }
            let lo = out.fp_lo[idx];
            let hi = out.fp_hi[idx];
            let fp = (hi as u128) << 64 | lo as u128;
            let expected = p as u8;
            let got = partition_of_fp(fp);
            if got != expected {
                return Err(format!(
                    "(b) partition {p} slot {slot}: fp 0x{fp:032x} \
                     hashes to partition {got}, expected {expected}"
                ));
            }
            emitted.push(fp);
        }
    }

    // Invariant (c): multiset equality with valid inputs.
    // Sorting both vectors and comparing element-wise is O(N log N)
    // but the simplest way to check equality of multisets in Rust
    // without adding a hashmap dep to the tests.
    let mut valid_inputs: Vec<u128> = Vec::with_capacity(valid_count as usize);
    for i in 0..fp_lo.len() {
        if valid[i] != 0 {
            let fp = (fp_hi[i] as u128) << 64 | fp_lo[i] as u128;
            valid_inputs.push(fp);
        }
    }
    valid_inputs.sort_unstable();
    emitted.sort_unstable();
    if valid_inputs != emitted {
        // Find the first divergence for a useful error message.
        for (i, (vi, em)) in valid_inputs.iter().zip(emitted.iter()).enumerate() {
            if vi != em {
                return Err(format!(
                    "(c) multiset mismatch at index {i}: \
                     input 0x{vi:032x} vs emitted 0x{em:032x}"
                ));
            }
        }
        return Err(format!(
            "(c) multiset size mismatch: {} valid inputs vs {} emitted",
            valid_inputs.len(),
            emitted.len()
        ));
    }

    Ok(())
}

/// xorshift64* RNG for deterministic benchmark input generation. No
/// dependency on `rand` — we only need a fast bit-mixing stream, not
/// a cryptographic PRNG.
///
/// The usual 2002 Marsaglia constants. Seed must be non-zero.
#[derive(Clone)]
pub struct Xorshift64 {
    state: u64,
}

impl Xorshift64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0xdeadbeefdeadbeef } else { seed },
        }
    }

    /// One step of xorshift64*. Returns a pseudo-random u64.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Two steps → one u128. Used to generate random fingerprints
    /// for the E2 synthetic benchmark.
    pub fn next_u128(&mut self) -> u128 {
        let lo = self.next_u64() as u128;
        let hi = self.next_u64() as u128;
        (hi << 64) | lo
    }
}

/// Generate `n` pseudo-random u128 fingerprints via xorshift64*,
/// seeded with `seed`. All entries marked valid.
///
/// Returns `(fp_lo, fp_hi, valid)` in the kernel's three-parallel-
/// buffer layout.
pub fn generate_random_fps(n: usize, seed: u64) -> (Vec<u64>, Vec<u64>, Vec<u8>) {
    let mut rng = Xorshift64::new(seed);
    let mut fp_lo = Vec::with_capacity(n);
    let mut fp_hi = Vec::with_capacity(n);
    let valid = vec![1u8; n];
    for _ in 0..n {
        let fp = rng.next_u128();
        fp_lo.push(fp as u64);
        fp_hi.push((fp >> 64) as u64);
    }
    (fp_lo, fp_hi, valid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_of_cpu_mirror() {
        // The kernel computes p = (fp_hi >> 56) & 0xff. On the host
        // side, fp is a u128 with fp_hi as the top 64 bits, so shifting
        // right by 120 extracts the same 8 bits.
        let fp: u128 = (0x8899_aabb_ccdd_eeffu128 << 64) | 0x0011_2233_4455_6677u128;
        // fp_hi = 0x8899aabbccddeeff → top byte 0x88.
        assert_eq!(partition_of_fp(fp), 0x88);

        // Lower byte of fp_hi: no effect.
        let fp2: u128 = (0x88aa_bbcc_dd11_2233u128 << 64) | 0u128;
        assert_eq!(partition_of_fp(fp2), 0x88);

        // fp_lo doesn't participate.
        let fp3: u128 = (0xff00_0000_0000_0000u128 << 64) | 0x0u128;
        assert_eq!(partition_of_fp(fp3), 0xff);
        let fp4: u128 = (0x00ff_ffff_ffff_ffffu128 << 64) | 0xffff_ffff_ffff_ffffu128;
        assert_eq!(partition_of_fp(fp4), 0x00);
    }

    #[test]
    fn xorshift_deterministic() {
        let mut a = Xorshift64::new(42);
        let mut b = Xorshift64::new(42);
        for _ in 0..100 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn xorshift_non_trivial_stream() {
        // Sanity: the stream isn't stuck or constant.
        let mut rng = Xorshift64::new(7);
        let first = rng.next_u64();
        let mut all_same = true;
        for _ in 0..10 {
            if rng.next_u64() != first {
                all_same = false;
                break;
            }
        }
        assert!(!all_same, "xorshift stream is constant; check constants");
    }

    #[test]
    fn generate_random_fps_length() {
        let (lo, hi, valid) = generate_random_fps(137, 0xcafe);
        assert_eq!(lo.len(), 137);
        assert_eq!(hi.len(), 137);
        assert_eq!(valid.len(), 137);
        assert!(valid.iter().all(|&v| v == 1));
    }
}
