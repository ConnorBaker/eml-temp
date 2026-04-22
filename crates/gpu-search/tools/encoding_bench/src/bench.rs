//! Benchmark harness for witness_arena_streaming §7 Experiment 4.
//!
//! Measures random-access latency for the three representations
//! (vec baseline, bit-packed shape_rank+leaves, lazy recursive)
//! against the K=17 mul arena. The harness:
//!
//! 1. Generates `PROBES = 1_000_000` random indices in `[0, |R_17|)`
//!    using xorshift64 (deterministic; same seed across runs).
//! 2. For each representation, warms the caches with one pass over
//!    the indices, then times a second pass.
//! 3. Reports median, p50, p99, and total wall-clock ns/probe.
//!
//! Per the task spec, `bench` *builds* all representations but the
//! main agent runs the actual measurements serially. Exposed entry
//! points:
//!
//! - `run_vec(...)` — vec baseline.
//! - `run_bitpacked(...)` — bit-packed representation.
//! - `run_lazy(...)` — lazy recursive representation.
//! - `run_all(...)` — runs all three and emits the full Exp 4 table.

use std::hint::black_box;
use std::time::Instant;

use crate::bitpacked::BitPackedArena;
use crate::dump_reader::DumpBundle;
use crate::lazy::LazyArena;
use crate::shape::K17;
use crate::vec_baseline::VecBaseline;

pub const PROBES: usize = 1_000_000;
const RNG_SEED: u64 = 0xE100_C0DE_2026_0422;

/// xorshift64 — the same deterministic RNG used by the other
/// measurement harnesses (`bench_rayon_sort.rs` etc.). No external
/// `rand` dependency.
#[inline(always)]
pub fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

pub fn gen_indices(n: usize, num_forms: usize) -> Vec<u32> {
    let mut state = RNG_SEED | 1;
    let mut out = Vec::with_capacity(n);
    let modulus = num_forms as u64;
    for _ in 0..n {
        let r = xorshift64(&mut state);
        out.push((r % modulus) as u32);
    }
    out
}

pub struct Percentiles {
    pub p50_ns: u64,
    pub p99_ns: u64,
    pub total_ns: u64,
    pub mean_ns: f64,
}

/// Compute percentiles from a sorted (or unsorted; we sort in place)
/// ns-per-probe sample vector.
pub fn percentiles(samples: &mut [u64]) -> Percentiles {
    samples.sort_unstable();
    let n = samples.len();
    let p50 = samples[n / 2];
    let p99 = samples[(n * 99) / 100];
    let total: u128 = samples.iter().map(|&x| x as u128).sum();
    let mean = total as f64 / n as f64;
    Percentiles {
        p50_ns: p50,
        p99_ns: p99,
        total_ns: total as u64,
        mean_ns: mean,
    }
}

/// Run the vec-baseline bench. Returns per-probe ns samples (one
/// entry per probe, each the elapsed ns for that probe).
///
/// For very fast operations (baseline copy = ~3 ns), per-probe
/// `Instant::now()` bracketing is dominated by the timer overhead
/// (~15-25 ns). We therefore measure in *batches* of `BATCH` probes
/// and report the mean per batch; the "median" and "p99" refer to
/// batch means. This is also how the other measurement harnesses in
/// this project (`bench_rayon_sort.rs`) operate and matches
/// `perf stat`'s typical presentation.
const BATCH: usize = 1024;

pub fn run_vec(baseline: &VecBaseline, indices: &[u32]) -> (Percentiles, u64) {
    assert_eq!(indices.len() % BATCH, 0);
    let batches = indices.len() / BATCH;
    let mut samples = Vec::with_capacity(batches);
    let mut out = [0u8; K17];

    // Warm-up pass.
    for &idx in indices.iter().take(BATCH.min(indices.len())) {
        baseline.read(idx as usize, &mut out);
        black_box(&out);
    }

    let whole_start = Instant::now();
    for b in 0..batches {
        let start = Instant::now();
        for k in 0..BATCH {
            let idx = indices[b * BATCH + k] as usize;
            baseline.read(idx, &mut out);
            black_box(&out);
        }
        let dt = start.elapsed();
        // Per-probe ns in this batch.
        let ns_per_probe = dt.as_nanos() as u64 / BATCH as u64;
        samples.push(ns_per_probe);
    }
    let total = whole_start.elapsed().as_nanos() as u64;
    (percentiles(&mut samples), total)
}

pub fn run_bitpacked(arena: &BitPackedArena, indices: &[u32]) -> (Percentiles, u64) {
    assert_eq!(indices.len() % BATCH, 0);
    let batches = indices.len() / BATCH;
    let mut samples = Vec::with_capacity(batches);
    let mut out = [0u8; K17];

    for &idx in indices.iter().take(BATCH.min(indices.len())) {
        arena.read(idx as usize, &mut out);
        black_box(&out);
    }

    let whole_start = Instant::now();
    for b in 0..batches {
        let start = Instant::now();
        for k in 0..BATCH {
            let idx = indices[b * BATCH + k] as usize;
            arena.read(idx, &mut out);
            black_box(&out);
        }
        let dt = start.elapsed();
        let ns_per_probe = dt.as_nanos() as u64 / BATCH as u64;
        samples.push(ns_per_probe);
    }
    let total = whole_start.elapsed().as_nanos() as u64;
    (percentiles(&mut samples), total)
}

pub fn run_lazy(bundle: &DumpBundle, lazy: &LazyArena, indices: &[u32]) -> (Percentiles, u64, u32) {
    assert_eq!(indices.len() % BATCH, 0);
    let batches = indices.len() / BATCH;
    let mut samples = Vec::with_capacity(batches);
    let mut out = [0u8; K17];
    let mut max_depth: u32 = 0;
    let mut depth: u32 = 0;

    for &idx in indices.iter().take(BATCH.min(indices.len())) {
        lazy.read(bundle, idx as usize, &mut out, &mut depth);
        max_depth = max_depth.max(depth);
        black_box(&out);
    }

    let whole_start = Instant::now();
    for b in 0..batches {
        let start = Instant::now();
        for k in 0..BATCH {
            let idx = indices[b * BATCH + k] as usize;
            lazy.read(bundle, idx, &mut out, &mut depth);
            max_depth = max_depth.max(depth);
            black_box(&out);
        }
        let dt = start.elapsed();
        let ns_per_probe = dt.as_nanos() as u64 / BATCH as u64;
        samples.push(ns_per_probe);
    }
    let total = whole_start.elapsed().as_nanos() as u64;
    (percentiles(&mut samples), total, max_depth)
}

/// Run a per-decode breakdown over a sample of `n` indices. Returns
/// `(unrank_ns_mean, extract_ns_mean, interleave_ns_mean)`.
pub fn decode_breakdown(arena: &BitPackedArena, indices: &[u32], n: usize) -> (f64, f64, f64) {
    let mut out = [0u8; K17];
    let mut unrank_tot: u128 = 0;
    let mut extract_tot: u128 = 0;
    let mut interleave_tot: u128 = 0;
    let sample_n = n.min(indices.len());
    for &idx in indices.iter().take(sample_n) {
        let (u, e, i) = arena.read_instrumented(idx as usize, &mut out);
        unrank_tot += u;
        extract_tot += e;
        interleave_tot += i;
        black_box(&out);
    }
    let n = sample_n as f64;
    (
        unrank_tot as f64 / n,
        extract_tot as f64 / n,
        interleave_tot as f64 / n,
    )
}
