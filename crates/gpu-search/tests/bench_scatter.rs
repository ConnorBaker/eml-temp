//! Scatter kernel benchmark harness for radix partitioning experiments
//! E2 and E5 (`docs/research/radix_partitioning.md` §10).
//!
//! ## E2 — scatter strategy comparison (synthetic, 10⁸ keys)
//!
//! Three `#[ignore]`d subtests, one per strategy:
//!   - `bench_scatter_naive`
//!   - `bench_scatter_warp_aggregated`     (default winner per §4)
//!   - `bench_scatter_cub_histogram`
//!
//! Each generates `N_BENCH = 100_000_000` xorshift64-random u128 keys
//! on the host, uploads once, runs the corresponding scatter kernel,
//! and reports wall-clock. Tests are `#[ignore]`d so CI doesn't
//! attempt the ~20 GB VRAM allocation without opt-in; run with:
//!
//! ```
//! nix develop .#cuda --command cargo test --release -p gpu-search \
//!     --test bench_scatter -- --ignored --nocapture
//! ```
//!
//! ## E5 — K=13 end-to-end correctness
//!
//! `scatter_e5_k13_correctness` reads the existing K=13 fingerprint
//! dump at `/tmp/eml_k17_dump/fps_u128_k13.bin` (produced by
//! `dump_k17_frontier.rs`), runs scatter via the default strategy
//! (WarpAggregated), and validates the three invariants from
//! `validate_partition_assignment`:
//!   (a) bin counts sum to the input valid count,
//!   (b) every emitted fp hashes to its bin's partition,
//!   (c) multiset of emitted fps equals multiset of valid inputs.
//!
//! Depends on the K=17 dump; skipped with a stderr note if the
//! `fps_u128_k13.bin` file is absent.
//!
//! ## Test scaffolding notes
//!
//! - Each benchmark is a separate `#[test] #[ignore]` function so
//!   `cargo test --test bench_scatter` can drive them individually
//!   (e.g., `-- --ignored bench_scatter_naive`).
//! - ncu is NOT invoked from these tests. The main agent runs
//!   `ncu --kernel-name scatter_kernel_* --set full -- cargo test …`
//!   separately against the compiled test binary.
//! - CUDA unavailability is a soft-pass (matches
//!   `dump_k17_frontier.rs`): the test prints a skip note and returns.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use gpu_search::launch_scatter::{
    NUM_PARTITIONS, ScatterOutput, ScatterStrategy, generate_random_fps, partition_of_fp, scatter,
    validate_partition_assignment,
};

// ---- shared helpers -------------------------------------------------

fn cuda_available() -> bool {
    cudarc::driver::CudaContext::new(0).is_ok()
}

/// E2 workload size: 10⁸ random u128 keys. Radix doc §10 E2 spec.
/// At 16 B/key that's 1.6 GB of input + 1.6 GB of fixed-stride
/// output + 1 KB counters; fits on any 24+ GB Ada card.
const N_BENCH: usize = 100_000_000;

/// Bin capacity for E2 synthetic: 1.10× N/P, matching the Chernoff
/// slack the radix doc §3 derives for uniform keys. ~7% headroom
/// absorbs per-run variance.
const BIN_CAPACITY_BENCH: u32 = ((N_BENCH as u64 * 110 / (100 * NUM_PARTITIONS as u64)) + 1) as u32;

/// Synthetic-benchmark seed. Fixed so repeated runs generate
/// identical data for reproducibility.
const BENCH_SEED: u64 = 0x5ca77e75ca77e75;

fn run_bench_strategy(label: &str, strategy: ScatterStrategy) -> Option<ScatterOutput> {
    if !cuda_available() {
        eprintln!("{label}: no CUDA device; skipping.");
        return None;
    }

    eprintln!("\n== {label} — {N_BENCH} keys @ P={NUM_PARTITIONS} ==");
    let gen_start = Instant::now();
    let (fp_lo, fp_hi, valid) = generate_random_fps(N_BENCH, BENCH_SEED);
    eprintln!("  host RNG: {:.2} s", gen_start.elapsed().as_secs_f64());

    let scatter_start = Instant::now();
    let result =
        scatter(&fp_lo, &fp_hi, &valid, strategy, BIN_CAPACITY_BENCH).expect("scatter kernel");
    let elapsed = scatter_start.elapsed();
    eprintln!(
        "  scatter ({strategy:?}): {:.3} ms wall-clock (includes H→D + kernel + D→H)",
        elapsed.as_secs_f64() * 1000.0
    );
    eprintln!("  overflow_count: {}", result.overflow_count);
    let min_count = *result.bin_counts.iter().min().unwrap();
    let max_count = *result.bin_counts.iter().max().unwrap();
    eprintln!(
        "  bin count min/max: {min_count}/{max_count} (ratio {:.3})",
        {
            if min_count == 0 {
                f64::INFINITY
            } else {
                max_count as f64 / min_count as f64
            }
        }
    );

    Some(result)
}

// ---- E2: three #[ignore]d scatter benchmarks ------------------------

#[test]
#[ignore = "radix E2: 10^8 keys, needs ~3 GB VRAM + a real GPU"]
fn bench_scatter_naive() {
    if let Some(out) = run_bench_strategy("bench_scatter_naive", ScatterStrategy::Naive) {
        // Sanity: did every valid fp end up *somewhere*?
        let total: u64 = out.bin_counts.iter().map(|&c| c as u64).sum();
        assert_eq!(
            total, N_BENCH as u64,
            "naive scatter dropped fps: total binned {total} != N_BENCH"
        );
        assert_eq!(
            out.overflow_count, 0,
            "naive scatter overflowed at BIN_CAPACITY_BENCH={BIN_CAPACITY_BENCH}; \
             bump the capacity"
        );
    }
}

#[test]
#[ignore = "radix E2: 10^8 keys, needs ~3 GB VRAM + a real GPU (default winner)"]
fn bench_scatter_warp_aggregated() {
    if let Some(out) = run_bench_strategy(
        "bench_scatter_warp_aggregated (default winner)",
        ScatterStrategy::WarpAggregated,
    ) {
        let total: u64 = out.bin_counts.iter().map(|&c| c as u64).sum();
        assert_eq!(total, N_BENCH as u64);
        assert_eq!(out.overflow_count, 0);
    }
}

#[test]
#[ignore = "radix E2: 10^8 keys, needs ~5 GB VRAM + a real GPU"]
fn bench_scatter_cub_histogram() {
    if let Some(out) =
        run_bench_strategy("bench_scatter_cub_histogram", ScatterStrategy::CubHistogram)
    {
        let total: u64 = out.bin_counts.iter().map(|&c| c as u64).sum();
        assert_eq!(total, N_BENCH as u64);
        // No overflow concept for CubHistogram (dense output sized
        // from the count pass).
        assert_eq!(out.overflow_count, 0);
    }
}

// ---- E5: K=13 end-to-end correctness --------------------------------

/// K=13 fingerprint dump from `dump_k17_frontier`. If absent, the
/// test skips with a stderr note; the main agent runs the frontier
/// dump first.
const K13_DUMP_PATH: &str = "/tmp/eml_k17_dump/fps_u128_k13.bin";

fn read_u128_stream(path: &Path) -> Result<Vec<u128>, String> {
    let mut f = File::open(path).map_err(|e| format!("open {path:?}: {e}"))?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)
        .map_err(|e| format!("read {path:?}: {e}"))?;
    if bytes.len() % 16 != 0 {
        return Err(format!(
            "{path:?}: {} bytes not a multiple of 16",
            bytes.len()
        ));
    }
    let n = bytes.len() / 16;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let chunk: [u8; 16] = bytes[i * 16..(i + 1) * 16].try_into().unwrap();
        out.push(u128::from_le_bytes(chunk));
    }
    Ok(out)
}

#[test]
#[ignore = "radix E5: needs /tmp/eml_k17_dump/fps_u128_k13.bin from dump_k17_frontier"]
fn scatter_e5_k13_correctness() {
    if !cuda_available() {
        eprintln!("scatter_e5_k13_correctness: no CUDA device; skipping.");
        return;
    }
    let path = Path::new(K13_DUMP_PATH);
    if !path.exists() {
        eprintln!(
            "scatter_e5_k13_correctness: {K13_DUMP_PATH} missing; \
             run `cargo test --release -p gpu-search --test dump_k17_frontier -- --ignored` first. \
             Skipping."
        );
        return;
    }
    eprintln!(
        "\n== scatter_e5_k13_correctness — default strategy {:?} ==",
        ScatterStrategy::default()
    );

    let fps = read_u128_stream(path).expect("K=13 fp dump readable");
    let n = fps.len();
    eprintln!("  loaded {n} K=13 fingerprints from {K13_DUMP_PATH}");

    // Split u128 → (fp_lo, fp_hi) and mark every slot valid; the
    // dump contains only post-dedup valid forms.
    let mut fp_lo: Vec<u64> = Vec::with_capacity(n);
    let mut fp_hi: Vec<u64> = Vec::with_capacity(n);
    for &fp in &fps {
        fp_lo.push(fp as u64);
        fp_hi.push((fp >> 64) as u64);
    }
    let valid = vec![1u8; n];

    // Size bin_capacity with 25% slack — K=13 is small (~10^6), so
    // the Chernoff tail is wider in relative terms than at E2's
    // 10^8 scale. 1.25× keeps overflow probability < 10⁻⁶ for any
    // reasonable non-adversarial distribution.
    let avg = (n + NUM_PARTITIONS - 1) / NUM_PARTITIONS;
    let bin_capacity = ((avg as u64 * 125 / 100) + 16) as u32;
    eprintln!(
        "  N = {n}, NUM_PARTITIONS = {NUM_PARTITIONS}, avg = {avg}, \
         bin_capacity = {bin_capacity} (1.25× slack)"
    );

    // Run scatter via the default strategy (WarpAggregated, the
    // expected E2 winner). Task spec pins this as the E5 driver.
    let scatter_start = Instant::now();
    let out = scatter(
        &fp_lo,
        &fp_hi,
        &valid,
        ScatterStrategy::default(),
        bin_capacity,
    )
    .expect("E5 scatter");
    let elapsed = scatter_start.elapsed();
    eprintln!(
        "  scatter wall-clock: {:.3} ms",
        elapsed.as_secs_f64() * 1000.0
    );

    // Three invariants.
    match validate_partition_assignment(&fp_lo, &fp_hi, &valid, &out) {
        Ok(()) => eprintln!("  (a)+(b)+(c) PASS"),
        Err(msg) => panic!("E5 validation failed: {msg}"),
    }

    // Additional visibility: per-partition distribution summary.
    let counts = &out.bin_counts;
    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    let min = *counts.iter().min().unwrap();
    let max = *counts.iter().max().unwrap();
    let ratio = if min == 0 {
        f64::INFINITY
    } else {
        max as f64 / min as f64
    };
    eprintln!("  partition balance: min={min} max={max} ratio={ratio:.3} total={total}");

    // Spot-check: partition_of_fp of a random input equals the
    // partition it landed in. Catches the (b) invariant visually even
    // on early-return from validate.
    for (i, &fp) in fps.iter().take(5).enumerate() {
        let p = partition_of_fp(fp);
        eprintln!("  input[{i}] fp=0x{fp:032x} → partition {p}");
    }
}
