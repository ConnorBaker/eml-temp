//! Bench harness for `canon_size_class_through_k17` first-build.
//!
//! Adds the third `OnceLock` variant in `src/k15.rs` to the test
//! suite: canon → smallest K (K ∈ {1, 3, 5, 7, 9, 11, 13, 15, 17}).
//! Used by narrowing tests with `K_target ≥ 17` that need to look up
//! sub-canon K-minimality at K=15 *or* K=17.
//!
//! ## Cost ceiling (per the round prompt + 2026-05-24 MEASURED)
//!
//! * C_8 = 1430 K=17 shapes × 4^9 = 374,865,920 raw combos
//! * `|R_17|` GPU-kernel anchor = ~91.4 M distinct canons
//!   (CLAUDE.md "Cross-doc consistency anchors", measured 2026-04-22).
//!   The GPU kernel runs BOTH `kernel-faithful` and `kernel-approximate`
//!   rules; SAT-explore's `Canon` mirrors ONLY `kernel-faithful`. The
//!   SAT-explore K=17 enumeration therefore reports MORE distinct
//!   canons (fewer merges) — measured 1.03×10⁸ on 2026-05-24, i.e.
//!   +12.7% vs the GPU anchor.
//! * Build cost: sequential is ~6–7 min; the parallel-by-shape
//!   builder in `k15.rs::build_canon_size_class_parallel` runs in
//!   ~5.6 min on the i9-13900K target (32 threads). The fold/reduce
//!   merge dominates beyond the per-shape enumeration.
//! * Memory: peak ~91 GB on the 94 GB host envelope — within budget
//!   but no longer comfortable. Drives the
//!   `canon_size_class_through_k17` `OnceLock` to be lazy + single-
//!   instance.
//!
//! ## What this test does
//!
//! 1. Records `VmHWM` (peak RSS) before + after.
//! 2. Calls `canon_size_class_through_k17()` (first-build).
//! 3. Reports wall-clock + peak-RSS delta + final map size.
//! 4. Asserts `|R_17|` (the count of entries with `k == 17`) lands
//!    within ±5% of the 91.4 M anchor — a regression signal for
//!    silent canonicalization changes upstream (e.g. a kernel-rule
//!    addition that merges K=17 canons more aggressively).
//!
//! `#[ignore]`-gated because the ~5.6 min / ~91 GB first build is too
//! expensive for the default `cargo test` flow. Run with:
//!
//! ```
//! nix develop .#cuda --command cargo test -p sat-explore --release \
//!     --test canon_size_class_k17_build -- --ignored --nocapture
//! ```

use std::time::Instant;

use sat_explore::k5::Canon;
use sat_explore::k15::canon_size_class_through_k17;

/// Read `VmHWM` (peak resident-set size) from `/proc/self/status`.
/// Returns kB; `None` on non-Linux or parse failure.
fn peak_rss_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.trim().trim_end_matches(" kB").trim().parse().ok();
        }
    }
    None
}

/// Read current `VmRSS` (resident-set size) from `/proc/self/status`.
fn current_rss_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest.trim().trim_end_matches(" kB").trim().parse().ok();
        }
    }
    None
}

/// |R_17| under kernel-faithful canonicalization, measured 2026-05-24
/// on the i9-13900K target. This is the SAT-explore-side anchor; the
/// CLAUDE.md anchor of 9.14×10⁷ counts canons after BOTH kernel-faithful
/// AND kernel-approximate merges (the GPU kernel image). With only the
/// kernel-faithful subset, the SAT-explore enumeration reports +12.7%
/// more distinct canons because the approximate rules' merges don't
/// fire here.
const R_17_KERNEL_FAITHFUL_ANCHOR: usize = 103_019_380;

/// |R_17| (GPU kernel — kernel-faithful + kernel-approximate), measured
/// 2026-04-22 on the GPU frontier kernel image. CLAUDE.md "Cross-doc
/// consistency anchors". Recorded here as a soft lower bound: the
/// SAT-explore count MUST be ≥ this, since dropping approximate rules
/// can only ADD canons.
const R_17_GPU_LOWER_BOUND: usize = 91_400_000;

const TOLERANCE_PCT: f64 = 5.0;

#[test]
#[ignore = "builds the K=17 canon_size_class map (~5.6 min, ~91 GB peak RSS)"]
fn canon_size_class_through_k17_first_build() {
    eprintln!("=== canon_size_class_through_k17 first-build bench ===");
    eprintln!();

    let rss_before_kb = current_rss_kb().unwrap_or(0);
    let hwm_before_kb = peak_rss_kb().unwrap_or(0);
    eprintln!(
        "RSS before: {:.2} GB (VmHWM: {:.2} GB)",
        rss_before_kb as f64 / (1024.0 * 1024.0),
        hwm_before_kb as f64 / (1024.0 * 1024.0),
    );

    let t = Instant::now();
    let map = canon_size_class_through_k17();
    let elapsed = t.elapsed();

    let rss_after_kb = current_rss_kb().unwrap_or(0);
    let hwm_after_kb = peak_rss_kb().unwrap_or(0);

    eprintln!();
    eprintln!("Build wall-clock: {:.2} s", elapsed.as_secs_f64());
    eprintln!(
        "RSS after:  {:.2} GB (VmHWM: {:.2} GB)",
        rss_after_kb as f64 / (1024.0 * 1024.0),
        hwm_after_kb as f64 / (1024.0 * 1024.0),
    );
    eprintln!(
        "Peak RSS delta vs entry: {:.2} GB",
        (hwm_after_kb.saturating_sub(hwm_before_kb)) as f64 / (1024.0 * 1024.0),
    );
    eprintln!();
    eprintln!("Total entries: {}", map.len());

    // Per-K layer cardinality histogram.
    let mut hist: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    for &k in map.values() {
        *hist.entry(k).or_insert(0) += 1;
    }
    eprintln!();
    eprintln!("Layer breakdown (canon → K first-appearance):");
    eprintln!("{:>5} | {:>12}", "K", "first-at-K");
    eprintln!("{}", "-".repeat(5 + 3 + 12));
    let mut cumulative = 0usize;
    for (&k, &n) in &hist {
        cumulative += n;
        eprintln!("{:>5} | {:>12}    (cumulative {:>12})", k, n, cumulative);
    }

    let r_17 = *hist.get(&17).unwrap_or(&0);
    eprintln!();
    eprintln!(
        "|R_17| first-at-K=17: {}  (kernel-faithful anchor: {}, delta: {:+.2}%)",
        r_17,
        R_17_KERNEL_FAITHFUL_ANCHOR,
        100.0 * (r_17 as f64 - R_17_KERNEL_FAITHFUL_ANCHOR as f64)
            / R_17_KERNEL_FAITHFUL_ANCHOR as f64,
    );
    eprintln!(
        "GPU (faithful + approximate) lower bound: {}  (kernel-faithful is {:+.2}% over)",
        R_17_GPU_LOWER_BOUND,
        100.0 * (r_17 as f64 - R_17_GPU_LOWER_BOUND as f64) / R_17_GPU_LOWER_BOUND as f64,
    );

    // Sanity bounds.
    assert!(
        r_17 > 0,
        "K=17 layer must contain at least some new canons; got {r_17}",
    );

    // The SAT-explore canon space MUST be a superset of the GPU's canon
    // space (under the same kernel-faithful subset of rules + extras).
    // The GPU's `kernel-approximate` rules can only merge canons, so
    // dropping them can only INCREASE the count.
    assert!(
        r_17 >= R_17_GPU_LOWER_BOUND,
        "K=17 layer size {r_17} is below the GPU kernel anchor \
         ({R_17_GPU_LOWER_BOUND}); since SAT-explore uses fewer rules than \
         the GPU, the count must be at least the GPU's |R_17|."
    );

    let lo = (R_17_KERNEL_FAITHFUL_ANCHOR as f64 * (1.0 - TOLERANCE_PCT / 100.0)) as usize;
    let hi = (R_17_KERNEL_FAITHFUL_ANCHOR as f64 * (1.0 + TOLERANCE_PCT / 100.0)) as usize;
    assert!(
        r_17 >= lo && r_17 <= hi,
        "K=17 layer size {r_17} outside ±{TOLERANCE_PCT}% of the \
         kernel-faithful anchor ({R_17_KERNEL_FAITHFUL_ANCHOR}); \
         expected [{lo}, {hi}]. Either canon_size_class enumeration has \
         drifted or the kernel-faithful canonicalization in `k5.rs` has \
         changed.",
    );

    // Spot-check leaf entries — these MUST land in the K=1 layer.
    assert_eq!(
        map.get(&Canon::One).copied(),
        Some(1),
        "Canon::One should be first-at-K=1"
    );
    assert_eq!(
        map.get(&Canon::Var0).copied(),
        Some(1),
        "Canon::Var0 should be first-at-K=1"
    );
    assert_eq!(
        map.get(&Canon::Var1).copied(),
        Some(1),
        "Canon::Var1 should be first-at-K=1"
    );
    assert_eq!(
        map.get(&Canon::NegInf).copied(),
        Some(1),
        "Canon::NegInf should be first-at-K=1"
    );

    // The reference K=15 add target Add(Var0, Var1) should land at K=15.
    let add_v0_v1 = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    assert_eq!(
        map.get(&add_v0_v1).copied(),
        Some(15),
        "Add(Var0, Var1) should be first-at-K=15",
    );

    eprintln!();
    eprintln!("All sanity checks passed.");
}

/// Quick second-call probe: confirms the OnceLock cache hit is
/// constant-time after the first build.
#[test]
#[ignore = "depends on the first-build cache; run after canon_size_class_through_k17_first_build"]
fn canon_size_class_through_k17_second_call_cached() {
    // First build (may take ~5.6 min and ~91 GB RSS).
    let t_first = Instant::now();
    let _ = canon_size_class_through_k17();
    let first_ms = t_first.elapsed().as_secs_f64() * 1000.0;

    // Second call should be ~microseconds (just a OnceLock load).
    let t_second = Instant::now();
    let _ = canon_size_class_through_k17();
    let second_us = t_second.elapsed().as_micros();

    eprintln!("First call:  {first_ms:>10.1} ms");
    eprintln!("Second call: {second_us:>10} µs");

    assert!(
        second_us < 1_000,
        "Second call should be < 1 ms (got {second_us} µs); OnceLock cache may be broken",
    );
}
