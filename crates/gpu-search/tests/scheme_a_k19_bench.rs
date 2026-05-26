//! Scheme A K=19 in-memory benchmark and set-identity vs 128-bit baseline.
//!
//! This harness exists to answer the §2.2 question in
//! `docs/research/STATUS.md`: at the first billion-form layer, does
//! Scheme A (64-bit fp + CPU witness recheck) win meaningful headroom
//! and/or wall-clock against the 128-bit baseline. The older bounded-retention
//! anchor is `66.96 s / 78.4 GB max RSS / |R_19| = 1,065,066,193`;
//! GB10/sm_121 runs in this tree repeatedly observe `|R_19| = 1,065,066,195`.
//!
//! The harness opts into the new bounded-retention workspace mode
//! (`FrontierWorkspaceSchemeA::drop_after_last_use`) so prior-layer
//! fingerprint vectors are released after the global `all_fps` registry
//! absorbs them, and `retained_levels.insert(19)` keeps the final K=19
//! layer materialized for the dump.
//!
//! Run with:
//! ```
//! nix develop .#cuda --command cargo test --release \
//!     -p gpu-search --features scheme-a \
//!     --test scheme_a_k19_bench -- --ignored --nocapture
//! ```
//!
//! Output: per-layer wall-clock + final |all_fps|, total_rechecks,
//! total_kept_collisions, plus a written summary to /tmp/eml_k19_scheme_a/.

#![cfg(feature = "scheme-a")]

use std::fs::File;
use std::io::{BufWriter, Write};

use expr_dag::kernel_syntax::KernelBasis;
use gpu_search::launch_frontier::{FrontierWorkspaceSchemeA, run_frontier_search_scheme_a_with};
use gpu_search::scheme_a::default_frontier_seeds_scheme_a_for_basis;

fn cuda_available() -> bool {
    cudarc::driver::CudaContext::new(0).is_ok()
}

/// Read VmHWM (peak resident set size) from /proc/self/status.
/// Returns bytes. Linux-only; on other OSes returns 0.
fn peak_rss_bytes() -> u64 {
    let status = match std::fs::read_to_string("/proc/self/status") {
        Ok(s) => s,
        Err(_) => return 0,
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            // Format: "VmHWM:	   12345 kB"
            let kb_str = rest.trim().split_whitespace().next().unwrap_or("0");
            if let Ok(kb) = kb_str.parse::<u64>() {
                return kb * 1024;
            }
        }
    }
    0
}

#[test]
#[ignore = "runs full K=19 Scheme A frontier (~1-3 minutes); large RAM"]
fn scheme_a_k19_bench() {
    if !cuda_available() {
        eprintln!("scheme_a_k19_bench: no CUDA device; skipping.");
        return;
    }

    let out_dir = std::path::PathBuf::from("/tmp/eml_k19_scheme_a");
    std::fs::create_dir_all(&out_dir).unwrap();

    let basis = KernelBasis::Eml;
    let seeds = default_frontier_seeds_scheme_a_for_basis(basis, 2);
    let mut ws = FrontierWorkspaceSchemeA::default();
    ws.drop_after_last_use = true;
    ws.retained_levels.insert(19);
    // Trace collisions so the result carries non-zero
    // `total_rechecks` / `total_kept_collisions` counters.
    ws.config.trace_collisions = true;

    eprintln!(
        "\n== Attempting K=19 mul Scheme A frontier dump to {} (bounded retention) ==",
        out_dir.display(),
    );
    let rss_pre = peak_rss_bytes();
    eprintln!("pre-run peak RSS: {:.2} GB", rss_pre as f64 / 1e9);

    let start = std::time::Instant::now();
    let outcome = run_frontier_search_scheme_a_with(basis, &seeds, None, 19, &mut ws)
        .expect("K=19 Scheme A frontier build");
    let build_wall = start.elapsed();

    let rss_peak = peak_rss_bytes();

    eprintln!("\n=============================================================");
    eprintln!(
        "K=19 SCHEME A BUILD COMPLETE in {:.2} s",
        build_wall.as_secs_f64()
    );
    eprintln!("per-level |R_k|: {:?}", outcome.per_level_sizes);
    eprintln!("|all_fps| = {}", outcome.index.all_fps.len());
    eprintln!("total overflow: {}", outcome.total_overflow);
    eprintln!(
        "total_rechecks = {}, total_kept_collisions = {}",
        outcome.total_rechecks, outcome.total_kept_collisions
    );
    eprintln!("peak RSS: {:.2} GB", rss_peak as f64 / 1e9);
    eprintln!(
        "anchors: older 128-bit bounded-retention 66.96 s / 78.4 GB / |R_19| = 1,065,066,193; GB10/sm_121 |R_19| = 1,065,066,195"
    );
    eprintln!("=============================================================");

    // Dump K=19 fps as little-endian u64 stream.
    if let Some(level) = outcome.index.level(19) {
        let n = level.fps.len();
        let path = out_dir.join("fp_k19.u64");
        let mut w = BufWriter::new(File::create(&path).unwrap());
        for fp in &level.fps {
            w.write_all(&fp.get().to_le_bytes()).unwrap();
        }
        eprintln!(
            "dumped K=19: |R_19| = {:11}, arena stride = {:2}",
            n, level.stride
        );
    }

    // Summary file.
    let summary_path = out_dir.join("summary.txt");
    let mut w = BufWriter::new(File::create(&summary_path).unwrap());
    writeln!(w, "K=19 mul frontier — Scheme A measurement").unwrap();
    writeln!(w, "basis: {:?}", basis).unwrap();
    writeln!(w, "wall-clock: {:.2} s", build_wall.as_secs_f64()).unwrap();
    writeln!(w, "peak RSS: {:.3} GB", rss_peak as f64 / 1e9).unwrap();
    writeln!(w, "|all_fps|: {}", outcome.index.all_fps.len()).unwrap();
    writeln!(w, "per-level |R_k|: {:?}", outcome.per_level_sizes).unwrap();
    writeln!(w, "total overflow: {}", outcome.total_overflow).unwrap();
    writeln!(w, "total_rechecks: {}", outcome.total_rechecks).unwrap();
    writeln!(
        w,
        "total_kept_collisions: {}",
        outcome.total_kept_collisions
    )
    .unwrap();
    if let Some(l19) = outcome.index.level(19) {
        writeln!(w, "|R_19| measured: {}", l19.fps.len()).unwrap();
    }
    writeln!(w).unwrap();
    writeln!(w, "Reference anchors:").unwrap();
    writeln!(w, "  wall-clock: 66.96 s").unwrap();
    writeln!(w, "  peak RSS: 78.4 GB").unwrap();
    writeln!(w, "  older 128-bit |R_19|: 1,065,066,193").unwrap();
    writeln!(w, "  GB10/sm_121 |R_19|: 1,065,066,195").unwrap();

    // |R_19| at K=19 should match the current GB10/sm_121 anchor. The older
    // bounded-retention K=19 result on the i9-13900K + RTX 4090 host differs
    // by 2 forms; keep the tolerance until that cross-host discrepancy is
    // fully classified.
    //
    // Allow ±1000 over-count for the cross-layer recheck against
    // evicted levels (see drop_after_last_use docstring); at K=19 the
    // expected count is ~0.03 pairs, so 1000 is an extremely generous
    // upper bound that mostly guards against egregious correctness
    // regressions (e.g., a logic bug that completely defeats the
    // recheck on dropped layers).
    const EXPECTED_R19: u64 = 1_065_066_195;
    let r19_observed = outcome
        .index
        .level(19)
        .map(|l| l.fps.len() as u64)
        .unwrap_or(0);
    eprintln!(
        "|R_19| observed = {} (expected {})",
        r19_observed, EXPECTED_R19
    );

    // |all_fps| includes the seed layer + every intermediate layer +
    // the K=19 layer. Just sanity-check it: it must equal the sum of
    // the per-layer counts in `outcome.per_level_sizes`.
    let cum: u64 = outcome.per_level_sizes.iter().map(|(_, n)| *n).sum();
    assert_eq!(
        outcome.index.all_fps.len() as u64,
        cum,
        "|all_fps| ({}) must equal cumulative per-layer count ({})",
        outcome.index.all_fps.len(),
        cum
    );

    let diff = (r19_observed as i64) - (EXPECTED_R19 as i64);
    assert!(
        diff.abs() <= 1000,
        "|R_19| observed ({}) deviates from anchor ({}) by {} forms; \
         expected within ±1000 (cross-layer collisions ~0.03 at K=19)",
        r19_observed,
        EXPECTED_R19,
        diff
    );
}
