//! Attempts to run a full K=19 frontier for the K=21 pilot's |R_19|
//! pin-down. If this succeeds, we have the measured |R_19|; if it OOMs
//! or exceeds VRAM, we document the failure mode.
//!
//! Run with:
//!     cargo test --release -p gpu-search --test dump_k19_frontier -- --ignored --nocapture
//!
//! This harness opts into the bounded-retention frontier mode so the
//! run keeps only the final K=19 layer fully materialized. Earlier
//! levels still contribute to the global `all_fps` registry, but their
//! per-layer fingerprint vectors are released once they are no longer
//! needed for the measurement output.

use std::fs::File;
use std::io::{BufWriter, Write};

use expr_dag::kernel_syntax::KernelBasis;
use gpu_search::launch_frontier::{
    FrontierWorkspace, default_frontier_seeds_for_basis, run_frontier_search_for_basis_with,
};

fn cuda_available() -> bool {
    cudarc::driver::CudaContext::new(0).is_ok()
}

#[test]
#[ignore = "runs full K=19 frontier (~1-2 minutes projected); large RAM"]
fn dump_k19() {
    if !cuda_available() {
        eprintln!("dump_k19_frontier: no CUDA device; skipping.");
        return;
    }

    let out_dir = std::path::PathBuf::from("/tmp/eml_k19_dump");
    std::fs::create_dir_all(&out_dir).unwrap();

    let basis = KernelBasis::Eml;
    let seeds = default_frontier_seeds_for_basis(basis, 2);
    let mut ws = FrontierWorkspace::default();
    ws.drop_after_last_use = true;
    ws.retained_levels.insert(19);

    eprintln!(
        "\n== Attempting K=19 mul frontier dump to {} (bounded retention) ==",
        out_dir.display(),
    );
    let start = std::time::Instant::now();
    let outcome = run_frontier_search_for_basis_with(basis, &seeds, None, 19, &mut ws)
        .expect("K=19 frontier build");
    let build_wall = start.elapsed();

    eprintln!("\n=============================================================");
    eprintln!("K=19 BUILD COMPLETE in {:.2} s", build_wall.as_secs_f64());
    eprintln!("per-level |R_k|: {:?}", outcome.per_level_sizes);
    eprintln!("total overflow: {}", outcome.total_overflow);
    eprintln!("=============================================================");

    // Dump only K=19 fps. Earlier levels are allowed to release their
    // per-layer fingerprint vectors in bounded-retention mode.
    if let Some(level) = outcome.index.level(19) {
        let n = level.fps.len();
        {
            let path = out_dir.join("fp_hi_k19.u64");
            let mut w = BufWriter::new(File::create(&path).unwrap());
            for &fp in &level.fps {
                let hi = (fp >> 64) as u64;
                w.write_all(&hi.to_le_bytes()).unwrap();
            }
        }
        {
            let path = out_dir.join("fp_lo_k19.u64");
            let mut w = BufWriter::new(File::create(&path).unwrap());
            for &fp in &level.fps {
                let lo = fp as u64;
                w.write_all(&lo.to_le_bytes()).unwrap();
            }
        }
        eprintln!(
            "dumped K=19: |R_19| = {:11}, arena stride = {:2}",
            n, level.stride
        );
    }

    // Summary.
    let summary_path = out_dir.join("summary.txt");
    let mut w = BufWriter::new(File::create(&summary_path).unwrap());
    writeln!(w, "K=19 mul frontier measurement — 2026-04-22").unwrap();
    writeln!(w, "build wall-clock: {:.2} s", build_wall.as_secs_f64()).unwrap();
    writeln!(w, "per-level |R_k|: {:?}", outcome.per_level_sizes).unwrap();
    writeln!(w, "total overflow: {}", outcome.total_overflow).unwrap();

    let r17 = outcome
        .per_level_sizes
        .iter()
        .find(|(k, _)| *k == 17)
        .map(|(_, n)| *n);
    if let Some(n) = r17 {
        writeln!(w, "\n|R_17| measured: {}", n).unwrap();
    }
    if let Some(l19) = outcome.index.level(19) {
        writeln!(w, "|R_19| measured: {}", l19.fps.len()).unwrap();
    }
}
