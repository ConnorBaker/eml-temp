//! Runs the K=17 mul frontier and dumps per-layer fingerprint + form_class
//! + arena data to `/tmp/eml_k17_dump/`. Artifacts feed streaming 6.B/6.F/
//! 6.G, radix E1/E3, and witness_arena Exp 1.
//!
//! Run with:
//!     cargo test --release -p gpu-search --test dump_k17_frontier -- --ignored --nocapture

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
#[ignore = "runs full K=17 frontier (~2-3 minutes on RTX 4090); writes ~2 GB of dumps"]
fn dump_k17() {
    if !cuda_available() {
        eprintln!("dump_k17_frontier: no CUDA device; skipping.");
        return;
    }

    let out_dir = std::path::PathBuf::from("/tmp/eml_k17_dump");
    std::fs::create_dir_all(&out_dir).unwrap();

    let basis = KernelBasis::Eml;
    let seeds = default_frontier_seeds_for_basis(basis, 2);
    let mut ws = FrontierWorkspace::default();
    ws.collect_form_classes = true;

    eprintln!("\n== Dumping K=17 mul frontier to {} ==", out_dir.display());
    let start = std::time::Instant::now();
    let outcome = run_frontier_search_for_basis_with(basis, &seeds, None, 17, &mut ws)
        .expect("K=17 frontier build");
    let build_wall = start.elapsed();
    eprintln!("K=17 build wall-clock: {:.2} s", build_wall.as_secs_f64());
    eprintln!("per-level |R_k|: {:?}", outcome.per_level_sizes);
    eprintln!("total overflow: {}", outcome.total_overflow);

    for k in 1..=17 {
        if let Some(level) = outcome.index.level(k) {
            let n = level.fps.len();
            // fp_hi + fp_lo split (each u64) for uniformity analysis.
            {
                let path = out_dir.join(format!("fp_hi_k{k:02}.u64"));
                let mut w = BufWriter::new(File::create(&path).unwrap());
                for &fp in &level.fps {
                    let hi = (fp >> 64) as u64;
                    w.write_all(&hi.to_le_bytes()).unwrap();
                }
                w.flush().unwrap();
            }
            {
                let path = out_dir.join(format!("fp_lo_k{k:02}.u64"));
                let mut w = BufWriter::new(File::create(&path).unwrap());
                for &fp in &level.fps {
                    let lo = fp as u64;
                    w.write_all(&lo.to_le_bytes()).unwrap();
                }
                w.flush().unwrap();
            }
            // Full u128 fp stream (for compression experiments).
            {
                let path = out_dir.join(format!("fps_u128_k{k:02}.bin"));
                let mut w = BufWriter::new(File::create(&path).unwrap());
                for &fp in &level.fps {
                    w.write_all(&fp.to_le_bytes()).unwrap();
                }
                w.flush().unwrap();
            }
            // form_class parallel array (1 byte per form).
            {
                let path = out_dir.join(format!("form_class_k{k:02}.u8"));
                let mut w = BufWriter::new(File::create(&path).unwrap());
                w.write_all(&level.form_classes).unwrap();
                w.flush().unwrap();
            }
            // Witness arena.
            {
                let path = out_dir.join(format!("arena_k{k:02}_stride{:02}.bin", level.stride));
                let mut w = BufWriter::new(File::create(&path).unwrap());
                w.write_all(&level.arena).unwrap();
                w.flush().unwrap();
            }
            eprintln!(
                "K={k:2}: |R_k| = {:10}, stride = {:2}, arena = {:.2} MB",
                n,
                level.stride,
                level.arena.len() as f64 / (1024.0 * 1024.0)
            );
        }
    }

    // Summary.
    let summary_path = out_dir.join("summary.txt");
    let mut w = BufWriter::new(File::create(&summary_path).unwrap());
    writeln!(
        w,
        "K=17 mul frontier dump — {:?}",
        std::time::SystemTime::now()
    )
    .unwrap();
    writeln!(w, "build wall-clock: {:.2} s", build_wall.as_secs_f64()).unwrap();
    writeln!(w, "per-level |R_k|: {:?}", outcome.per_level_sizes).unwrap();
    writeln!(w, "total overflow: {}", outcome.total_overflow).unwrap();
    w.flush().unwrap();

    eprintln!("\nDump complete. Artifacts in {}", out_dir.display());
}
