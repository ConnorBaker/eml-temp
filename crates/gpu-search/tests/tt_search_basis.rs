//! Runtime correctness smoke for the TT search basis.
//!
//! The compile-only TT audits prove shape coverage and type plumbing.
//! This test also launches a tiny CUDA kernel that evaluates exact TT
//! identities through `TtSearchBasis::combine`, catching formula/order
//! mistakes in the landed search basis.

use std::path::PathBuf;

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use gpu_search::{gpu_search_rewrite_supported_targets, gpu_search_rewrite_supports_target};

mod support;

fn driver_dir() -> PathBuf {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidate_a = crate_dir.join("tests/tt_search_basis");
    if candidate_a.exists() {
        return candidate_a;
    }
    PathBuf::from("crates/gpu-search/tests/tt_search_basis")
}

#[test]
fn tt_search_basis_supported_targets_match_manifest() {
    let expected = [
        "exp", "ln", "neg", "recip", "sub", "add", "mul", "div", "sqr",
    ];
    assert_eq!(gpu_search_rewrite_supported_targets(), &expected[..]);
    for name in expected {
        assert!(
            gpu_search_rewrite_supports_target(name),
            "supported-target manifest should include {name}"
        );
    }
    assert!(!gpu_search_rewrite_supports_target("sqrt"));
}

#[test]
fn tt_search_basis_runtime_identities_hold() {
    if !support::nvcc_available() {
        eprintln!(
            "tt_search_basis: nvcc not in PATH, skipping. Run under \
             `nix develop .#cuda` to exercise it."
        );
        return;
    }
    match support::probe_gpu() {
        support::GpuState::Absent => {
            eprintln!("tt_search_basis: no GPU detected, skipping runtime launch.");
            return;
        }
        support::GpuState::BrokenWith(e) => {
            panic!("tt_search_basis: GPU present but CUDA context failed: {e}");
        }
        support::GpuState::Working => {}
    }

    let driver_path = driver_dir().join("driver.cu");
    assert!(
        driver_path.exists(),
        "driver.cu missing at {}",
        driver_path.display()
    );

    let ptx_path = support::compile_cuda_ptx(&driver_path, "tt_search_basis");

    let ctx = CudaContext::new(0).expect("CUDA context");
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_file(&ptx_path))
        .expect("load TT search-basis PTX");
    let func = module
        .load_function("tt_search_basis_correctness")
        .expect("load tt_search_basis_correctness");
    const CHECK_COUNT: usize = 35;
    let mut out = stream
        .alloc_zeros::<u32>(CHECK_COUNT)
        .expect("alloc output");
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&mut out)
            .launch(cfg)
            .expect("launch TT correctness kernel");
    }
    let host = stream.memcpy_dtov(&out).expect("copy output");
    std::fs::remove_file(&ptx_path).ok();

    assert_eq!(host, vec![1; CHECK_COUNT]);
}
