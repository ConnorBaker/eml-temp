//! Runtime correctness smoke for the EML search basis.
//!
//! This covers operand-order-sensitive commutative rewrites in the
//! CUDA runtime. Those rules are authored in canonical child order, so
//! this test catches drift in pre-hylo commutative sorting.

use std::path::PathBuf;

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

mod support;

fn driver_dir() -> PathBuf {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidate_a = crate_dir.join("tests/eml_search_basis");
    if candidate_a.exists() {
        return candidate_a;
    }
    PathBuf::from("crates/gpu-search/tests/eml_search_basis")
}

#[test]
fn eml_search_basis_runtime_commutative_orders_hold() {
    if !support::nvcc_available() {
        eprintln!(
            "eml_search_basis: nvcc not in PATH, skipping. Run under \
             `nix develop .#cuda` to exercise it."
        );
        return;
    }
    match support::probe_gpu() {
        support::GpuState::Absent => {
            eprintln!("eml_search_basis: no GPU detected, skipping runtime launch.");
            return;
        }
        support::GpuState::BrokenWith(e) => {
            panic!("eml_search_basis: GPU present but CUDA context failed: {e}");
        }
        support::GpuState::Working => {}
    }

    let driver_path = driver_dir().join("driver.cu");
    assert!(
        driver_path.exists(),
        "driver.cu missing at {}",
        driver_path.display()
    );

    let ptx_path = support::compile_cuda_ptx(&driver_path, "eml_search_basis");
    let ctx = CudaContext::new(0).expect("CUDA context");
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_file(&ptx_path))
        .expect("load EML search-basis PTX");
    let func = module
        .load_function("eml_search_basis_correctness")
        .expect("load eml_search_basis_correctness");
    const CHECK_COUNT: usize = 16;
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
            .expect("launch EML correctness kernel");
    }
    let host = stream.memcpy_dtov(&out).expect("copy output");
    std::fs::remove_file(&ptx_path).ok();

    assert_eq!(host, vec![1; CHECK_COUNT]);
}
