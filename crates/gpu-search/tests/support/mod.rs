#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

pub enum GpuState {
    Absent,
    BrokenWith(String),
    Working,
}

pub fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

pub fn workspace_root() -> PathBuf {
    crate_dir()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

pub fn test_driver_dir(name: &str) -> PathBuf {
    let candidate = crate_dir().join("tests").join(name);
    if candidate.exists() {
        return candidate;
    }
    workspace_root().join("crates/gpu-search/tests").join(name)
}

fn generated_include_dir() -> &'static Path {
    Path::new(env!("GPU_SEARCH_GENERATED_INCLUDE_DIR"))
}

fn src_include_dir() -> PathBuf {
    crate_dir().join("src")
}

pub fn nvcc_available() -> bool {
    Command::new("nvcc")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

pub fn probe_gpu() -> GpuState {
    match Command::new("nvidia-smi")
        .arg("--query-gpu=name")
        .arg("--format=csv,noheader")
        .output()
    {
        Ok(o) if o.status.success() && !o.stdout.is_empty() => match CudaContext::new(0) {
            Ok(_) => GpuState::Working,
            Err(e) => GpuState::BrokenWith(format!("{e:?}")),
        },
        _ => GpuState::Absent,
    }
}

pub fn compile_cuda_driver(driver_path: &Path, stem: &str) -> PathBuf {
    let pid = std::process::id();
    let exe_path = std::env::temp_dir().join(format!("{stem}_{pid}.exe"));

    let compile = Command::new("nvcc")
        .arg("-std=c++20")
        .arg("-arch=sm_89")
        .arg("--expt-relaxed-constexpr")
        .arg("--ftemplate-backtrace-limit")
        .arg("50")
        .arg("--ftemplate-depth")
        .arg("4096")
        .arg("-I")
        .arg(src_include_dir())
        .arg("-I")
        .arg(generated_include_dir())
        .arg("-o")
        .arg(&exe_path)
        .arg(driver_path)
        .output()
        .expect("failed to invoke nvcc");

    if !compile.status.success() {
        let stderr = String::from_utf8_lossy(&compile.stderr);
        let stdout = String::from_utf8_lossy(&compile.stdout);
        panic!(
            "nvcc failed to compile {}:\n--- stderr ---\n{stderr}\n\
             --- stdout ---\n{stdout}",
            driver_path.display()
        );
    }

    exe_path
}

pub fn compile_cuda_ptx(driver_path: &Path, stem: &str) -> PathBuf {
    let pid = std::process::id();
    let ptx_path = std::env::temp_dir().join(format!("{stem}_{pid}.ptx"));

    let compile = Command::new("nvcc")
        .arg("-ptx")
        .arg("-arch=sm_89")
        .arg("-O3")
        .arg("-lineinfo")
        .arg("-std=c++20")
        .arg("--expt-relaxed-constexpr")
        .arg("--extra-device-vectorization")
        .arg("--ftemplate-backtrace-limit")
        .arg("50")
        .arg("--ftemplate-depth")
        .arg("4096")
        .arg("-I")
        .arg(src_include_dir())
        .arg("-I")
        .arg(generated_include_dir())
        .arg("-o")
        .arg(&ptx_path)
        .arg(driver_path)
        .output()
        .expect("failed to invoke nvcc");

    if !compile.status.success() {
        let stderr = String::from_utf8_lossy(&compile.stderr);
        let stdout = String::from_utf8_lossy(&compile.stdout);
        std::fs::remove_file(&ptx_path).ok();
        panic!(
            "nvcc failed to compile {}:\n--- stderr ---\n{stderr}\n\
             --- stdout ---\n{stdout}",
            driver_path.display()
        );
    }

    ptx_path
}

pub fn run_single_u32_ptx_kernel(
    stem: &str,
    driver_dir_name: &str,
    kernel_name: &str,
    check_count: usize,
) -> Option<Vec<u32>> {
    if !nvcc_available() {
        eprintln!(
            "{stem}: nvcc not in PATH, skipping. Run under `nix develop .#cuda` to exercise it."
        );
        return None;
    }
    match probe_gpu() {
        GpuState::Absent => {
            eprintln!("{stem}: no GPU detected, skipping runtime launch.");
            return None;
        }
        GpuState::BrokenWith(e) => {
            panic!("{stem}: GPU present but CUDA context failed: {e}");
        }
        GpuState::Working => {}
    }

    let driver_path = test_driver_dir(driver_dir_name).join("driver.cu");
    assert!(
        driver_path.exists(),
        "driver.cu missing at {}",
        driver_path.display()
    );

    let ptx_path = compile_cuda_ptx(&driver_path, stem);
    let ctx = CudaContext::new(0).expect("CUDA context");
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_file(&ptx_path))
        .unwrap_or_else(|e| panic!("load {stem} PTX: {e}"));
    let func = module
        .load_function(kernel_name)
        .unwrap_or_else(|e| panic!("load {kernel_name}: {e}"));
    let mut out = stream
        .alloc_zeros::<u32>(check_count)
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
            .unwrap_or_else(|e| panic!("launch {kernel_name}: {e}"));
    }
    let host = stream.memcpy_dtov(&out).expect("copy output");
    std::fs::remove_file(&ptx_path).ok();
    Some(host)
}
