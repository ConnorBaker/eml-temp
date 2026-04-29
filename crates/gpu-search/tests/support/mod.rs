#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use cudarc::driver::CudaContext;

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

fn generated_include_dir() -> &'static Path {
    Path::new(env!("GPU_SEARCH_GENERATED_INCLUDE_DIR"))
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
