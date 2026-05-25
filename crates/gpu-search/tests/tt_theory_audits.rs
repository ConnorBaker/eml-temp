//! Compiles the TT theory's audit block standalone.
//!
//! The TT basis has theory and backend-shape audits in the main TT
//! search kernel build. This test also compiles that audit block
//! standalone: it shells out to `nvcc` to compile
//! `tests/tt_theory_audits/driver.cu` to PTX, asserting that every
//! `static_assert` in TT's audit block passes.
//!
//! If a classifier refactor breaks TT's zero-Rearrangement audit, or
//! a NormalizeProgram change breaks idempotence on a TT op, this
//! catches it without requiring the full TT search kernel TU.
//!
//! Gated on `nvcc` availability; returns cleanly on CUDA-less hosts.
//! Also gated on `gpu-bases-full`: the driver `#include`s
//! `theory/tt/audits.cuh`, which is only written to OUT_DIR when TT is
//! in the active kernel-base set (see `docs/research/build_speedup.md`
//! Tier 2 #5).

#![cfg(feature = "gpu-bases-full")]

use std::path::PathBuf;
use std::process::Command;

fn nvcc_available() -> bool {
    Command::new("nvcc")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn driver_dir() -> PathBuf {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidate_a = crate_dir.join("tests/tt_theory_audits");
    if candidate_a.exists() {
        return candidate_a;
    }
    PathBuf::from("crates/gpu-search/tests/tt_theory_audits")
}

fn src_include_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn generated_include_dir() -> &'static str {
    env!("GPU_SEARCH_GENERATED_INCLUDE_DIR")
}

#[test]
fn tt_audits_compile_cleanly() {
    if !nvcc_available() {
        eprintln!(
            "tt_theory_audits: nvcc not in PATH, skipping. Run under \
             `nix develop .#cuda` to exercise it."
        );
        return;
    }

    let driver_dir = driver_dir();
    let driver_path = driver_dir.join("driver.cu");
    assert!(
        driver_path.exists(),
        "driver.cu missing at {}",
        driver_path.display()
    );

    let pid = std::process::id();
    let ptx_path = std::env::temp_dir().join(format!("tt_audits_{pid}.ptx"));

    let output = Command::new("nvcc")
        .arg("-ptx")
        .arg("-arch=sm_89")
        .arg("-std=c++20")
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
        .arg(&ptx_path)
        .arg(&driver_path)
        .output()
        .expect("failed to invoke nvcc");

    // Clean up even on failure to not leave stale artifacts.
    std::fs::remove_file(&ptx_path).ok();

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        panic!(
            "nvcc failed to compile the TT audit block:\n--- stderr ---\n{stderr}\n\
             --- stdout ---\n{stdout}"
        );
    }
}
