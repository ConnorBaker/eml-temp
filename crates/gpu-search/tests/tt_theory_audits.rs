//! Compiles the TT theory's audit block standalone.
//!
//! The TT basis has a theory + audits at the rewrite-library level
//! (`src/theory/tt/`), but no GPU backend yet — so TT isn't included
//! in the main kernel build. This test closes the gap: it shells out
//! to `nvcc` to compile `tests/tt_theory_audits/driver.cu` to PTX,
//! asserting that every `static_assert` in TT's audit block passes.
//!
//! If a classifier refactor breaks TT's zero-Rearrangement audit, or
//! a NormalizeProgram change breaks idempotence on a TT op, this
//! catches it without requiring a full TT kernel.
//!
//! Gated on `nvcc` availability; returns cleanly on CUDA-less hosts.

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
