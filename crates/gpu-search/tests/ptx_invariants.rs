//! PTX regression checks — DESIGN Part IX raises "PTX divergence from
//! hand-written" as a risk. These tests read each compiled PTX blob
//! and assert structural invariants (no stray printf, kernel size
//! within budget, expected kernel entry points present).
//!
//! Runs without a GPU — inspects the PTX files as text. Covers every
//! generated kernel artifact emitted by build.rs for the active basis
//! registry and feature set.

use std::collections::BTreeMap;
use std::fs;
use std::process::Command;

use gpu_search::kernel_manifest::{KERNEL_ENTRYPOINT_ARTIFACTS, KernelEntrypointArtifact};

fn ptx_text_at(path: &str) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| {
        panic!("failed to read PTX at {path}: {e}. Was gpu-search's build.rs run?")
    })
}

fn cubin_symbols_at(path: &str) -> String {
    let output = Command::new("cuobjdump")
        .arg("--dump-elf-symbols")
        .arg(path)
        .output()
        .unwrap_or_else(|e| panic!("failed to run cuobjdump for {path}: {e}"));
    assert!(
        output.status.success(),
        "cuobjdump --dump-elf-symbols failed for {path}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn unique_ptx_modules() -> BTreeMap<&'static str, &'static str> {
    KERNEL_ENTRYPOINT_ARTIFACTS
        .iter()
        .map(|artifact| (artifact.module_name, artifact.ptx_path))
        .collect()
}

fn body_line_budget(module_name: &str) -> usize {
    if module_name == "scatter" || module_name.starts_with("eml-") {
        650_000
    } else {
        690_000
    }
}

/// The default (no `rule-tracing` feature) build must NOT contain any
/// `vprintf` calls — those are introduced only by
/// `#ifdef KERNEL_TRACE_RULES`. Gated out under
/// `--features rule-tracing` (where `vprintf` is expected).
#[cfg(not(feature = "rule-tracing"))]
#[test]
fn default_build_has_no_vprintf() {
    for artifact in KERNEL_ENTRYPOINT_ARTIFACTS {
        let ptx = ptx_text_at(artifact.ptx_path);
        let vprintf_count = ptx.matches("vprintf").count();
        assert_eq!(
            vprintf_count, 0,
            "{} PTX contains {vprintf_count} vprintf call(s); device printf \
             leaked into the hot path",
            artifact.module_name
        );
    }
}

/// Kernel size sanity: PTX body should stay within a budget. The production
/// build emits line info for ncu source attribution, so source-mapping line
/// churn must not be part of the regression signal.
#[test]
fn kernel_ptx_body_line_count_within_budget() {
    for (module_name, path) in unique_ptx_modules() {
        let ptx = ptx_text_at(path);
        let mut body_lines = 0usize;
        for line in ptx.lines() {
            let trimmed = line.trim_start();
            if !(trimmed.starts_with(".loc") || trimmed.starts_with(".file")) {
                body_lines += 1;
            }
        }
        let max_body_lines = body_line_budget(module_name);
        assert!(
            body_lines < max_body_lines,
            "{module_name} PTX has {body_lines} non-line-info lines, exceeds budget of \
             {max_body_lines}. Template expansion may have regressed; investigate."
        );
    }
}

/// Every active generated search specialization must be present in its PTX.
/// Missing it indicates a launch-bounds or visibility regression.
#[test]
fn search_batched_kernels_present() {
    let search_specs = KERNEL_ENTRYPOINT_ARTIFACTS
        .iter()
        .filter(|artifact| artifact.kernel_name.starts_with("search_kernel_"))
        .collect::<Vec<_>>();
    assert!(
        search_specs.len() >= 2,
        "generated manifest should contain search kernels"
    );
    for artifact in search_specs {
        assert_entrypoint_in_ptx(artifact);
    }
}

/// Leaf alphabets must stay inline/switch-based rather than leaking
/// policy arrays into any PTX image.
#[test]
fn production_ptx_has_no_leaf_policy_globals() {
    for (module_name, path) in unique_ptx_modules() {
        let ptx = ptx_text_at(path);
        assert!(
            !ptx.contains("EXTENDED_LEAVES"),
            "{module_name} PTX contains unused FullExtendedReal leaf globals"
        );
    }
}

/// Expected entry points are present in each PTX blob.
#[test]
fn per_kernel_entry_points_present() {
    for artifact in KERNEL_ENTRYPOINT_ARTIFACTS {
        assert_entrypoint_in_ptx(artifact);
    }
}

fn assert_entrypoint_in_ptx(artifact: &KernelEntrypointArtifact) {
    let ptx = ptx_text_at(artifact.ptx_path);
    assert!(
        ptx.contains(artifact.kernel_name),
        "kernel {} missing from PTX module {} ({})",
        artifact.kernel_name,
        artifact.module_name,
        artifact.ptx_path
    );
}

/// The runtime loads exact-arch CUBINs by default, so mirror the PTX
/// entry-point check against the CUBIN symbol table.
#[test]
fn per_kernel_entry_points_present_in_cubins() {
    for artifact in KERNEL_ENTRYPOINT_ARTIFACTS {
        let symbols = cubin_symbols_at(artifact.cubin_path);
        assert!(
            symbols.contains(artifact.kernel_name),
            "kernel {} missing from CUBIN module {} ({})",
            artifact.kernel_name,
            artifact.module_name,
            artifact.cubin_path
        );
    }
}
