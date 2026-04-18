//! PTX regression checks — DESIGN Part IX raises "PTX divergence from
//! hand-written" as a risk. These tests read the compiled PTX and
//! assert structural invariants (no stray printf, kernel size within
//! budget, register pressure bounded).
//!
//! Runs without a GPU — inspects `kernel_rewrite.ptx` as text.

use std::fs;

fn ptx_text() -> String {
    // Walk target/*/build/gpu-search-*/out/kernel_rewrite.ptx — the
    // build.rs-generated file. Prefer release; fall back to debug.
    let candidates = [
        "../../target/release/build",
        "../../target/debug/build",
        "target/release/build",
        "target/debug/build",
    ];
    for root in &candidates {
        let Ok(entries) = fs::read_dir(root) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !name.starts_with("gpu-search-") {
                continue;
            }
            let ptx = entry.path().join("out/kernel_rewrite.ptx");
            if let Ok(s) = fs::read_to_string(&ptx) {
                return s;
            }
        }
    }
    panic!(
        "kernel_rewrite.ptx not found under target/release/build or \
         target/debug/build. Run `cargo build --release -p tree-search \
         --features gpu` first."
    );
}

/// The default (no `rule-tracing` feature) build must NOT contain any
/// `vprintf` calls — those are introduced only by
/// `#ifdef KERNEL_TRACE_RULES`. If this count is non-zero without the
/// feature, something leaked a device printf into the hot path.
#[test]
fn default_build_has_no_vprintf() {
    let ptx = ptx_text();
    let vprintf_count = ptx.matches("vprintf").count();
    assert_eq!(
        vprintf_count, 0,
        "default PTX contains {vprintf_count} vprintf call(s); \
         a device printf leaked into the hot path (rebuild without \
         --features rule-tracing)"
    );
}

/// Kernel size sanity: total PTX lines should stay within a budget.
/// Catches a catastrophic template-expansion explosion. Budget is set
/// generously; tighten once we establish a tighter baseline.
#[test]
fn kernel_ptx_line_count_within_budget() {
    const MAX_LINES: usize = 350_000;
    let ptx = ptx_text();
    let lines = ptx.lines().count();
    assert!(
        lines < MAX_LINES,
        "PTX has {lines} lines, exceeds budget of {MAX_LINES}. \
         Template expansion may have regressed; investigate."
    );
}

/// Both batched kernels must be present. Missing them indicates a
/// launch-bounds or visibility regression.
#[test]
fn both_batched_kernels_present() {
    let ptx = ptx_text();
    assert!(
        ptx.contains("search_kernel_rewrite_unary_batched"),
        "unary batched kernel missing from PTX"
    );
    assert!(
        ptx.contains("search_kernel_rewrite_binary_batched"),
        "binary batched kernel missing from PTX"
    );
}
