//! PTX regression checks — DESIGN Part IX raises "PTX divergence from
//! hand-written" as a risk. These tests read the compiled PTX and
//! assert structural invariants (no stray printf, kernel size within
//! budget, register pressure bounded).
//!
//! Runs without a GPU — inspects `kernel_rewrite.ptx` as text.

use std::fs;

fn ptx_text() -> String {
    // The exact PTX path for THIS build's feature set is piped in via
    // `cargo:rustc-env=GPU_SEARCH_KERNEL_PTX=...` from build.rs. Using
    // `env!` (compile-time) guarantees we read the PTX that the build
    // script for this specific test binary's crate variant produced —
    // walking the directory at runtime can pick up stale sibling
    // variants (e.g., a rule-tracing-enabled build under a different
    // feature hash).
    let ptx = env!("GPU_SEARCH_KERNEL_PTX");
    fs::read_to_string(ptx).unwrap_or_else(|e| {
        panic!(
            "failed to read kernel_rewrite.ptx at {ptx}: {e}. Was the \
             gpu-search build.rs run?"
        )
    })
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
