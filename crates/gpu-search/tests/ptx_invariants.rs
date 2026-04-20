//! PTX regression checks — DESIGN Part IX raises "PTX divergence from
//! hand-written" as a risk. These tests read each compiled PTX blob
//! and assert structural invariants (no stray printf, kernel size
//! within budget, expected kernel entry points present).
//!
//! Runs without a GPU — inspects the PTX files as text. Covers all
//! three per-kernel PTX blobs (search, pilot, frontier) since the
//! file-split refactor. A vprintf leak in any of them fails the
//! corresponding test.

use std::fs;

/// One compile-time env var per kernel PTX, emitted by build.rs.
/// Using env! (vs. re-deriving OUT_DIR) picks up THIS build's
/// feature set — a rule-tracing-enabled sibling build in a different
/// target hash can't leak in.
fn search_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_SEARCH_PTX").to_string()
}
fn pilot_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_PILOT_PTX").to_string()
}
fn frontier_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_FRONTIER_PTX").to_string()
}

fn ptx_text_at(path: &str) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| {
        panic!("failed to read PTX at {path}: {e}. Was gpu-search's build.rs run?")
    })
}

/// Reads the search kernel PTX. The other two kernels each have
/// their own reader; call them by name rather than reaching through
/// sibling paths so that a build.rs rename surfaces here and not in
/// a cryptic file-not-found.
fn ptx_text() -> String {
    ptx_text_at(&search_ptx_path())
}

/// The default (no `rule-tracing` feature) build must NOT contain any
/// `vprintf` calls — those are introduced only by
/// `#ifdef KERNEL_TRACE_RULES`. Gated out under
/// `--features rule-tracing` (where `vprintf` is expected).
#[cfg(not(feature = "rule-tracing"))]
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

/// Both batched kernels must be present in the search PTX.
/// Missing them indicates a launch-bounds or visibility regression.
#[test]
fn both_batched_kernels_present() {
    use gpu_search::kernels;
    let ptx = ptx_text();
    assert!(
        ptx.contains(kernels::SEARCH_UNARY),
        "unary batched kernel ({}) missing from PTX",
        kernels::SEARCH_UNARY
    );
    assert!(
        ptx.contains(kernels::SEARCH_BINARY),
        "binary batched kernel ({}) missing from PTX",
        kernels::SEARCH_BINARY
    );
}

/// vprintf-free check extends to the pilot and frontier PTX blobs:
/// none of the kernels should emit device printfs without
/// --features rule-tracing. All three kernels include the rewrite
/// runtime where `KERNEL_TRACE_RULES` guards live, so the check
/// must be gated out under `--features rule-tracing`.
#[cfg(not(feature = "rule-tracing"))]
#[test]
fn pilot_and_frontier_ptx_have_no_vprintf() {
    for (name, path) in [
        ("pilot", pilot_ptx_path()),
        ("frontier", frontier_ptx_path()),
    ] {
        let ptx = ptx_text_at(&path);
        let vprintf_count = ptx.matches("vprintf").count();
        assert_eq!(
            vprintf_count, 0,
            "{name} PTX contains {vprintf_count} vprintf call(s); \
             device printf should not appear in this kernel — check \
             whether the per-kernel build flags diverged."
        );
    }
}

/// Expected entry points are present in each PTX blob.
#[test]
fn per_kernel_entry_points_present() {
    use gpu_search::kernels;
    let pilot = ptx_text_at(&pilot_ptx_path());
    assert!(pilot.contains(kernels::PILOT_UNARY));
    assert!(pilot.contains(kernels::PILOT_BINARY));
    let frontier = ptx_text_at(&frontier_ptx_path());
    assert!(frontier.contains(kernels::FRONTIER_BINARY));
}
