//! PTX regression checks — DESIGN Part IX raises "PTX divergence from
//! hand-written" as a risk. These tests read each compiled PTX blob
//! and assert structural invariants (no stray printf, kernel size
//! within budget, expected kernel entry points present).
//!
//! Runs without a GPU — inspects the PTX files as text. Covers every
//! default per-kernel PTX blob (EML search, TT search, EML pilot, TT pilot,
//! frontier, scatter) since the file-split refactor. A vprintf leak in any of
//! them fails the corresponding test.

use std::fs;

/// One compile-time env var per kernel PTX, emitted by build.rs.
/// Using env! (vs. re-deriving OUT_DIR) picks up THIS build's
/// feature set — a rule-tracing-enabled sibling build in a different
/// target hash can't leak in.
fn search_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_SEARCH_PTX").to_string()
}
fn tt_search_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_SEARCH_PTX").to_string()
}
fn pilot_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_PILOT_PTX").to_string()
}
fn tt_pilot_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_PILOT_PTX").to_string()
}
fn frontier_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_FRONTIER_PTX").to_string()
}
fn tt_frontier_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_FRONTIER_PTX").to_string()
}
fn scatter_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_SCATTER_PTX").to_string()
}
#[cfg(feature = "scheme-a")]
fn scheme_a_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_SCHEME_A_PTX").to_string()
}

fn ptx_text_at(path: &str) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| {
        panic!("failed to read PTX at {path}: {e}. Was gpu-search's build.rs run?")
    })
}

/// Reads the search kernel PTX. The other kernels each have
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

/// Kernel size sanity: PTX should stay within a budget. The production
/// build emits line info for ncu source attribution, so budget the
/// non-line-info body separately from total lines.
#[test]
fn kernel_ptx_line_count_within_budget() {
    for (name, path, max_total_lines, max_body_lines) in [
        ("search", search_ptx_path(), 800_000, 650_000),
        // Line info is deliberately always present for NCU source
        // attribution. TT TUs include the larger ternary basis and
        // target-var leaf maps, so keep TT-specific code-size budgets
        // instead of weakening the EML/scatter budgets.
        ("tt-search", tt_search_ptx_path(), 850_000, 690_000),
        ("pilot", pilot_ptx_path(), 800_000, 650_000),
        ("tt-pilot", tt_pilot_ptx_path(), 850_000, 690_000),
        ("frontier", frontier_ptx_path(), 800_000, 650_000),
        ("tt-frontier", tt_frontier_ptx_path(), 850_000, 690_000),
        ("scatter", scatter_ptx_path(), 800_000, 650_000),
    ] {
        let ptx = ptx_text_at(&path);
        let mut total_lines = 0usize;
        let mut body_lines = 0usize;
        for line in ptx.lines() {
            total_lines += 1;
            let trimmed = line.trim_start();
            if !(trimmed.starts_with(".loc") || trimmed.starts_with(".file")) {
                body_lines += 1;
            }
        }
        assert!(
            total_lines < max_total_lines,
            "{name} PTX has {total_lines} total lines, exceeds budget of {max_total_lines}. \
             Template expansion may have regressed; investigate."
        );
        assert!(
            body_lines < max_body_lines,
            "{name} PTX has {body_lines} non-line-info lines, exceeds budget of {max_body_lines}. \
             Template expansion may have regressed; investigate."
        );
    }
}

/// Both batched kernels must be present in the search PTX.
/// Missing them indicates a launch-bounds or visibility regression.
#[test]
fn both_batched_kernels_present() {
    use gpu_search::kernels;
    let ptx = ptx_text();
    assert!(
        ptx.contains(kernels::SEARCH_VARS1),
        "vars1 batched kernel ({}) missing from PTX",
        kernels::SEARCH_VARS1
    );
    assert!(
        ptx.contains(kernels::SEARCH_VARS2),
        "vars2 batched kernel ({}) missing from PTX",
        kernels::SEARCH_VARS2
    );
    let tt_ptx = ptx_text_at(&tt_search_ptx_path());
    assert!(
        tt_ptx.contains(kernels::TT_SEARCH_VARS1),
        "TT vars1 batched kernel ({}) missing from PTX",
        kernels::TT_SEARCH_VARS1
    );
    assert!(
        tt_ptx.contains(kernels::TT_SEARCH_VARS2),
        "TT vars2 batched kernel ({}) missing from PTX",
        kernels::TT_SEARCH_VARS2
    );
}

/// vprintf-free check extends to the non-search PTX blobs: none of the
/// default kernels should emit device printfs without --features
/// rule-tracing. The rewrite kernels are gated by `KERNEL_TRACE_RULES`;
/// scatter has no reason to contain device printf at all.
#[cfg(not(feature = "rule-tracing"))]
#[test]
fn non_search_ptx_have_no_vprintf() {
    for (name, path) in [
        ("tt-search", tt_search_ptx_path()),
        ("pilot", pilot_ptx_path()),
        ("tt-pilot", tt_pilot_ptx_path()),
        ("frontier", frontier_ptx_path()),
        ("tt-frontier", tt_frontier_ptx_path()),
        ("scatter", scatter_ptx_path()),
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

/// Full leaf policies are supported by the basis templates, but the
/// production kernels instantiate only the minimal policy. The leaf
/// alphabet must stay inline/switch-based rather than leaking unused
/// policy arrays into every PTX image.
#[test]
fn production_ptx_has_no_extended_leaf_globals() {
    for (name, path) in [
        ("search", search_ptx_path()),
        ("tt-search", tt_search_ptx_path()),
        ("pilot", pilot_ptx_path()),
        ("tt-pilot", tt_pilot_ptx_path()),
        ("frontier", frontier_ptx_path()),
        ("tt-frontier", tt_frontier_ptx_path()),
        ("scatter", scatter_ptx_path()),
    ] {
        let ptx = ptx_text_at(&path);
        assert!(
            !ptx.contains("EXTENDED_LEAVES"),
            "{name} PTX contains unused FullExtendedReal leaf globals"
        );
    }
}

/// Expected entry points are present in each PTX blob.
#[test]
fn per_kernel_entry_points_present() {
    use gpu_search::kernels;
    let tt_search = ptx_text_at(&tt_search_ptx_path());
    assert!(tt_search.contains(kernels::TT_SEARCH_VARS1));
    assert!(tt_search.contains(kernels::TT_SEARCH_VARS2));
    let pilot = ptx_text_at(&pilot_ptx_path());
    assert!(pilot.contains(kernels::PILOT_VARS1));
    assert!(pilot.contains(kernels::PILOT_VARS2));
    let tt_pilot = ptx_text_at(&tt_pilot_ptx_path());
    assert!(tt_pilot.contains(kernels::TT_PILOT_VARS1));
    assert!(tt_pilot.contains(kernels::TT_PILOT_VARS2));
    assert!(tt_pilot.contains(kernels::TT_PILOT_VARS3));
    let frontier = ptx_text_at(&frontier_ptx_path());
    assert!(frontier.contains(kernels::FRONTIER_BINARY));
    let tt_frontier = ptx_text_at(&tt_frontier_ptx_path());
    assert!(tt_frontier.contains(kernels::TT_FRONTIER_TERNARY));
    let scatter = ptx_text_at(&scatter_ptx_path());
    assert!(scatter.contains(kernels::SCATTER_NAIVE));
    assert!(scatter.contains(kernels::SCATTER_WARP_AGGREGATED));
    assert!(scatter.contains(kernels::SCATTER_COUNT_ONLY));
    assert!(scatter.contains(kernels::SCATTER_SCATTER_OFFSETS));
}

#[cfg(feature = "scheme-a")]
#[test]
fn scheme_a_entry_point_present() {
    use gpu_search::kernels;
    let scheme_a = ptx_text_at(&scheme_a_ptx_path());
    assert!(scheme_a.contains(kernels::FRONTIER_BINARY_SCHEME_A));
}
