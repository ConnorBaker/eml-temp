//! PTX regression checks — DESIGN Part IX raises "PTX divergence from
//! hand-written" as a risk. These tests read each compiled PTX blob
//! and assert structural invariants (no stray printf, kernel size
//! within budget, expected kernel entry points present).
//!
//! Runs without a GPU — inspects the PTX files as text. Covers every
//! generated per-kernel PTX blob (EML/TT search, pilot, frontier, and scatter).
//! A vprintf leak in any of them fails the corresponding test.

use std::fs;
use std::process::Command;

/// One compile-time env var per kernel PTX, emitted by build.rs.
/// Using env! (vs. re-deriving OUT_DIR) picks up THIS build's
/// feature set — a rule-tracing-enabled sibling build in a different
/// target hash can't leak in.
fn eml_search_minimal_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_EML_SEARCH_MINIMAL_PTX").to_string()
}
fn eml_search_minimal_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_EML_SEARCH_MINIMAL_CUBIN").to_string()
}
fn eml_search_full_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_EML_SEARCH_FULL_PTX").to_string()
}
fn eml_search_full_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_EML_SEARCH_FULL_CUBIN").to_string()
}
fn tt_search_minimal_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_SEARCH_MINIMAL_PTX").to_string()
}
fn tt_search_minimal_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_SEARCH_MINIMAL_CUBIN").to_string()
}
fn tt_search_full_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_SEARCH_FULL_PTX").to_string()
}
fn tt_search_full_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_SEARCH_FULL_CUBIN").to_string()
}
fn eml_pilot_minimal_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_EML_PILOT_MINIMAL_PTX").to_string()
}
fn eml_pilot_minimal_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_EML_PILOT_MINIMAL_CUBIN").to_string()
}
fn eml_pilot_full_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_EML_PILOT_FULL_PTX").to_string()
}
fn eml_pilot_full_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_EML_PILOT_FULL_CUBIN").to_string()
}
fn tt_pilot_minimal_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_PILOT_MINIMAL_PTX").to_string()
}
fn tt_pilot_minimal_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_PILOT_MINIMAL_CUBIN").to_string()
}
fn tt_pilot_full_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_PILOT_FULL_PTX").to_string()
}
fn tt_pilot_full_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_PILOT_FULL_CUBIN").to_string()
}
fn eml_frontier_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_EML_FRONTIER_PTX").to_string()
}
fn eml_frontier_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_EML_FRONTIER_CUBIN").to_string()
}
fn tt_frontier_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_FRONTIER_PTX").to_string()
}
fn tt_frontier_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_FRONTIER_CUBIN").to_string()
}
fn scatter_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_SCATTER_PTX").to_string()
}
fn scatter_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_SCATTER_CUBIN").to_string()
}
#[cfg(feature = "scheme-a")]
fn eml_frontier_fp64_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_EML_FRONTIER_FP64_PTX").to_string()
}
#[cfg(feature = "scheme-a")]
fn eml_frontier_fp64_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_EML_FRONTIER_FP64_CUBIN").to_string()
}
#[cfg(feature = "scheme-a")]
fn tt_frontier_fp64_ptx_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_FRONTIER_FP64_PTX").to_string()
}
#[cfg(feature = "scheme-a")]
fn tt_frontier_fp64_cubin_path() -> String {
    env!("GPU_SEARCH_KERNEL_TT_FRONTIER_FP64_CUBIN").to_string()
}

fn ptx_text_at(path: &str) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| {
        panic!("failed to read PTX at {path}: {e}. Was gpu-search's build.rs run?")
    })
}

fn generated_kernel_ptx_path(
    workload: gpu_search::kernel_manifest::AotKernelWorkload,
    base_name: &str,
    leaf_policy: expr_dag::LeafPolicy,
) -> String {
    use expr_dag::LeafPolicy;
    use gpu_search::kernel_manifest::AotKernelWorkload;

    match (workload, base_name, leaf_policy) {
        (AotKernelWorkload::Search, "eml", LeafPolicy::Minimal) => eml_search_minimal_ptx_path(),
        (AotKernelWorkload::Search, "eml", LeafPolicy::FullExtendedReal) => {
            eml_search_full_ptx_path()
        }
        (AotKernelWorkload::Search, "tt", LeafPolicy::Minimal) => tt_search_minimal_ptx_path(),
        (AotKernelWorkload::Search, "tt", LeafPolicy::FullExtendedReal) => {
            tt_search_full_ptx_path()
        }
        (AotKernelWorkload::Pilot, "eml", LeafPolicy::Minimal) => eml_pilot_minimal_ptx_path(),
        (AotKernelWorkload::Pilot, "eml", LeafPolicy::FullExtendedReal) => {
            eml_pilot_full_ptx_path()
        }
        (AotKernelWorkload::Pilot, "tt", LeafPolicy::Minimal) => tt_pilot_minimal_ptx_path(),
        (AotKernelWorkload::Pilot, "tt", LeafPolicy::FullExtendedReal) => tt_pilot_full_ptx_path(),
        _ => panic!(
            "unexpected generated kernel specialization {workload:?}/{base_name}/{leaf_policy:?}"
        ),
    }
}

fn generated_kernel_cubin_path(
    workload: gpu_search::kernel_manifest::AotKernelWorkload,
    base_name: &str,
    leaf_policy: expr_dag::LeafPolicy,
) -> String {
    use expr_dag::LeafPolicy;
    use gpu_search::kernel_manifest::AotKernelWorkload;

    match (workload, base_name, leaf_policy) {
        (AotKernelWorkload::Search, "eml", LeafPolicy::Minimal) => eml_search_minimal_cubin_path(),
        (AotKernelWorkload::Search, "eml", LeafPolicy::FullExtendedReal) => {
            eml_search_full_cubin_path()
        }
        (AotKernelWorkload::Search, "tt", LeafPolicy::Minimal) => tt_search_minimal_cubin_path(),
        (AotKernelWorkload::Search, "tt", LeafPolicy::FullExtendedReal) => {
            tt_search_full_cubin_path()
        }
        (AotKernelWorkload::Pilot, "eml", LeafPolicy::Minimal) => eml_pilot_minimal_cubin_path(),
        (AotKernelWorkload::Pilot, "eml", LeafPolicy::FullExtendedReal) => {
            eml_pilot_full_cubin_path()
        }
        (AotKernelWorkload::Pilot, "tt", LeafPolicy::Minimal) => tt_pilot_minimal_cubin_path(),
        (AotKernelWorkload::Pilot, "tt", LeafPolicy::FullExtendedReal) => {
            tt_pilot_full_cubin_path()
        }
        _ => panic!(
            "unexpected generated kernel specialization {workload:?}/{base_name}/{leaf_policy:?}"
        ),
    }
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

/// Reads the EML search kernel PTX. The other kernels each have
/// their own reader; call them by name rather than reaching through
/// sibling paths so that a build.rs rename surfaces here and not in
/// a cryptic file-not-found.
fn ptx_text() -> String {
    ptx_text_at(&eml_search_minimal_ptx_path())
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

/// Kernel size sanity: PTX body should stay within a budget. The production
/// build emits line info for ncu source attribution, so source-mapping line
/// churn must not be part of the regression signal.
#[test]
fn kernel_ptx_body_line_count_within_budget() {
    for (name, path, max_body_lines) in [
        ("eml-search-minimal", eml_search_minimal_ptx_path(), 650_000),
        ("eml-search-full", eml_search_full_ptx_path(), 650_000),
        // TT TUs include the larger ternary basis and target-var leaf maps,
        // so keep TT-specific body budgets instead of weakening EML/scatter.
        ("tt-search-minimal", tt_search_minimal_ptx_path(), 690_000),
        ("tt-search-full", tt_search_full_ptx_path(), 690_000),
        ("eml-pilot-minimal", eml_pilot_minimal_ptx_path(), 650_000),
        ("eml-pilot-full", eml_pilot_full_ptx_path(), 650_000),
        ("tt-pilot-minimal", tt_pilot_minimal_ptx_path(), 690_000),
        ("tt-pilot-full", tt_pilot_full_ptx_path(), 690_000),
        ("eml-frontier", eml_frontier_ptx_path(), 650_000),
        ("tt-frontier", tt_frontier_ptx_path(), 690_000),
        ("scatter", scatter_ptx_path(), 650_000),
    ] {
        let ptx = ptx_text_at(&path);
        let mut body_lines = 0usize;
        for line in ptx.lines() {
            let trimmed = line.trim_start();
            if !(trimmed.starts_with(".loc") || trimmed.starts_with(".file")) {
                body_lines += 1;
            }
        }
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
    use gpu_search::kernel_manifest::{self, AotKernelWorkload};

    let search_specs = kernel_manifest::all_kernel_specializations()
        .into_iter()
        .filter(|spec| spec.workload == AotKernelWorkload::Search)
        .collect::<Vec<_>>();
    assert!(
        search_specs.len() >= 2,
        "generated manifest should contain search kernels"
    );
    for spec in search_specs {
        let path = generated_kernel_ptx_path(spec.workload, spec.base_name, spec.leaf_policy);
        let ptx = ptx_text_at(&path);
        assert!(
            ptx.contains(spec.kernel_name),
            "generated search kernel {:?}/{} {:?} vars{} ({}) missing from PTX",
            spec.workload,
            spec.base_name,
            spec.leaf_policy,
            spec.target_vars,
            spec.kernel_name
        );
    }
}

/// vprintf-free check extends to the non-search PTX blobs: none of the
/// default kernels should emit device printfs without --features
/// rule-tracing. The rewrite kernels are gated by `KERNEL_TRACE_RULES`;
/// scatter has no reason to contain device printf at all.
#[cfg(not(feature = "rule-tracing"))]
#[test]
fn non_search_ptx_have_no_vprintf() {
    for (name, path) in [
        ("tt-search-minimal", tt_search_minimal_ptx_path()),
        ("tt-search-full", tt_search_full_ptx_path()),
        ("eml-pilot-minimal", eml_pilot_minimal_ptx_path()),
        ("eml-pilot-full", eml_pilot_full_ptx_path()),
        ("tt-pilot-minimal", tt_pilot_minimal_ptx_path()),
        ("tt-pilot-full", tt_pilot_full_ptx_path()),
        ("eml-frontier", eml_frontier_ptx_path()),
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

/// Leaf alphabets must stay inline/switch-based rather than leaking
/// policy arrays into every PTX image.
#[test]
fn production_ptx_has_no_leaf_policy_globals() {
    for (name, path) in [
        ("eml-search-minimal", eml_search_minimal_ptx_path()),
        ("eml-search-full", eml_search_full_ptx_path()),
        ("tt-search-minimal", tt_search_minimal_ptx_path()),
        ("tt-search-full", tt_search_full_ptx_path()),
        ("eml-pilot-minimal", eml_pilot_minimal_ptx_path()),
        ("eml-pilot-full", eml_pilot_full_ptx_path()),
        ("tt-pilot-minimal", tt_pilot_minimal_ptx_path()),
        ("tt-pilot-full", tt_pilot_full_ptx_path()),
        ("eml-frontier", eml_frontier_ptx_path()),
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
    use gpu_search::kernel_manifest;
    use gpu_search::kernels;

    for spec in kernel_manifest::all_kernel_specializations() {
        let path = generated_kernel_ptx_path(spec.workload, spec.base_name, spec.leaf_policy);
        let ptx = ptx_text_at(&path);
        assert!(
            ptx.contains(spec.kernel_name),
            "generated {:?}/{} {:?} vars{} kernel ({}) missing from PTX",
            spec.workload,
            spec.base_name,
            spec.leaf_policy,
            spec.target_vars,
            spec.kernel_name
        );
    }

    let frontier = ptx_text_at(&eml_frontier_ptx_path());
    assert!(frontier.contains(kernels::EML_FRONTIER_ARITY2));
    let tt_frontier = ptx_text_at(&tt_frontier_ptx_path());
    assert!(tt_frontier.contains(kernels::TT_FRONTIER_ARITY3));
    let scatter = ptx_text_at(&scatter_ptx_path());
    assert!(scatter.contains(kernels::SCATTER_NAIVE));
    assert!(scatter.contains(kernels::SCATTER_WARP_AGGREGATED));
    assert!(scatter.contains(kernels::SCATTER_COUNT_ONLY));
    assert!(scatter.contains(kernels::SCATTER_SCATTER_OFFSETS));
}

/// The runtime loads exact-arch CUBINs by default, so mirror the PTX
/// entry-point check against the CUBIN symbol table.
#[test]
fn per_kernel_entry_points_present_in_cubins() {
    use gpu_search::kernel_manifest;
    use gpu_search::kernels;

    for spec in kernel_manifest::all_kernel_specializations() {
        let path = generated_kernel_cubin_path(spec.workload, spec.base_name, spec.leaf_policy);
        let symbols = cubin_symbols_at(&path);
        assert!(
            symbols.contains(spec.kernel_name),
            "generated {:?}/{} {:?} vars{} kernel ({}) missing from CUBIN symbols",
            spec.workload,
            spec.base_name,
            spec.leaf_policy,
            spec.target_vars,
            spec.kernel_name
        );
    }

    let frontier = cubin_symbols_at(&eml_frontier_cubin_path());
    assert!(frontier.contains(kernels::EML_FRONTIER_ARITY2));
    let tt_frontier = cubin_symbols_at(&tt_frontier_cubin_path());
    assert!(tt_frontier.contains(kernels::TT_FRONTIER_ARITY3));
    let scatter = cubin_symbols_at(&scatter_cubin_path());
    assert!(scatter.contains(kernels::SCATTER_NAIVE));
    assert!(scatter.contains(kernels::SCATTER_WARP_AGGREGATED));
    assert!(scatter.contains(kernels::SCATTER_COUNT_ONLY));
    assert!(scatter.contains(kernels::SCATTER_SCATTER_OFFSETS));
}

#[cfg(feature = "scheme-a")]
#[test]
fn scheme_a_entry_point_present() {
    use gpu_search::kernels;
    let eml = ptx_text_at(&eml_frontier_fp64_ptx_path());
    assert!(eml.contains(kernels::EML_FRONTIER_ARITY2_FP64));
    let tt = ptx_text_at(&tt_frontier_fp64_ptx_path());
    assert!(tt.contains(kernels::TT_FRONTIER_ARITY3_FP64));
}

#[cfg(feature = "scheme-a")]
#[test]
fn scheme_a_entry_point_present_in_cubin() {
    use gpu_search::kernels;
    let eml = cubin_symbols_at(&eml_frontier_fp64_cubin_path());
    assert!(eml.contains(kernels::EML_FRONTIER_ARITY2_FP64));
    let tt = cubin_symbols_at(&tt_frontier_fp64_cubin_path());
    assert!(tt.contains(kernels::TT_FRONTIER_ARITY3_FP64));
}
