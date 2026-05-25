//! Integration test: Implementation 3's right-child Undef filter
//! must not change the set of retained forms. Run the frontier at a
//! small K twice — once with `workspace.filter_enabled = true` and
//! once with `false` — and assert the two `R_k` are set-identical
//! at every layer up to `max_k`.
//!
//! The filter's correctness claim is: "every pair-join skipped by
//! the generated EML frontier filter would have produced
//! `valid == 0` from the kernel, so skipping them doesn't drop any
//! retained form." This test operationalizes that claim against
//! the live kernel.
//!
//! Gated on `CudaContext::new(0)` succeeding — CUDA-less CI skips
//! with a stderr note, matching other GPU-dependent tests in this
//! crate.

use expr_dag::kernel_syntax::KernelBasis;
use gpu_search::launch_frontier::{
    FrontierWorkspace, default_frontier_seeds_for_basis, run_frontier_search_for_basis_with,
};

fn cuda_available() -> bool {
    cudarc::driver::CudaContext::new(0).is_ok()
}

/// Driver: run at `max_k` with filter on/off and assert identity.
/// Called by the per-K tests below so each K gets its own listed
/// test entry (easier to diagnose a regression that only manifests
/// at a specific depth).
fn filter_identity_at(max_k: u32) {
    let basis = KernelBasis::Eml;
    let seeds = default_frontier_seeds_for_basis(basis, 2);

    // Run WITH the filter. Filtering implies form-class collection
    // because packed right-level construction needs class labels.
    let mut ws_with = FrontierWorkspace::default();
    ws_with.filter_enabled = true;
    let with = run_frontier_search_for_basis_with(basis, &seeds, None, max_k, &mut ws_with)
        .expect("filter-on frontier");

    // Run WITHOUT the filter, but still collect class labels so the
    // label-side invariant is checked independently of the filter.
    let mut ws_without = FrontierWorkspace::default();
    ws_without.filter_enabled = false;
    ws_without.collect_form_classes = true;
    let without = run_frontier_search_for_basis_with(basis, &seeds, None, max_k, &mut ws_without)
        .expect("filter-off frontier");

    // Per-layer comparison. The fingerprint *sets* at each odd k
    // must be identical; ordering is fixed by the sort in both
    // paths, so Vec equality on the sorted fps is the right
    // comparison.
    for k in (1..=max_k).step_by(2) {
        let l_with = with.index.level(k);
        let l_without = without.index.level(k);
        match (l_with, l_without) {
            (Some(a), Some(b)) => {
                // Primary invariant: the set of retained fingerprints
                // is exactly equal. This is the filter's correctness
                // contract ("skipped pairs would have valid == 0").
                assert_eq!(
                    a.fps,
                    b.fps,
                    "R_{k} fingerprint set differs between filter-on ({} forms) \
                     and filter-off ({} forms); filter is not identity on output",
                    a.fps.len(),
                    b.fps.len()
                );
                // The form-class labels should also match — both
                // paths run the same kernel and the same seed
                // classification.
                assert_eq!(
                    a.form_classes, b.form_classes,
                    "R_{k} form-class labels differ; filter affected labeling"
                );
                // NOTE: arena-bytes equality is intentionally NOT
                // asserted here. The filter's correctness claim is
                // that the retained *set* of fingerprints matches,
                // not that the witness arena is byte-identical. A
                // future change that repacks witnesses (say, by
                // picking a different representative among several
                // witnesses that hash to the same fingerprint)
                // would still satisfy the filter's contract but
                // break byte-equality. If arena stability becomes a
                // separately-contracted property, add a focused
                // test for it rather than coupling it here.
            }
            (None, None) => {}
            _ => panic!("one of filter-on/filter-off is missing R_{k}; the other has it"),
        }
    }

    // And the top-level R-size summary should agree.
    assert_eq!(
        with.per_level_sizes, without.per_level_sizes,
        "per-level size sequence differs between filter-on/off"
    );
    assert_eq!(
        with.total_overflow, without.total_overflow,
        "total overflow differs between filter-on/off"
    );
    // Layer-pair counts DIFFER (the filter skips some pairs — that's
    // the point). But total retained form counts must match above.
    // Overflow count must match because overflow is an invariant of
    // the kernel evaluation, not of which pairs are launched.

    eprintln!(
        "filter invariance OK through K={max_k}: R-sizes {:?}",
        with.per_level_sizes
    );
}

#[cfg(feature = "gpu-bases-full")]
fn tt_filter_identity_at(max_k: u32) {
    let basis = KernelBasis::Tt;
    let seeds = default_frontier_seeds_for_basis(basis, 2);

    let mut ws_with = FrontierWorkspace::default();
    ws_with.filter_enabled = true;
    let with = run_frontier_search_for_basis_with(basis, &seeds, None, max_k, &mut ws_with)
        .expect("TT filter-on frontier");

    let mut ws_without = FrontierWorkspace::default();
    ws_without.filter_enabled = false;
    ws_without.collect_form_classes = true;
    let without = run_frontier_search_for_basis_with(basis, &seeds, None, max_k, &mut ws_without)
        .expect("TT filter-off frontier");

    for k in (1..=max_k).filter(|k| (*k - 1) % 3 == 0) {
        let l_with = with.index.level(k);
        let l_without = without.index.level(k);
        match (l_with, l_without) {
            (Some(a), Some(b)) => {
                assert_eq!(
                    a.fps, b.fps,
                    "TT R_{k} fingerprint set differs between filter-on/off"
                );
                assert_eq!(
                    a.form_classes, b.form_classes,
                    "TT R_{k} form-class labels differ between filter-on/off"
                );
            }
            (None, None) => {}
            _ => panic!("one of TT filter-on/filter-off is missing R_{k}"),
        }
    }
    assert_eq!(with.per_level_sizes, without.per_level_sizes);
    assert_eq!(with.total_overflow, without.total_overflow);
}

#[test]
fn filter_identity_k7() {
    if !cuda_available() {
        eprintln!("frontier_filter_invariance: no CUDA device; skipping.");
        return;
    }
    filter_identity_at(7);
}

// TT frontier kernels are only built when `gpu-bases-full` is on
// (default builds emit just EML — see `docs/research/build_speedup.md`
// Tier 2 #5). The lookup `frontier_module_for_base("tt")` returns
// `None` without it, so these tests would panic in the `expect` call.
#[cfg(feature = "gpu-bases-full")]
#[test]
fn tt_filter_identity_k4() {
    if !cuda_available() {
        eprintln!("frontier_filter_invariance: no CUDA device; skipping.");
        return;
    }
    tt_filter_identity_at(4);
}

#[cfg(feature = "gpu-bases-full")]
#[test]
fn tt_filter_identity_k7() {
    if !cuda_available() {
        eprintln!("frontier_filter_invariance: no CUDA device; skipping.");
        return;
    }
    tt_filter_identity_at(7);
}

#[test]
fn filter_identity_k11() {
    if !cuda_available() {
        eprintln!("frontier_filter_invariance: no CUDA device; skipping.");
        return;
    }
    // K=11 exercises deeper decompositions — R_9 × R_1, R_7 × R_3,
    // R_5 × R_5 — and introduces forms reachable via more rewrite
    // chains than K=7. A regression that first surfaces via
    // NegRat-producing chains (e.g. Mul(-1, X)) typically manifests
    // by K=11, not earlier.
    filter_identity_at(11);
}

// K=13 runs the full frontier twice (filter on + off) — on CI-class
// hardware this can take minutes, and the wall-clock is sensitive
// to concurrent system load. Gated behind `#[ignore]` so `cargo
// test` stays responsive; run with `cargo test --ignored` or via a
// scheduled integration job.
#[test]
#[ignore = "runs the full K=13 frontier twice; minutes of GPU time"]
fn filter_identity_k13() {
    if !cuda_available() {
        eprintln!("frontier_filter_invariance: no CUDA device; skipping.");
        return;
    }
    filter_identity_at(13);
}
