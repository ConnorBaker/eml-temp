//! Runtime correctness smoke for the TT search basis.
//!
//! The compile-only TT audits prove shape coverage and type plumbing.
//! This test also launches a tiny CUDA kernel that evaluates exact TT
//! identities through `TtSearchBasis::combine`, catching formula/order
//! mistakes in the landed search basis.

use expr_dag::target_catalog;
use gpu_search::{gpu_search_rewrite_supported_targets, gpu_search_rewrite_supports_target};

mod support;

#[test]
fn tt_search_basis_supported_targets_match_manifest() {
    let expected: Vec<_> = target_catalog::gpu_rewrite_targets()
        .map(|target| target.name())
        .collect();
    assert_eq!(gpu_search_rewrite_supported_targets(), expected.as_slice());
    for name in expected {
        assert!(
            gpu_search_rewrite_supports_target(name),
            "supported-target manifest should include {name}"
        );
    }
    assert!(!gpu_search_rewrite_supports_target("sqrt"));
}

// The TT-backend driver `#include`s headers from `backend/gpu/tt/`
// and `theory/tt/`, which are only generated when `gpu-bases-full`
// is on (default builds emit just EML — see
// `docs/research/build_speedup.md` Tier 2 #5).
#[cfg(feature = "gpu-bases-full")]
#[test]
fn tt_search_basis_runtime_identities_hold() {
    const CHECK_COUNT: usize = 37;
    let Some(host) = support::run_single_u32_ptx_kernel(
        "tt_search_basis",
        "tt_search_basis",
        "tt_search_basis_correctness",
        CHECK_COUNT,
    ) else {
        return;
    };

    assert_eq!(host, vec![1; CHECK_COUNT]);
}
