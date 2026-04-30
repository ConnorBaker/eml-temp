//! Runtime correctness smoke for the EML search basis.
//!
//! This covers operand-order-sensitive commutative rewrites in the
//! CUDA runtime. Those rules are authored in canonical child order, so
//! this test catches drift in pre-hylo commutative sorting.

mod support;

#[test]
fn eml_search_basis_runtime_commutative_orders_hold() {
    const CHECK_COUNT: usize = 27;
    let Some(host) = support::run_single_u32_ptx_kernel(
        "eml_search_basis",
        "eml_search_basis",
        "eml_search_basis_correctness",
        CHECK_COUNT,
    ) else {
        return;
    };

    assert_eq!(host, vec![1; CHECK_COUNT]);
}
