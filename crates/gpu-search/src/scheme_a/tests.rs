//! Scheme A internal tests — set-identity verification at small K and
//! unit coverage of the fingerprint combinators.
//!
//! All tests here run without a GPU (they exercise the CPU halves
//! only). GPU-dependent end-to-end tests live in
//! `tests/scheme_a_integration.rs` and are `#[ignore]`d.

use super::*;
use crate::launch_frontier::{
    binary_fp_with_commutativity, fp128, rat_fingerprint, rat_fingerprint_with_disc, unary_fp,
};

#[test]
fn fp64_matches_fp128_lo_for_var() {
    // disc = 3 is the parametric Var kind; c1 stores the variable number.
    let fp64 = fp64_rat_with_disc(3, 0);
    let fp128 = rat_fingerprint_with_disc(3, 0);
    assert_eq!(
        fp64.0, fp128 as u64,
        "Scheme A nullary fp should equal the low 64 bits of the 128-bit fp"
    );
}

#[test]
fn fp64_matches_fp128_lo_for_rat() {
    for v in [-2i8, -1, 0, 1, 2, 7] {
        let fp64 = fp64_rat(v);
        let fp128 = rat_fingerprint(v);
        assert_eq!(
            fp64.0, fp128 as u64,
            "Scheme A Rat({v}) fp should equal the low 64 bits of the 128-bit Rat({v}) fp"
        );
    }
}

#[test]
fn fp64_matches_fp128_lo_for_unary() {
    let child_lo = fp64_rat_with_disc(3, 0);
    let child_128 = rat_fingerprint_with_disc(3, 0);
    // disc 5 = Exp.
    let fp64 = fp64_unary(5, child_lo);
    let fp128 = unary_fp(5, child_128);
    assert_eq!(fp64.0, fp128 as u64);
}

#[test]
fn fp64_binary_commutative_is_order_invariant() {
    let a = fp64_rat_with_disc(3, 0);
    let b = fp64_rat_with_disc(3, 1);
    for disc in [9u8, 10u8] {
        assert_eq!(
            fp64_binary_with_commutativity(disc, a, b, true),
            fp64_binary_with_commutativity(disc, b, a, true),
            "disc {disc} (commutative) must be order-invariant under Scheme A"
        );
    }
}

#[test]
fn fp64_binary_noncommutative_distinguishes_order() {
    let a = fp64_rat_with_disc(3, 0);
    let b = fp64_rat_with_disc(3, 1);
    // disc 8 = Sub, non-commutative.
    assert_ne!(
        fp64_binary_with_commutativity(8, a, b, false),
        fp64_binary_with_commutativity(8, b, a, false)
    );
}

#[test]
fn fp64_binary_matches_fp128_lo_noncommutative() {
    // For non-commutative discs the Scheme A fp is simply
    // fp128_lo(disc, a_lo ++ b_lo). When both 128-bit children
    // agree with their 64-bit counterparts in the low 64 bits,
    // the 64-bit binary result must too.
    let a128 = rat_fingerprint_with_disc(3, 0);
    let b128 = rat_fingerprint_with_disc(3, 1);
    let a64 = fp64_rat_with_disc(3, 0);
    let b64 = fp64_rat_with_disc(3, 1);
    assert_eq!(a64.0, a128 as u64);
    assert_eq!(b64.0, b128 as u64);

    // disc 8 = Sub. 128-bit path runs fnv1a_lo_step for each disc+children,
    // same as Scheme A (no commutative sort, no hi channel).
    let fp128 = binary_fp_with_commutativity(8, a128, b128, false);
    let fp64 = fp64_binary_with_commutativity(8, a64, b64, false);
    assert_eq!(fp64.0, fp128 as u64);
}

#[test]
fn fp64_binary_commutative_lo_may_differ_from_fp128_lo() {
    // The 128-bit commutative path sorts children by the (hi, lo)
    // pair, while Scheme A sorts by the u64 alone. When the two
    // children's LO halves sort opposite to their (hi, lo) pairs,
    // the Scheme A low 64 bits can diverge from the 128-bit path's
    // low 64 bits — still sound (both are deterministic, both are
    // commutative-invariant) but the diff shows this is a NEW 64-bit
    // hash, not just "128-bit low".
    //
    // Finding a small reproducer takes craft: construct child fps
    // where the lo halves swap under Scheme A but not under the
    // 128-bit path. The set-identity K=17 integration test is the
    // authoritative check that the two paths still build IDENTICAL
    // `R_k` sets despite this per-fp divergence.
    //
    // For the unit test, just exercise the combinator on a pair of
    // literal fps and confirm the fp64 result IS equal to
    // `fp64_binary_with_commutativity` called on the swapped pair (the invariant that
    // matters — commutativity inside the 64-bit space).
    let a = SchemeAFingerprint(0xdead_beef_cafe_0001);
    let b = SchemeAFingerprint(0x1234_5678_90ab_0002);
    for disc in [9u8, 10u8] {
        assert_eq!(
            fp64_binary_with_commutativity(disc, a, b, true),
            fp64_binary_with_commutativity(disc, b, a, true)
        );
    }
}

#[test]
fn scheme_a_target_fingerprint_matches_fp128_lo() {
    // Every non-None target should produce a 64-bit fp that equals
    // the low 64 bits of the 128-bit target for the same name.
    // Some targets (mul, add, sqr) go through the commutative sort
    // and MAY differ in the low 64 bits from the 128-bit target's
    // low 64 bits — see `fp64_binary_commutative_lo_may_differ_from_fp128_lo`.
    // Here we only assert the NON-commutative and unary targets.
    for name in ["sub", "exp", "ln", "recip", "neg"] {
        let fp64 =
            scheme_a_target_fingerprint_for_basis(expr_dag::kernel_syntax::KernelBasis::Eml, name)
                .unwrap_or_else(|| {
                    panic!("target {name} missing from scheme_a_target_fingerprint_for_basis")
                });
        let fp128 = crate::launch_frontier::target_fingerprint_for_basis(
            expr_dag::kernel_syntax::KernelBasis::Eml,
            name,
        )
        .unwrap_or_else(|| {
            panic!("target {name} missing from launch_frontier::target_fingerprint_for_basis")
        });
        assert_eq!(
            fp64.0, fp128 as u64,
            "target {name}: 64-bit fp must equal low-64 of 128-bit fp"
        );
    }
}

#[test]
fn scheme_a_target_fingerprints_cover_gpu_target_catalog() {
    for target in expr_dag::target_catalog::gpu_rewrite_targets() {
        assert!(
            scheme_a_target_fingerprint_for_basis(
                expr_dag::kernel_syntax::KernelBasis::Eml,
                target.name()
            )
            .is_some(),
            "Scheme A target fingerprint missing catalog target {}",
            target.name()
        );
    }
}

#[test]
fn default_frontier_seeds_scheme_a_have_minimal_leaves() {
    let seeds =
        default_frontier_seeds_scheme_a_for_basis(expr_dag::kernel_syntax::KernelBasis::Eml, 2);
    assert_eq!(seeds.len(), 4, "EML has four binary-pipeline seeds");
    use crate::witness::{LEAF_NEGINF, LEAF_ONE, LEAF_VAR0, LEAF_VAR1};
    let leaves: std::collections::HashSet<u8> = seeds.iter().map(|(b, _)| *b).collect();
    assert!(leaves.contains(&LEAF_ONE));
    assert!(leaves.contains(&LEAF_VAR0));
    assert!(leaves.contains(&LEAF_VAR1));
    assert!(leaves.contains(&LEAF_NEGINF));
}

#[test]
fn scheme_a_fingerprint_from_fp128_lo() {
    let fp128 = fp128(0x1122_3344_5566_7788, 0x9900_aabb_ccdd_eeff);
    let fp_a = SchemeAFingerprint::from_fp128_lo(fp128);
    assert_eq!(fp_a.0, 0x1122_3344_5566_7788);
    assert_eq!(fp_a.get(), 0x1122_3344_5566_7788);
}

#[test]
fn scheme_a_config_defaults_sensible() {
    let cfg = SchemeAConfig::default();
    assert!(
        !cfg.trace_collisions,
        "production default MUST NOT trace (avoid atomic traffic in hot path)"
    );
}

/// Set-identity scaffold at K=7. Validates the recheck *decision*
/// path in isolation from the GPU driver: given two byte-distinct
/// witnesses that would share a simulated 64-bit fp, the recheck
/// must KEEP them (distinct forms survive); byte-equal witnesses
/// must DROP (true duplicate).
///
/// The test exercises `recheck_collision_for_basis` directly, not the dedup
/// loop. The full driver integration is covered by the K=17 test in
/// `tests/scheme_a_integration.rs`. No GPU required.
#[test]
fn scheme_a_set_identity_k7() {
    use crate::scheme_a::recheck::{RecheckOutcome, recheck_collision_for_basis};

    // Two witness bytecodes of stride 7 that are clearly distinct:
    // eml(eml(Var0, Var0), eml(Var1, eml(Var0, Var1))) vs
    // eml(eml(Var1, Var0), eml(Var0, eml(Var0, Var1))). OP_BASIS = 255.
    const OP: u8 = 255;
    let w1: [u8; 7] = [1, 1, OP, 2, 1, 2, OP];
    let w2: [u8; 7] = [2, 1, OP, 1, 1, 2, OP];
    assert_ne!(w1, w2, "witnesses must be byte-distinct for the test");

    // Byte-distinct with non-matching canonical forms ⇒ KeepCollision.
    // Pass `trace=false` so the assertion is independent of the
    // process-global counter, which concurrent tests can bump.
    let outcome = recheck_collision_for_basis(
        expr_dag::kernel_syntax::KernelBasis::Eml,
        &w1,
        &w2,
        /*trace=*/ false,
    );
    assert_eq!(
        outcome,
        RecheckOutcome::KeepCollision,
        "distinct witnesses with matching fp must be kept as distinct R_k elements"
    );

    // Byte-equal witnesses ⇒ DropDuplicate (bytes-equal fast-path in
    // recheck, never reaches pool evaluation).
    let outcome_dup = recheck_collision_for_basis(
        expr_dag::kernel_syntax::KernelBasis::Eml,
        &w1,
        &w1,
        /*trace=*/ false,
    );
    assert_eq!(
        outcome_dup,
        RecheckOutcome::DropDuplicate,
        "byte-equal witnesses must collapse to one via the recheck fast-path"
    );

    let cfg = SchemeAConfig::default();
    assert!(!cfg.trace_collisions);
}
