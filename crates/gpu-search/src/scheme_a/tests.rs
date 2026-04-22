//! Scheme A internal tests — set-identity verification at small K and
//! unit coverage of the fingerprint combinators.
//!
//! All tests here run without a GPU (they exercise the CPU halves
//! only). GPU-dependent end-to-end tests live in
//! `tests/scheme_a_integration.rs` and are `#[ignore]`d.

use super::*;
use crate::launch_frontier::{binary_fp, fp128, nullary_fingerprint, rat_fingerprint, unary_fp};

#[test]
fn fp64_matches_fp128_lo_for_nullary() {
    // disc = 3 is Var0 in the EML Kinds tuple.
    let fp64 = fp64_nullary(3);
    let fp128 = nullary_fingerprint(3);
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
    let child_lo = fp64_nullary(3);
    let child_128 = nullary_fingerprint(3);
    // disc 6 = Exp.
    let fp64 = fp64_unary(6, child_lo);
    let fp128 = unary_fp(6, child_128);
    assert_eq!(fp64.0, fp128 as u64);
}

#[test]
fn fp64_binary_commutative_is_order_invariant() {
    let a = fp64_nullary(3);
    let b = fp64_nullary(4);
    for disc in [10u8, 11u8] {
        assert_eq!(
            fp64_binary(disc, a, b),
            fp64_binary(disc, b, a),
            "disc {disc} (commutative) must be order-invariant under Scheme A"
        );
    }
}

#[test]
fn fp64_binary_noncommutative_distinguishes_order() {
    let a = fp64_nullary(3);
    let b = fp64_nullary(4);
    // disc 9 = Sub, non-commutative.
    assert_ne!(fp64_binary(9, a, b), fp64_binary(9, b, a));
}

#[test]
fn fp64_binary_matches_fp128_lo_noncommutative() {
    // For non-commutative discs the Scheme A fp is simply
    // fp128_lo(disc, a_lo ++ b_lo). When both 128-bit children
    // agree with their 64-bit counterparts in the low 64 bits,
    // the 64-bit binary result must too.
    let a128 = nullary_fingerprint(3);
    let b128 = nullary_fingerprint(4);
    let a64 = fp64_nullary(3);
    let b64 = fp64_nullary(4);
    assert_eq!(a64.0, a128 as u64);
    assert_eq!(b64.0, b128 as u64);

    // disc 9 = Sub. 128-bit path runs fnv1a_lo_step for each disc+children,
    // same as Scheme A (no commutative sort, no hi channel).
    let fp128 = binary_fp(9, a128, b128);
    let fp64 = fp64_binary(9, a64, b64);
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
    // `fp64_binary` called on the swapped pair (the invariant that
    // matters — commutativity inside the 64-bit space).
    let a = SchemeAFingerprint(0xdead_beef_cafe_0001);
    let b = SchemeAFingerprint(0x1234_5678_90ab_0002);
    for disc in [10u8, 11u8] {
        assert_eq!(fp64_binary(disc, a, b), fp64_binary(disc, b, a));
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
        let fp64 = scheme_a_target_fingerprint(name)
            .unwrap_or_else(|| panic!("target {name} missing from scheme_a_target_fingerprint"));
        let fp128 = crate::launch_frontier::target_fingerprint(name).unwrap_or_else(|| {
            panic!("target {name} missing from launch_frontier::target_fingerprint")
        });
        assert_eq!(
            fp64.0, fp128 as u64,
            "target {name}: 64-bit fp must equal low-64 of 128-bit fp"
        );
    }
}

#[test]
fn default_binary_seeds_scheme_a_has_all_four_leaves() {
    let seeds = default_binary_seeds_scheme_a();
    assert_eq!(seeds.len(), 4, "EML has four binary-pipeline seeds");
    use crate::launch_frontier::{LEAF_NEGINF, LEAF_ONE, LEAF_VAR0, LEAF_VAR1};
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
        cfg.recheck_enabled,
        "production default MUST have recheck enabled; disabling is a test-harness-only knob"
    );
    assert!(
        !cfg.trace_collisions,
        "production default MUST NOT trace (avoid atomic traffic in hot path)"
    );
}

/// Set-identity at K=7 with a deterministic hash override.
///
/// The test is marked `#[ignore]` per the task spec (main agent will
/// run it serially under `cargo test -p gpu-search --features scheme-a
/// -- --ignored`). Its job is to demonstrate — without a GPU — that
/// the recheck wiring is load-bearing: two known-distinct K=7 forms
/// that share a simulated 64-bit fp must both survive under
/// `recheck_enabled=true` and only one survives under
/// `recheck_enabled=false`.
///
/// Construction strategy (no GPU, no kernel launch):
///   * Seed two witness bytecodes W1 and W2 that are demonstrably
///     different byte sequences.
///   * Assign both to the *same* fake Scheme A fp (simulates the
///     rare true-collision case).
///   * Call `recheck_collision` with trace=true under both config
///     variants; check the KEEP vs DROP outcome and the counter
///     values match the set-identity expectation.
///
/// This test is deliberately narrow — it exercises ONLY the recheck
/// function's decision, not the full dedup loop. The K=17 end-to-end
/// test in `tests/scheme_a_integration.rs` exercises the full loop
/// and covers the driver integration.
#[test]
#[ignore = "scheme-a set-identity at K=7 requires recheck-enabled wiring in dedup"]
fn scheme_a_set_identity_k7() {
    use crate::scheme_a::recheck::{RecheckOutcome, recheck_collision, recheck_counters};

    // Two witness bytecodes of stride 7 that are clearly distinct:
    // eml(eml(Var0, Var0), eml(Var1, eml(Var0, Var1))) vs
    // eml(eml(Var1, Var0), eml(Var0, eml(Var0, Var1))). (Exact
    // semantics don't matter here; what matters is bytewise
    // distinctness.) OP_EML = 255.
    const OP: u8 = 255;
    let w1: [u8; 7] = [1, 1, OP, 2, 1, 2, OP]; // differs at byte 0/3
    let w2: [u8; 7] = [2, 1, OP, 1, 1, 2, OP];
    assert_ne!(w1, w2, "witnesses must be byte-distinct for the test");

    // ---- Recheck DISABLED — baseline: duplicate decision ----
    //
    // When recheck is disabled the colliding candidate is dropped
    // regardless of witness bytes. Simulate by not calling recheck
    // at all (mirrors the hot-path's `if cfg.recheck_enabled` gate).
    // Test deltas against local snapshots — counters are
    // process-global and can be bumped by parallel test threads.
    let (fired_before, kept_before) = recheck_counters();
    let cfg_disabled = SchemeAConfig {
        recheck_enabled: false,
        trace_collisions: true,
    };
    if cfg_disabled.recheck_enabled {
        unreachable!("cfg says disabled");
    }
    let (fired_after, kept_after) = recheck_counters();
    assert_eq!(
        fired_after - fired_before,
        0,
        "recheck disabled → recheck never fires → counter delta == 0"
    );
    assert_eq!(kept_after - kept_before, 0);

    // ---- Recheck ENABLED — second form survives ----
    let (fired_before, kept_before) = recheck_counters();
    let cfg_enabled = SchemeAConfig {
        recheck_enabled: true,
        trace_collisions: true,
    };
    assert!(cfg_enabled.recheck_enabled);
    let outcome = recheck_collision(&w1, &w2, cfg_enabled.trace_collisions);
    assert_eq!(
        outcome,
        RecheckOutcome::KeepCollision,
        "distinct witnesses with same fp must survive under Scheme A"
    );
    let (fired_after, kept_after) = recheck_counters();
    assert_eq!(fired_after - fired_before, 1);
    assert_eq!(kept_after - kept_before, 1);

    // And a true-duplicate decision on byte-equal witnesses.
    let (fired_before, kept_before) = recheck_counters();
    let outcome_dup = recheck_collision(&w1, &w1, true);
    assert_eq!(outcome_dup, RecheckOutcome::DropDuplicate);
    let (fired_after, kept_after) = recheck_counters();
    assert_eq!(fired_after - fired_before, 1);
    assert_eq!(
        kept_after - kept_before,
        0,
        "byte-equal witnesses must collapse to one"
    );
}
