#![cfg(feature = "sat")]
//! K=11 EML synthesis: ask CaDiCaL to find a K=11 EML tree whose
//! canonical polynomial-hash fingerprint equals `(Sub (Var0) (Var1))`.
//!
//! The reference answer from `bases/eml/reductions.csv:5` is
//! `(EML (EML (One) (EML (EML (One) (Var 0)) (One))) (EML (Var 1) (One)))`
//! — outer split (left=3 internal, right=1 internal), left subshape is
//! the K=7 ln tree, leaves `[One, One, Var0, One, Var1, One]`. The SAT
//! solver may legitimately return any K=11 tree whose canonicalization
//! produces `Sub(Var0, Var1)`.
//!
//! Wall-clock budget: under 5 minutes (CNF is roughly 50× the K=9
//! instance, ~5.3M clauses).

use std::time::Instant;

use sat_explore::k5::Canon;
use sat_explore::k11::{
    K11_LEAVES, K11_SHAPES, K11Solution, build_k11_canon, k11_cnf_stats, reference_sub_leaves,
    reference_sub_shape_id, solve_k11_synthesis, target_sub_hash,
};
use sat_explore::{LeafKind, POLY_MOD};

#[test]
fn k11_target_sub_hash_in_polynomial_domain() {
    let h = target_sub_hash();
    assert!(h < POLY_MOD, "hash {h} ≥ POLY_MOD");
}

#[test]
fn k11_reference_shape_id_decodes_to_sub_var0_var1() {
    // Sanity: the computed reference shape ID + leaves must produce the
    // expected canonical AST when fed back through the builder.
    let c = build_k11_canon(reference_sub_shape_id(), reference_sub_leaves());
    assert_eq!(
        c,
        Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1)),
        "K=11 sub reference must canonicalize to Sub(Var0, Var1)"
    );
}

#[test]
fn k11_cnf_stats_match_predictions() {
    let stats = k11_cnf_stats(target_sub_hash());
    eprintln!(
        "K=11 CNF: n_vars={} n_clauses={} (n_card_constraints={})",
        stats.n_vars, stats.n_clauses, stats.n_cards
    );
    // Prediction: 42 + 6*4 + 31 = 97 base vars + cardinality auxiliaries.
    assert!(
        stats.n_vars >= 90,
        "n_vars {} smaller than expected base count",
        stats.n_vars
    );
    // Implication clauses: 42 × 4^6 × 31 = 5,332,992.
    // Plus 31 hash unit clauses + cardinality lowerings.
    assert!(
        stats.n_clauses >= 5_300_000 && stats.n_clauses <= 6_000_000,
        "n_clauses {} outside expected [5.3M, 6M]",
        stats.n_clauses
    );
    assert_eq!(stats.n_cards, 1 + K11_LEAVES);
}

#[test]
fn k11_synthesis_finds_sub() {
    let stats = k11_cnf_stats(target_sub_hash());
    eprintln!(
        "K=11 CNF: n_vars={} n_clauses={} (cardinality={}, total shapes={})",
        stats.n_vars, stats.n_clauses, stats.n_cards, K11_SHAPES
    );

    let start = Instant::now();
    let K11Solution { shape_id, leaves } = solve_k11_synthesis(target_sub_hash())
        .expect("solver call failed")
        .expect("K=11 sub synthesis must be SAT");
    let elapsed = start.elapsed();

    eprintln!(
        "K=11 sub solved in {:?}: shape_id={} leaves={:?}",
        elapsed, shape_id, leaves
    );

    assert!(
        elapsed.as_secs_f64() < 300.0,
        "solve took {elapsed:?}, exceeds 5-min budget"
    );

    // SAT may find any K=11 tree canonicalizing to Sub(Var0, Var1) —
    // verify the returned tree actually does.
    let returned = build_k11_canon(shape_id, leaves);
    assert_eq!(
        returned,
        Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1)),
        "SAT-found K=11 tree must canonicalize to Sub(Var0, Var1)"
    );

    // Confirm at least one variable leaf of each kind is present (we
    // need both `Var0` and `Var1` in the leaves; otherwise the canonical
    // form can't contain both Var0 and Var1).
    let has_var0 = leaves.iter().any(|&l| l == LeafKind::Var0);
    let has_var1 = leaves.iter().any(|&l| l == LeafKind::Var1);
    assert!(has_var0, "leaves missing Var0: {leaves:?}");
    assert!(has_var1, "leaves missing Var1: {leaves:?}");
}
