#![cfg(feature = "sat")]
//! K=3 EML synthesis: ask CaDiCaL to find an EML tree of size 3 whose
//! canonical polynomial-hash fingerprint equals `(Exp (Var 0))`. The
//! reference answer from `bases/eml/reductions.csv:2` is
//! `(EML (Var 0) (One))`, so we expect `L = Var0, R = One`.
//!
//! Wall-clock budget: the whole solve must finish well under 1 s.

use std::time::Instant;

use sat_explore::{
    DISC_EXP, DISC_NEGINF, DISC_ONE, DISC_VAR0, K3Solution, LeafKind, POLY_INIT, POLY_MOD,
    POLY_PRIME, canonical_eml_hash, k3_cnf_stats, poly_hash_leaf, poly_hash_node,
    solve_k3_exp_synthesis, target_exp_var0_hash,
};

#[test]
fn poly_hash_constants_are_well_defined() {
    // The polynomial hash output stays inside GF(2^31 - 1).
    let h_one = poly_hash_leaf(DISC_ONE);
    let h_var0 = poly_hash_leaf(DISC_VAR0);
    let h_neginf = poly_hash_leaf(DISC_NEGINF);
    for h in [h_one, h_var0, h_neginf, target_exp_var0_hash()] {
        assert!(h < POLY_MOD, "hash {h} not in GF(2^31 - 1)");
    }
    // All three leaves get distinct hashes (so the SAT encoding can
    // tell them apart by fingerprint).
    assert_ne!(h_one, h_var0);
    assert_ne!(h_one, h_neginf);
    assert_ne!(h_var0, h_neginf);

    // Constants are non-trivial (not accidentally zero).
    assert_ne!(POLY_INIT, 0);
    assert!(POLY_PRIME > 1);
}

#[test]
fn target_hash_matches_recurrence() {
    // (Exp (Var 0)) is a unary node: encode as disc=EXP, left=h(Var0), right=0.
    let h_var0 = LeafKind::Var0.hash();
    let target = poly_hash_node(DISC_EXP, h_var0, 0);
    assert_eq!(target, target_exp_var0_hash());
}

#[test]
fn canonical_table_hits_the_target() {
    // The K=3-reachable canonicalization is `EML(x, One) → Exp(x)`. The
    // target is `Exp(Var0)`, so exactly the (Var0, One) entry must hit
    // the target hash; the other 8 entries must NOT.
    let target = target_exp_var0_hash();
    let mut hits = vec![];
    for l in LeafKind::ALL {
        for r in LeafKind::ALL {
            if canonical_eml_hash(l, r) == target {
                hits.push((l, r));
            }
        }
    }
    assert_eq!(
        hits,
        vec![(LeafKind::Var0, LeafKind::One)],
        "exactly EML(Var0, One) should canonicalize to Exp(Var0)"
    );
}

#[test]
fn poly_hash_is_order_sensitive() {
    // The recurrence multiplies left and right by distinct primes so
    // `EML(a, b) ≢ EML(b, a)` whenever `a ≠ b`. Without this property
    // K=3 would have spurious collisions.
    let a = LeafKind::Var0.hash();
    let b = LeafKind::NegInf.hash();
    assert_ne!(poly_hash_node(42, a, b), poly_hash_node(42, b, a));
}

#[test]
fn k3_synthesis_finds_var0_one() {
    let stats = k3_cnf_stats();
    eprintln!(
        "K=3 CNF: n_vars={} n_clauses={} (n_card_constraints={})",
        stats.n_vars, stats.n_clauses, stats.n_cards
    );

    let start = Instant::now();
    let solution = solve_k3_exp_synthesis()
        .expect("solver call failed")
        .expect("K=3 synthesis must be SAT");
    let elapsed = start.elapsed();

    eprintln!(
        "solved in {:?}: L={:?}, R={:?}",
        elapsed, solution.left, solution.right
    );

    assert!(
        elapsed.as_secs_f64() < 1.0,
        "solve took {elapsed:?}, exceeds 1 s budget"
    );

    assert_eq!(
        solution,
        K3Solution {
            left: LeafKind::Var0,
            right: LeafKind::One,
        },
        "expected EML(Var 0, One) ≡ Exp(Var 0)"
    );
}
