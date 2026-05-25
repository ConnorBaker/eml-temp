#![cfg(feature = "sat")]
//! K=13 EML synthesis: round-trip validation. No K=13 reference target
//! exists in `bases/eml/reductions.csv` (gap between K=11 sub and K=15
//! add), so the test:
//!
//! 1. Builds a sample K=13 tree (structurally rich shape + mixed leaves).
//! 2. Computes its canonical hash via `canonical_k13_hash`.
//! 3. Asks SAT to find any K=13 tree with that target hash.
//! 4. Asserts the returned tree canonicalizes to the SAME Canon AST as
//!    the seed.
//!
//! Wall-clock budget: 30 minutes. Empirical extrapolation from K=11
//! (5.7 s for 5.3M clauses) suggests 10-15 minutes for the ~67M-clause
//! K=13 instance.

use std::time::Instant;

use sat_explore::k13::{
    K13_LEAVES, K13_SHAPES, K13Solution, build_k13_canon, canonical_k13_hash, k13_cnf_stats,
    solve_k13_synthesis,
};
use sat_explore::{LeafKind, POLY_MOD};

/// Sample K=13 seed: shape_id 60 (mid-table), alternating One/Var0/Var1
/// leaves. Chosen so the canonicalization is non-trivial (rules fire)
/// but the resulting Canon contains both variables so SAT can't just
/// pick the smallest substitution.
fn seed_shape_id() -> u16 {
    60
}

fn seed_leaves() -> [LeafKind; K13_LEAVES] {
    [
        LeafKind::Var0,
        LeafKind::One,
        LeafKind::Var1,
        LeafKind::One,
        LeafKind::Var0,
        LeafKind::One,
        LeafKind::Var1,
    ]
}

#[test]
fn k13_seed_hash_in_polynomial_domain() {
    let h = canonical_k13_hash(seed_shape_id(), seed_leaves());
    assert!(h < POLY_MOD, "hash {h} ≥ POLY_MOD");
}

#[test]
fn k13_cnf_stats_match_predictions() {
    let target = canonical_k13_hash(seed_shape_id(), seed_leaves());
    let start = Instant::now();
    let stats = k13_cnf_stats(target);
    let build = start.elapsed();
    eprintln!(
        "K=13 CNF: n_vars={} n_clauses={} (n_card_constraints={}) — built in {:?}",
        stats.n_vars, stats.n_clauses, stats.n_cards, build
    );
    assert!(
        stats.n_vars >= 180,
        "n_vars {} smaller than expected base count (~191)",
        stats.n_vars
    );
    // Implication clauses: 132 × 4^7 × 31 = 67,043,328
    assert!(
        stats.n_clauses >= 67_000_000 && stats.n_clauses <= 70_000_000,
        "n_clauses {} outside expected [67M, 70M]",
        stats.n_clauses
    );
    assert_eq!(stats.n_cards, 1 + K13_LEAVES);
}

#[test]
#[ignore = "K=13 SAT solve takes 10-15 minutes; run with --ignored"]
fn k13_synthesis_roundtrips_seed() {
    let target = canonical_k13_hash(seed_shape_id(), seed_leaves());
    let seed_canon = build_k13_canon(seed_shape_id(), seed_leaves());
    eprintln!(
        "K=13 roundtrip: seed shape_id={} leaves={:?}",
        seed_shape_id(),
        seed_leaves()
    );
    eprintln!("                seed canon = {:?}", seed_canon);
    eprintln!("                target hash = {target}");
    eprintln!(
        "                total shapes = {}, total candidates ≈ {}",
        K13_SHAPES,
        K13_SHAPES as u64 * 4u64.pow(K13_LEAVES as u32)
    );

    let start = Instant::now();
    let K13Solution { shape_id, leaves } = solve_k13_synthesis(target)
        .expect("solver call failed")
        .expect("K=13 seed target must be SAT (seed itself is a valid model)");
    let elapsed = start.elapsed();

    eprintln!(
        "K=13 solved in {:?}: shape_id={} leaves={:?}",
        elapsed, shape_id, leaves
    );

    assert!(
        elapsed.as_secs_f64() < 1800.0,
        "solve took {elapsed:?}, exceeds 30-min budget"
    );

    let returned = build_k13_canon(shape_id, leaves);
    eprintln!("                returned canon = {:?}", returned);
    assert_eq!(
        returned, seed_canon,
        "SAT-found K=13 tree must canonicalize to the same Canon as the seed"
    );
}
