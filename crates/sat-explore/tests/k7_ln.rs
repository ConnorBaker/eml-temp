#![cfg(feature = "sat")]
//! K=7 EML synthesis: ask CaDiCaL to find a K=7 EML tree whose canonical
//! polynomial-hash fingerprint equals `(Log Var0)`. The reference answer
//! from `bases/eml/reductions.csv:3` is
//! `(EML (One) (EML (EML (One) (Var 0)) (One)))` (shape 4,
//! `[One, One, Var0, One]`), but the SAT solver may legitimately return
//! any K=7 tree whose canonicalization produces `Ln(Var0)`.
//!
//! Wall-clock budget: under 5 s (CNF is roughly 8x the K=5 instance).

use std::collections::HashSet;
use std::time::Instant;

use sat_explore::k5::Canon;
use sat_explore::k7::{
    K7Shape, build_k7_canon, canonical_k7_hash, k7_cnf_stats, solve_k7_synthesis, target_ln_hash,
};
use sat_explore::{LeafKind, POLY_MOD};

#[test]
fn k7_target_ln_hash_matches_canonical_form() {
    // The K=7 ln tree (EML(One, EML(EML(One, Var0), One))) should
    // canonicalize to Ln(Var0). Verify the target hash agrees with
    // directly hashing Ln(Var0).
    let direct = Canon::Ln(Box::new(Canon::Var0)).hash();
    assert_eq!(target_ln_hash(), direct);
    assert!(target_ln_hash() < POLY_MOD);
}

#[test]
fn k7_canonical_table_collapse_ratio() {
    // The 5 * 81 = 405 (shape, leaf-assignment) combinations should
    // collapse to far fewer distinct canonical hashes after rule
    // application. Expected ratio: ~50-65% per the round-7 brief.
    let mut hashes = HashSet::new();
    for &shape in &K7Shape::ALL {
        for &l0 in &LeafKind::ALL {
            for &l1 in &LeafKind::ALL {
                for &l2 in &LeafKind::ALL {
                    for &l3 in &LeafKind::ALL {
                        hashes.insert(canonical_k7_hash(shape, l0, l1, l2, l3));
                    }
                }
            }
        }
    }
    let distinct = hashes.len();
    let total = 5 * 3usize.pow(4);
    let ratio = distinct as f64 / total as f64;
    eprintln!(
        "K=7: {total} trees → {distinct} distinct canonical hashes ({:.1}% retained, {:.1}% collapsed)",
        ratio * 100.0,
        (1.0 - ratio) * 100.0
    );
    // Sanity bounds: between 20% and 80% retained is a sensible window
    // (40%-80% collapsed). Outside that range suggests a canonicalization
    // bug or a missed rule.
    assert!(distinct > 1, "no collapse happened at all");
    assert!(distinct < total, "no collapse happened at all");
    assert!(
        ratio >= 0.20 && ratio <= 0.80,
        "collapse ratio {ratio:.3} outside [0.20, 0.80]; check the rule audit"
    );
}

#[test]
fn k7_synthesis_finds_ln() {
    let stats = k7_cnf_stats(target_ln_hash());
    eprintln!(
        "K=7 CNF: n_vars={} n_clauses={} (n_card_constraints={})",
        stats.n_vars, stats.n_clauses, stats.n_cards
    );

    let start = Instant::now();
    let solution = solve_k7_synthesis(target_ln_hash())
        .expect("solver call failed")
        .expect("K=7 ln synthesis must be SAT");
    let elapsed = start.elapsed();

    eprintln!(
        "solved in {:?}: shape={:?}, leaves={:?}",
        elapsed, solution.shape, solution.leaves
    );

    assert!(
        elapsed.as_secs_f64() < 5.0,
        "solve took {elapsed:?}, exceeds 5 s budget"
    );

    // The solver may find any K=7 tree whose canonical hash matches; we
    // verify it actually canonicalizes to Ln(Var0).
    let returned = build_k7_canon(
        solution.shape,
        solution.leaves[0],
        solution.leaves[1],
        solution.leaves[2],
        solution.leaves[3],
    );
    assert_eq!(
        returned,
        Canon::Ln(Box::new(Canon::Var0)),
        "SAT-found tree must canonicalize to Ln(Var0)"
    );
}

#[test]
fn k7_synthesis_unsat_for_impossible_target() {
    // A hash not present in the K=7 canonical-hash set should return UNSAT.
    let mut hashes = HashSet::new();
    for &shape in &K7Shape::ALL {
        for &l0 in &LeafKind::ALL {
            for &l1 in &LeafKind::ALL {
                for &l2 in &LeafKind::ALL {
                    for &l3 in &LeafKind::ALL {
                        hashes.insert(canonical_k7_hash(shape, l0, l1, l2, l3));
                    }
                }
            }
        }
    }
    let mut probe: u64 = 1;
    while hashes.contains(&probe) {
        probe += 1;
    }
    let solution = solve_k7_synthesis(probe).expect("solver call failed");
    assert!(
        solution.is_none(),
        "expected UNSAT for target {probe} not in K=7 canonical-hash set"
    );
}
