#![cfg(feature = "sat")]
//! K=5 EML synthesis: ask CaDiCaL to find a K=5 EML tree whose canonical
//! polynomial-hash fingerprint equals `(Sub 0 Var0)` (the canonical form
//! of `neg = -Var0`). The reference answer from
//! `bases/eml/reductions.csv:4` is `(EML (NegInf) (EML (Var 0) (One)))`,
//! but the SAT solver may legitimately return any K=5 tree with the same
//! canonical hash if one exists.
//!
//! Wall-clock budget: the whole solve must finish under 5 s (option-1
//! case-split target). On the development host the actual solve time is
//! sub-millisecond after CaDiCaL preprocessing.

use std::time::Instant;

use sat_explore::k5::{
    Canon, K5Shape, canonical_eml, canonical_k5_hash, k5_cnf_stats, solve_k5_synthesis,
    target_neg_hash, target_recip_hash,
};
use sat_explore::{LeafKind, POLY_MOD};

fn leaf_canon(l: LeafKind) -> Canon {
    match l {
        LeafKind::One => Canon::One,
        LeafKind::Var0 => Canon::Var0,
        LeafKind::Var1 => Canon::Var1,
        LeafKind::NegInf => Canon::NegInf,
    }
}

#[test]
fn k5_target_neg_hash_matches_canonical_form() {
    // The neg tree EML(NegInf, EML(Var0, One)) should canonicalize to
    // Sub(0, Var0). Verify the hash agrees with directly hashing
    // Sub(0, Var0).
    let direct = Canon::Sub(Box::new(Canon::Zero), Box::new(Canon::Var0)).hash();
    assert_eq!(target_neg_hash(), direct);
    assert!(target_neg_hash() < POLY_MOD);
}

#[test]
fn k5_target_recip_hash_matches_canonical_form() {
    // The recip tree EML(EML(NegInf, Var0), One) should canonicalize to
    // Recip(Var0).
    let direct = Canon::Recip(Box::new(Canon::Var0)).hash();
    assert_eq!(target_recip_hash(), direct);
    assert!(target_recip_hash() < POLY_MOD);
}

#[test]
fn k5_canonical_table_collapses_redundant_assignments() {
    // The 54 (shape, leaf-assignment) combinations should map to far
    // fewer distinct canonical hashes — the canonicalization rules
    // collapse many trees together. We log the distinct count so we can
    // track how much the rule audit is doing.
    use std::collections::HashSet;
    let mut hashes = HashSet::new();
    for &shape in &K5Shape::ALL {
        for &l0 in &LeafKind::ALL {
            for &l1 in &LeafKind::ALL {
                for &l2 in &LeafKind::ALL {
                    hashes.insert(canonical_k5_hash(shape, l0, l1, l2));
                }
            }
        }
    }
    eprintln!(
        "K=5: 54 trees → {} distinct canonical hashes after rule application",
        hashes.len()
    );
    // Sanity: there are definitely more than 1 (some trees give distinct
    // forms) and fewer than 54 (canonicalization actually collapses some).
    assert!(hashes.len() > 1);
    assert!(hashes.len() < 54);
}

#[test]
fn k5_synthesis_finds_neg() {
    let stats = k5_cnf_stats(target_neg_hash());
    eprintln!(
        "K=5 CNF: n_vars={} n_clauses={} (n_card_constraints={})",
        stats.n_vars, stats.n_clauses, stats.n_cards
    );

    let start = Instant::now();
    let solution = solve_k5_synthesis(target_neg_hash())
        .expect("solver call failed")
        .expect("K=5 neg synthesis must be SAT");
    let elapsed = start.elapsed();

    eprintln!(
        "solved in {:?}: shape={:?}, leaves={:?}",
        elapsed, solution.shape, solution.leaves
    );

    assert!(
        elapsed.as_secs_f64() < 5.0,
        "solve took {elapsed:?}, exceeds 5 s budget"
    );

    // The solver may find any K=5 tree whose canonical hash matches; we
    // verify it actually canonicalizes to Sub(0, Var0).
    let returned_canon = match solution.shape {
        K5Shape::LeftHeavy => {
            let inner = canonical_eml(
                leaf_canon(solution.leaves[0]),
                leaf_canon(solution.leaves[1]),
            );
            canonical_eml(inner, leaf_canon(solution.leaves[2]))
        }
        K5Shape::RightHeavy => {
            let inner = canonical_eml(
                leaf_canon(solution.leaves[1]),
                leaf_canon(solution.leaves[2]),
            );
            canonical_eml(leaf_canon(solution.leaves[0]), inner)
        }
    };
    let expected = Canon::Sub(Box::new(Canon::Zero), Box::new(Canon::Var0));
    assert_eq!(
        returned_canon, expected,
        "SAT-found tree must canonicalize to Sub(0, Var0)"
    );
}

#[test]
fn k5_synthesis_finds_recip() {
    let stats = k5_cnf_stats(target_recip_hash());
    eprintln!(
        "K=5 CNF (recip target): n_vars={} n_clauses={}",
        stats.n_vars, stats.n_clauses
    );

    let start = Instant::now();
    let solution = solve_k5_synthesis(target_recip_hash())
        .expect("solver call failed")
        .expect("K=5 recip synthesis must be SAT");
    let elapsed = start.elapsed();

    eprintln!(
        "solved in {:?}: shape={:?}, leaves={:?}",
        elapsed, solution.shape, solution.leaves
    );

    assert!(elapsed.as_secs_f64() < 5.0);

    let returned_canon = match solution.shape {
        K5Shape::LeftHeavy => {
            let inner = canonical_eml(
                leaf_canon(solution.leaves[0]),
                leaf_canon(solution.leaves[1]),
            );
            canonical_eml(inner, leaf_canon(solution.leaves[2]))
        }
        K5Shape::RightHeavy => {
            let inner = canonical_eml(
                leaf_canon(solution.leaves[1]),
                leaf_canon(solution.leaves[2]),
            );
            canonical_eml(leaf_canon(solution.leaves[0]), inner)
        }
    };
    assert_eq!(
        returned_canon,
        Canon::Recip(Box::new(Canon::Var0)),
        "SAT-found tree must canonicalize to Recip(Var0)"
    );
}

#[test]
fn k5_synthesis_unsat_for_impossible_target() {
    // A random hash unlikely to coincide with any K=5 canonical form
    // should return UNSAT. We pick a constant that we verify is NOT in
    // the K=5 canonical-hash set.
    use std::collections::HashSet;
    let mut hashes = HashSet::new();
    for &shape in &K5Shape::ALL {
        for &l0 in &LeafKind::ALL {
            for &l1 in &LeafKind::ALL {
                for &l2 in &LeafKind::ALL {
                    hashes.insert(canonical_k5_hash(shape, l0, l1, l2));
                }
            }
        }
    }
    // Scan small integers for one outside the set.
    let mut probe: u64 = 1;
    while hashes.contains(&probe) {
        probe += 1;
    }
    let solution = solve_k5_synthesis(probe).expect("solver call failed");
    assert!(
        solution.is_none(),
        "expected UNSAT for target {probe} not in K=5 canonical-hash set"
    );
}
