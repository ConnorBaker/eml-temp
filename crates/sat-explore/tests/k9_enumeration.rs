#![cfg(feature = "sat")]
//! K=9 EML synthesis: enumerate the canonical-hash set and verify the
//! SAT encoding can round-trip a sample of targets. No K-resolved K=9
//! target exists in `bases/eml/reductions.csv` (the K-resolved column
//! jumps from K=7 ln directly to K=11 sub), so the validation is:
//!
//! 1. The 14 × 243 = 3402 candidate trees collapse to a sensible
//!    fraction of distinct canonical hashes (≥ 20%, ≤ 80% retained).
//! 2. For a sample of canonical hashes from the K=9 set, SAT returns
//!    SAT and the decoded tree canonicalizes back to the target.
//! 3. For hashes NOT in the K=9 set, SAT returns UNSAT.
//! 4. `Ln(Var0)` (reachable at K=7) is NOT necessarily in R_9 (the
//!    frontier-DP set is non-monotonic across K parities); the test
//!    just reports whether it is, without asserting either way.
//!
//! Wall-clock budget: 60 s per SAT solve (CNF is ~8× the K=7 instance).
//! Empirical: well under 1 s on this host.

use std::collections::HashSet;
use std::time::Instant;

use sat_explore::k5::Canon;
use sat_explore::k9::{
    K9Shape, build_k9_canon, canonical_k9_hash, enumerate_k9_canonical_hashes, k9_cnf_stats,
    solve_k9_synthesis,
};
use sat_explore::{LeafKind, POLY_MOD};

#[test]
fn k9_canonical_table_collapse_ratio() {
    let hashes = enumerate_k9_canonical_hashes();
    let distinct = hashes.len();
    let total = K9Shape::ALL.len() * 3usize.pow(5);
    let ratio = distinct as f64 / total as f64;
    eprintln!(
        "K=9: {total} trees → {distinct} distinct canonical hashes ({:.1}% retained, {:.1}% collapsed)",
        ratio * 100.0,
        (1.0 - ratio) * 100.0
    );
    assert!(distinct > 1, "no collapse happened at all");
    assert!(distinct < total, "no collapse happened at all");
    assert!(
        (0.20..=0.80).contains(&ratio),
        "collapse ratio {ratio:.3} outside [0.20, 0.80]; check the rule audit"
    );
    // All hashes must be inside the polynomial-hash domain.
    for &h in &hashes {
        assert!(h < POLY_MOD, "hash {h} ≥ POLY_MOD");
    }
}

#[test]
fn k9_cnf_stats_match_predictions() {
    let stats = k9_cnf_stats(0);
    eprintln!(
        "K=9 CNF: n_vars={} n_clauses={} (n_card_constraints={})",
        stats.n_vars, stats.n_clauses, stats.n_cards
    );
    // Prediction: 14 + 5*3 + 31 = 60 base vars plus cardinality auxiliaries.
    // Allow a healthy upper bound for `rustsat`'s cardinality encoding overhead.
    assert!(
        stats.n_vars >= 60 && stats.n_vars <= 200,
        "n_vars {} outside expected [60, 200]",
        stats.n_vars
    );
    // Implication clauses: 14 * 243 * 31 = 105,462.
    // Plus 31 hash unit clauses + cardinality lowerings.
    assert!(
        stats.n_clauses >= 105_000 && stats.n_clauses <= 150_000,
        "n_clauses {} outside expected [105k, 150k]",
        stats.n_clauses
    );
    assert_eq!(stats.n_cards, 6);
}

#[test]
fn k9_synthesis_finds_sample_targets() {
    // Take three distinct hashes from the K=9 canonical-hash set: smallest,
    // largest, and a middle one. For each, SAT should return a decoded
    // (shape, leaves) tuple that round-trips through `build_k9_canon` to
    // the same canonical AST as the seed.
    let hashes = enumerate_k9_canonical_hashes();
    assert!(
        hashes.len() >= 3,
        "need at least 3 distinct hashes for sample"
    );

    let mut sorted: Vec<u64> = hashes.iter().copied().collect();
    sorted.sort();
    let probes = [sorted[0], sorted[sorted.len() / 2], *sorted.last().unwrap()];

    // Seed canonicals for the probes (compute the first matching tree by
    // brute force so we can compare AST identity, not just hash identity).
    let mut probe_canons: [Option<Canon>; 3] = [None, None, None];
    'outer: for &shape in &K9Shape::ALL {
        for &l0 in &LeafKind::ALL {
            for &l1 in &LeafKind::ALL {
                for &l2 in &LeafKind::ALL {
                    for &l3 in &LeafKind::ALL {
                        for &l4 in &LeafKind::ALL {
                            let h = canonical_k9_hash(shape, [l0, l1, l2, l3, l4]);
                            for (i, &p) in probes.iter().enumerate() {
                                if probe_canons[i].is_none() && h == p {
                                    probe_canons[i] =
                                        Some(build_k9_canon(shape, [l0, l1, l2, l3, l4]));
                                }
                            }
                            if probe_canons.iter().all(|c| c.is_some()) {
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
    }
    let probe_canons: [Canon; 3] = probe_canons.map(|c| c.expect("probe canon must exist"));

    for (i, &target) in probes.iter().enumerate() {
        let start = Instant::now();
        let solution = solve_k9_synthesis(target)
            .expect("solver call failed")
            .unwrap_or_else(|| panic!("K=9 sample target {target} expected SAT"));
        let elapsed = start.elapsed();
        let returned = build_k9_canon(solution.shape, solution.leaves);
        eprintln!(
            "K=9 probe {i} target={target}: solved in {:?}, shape={:?} leaves={:?} -> {:?}",
            elapsed, solution.shape, solution.leaves, returned
        );
        assert!(
            elapsed.as_secs_f64() < 60.0,
            "solve took {elapsed:?}, exceeds 60 s budget"
        );
        assert_eq!(
            returned, probe_canons[i],
            "SAT-found tree for probe {i} canonicalizes differently than seed"
        );
    }
}

#[test]
fn k9_synthesis_unsat_for_targets_outside_set() {
    // Find the smallest u64 ≥ 1 NOT in the K=9 canonical-hash set and
    // confirm SAT returns UNSAT.
    let hashes: HashSet<u64> = enumerate_k9_canonical_hashes();
    let mut probe: u64 = 1;
    while hashes.contains(&probe) {
        probe += 1;
        // Safety: the set is finite (≤ 3402 elements), so we will exit.
    }
    let start = Instant::now();
    let solution = solve_k9_synthesis(probe).expect("solver call failed");
    let elapsed = start.elapsed();
    eprintln!(
        "K=9 UNSAT probe {probe}: solved in {:?}, solution={:?}",
        elapsed, solution
    );
    assert!(
        elapsed.as_secs_f64() < 60.0,
        "UNSAT solve took {elapsed:?}, exceeds 60 s budget"
    );
    assert!(
        solution.is_none(),
        "expected UNSAT for target {probe} not in K=9 canonical-hash set"
    );
}

#[test]
fn k9_ln_var0_reachability_report() {
    // Informational: is `Ln(Var0)` (the K=7 ln canonical form) reachable
    // at K=9? Report-only; do not assert. The frontier-DP construction
    // R_k is not monotone in k, so K=7 forms may or may not survive at
    // K=9 depending on which canonicalization chains exist.
    let target = Canon::Ln(Box::new(Canon::Var0)).hash();
    let hashes = enumerate_k9_canonical_hashes();
    let present = hashes.contains(&target);
    eprintln!(
        "K=9 Ln(Var0) reachability: {} (target hash {target})",
        if present {
            "PRESENT in R_9"
        } else {
            "ABSENT from R_9"
        }
    );
    if present {
        let solution = solve_k9_synthesis(target)
            .expect("solver call failed")
            .expect("Ln(Var0) present in set must yield SAT");
        let returned = build_k9_canon(solution.shape, solution.leaves);
        eprintln!(
            "  SAT-found K=9 tree for Ln(Var0): shape={:?}, leaves={:?}, canon={:?}",
            solution.shape, solution.leaves, returned
        );
        assert_eq!(
            returned,
            Canon::Ln(Box::new(Canon::Var0)),
            "SAT-found K=9 tree must canonicalize to Ln(Var0)"
        );
    }
}
