#![cfg(feature = "sat")]
//! Round-13 item 8: K=15 add SAT execution.
//!
//! First reductions.csv reference target since K=11. Tests whether
//! case-split scales to 870M clauses / ~28 GB CNF.

use std::time::Instant;

use sat_explore::k5::Canon;
use sat_explore::k15::{
    K15Solution, build_k15_canon, k15_cnf_stats, reference_add_leaves, reference_add_shape_id,
    solve_k15_synthesis, target_add_hash,
};

#[test]
fn k15_add_reference_canonicalizes() {
    let c = build_k15_canon(reference_add_shape_id(), reference_add_leaves());
    assert_eq!(
        c,
        Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1)),
        "K=15 add reference must canonicalize to Add(Var0, Var1); got {c:?}"
    );
}

#[test]
#[ignore = "K=15 monolithic encoding OOMs at ~68 GB on a 121 GB host; \
            use k15_add_per_shape_parallel.rs instead"]
fn k15_add_synthesis() {
    let target = target_add_hash();
    eprintln!("=== Round-13 item 8: K=15 add SAT execution ===\n");
    eprintln!("Target: Add(Var0, Var1), hash={target}");

    eprintln!("Building K=15 CNF (PROJECTED ~870M clauses)...");
    let build_start = Instant::now();
    let stats = k15_cnf_stats(target);
    let build_elapsed = build_start.elapsed();
    eprintln!(
        "  CNF: n_vars={}, n_clauses={}, n_cards={}",
        stats.n_vars, stats.n_clauses, stats.n_cards
    );
    eprintln!("  Build time: {:?}", build_elapsed);
    eprintln!();

    let solve_start = Instant::now();
    let result = solve_k15_synthesis(target).expect("solver call failed");
    let solve_elapsed = solve_start.elapsed();

    eprintln!("Solve elapsed: {:?}", solve_elapsed);
    match result {
        Some(K15Solution { shape_id, leaves }) => {
            eprintln!("SAT: shape_id={shape_id}, leaves={leaves:?}");
            let returned = build_k15_canon(shape_id, leaves);
            assert_eq!(
                returned,
                Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1)),
                "SAT-found K=15 tree must canonicalize to Add(Var0, Var1)"
            );
            eprintln!("Verification: PASS");
        }
        None => panic!("K=15 add expected SAT, got UNSAT"),
    }
    eprintln!();
    eprintln!(
        "Total wall-clock: build {:?} + solve {:?} = {:?}",
        build_elapsed,
        solve_elapsed,
        build_elapsed + solve_elapsed
    );
}
