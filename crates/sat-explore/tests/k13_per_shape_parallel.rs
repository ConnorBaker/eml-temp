#![cfg(feature = "sat")]
//! Round-13 item 6: per-shape parallel K=13 SAT.
//!
//! Round 12 §12.2 code-verified that the K=13 CNF has only ONE
//! cross-shape coupling (the shape `Exactly(1)` cardinality), so
//! per-shape disjoint search is correct by construction. This test
//! measures whether splitting the 132 shapes across rayon threads
//! beats the monolithic 65 s K=13 round-trip solve.
//!
//! Method: for the K=13 seed (shape_id=60, leaves [Var0, One, Var1,
//! One, Var0, One, Var1]), use rayon `par_iter().find_any()` over
//! all 132 shape-pinned instances. First thread to return SAT wins;
//! cancellation of siblings is implicit in find_any.
//!
//! Comparison baseline: round-9 §9.1 K=13 round-trip MEASURED 64.9s
//! monolithic.

use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use rustsat::solvers::{Solve, SolverResult};
use rustsat::types::TernaryVal;
use rustsat_cadical::{CaDiCaL, Config};
use sat_explore::LeafKind;
use sat_explore::k13::{
    K13_LEAVES, K13_SHAPES, K13Solution, canonical_k13_hash, encode_k13_for_shape,
};

fn solve_one_shape(shape_id: u16, target: u64, config: Config) -> Option<K13Solution> {
    let (instance, choice) = encode_k13_for_shape(shape_id, target);
    let cnf = instance.into_cnf().0;
    let mut solver = CaDiCaL::default();
    solver.set_configuration(config).ok()?;
    solver.add_cnf(cnf).ok()?;
    let result = solver.solve().ok()?;
    if !matches!(result, SolverResult::Sat) {
        return None;
    }
    let model = solver.full_solution().ok()?;
    let mut leaves = [LeafKind::One; K13_LEAVES];
    for pos in 0..K13_LEAVES {
        for (i, &kind) in LeafKind::ALL_WITH_VAR1.iter().enumerate() {
            if model[choice.leaf_choice[pos][i]] == TernaryVal::True {
                leaves[pos] = kind;
                break;
            }
        }
    }
    Some(K13Solution { shape_id, leaves })
}

#[test]
#[ignore = "long-running K=13 per-shape parallel: run with --ignored"]
fn k13_per_shape_parallel_sub() {
    eprintln!("=== Round-13 item 6: per-shape parallel K=13 SAT ===\n");

    // Seed from round-9 §9.1.3 K=13 round-trip (shape_id=60).
    let seed_shape_id: u16 = 60;
    let seed_leaves: [LeafKind; K13_LEAVES] = [
        LeafKind::Var0,
        LeafKind::One,
        LeafKind::Var1,
        LeafKind::One,
        LeafKind::Var0,
        LeafKind::One,
        LeafKind::Var1,
    ];
    let target = canonical_k13_hash(seed_shape_id, seed_leaves);

    eprintln!("Target hash: {target}");
    eprintln!("Total shapes: {K13_SHAPES}");
    eprintln!("Threads available: {}", rayon::current_num_threads());
    eprintln!();

    // First test: rayon find_any across all 132 shape-pinned instances
    // with Config::Default.
    for config_label in &[("Default", Config::Default), ("Unsat", Config::Unsat)] {
        let (name, config) = *config_label;
        eprintln!("--- Config::{name} parallel search ---");
        let n_runs = 2;
        let mut times = Vec::with_capacity(n_runs);
        let mut last_result = None;
        for run_idx in 0..n_runs {
            let start = Instant::now();
            let solved = AtomicBool::new(false);
            let found_shape = AtomicU16::new(0);
            let result: Option<K13Solution> =
                (0..K13_SHAPES as u16)
                    .into_par_iter()
                    .find_map_any(|shape_id| {
                        if solved.load(Ordering::Relaxed) {
                            return None;
                        }
                        let sol = solve_one_shape(shape_id, target, config);
                        if sol.is_some() {
                            solved.store(true, Ordering::Relaxed);
                            found_shape.store(shape_id, Ordering::Relaxed);
                        }
                        sol
                    });
            let elapsed = start.elapsed();
            eprintln!(
                "  run {}: {:?}, found shape {} ({})",
                run_idx + 1,
                elapsed,
                found_shape.load(Ordering::Relaxed),
                if result.is_some() { "SAT" } else { "UNSAT" }
            );
            times.push(elapsed);
            last_result = result;
        }
        times.sort();
        let median = times[n_runs / 2];
        eprintln!("  Config::{name} median: {:.3} s", median.as_secs_f64());
        assert!(last_result.is_some(), "expected SAT for K=13 seed target");
        eprintln!();
    }

    // Reference comparisons.
    let monolithic_default = 64.9; // round-9 §9.1.3 MEASURED
    eprintln!("Comparison vs monolithic K=13 (CaDiCaL Config::Default 64.9 s):");
    eprintln!("  monolithic: 64.9 s (round-9 §9.1.3 MEASURED)");
    eprintln!("  Goal: per-shape parallel ≥ 6.5× speedup (round-12 §12.2 lower bound)");
    eprintln!();
}
