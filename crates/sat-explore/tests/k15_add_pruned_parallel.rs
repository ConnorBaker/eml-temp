#![cfg(feature = "sat")]
//! Round-14 §13.11.18 follow-on: per-shape parallel K=15 add SAT using
//! the **pruned** encoder (Items 8 + 31 from §13.11.17).
//!
//! Baseline (`k15_add_per_shape_parallel.rs`): 267 s wall-clock
//! post-§13.11.12 mirror fix, ~871 M body clauses across 429 shapes.
//!
//! This variant calls `encode_k15_for_shape_pruned` which:
//!
//! - Filters combos whose proper subtrees aren't K-minimal at their
//!   slot K (Item 8).
//! - Filters combos whose root canonicalizes to `Undef` (Item 31).
//! - Collapses each filterable combo's 31 implication clauses to one
//!   9-literal blocking clause.
//! - Emits *nothing* for the rare combo whose canon = target AND all
//!   subtrees are K-minimal — the pre-pinned `tree_hash = target_hash`
//!   unit clauses already constrain the model.
//!
//! Sample-audit (`k15_prune_clause_count_audit`) reported a **96.8%**
//! body-clause reduction at K=15 add, with 8 matching combos in the
//! reference shape 210 surviving. The SAT solver must still return
//! one of those 8 — anything else is a soundness bug.

use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use rustsat::solvers::{Solve, SolverResult};
use rustsat::types::TernaryVal;
use rustsat_cadical::{CaDiCaL, Config};
use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k15::{
    K15_LEAVES, K15_SHAPES, K15Solution, build_k15_canon, canon_size_class,
    encode_k15_for_shape_pruned, reference_add_shape_id,
};

fn solve_one_shape_pruned(shape_id: u16, target: &Canon, config: Config) -> Option<K15Solution> {
    let (instance, choice, _stats) = encode_k15_for_shape_pruned(shape_id, target);
    let cnf = instance.into_cnf().0;
    let mut solver = CaDiCaL::default();
    solver.set_configuration(config).ok()?;
    solver.add_cnf(cnf).ok()?;
    let result = solver.solve().ok()?;
    if !matches!(result, SolverResult::Sat) {
        return None;
    }
    let model = solver.full_solution().ok()?;
    let mut leaves = [LeafKind::One; K15_LEAVES];
    for pos in 0..K15_LEAVES {
        for (i, &kind) in LeafKind::ALL_WITH_VAR1.iter().enumerate() {
            if model[choice.leaf_choice[pos][i]] == TernaryVal::True {
                leaves[pos] = kind;
                break;
            }
        }
    }
    Some(K15Solution { shape_id, leaves })
}

#[test]
#[ignore = "K=15 per-shape parallel SAT (PRUNED): long wall-clock; run with --ignored"]
fn k15_add_per_shape_parallel_pruned() {
    let target = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));

    eprintln!("=== Round-14 §13.11.18 follow-on: K=15 add PRUNED per-shape parallel SAT ===\n");
    eprintln!("Target: {target:?}");
    eprintln!("Total shapes: {K15_SHAPES}");
    eprintln!("Threads available: {}", rayon::current_num_threads());
    eprintln!("Reference seed shape_id: {}", reference_add_shape_id());

    let t_warm = Instant::now();
    let class = canon_size_class();
    eprintln!(
        "canon_size_class first-build: {:.0} ms, {} distinct canons",
        t_warm.elapsed().as_secs_f64() * 1000.0,
        class.len(),
    );
    eprintln!();

    let start = Instant::now();
    let solved = AtomicBool::new(false);
    let found_shape = AtomicU16::new(u16::MAX);
    let result: Option<K15Solution> =
        (0..K15_SHAPES as u16)
            .into_par_iter()
            .find_map_any(|shape_id| {
                if solved.load(Ordering::Relaxed) {
                    return None;
                }
                let sol = solve_one_shape_pruned(shape_id, &target, Config::Default);
                if sol.is_some() {
                    solved.store(true, Ordering::Relaxed);
                    found_shape.store(shape_id, Ordering::Relaxed);
                }
                sol
            });
    let elapsed = start.elapsed();

    eprintln!("Wall-clock: {:?}", elapsed);
    let sol = result.expect("K=15 add (pruned): expected SAT, got UNSAT");
    eprintln!("SAT: shape_id={}, leaves={:?}", sol.shape_id, sol.leaves);

    let returned = build_k15_canon(sol.shape_id, sol.leaves);
    assert_eq!(
        returned, target,
        "SAT-found K=15 tree must canonicalize to Add(Var0, Var1); got {returned:?}"
    );
    eprintln!("Verification: PASS");
    eprintln!();
    eprintln!(
        "Throughput: {} shapes / {:.2}s = {:.1} shapes/s aggregate",
        K15_SHAPES,
        elapsed.as_secs_f64(),
        K15_SHAPES as f64 / elapsed.as_secs_f64()
    );
    eprintln!();
    eprintln!("Baseline comparison (post-§13.11.12 mirror fix):");
    eprintln!("  k15_add_per_shape_parallel: ~267 s (Default config)");
    eprintln!(
        "  k15_add_per_shape_parallel_pruned: {:.2} s",
        elapsed.as_secs_f64()
    );
    eprintln!("  speedup: {:.2}x", 267.0 / elapsed.as_secs_f64());
}
