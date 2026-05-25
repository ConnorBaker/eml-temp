#![cfg(feature = "sat")]
//! Round-13 item 8 (rev. 2): per-shape parallel K=15 add SAT.
//!
//! The monolithic K=15 encoding (`encode_k15_synthesis` →
//! `solve_k15_synthesis`) OOMed at ~68 GB while building the 871M-
//! clause `SatInstance`, and the subsequent re-encode in the solve
//! path doubled it. The K=13 per-shape parallel pattern from §13.6
//! generalizes cleanly: each shape gets its own ~2M-clause CNF
//! (~100 MB CaDiCaL footprint), and rayon's `find_map_any` cancels
//! sibling threads once any shape returns SAT.
//!
//! Round-14 §13.11.14 Item 27 (orbit-canonicalized iteration) was
//! REVERTED: the Wedderburn-Etherington orbits aggregate "rooted
//! binary trees up to reflection-at-each-internal-node", an
//! equivalence that does NOT preserve canonical forms under our
//! kernel theory because EML (and its lowered `Sub(Exp(·), Ln(·))`
//! form) is non-commutative. Reflecting children swaps Sub argument
//! order, which breaks positional rules like SubXSubZeroY. The
//! orbit-restricted search returned UNSAT in 20 s at K=15 add (a
//! true counterexample: shape 210's orbit rep 202 cannot produce
//! Add(Var0, Var1) under any leaf assignment because the reflection
//! that maps 210 → 202 also reflects every internal Sub's children
//! and thereby breaks the SubXSubZeroY firing pattern). See
//! §13.11.14 lever-4-Part-A NEGATIVE block for the full diagnosis.

use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use rustsat::solvers::{Solve, SolverResult};
use rustsat::types::TernaryVal;
use rustsat_cadical::{CaDiCaL, Config};
use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k15::{
    K15_LEAVES, K15_SHAPES, K15Solution, build_k15_canon, encode_k15_for_shape,
    reference_add_leaves, reference_add_shape_id, target_add_hash,
};

fn solve_one_shape(shape_id: u16, target: u64, config: Config) -> Option<K15Solution> {
    let (instance, choice) = encode_k15_for_shape(shape_id, target);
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
#[ignore = "K=15 per-shape parallel SAT: long wall-clock; run with --ignored"]
fn k15_add_per_shape_parallel() {
    let target = target_add_hash();
    eprintln!("=== Round-13 item 8 (rev. 2): per-shape parallel K=15 add SAT ===\n");
    eprintln!("Target: Add(Var0, Var1), hash={target}");
    eprintln!("Total shapes: {K15_SHAPES}");
    eprintln!("Threads available: {}", rayon::current_num_threads());
    eprintln!("Reference seed shape_id: {}", reference_add_shape_id());
    eprintln!();

    // Sanity check the reference canonicalization before going wide.
    let reference_canon = build_k15_canon(reference_add_shape_id(), reference_add_leaves());
    let expected_canon = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    assert_eq!(
        reference_canon, expected_canon,
        "reference K=15 add tree must canonicalize to Add(Var0, Var1)"
    );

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
                let sol = solve_one_shape(shape_id, target, Config::Default);
                if sol.is_some() {
                    solved.store(true, Ordering::Relaxed);
                    found_shape.store(shape_id, Ordering::Relaxed);
                }
                sol
            });
    let elapsed = start.elapsed();

    eprintln!("Wall-clock: {:?}", elapsed);
    let sol = result.expect("K=15 add: expected SAT, got UNSAT");
    eprintln!("SAT: shape_id={}, leaves={:?}", sol.shape_id, sol.leaves);
    let returned = build_k15_canon(sol.shape_id, sol.leaves);
    assert_eq!(
        returned, expected_canon,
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
}
