//! Round-13 item 3: Pumpkin K=11 re-bench.
//!
//! Round 12 §12.3 revised the round-9 Pumpkin K=5 DROP into a TRACK
//! for K=11+ re-evaluation, on the grounds that at K=5 the table-row
//! count (54) was much smaller than the SAT CNF (1.7k clauses) so
//! Pumpkin's CNF lowering of the table couldn't show its strength.
//! At K=11 the comparison is different: 172,032 table rows vs 5.3M
//! CNF clauses — a 30× gap that might let Pumpkin's CP layer pull
//! ahead.
//!
//! Round 12 §12.9 adversarial pass: revised this from TRACK to
//! PROMOTE because the crate already exists; the spike is essentially
//! free.
//!
//! This module enables `--features k11-rebench` so the default
//! shell build (no LIBCLANG_PATH) still works for the K=5 port.

use anyhow::Result;
use pumpkin_solver::Solver;
use pumpkin_solver::conflict_resolvers::resolvers::ResolutionResolver;
use pumpkin_solver::core::ConstraintOperationError;
use pumpkin_solver::core::results::ProblemSolution;
use pumpkin_solver::core::results::SatisfactionResult;
use pumpkin_solver::core::termination::Indefinite;
use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{
    K11_LEAVES, K11_SHAPES, build_k11_canon, canonical_k11_hash, target_sub_hash,
};
use sat_explore::k13::{K13_LEAVES, K13_SHAPES, build_k13_canon, canonical_k13_hash};

const K11_ALPHABET: usize = LeafKind::ALL_WITH_VAR1.len(); // 4
const K13_ALPHABET: usize = LeafKind::ALL_WITH_VAR1.len();

fn hash_to_i32(h: u64) -> i32 {
    debug_assert!(h < (1u64 << 31));
    h as i32
}

/// Row: [shape_idx, leaf0_idx, ..., leaf5_idx, hash]
/// 8 columns × (42 × 4^6 = 172,032) rows.
pub fn build_k11_table() -> Vec<Vec<i32>> {
    let mut rows = Vec::with_capacity(K11_SHAPES * K11_ALPHABET.pow(K11_LEAVES as u32));
    for s_idx in 0..K11_SHAPES {
        let mut counter: usize = 0;
        loop {
            let mut t = counter;
            let mut leaves = [LeafKind::One; K11_LEAVES];
            for pos in 0..K11_LEAVES {
                leaves[pos] = LeafKind::ALL_WITH_VAR1[t % K11_ALPHABET];
                t /= K11_ALPHABET;
            }
            let h = canonical_k11_hash(s_idx as u8, leaves);
            let mut row: Vec<i32> = Vec::with_capacity(K11_LEAVES + 2);
            row.push(s_idx as i32);
            for pos in 0..K11_LEAVES {
                let li = LeafKind::ALL_WITH_VAR1
                    .iter()
                    .position(|&k| k == leaves[pos])
                    .unwrap() as i32;
                row.push(li);
            }
            row.push(hash_to_i32(h));
            rows.push(row);
            counter += 1;
            if counter == K11_ALPHABET.pow(K11_LEAVES as u32) {
                break;
            }
        }
    }
    rows
}

#[derive(Debug, Clone)]
pub struct PumpkinK11Solution {
    pub shape_id: u8,
    pub leaves: [LeafKind; K11_LEAVES],
}

pub fn solve_k11_synthesis(target_hash: u64) -> Result<Option<PumpkinK11Solution>> {
    let target = hash_to_i32(target_hash);

    let mut solver = Solver::default();

    let shape = solver.new_bounded_integer(0, (K11_SHAPES - 1) as i32);
    let mut leaf_vars = Vec::with_capacity(K11_LEAVES);
    for _ in 0..K11_LEAVES {
        leaf_vars.push(solver.new_bounded_integer(0, (K11_ALPHABET - 1) as i32));
    }
    let tree_hash = solver.new_bounded_integer(target, target);

    let table = build_k11_table();
    let constraint_tag = solver.new_constraint_tag();

    let mut all_vars = vec![shape];
    all_vars.extend(leaf_vars.iter().copied());
    all_vars.push(tree_hash);

    let post_result = solver
        .add_constraint(pumpkin_solver::table(all_vars, table, constraint_tag))
        .post();
    if let Err(err) = post_result {
        return match err {
            ConstraintOperationError::InfeasibleNogood
            | ConstraintOperationError::InfeasibleClause
            | ConstraintOperationError::InfeasibleState
            | ConstraintOperationError::InfeasiblePropagator => Ok(None),
        };
    }

    let mut brancher = solver.default_brancher();
    let mut resolver = ResolutionResolver::default();
    let mut termination = Indefinite;

    match solver.satisfy(&mut brancher, &mut termination, &mut resolver) {
        SatisfactionResult::Satisfiable(satisfiable) => {
            let solution = satisfiable.solution();
            let shape_id = solution.get_integer_value(shape) as u8;
            let mut leaves = [LeafKind::One; K11_LEAVES];
            for pos in 0..K11_LEAVES {
                let li = solution.get_integer_value(leaf_vars[pos]) as usize;
                leaves[pos] = LeafKind::ALL_WITH_VAR1[li];
            }
            Ok(Some(PumpkinK11Solution { shape_id, leaves }))
        }
        SatisfactionResult::Unsatisfiable(_, _, _) => Ok(None),
        SatisfactionResult::Unknown(_, _, _) => {
            anyhow::bail!("Pumpkin returned Unknown with Indefinite termination")
        }
    }
}

pub fn sub_target() -> u64 {
    target_sub_hash()
}

// --- K=13 round-trip via Pumpkin ----------------------------------------

#[derive(Debug, Clone)]
pub struct PumpkinK13Solution {
    pub shape_id: u16,
    pub leaves: [LeafKind; K13_LEAVES],
}

pub fn build_k13_table() -> Vec<Vec<i32>> {
    let mut rows = Vec::with_capacity(K13_SHAPES * K13_ALPHABET.pow(K13_LEAVES as u32));
    for s_idx in 0..K13_SHAPES {
        let mut counter: usize = 0;
        loop {
            let mut t = counter;
            let mut leaves = [LeafKind::One; K13_LEAVES];
            for pos in 0..K13_LEAVES {
                leaves[pos] = LeafKind::ALL_WITH_VAR1[t % K13_ALPHABET];
                t /= K13_ALPHABET;
            }
            let h = canonical_k13_hash(s_idx as u16, leaves);
            let mut row: Vec<i32> = Vec::with_capacity(K13_LEAVES + 2);
            row.push(s_idx as i32);
            for pos in 0..K13_LEAVES {
                let li = LeafKind::ALL_WITH_VAR1
                    .iter()
                    .position(|&k| k == leaves[pos])
                    .unwrap() as i32;
                row.push(li);
            }
            row.push(hash_to_i32(h));
            rows.push(row);
            counter += 1;
            if counter == K13_ALPHABET.pow(K13_LEAVES as u32) {
                break;
            }
        }
    }
    rows
}

pub fn solve_k13_synthesis(target_hash: u64) -> Result<Option<PumpkinK13Solution>> {
    let target = hash_to_i32(target_hash);
    let mut solver = Solver::default();

    let shape = solver.new_bounded_integer(0, (K13_SHAPES - 1) as i32);
    let mut leaf_vars = Vec::with_capacity(K13_LEAVES);
    for _ in 0..K13_LEAVES {
        leaf_vars.push(solver.new_bounded_integer(0, (K13_ALPHABET - 1) as i32));
    }
    let tree_hash = solver.new_bounded_integer(target, target);

    let table = build_k13_table();
    let constraint_tag = solver.new_constraint_tag();

    let mut all_vars = vec![shape];
    all_vars.extend(leaf_vars.iter().copied());
    all_vars.push(tree_hash);

    let post_result = solver
        .add_constraint(pumpkin_solver::table(all_vars, table, constraint_tag))
        .post();
    if let Err(err) = post_result {
        return match err {
            ConstraintOperationError::InfeasibleNogood
            | ConstraintOperationError::InfeasibleClause
            | ConstraintOperationError::InfeasibleState
            | ConstraintOperationError::InfeasiblePropagator => Ok(None),
        };
    }

    let mut brancher = solver.default_brancher();
    let mut resolver = ResolutionResolver::default();
    let mut termination = Indefinite;

    match solver.satisfy(&mut brancher, &mut termination, &mut resolver) {
        SatisfactionResult::Satisfiable(satisfiable) => {
            let solution = satisfiable.solution();
            let shape_id = solution.get_integer_value(shape) as u16;
            let mut leaves = [LeafKind::One; K13_LEAVES];
            for pos in 0..K13_LEAVES {
                let li = solution.get_integer_value(leaf_vars[pos]) as usize;
                leaves[pos] = LeafKind::ALL_WITH_VAR1[li];
            }
            Ok(Some(PumpkinK13Solution { shape_id, leaves }))
        }
        SatisfactionResult::Unsatisfiable(_, _, _) => Ok(None),
        SatisfactionResult::Unknown(_, _, _) => {
            anyhow::bail!("Pumpkin returned Unknown with Indefinite termination")
        }
    }
}

pub fn check_k13_solution(sol: &PumpkinK13Solution, expected: &Canon) -> bool {
    let canon = build_k13_canon(sol.shape_id, sol.leaves);
    canon == *expected
}

/// Verify a Pumpkin K=11 solution canonicalizes to `Sub(Var0, Var1)`.
pub fn check_k11_sub_solution(sol: &PumpkinK11Solution) -> bool {
    let canon = build_k11_canon(sol.shape_id, sol.leaves);
    canon == Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1))
}
