//! Pumpkin K=5 EML synthesis port.
//!
//! See `docs/research/k_minimal_synthesis_strategies.md` §8.9 for the
//! rationale. The SAT version of this problem lives in
//! `crates/sat-explore/src/k5.rs` and goes:
//!
//! 1. Allocate 41 Boolean vars (1 shape + 9 leaf-choice + 31 tree-hash).
//! 2. Three Exactly(1) cardinality constraints (one per leaf position).
//! 3. 54 × 31 = 1674 5-literal implication clauses encoding
//!    `(shape ∧ l0 ∧ l1 ∧ l2) → tree_hash == canonical_k5_hash(...)`.
//! 4. 31 unit clauses pinning `tree_hash` to the target constant.
//!
//! That encoding is dominated by step 3 — the implications are how the
//! solver learns "the four choice vars collectively determine the
//! hash". On CaDiCaL, K=5 neg solves in ~364 µs (release).
//!
//! The CP version below collapses steps 1–4 into a single `table`
//! global constraint:
//!
//! 1. Five integer variables — `shape ∈ {0,1}`, `leaf{0,1,2} ∈ {0,1,2}`,
//!    `tree_hash ∈ {target..=target}`.
//! 2. One `table` constraint with 54 tuples
//!    `(shape_idx, l0_idx, l1_idx, l2_idx, hash)`.
//!
//! Whether this is *empirically* faster than the SAT encoding is the
//! whole point of the spike. Pumpkin's table propagator internally
//! lowers to clauses (see `pumpkin-constraints/src/constraints/table.rs`)
//! so we shouldn't expect a dramatic speedup; the question is whether
//! Pumpkin's domain-style propagation amortizes faster than CaDiCaL's
//! pure CNF resolution on something this small.
//!
//! See [`solve_k5_synthesis`] for the entry point and [`PumpkinK5Stats`]
//! for what we report.

#![allow(dead_code)]

mod canonical;
#[cfg(feature = "k11-rebench")]
pub mod k11;

use anyhow::Result;
use pumpkin_solver::Solver;
use pumpkin_solver::conflict_resolvers::resolvers::ResolutionResolver;
use pumpkin_solver::core::results::ProblemSolution;
use pumpkin_solver::core::results::SatisfactionResult;
use pumpkin_solver::core::termination::Indefinite;
use pumpkin_solver::core::variables::DomainId;

pub use canonical::{K5Shape, LeafKind, canonical_k5_hash, target_neg_hash, target_recip_hash};

/// The hash modulus is `2^31 - 1`, so canonical hashes fit in `i32`
/// (which caps at `2^31 - 1` inclusive).
fn hash_to_i32(h: u64) -> i32 {
    debug_assert!(h < (1u64 << 31));
    h as i32
}

fn shape_idx(s: K5Shape) -> i32 {
    match s {
        K5Shape::LeftHeavy => 0,
        K5Shape::RightHeavy => 1,
    }
}

fn shape_from_idx(i: i32) -> K5Shape {
    match i {
        0 => K5Shape::LeftHeavy,
        1 => K5Shape::RightHeavy,
        _ => unreachable!("shape index out of bounds: {}", i),
    }
}

fn leaf_idx(l: LeafKind) -> i32 {
    match l {
        LeafKind::One => 0,
        LeafKind::Var0 => 1,
        LeafKind::NegInf => 2,
    }
}

fn leaf_from_idx(i: i32) -> LeafKind {
    match i {
        0 => LeafKind::One,
        1 => LeafKind::Var0,
        2 => LeafKind::NegInf,
        _ => unreachable!("leaf index out of bounds: {}", i),
    }
}

/// All 54 (shape, l0, l1, l2, canonical-hash) tuples that constitute the
/// K=5 search space. Built once per call; the work is trivial (54 hash
/// computations).
fn build_table() -> Vec<Vec<i32>> {
    let mut rows = Vec::with_capacity(54);
    for &shape in &K5Shape::ALL {
        for &l0 in &LeafKind::ALL {
            for &l1 in &LeafKind::ALL {
                for &l2 in &LeafKind::ALL {
                    let h = canonical_k5_hash(shape, l0, l1, l2);
                    rows.push(vec![
                        shape_idx(shape),
                        leaf_idx(l0),
                        leaf_idx(l1),
                        leaf_idx(l2),
                        hash_to_i32(h),
                    ]);
                }
            }
        }
    }
    rows
}

/// What the Pumpkin solver returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PumpkinK5Solution {
    pub shape: K5Shape,
    pub leaves: [LeafKind; 3],
}

/// Encoding-size stats reported to callers for comparison with the
/// CaDiCaL CNF counts (`sat_explore::k5::k5_cnf_stats`).
#[derive(Debug, Clone, Copy)]
pub struct PumpkinK5Stats {
    /// Integer variables created (`shape`, `l0`, `l1`, `l2`, `tree_hash`).
    pub n_int_vars: u32,
    /// Constraints posted (one table, no auxiliaries).
    pub n_constraints: u32,
    /// Number of tuples in the table.
    pub table_rows: usize,
    /// Number of columns in the table.
    pub table_cols: usize,
}

impl PumpkinK5Stats {
    pub const fn k5_stats() -> Self {
        Self {
            n_int_vars: 5,
            n_constraints: 1,
            table_rows: 54,
            table_cols: 5,
        }
    }
}

/// Build the K=5 Pumpkin model around a target hash, run the solver,
/// and decode the solution. Returns `Ok(None)` if Pumpkin proves
/// unsatisfiability (which shouldn't happen for the two reference
/// targets but is exposed for fuzzing).
pub fn solve_k5_synthesis(target_hash: u64) -> Result<Option<PumpkinK5Solution>> {
    let target = hash_to_i32(target_hash);

    let mut solver = Solver::default();

    // Integer variables with their natural CP domains. The hash variable
    // is pinned to the target by giving it a singleton domain — Pumpkin's
    // propagation treats `[target, target]` as a fixed value with no extra
    // overhead.
    let shape = solver.new_bounded_integer(0, 1);
    let leaf0 = solver.new_bounded_integer(0, 2);
    let leaf1 = solver.new_bounded_integer(0, 2);
    let leaf2 = solver.new_bounded_integer(0, 2);
    let tree_hash: DomainId = solver.new_bounded_integer(target, target);

    let table = build_table();
    let constraint_tag = solver.new_constraint_tag();

    // Posting the table constraint can fail with a `ConstraintOperationError`
    // variant. Pumpkin treats root-level infeasibility detected at post-time
    // (e.g. the singleton tree_hash domain conflicts with every table row,
    // which is the UNSAT case for a hash not in the K=5 image) as a post
    // failure rather than a `SatisfactionResult::Unsatisfiable`. Map those
    // back to `Ok(None)`.
    use pumpkin_solver::core::ConstraintOperationError;
    let post_result = solver
        .add_constraint(pumpkin_solver::table(
            vec![shape, leaf0, leaf1, leaf2, tree_hash],
            table,
            constraint_tag,
        ))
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
            let s = shape_from_idx(solution.get_integer_value(shape));
            let l0 = leaf_from_idx(solution.get_integer_value(leaf0));
            let l1 = leaf_from_idx(solution.get_integer_value(leaf1));
            let l2 = leaf_from_idx(solution.get_integer_value(leaf2));
            Ok(Some(PumpkinK5Solution {
                shape: s,
                leaves: [l0, l1, l2],
            }))
        }
        SatisfactionResult::Unsatisfiable(_, _, _) => Ok(None),
        SatisfactionResult::Unknown(_, _, _) => {
            anyhow::bail!("Pumpkin returned Unknown with Indefinite termination")
        }
    }
}

/// Convenience: the K=5 `neg` target hash.
pub fn neg_target() -> u64 {
    target_neg_hash()
}

/// Convenience: the K=5 `recip` target hash.
pub fn recip_target() -> u64 {
    target_recip_hash()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_54_rows() {
        assert_eq!(build_table().len(), 54);
    }

    #[test]
    fn stats_are_constant() {
        let s = PumpkinK5Stats::k5_stats();
        assert_eq!(s.n_int_vars, 5);
        assert_eq!(s.n_constraints, 1);
        assert_eq!(s.table_rows, 54);
    }
}
