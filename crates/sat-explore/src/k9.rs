//! K=9 EML synthesis SAT encoding.
//!
//! A K=9 EML tree has 4 internal `EML` nodes and 5 leaves drawn from
//! `{One, Var0, NegInf}`. The fourteen Catalan shapes for 4 internal
//! binary nodes (C₄ = 14) are enumerated in `K9Shape::ALL` in
//! lexicographic left-internal-count order:
//!
//! * Shapes 0–4: left-leaf, right is one of 5 K=7 shapes
//! * Shapes 5–6: left is K=3 EML(L0,L1), right is one of 2 K=5 shapes
//! * Shapes 7–8: left is one of 2 K=5 shapes, right is K=3 EML(L?,L?)
//! * Shapes 9–13: left is one of 5 K=7 shapes, right-leaf
//!
//! Total candidates: `14 * 3^5 = 3402` trees. The full K=9 canonical-
//! hash set (after applying all kernel-faithful rules from k5) is a
//! subset of this size.
//!
//! No K=9 target appears in `bases/eml/reductions.csv`. The K-resolved
//! targets jump from K=7 (ln) directly to K=11 (sub). K=9 is therefore
//! enumeration-only validation: the test suite asserts on (a) collapse
//! ratio inside [20%, 80%], (b) SAT-finds-SAT for any hash in the
//! K=9 canonical-hash set, (c) SAT-finds-UNSAT for hashes outside the
//! set.
//!
//! ## Strategy
//!
//! Reuses `k5.rs`'s `Canon` AST and `canonical_eml` function verbatim.
//! Per round-9 stream A, k5's rule set already covers every 2-level
//! pattern that fires at K=7 (and by induction at K=9, since each
//! `canonical_eml` step only matches local 2-level patterns). This
//! module is purely a wider shape × leaf enumeration than k7.
//!
//! ## Encoding
//!
//! 1. Allocate 14 one-hot `shape_choice[0..14]` vars + exactly-one card.
//! 2. Allocate 5 × 3 leaf choice vars + exactly-one card per position.
//! 3. Allocate the 31-bit `tree_hash` bit-vector, pinned to `target_hash`.
//! 4. For each of the 14 × 243 = 3402 (shape, l0..l4) combinations, emit
//!    an 8-literal clause per bit:
//!    `(shape ∧ l0 ∧ l1 ∧ l2 ∧ l3 ∧ l4) → (tree_hash[bit] iff target_bit)`.
//!
//! Predicted size: ~60 vars, ~106,000 clauses, ~50 ms wall-clock
//! (extrapolating from K=7's 4.5 ms × 3402/405 ≈ 38 ms with some headroom
//! for cardinality growth).

#[cfg(feature = "sat")]
use anyhow::Result;
#[cfg(feature = "sat")]
use rustsat::instances::{BasicVarManager, SatInstance};
#[cfg(feature = "sat")]
use rustsat::solvers::{Solve, SolverResult};
#[cfg(feature = "sat")]
use rustsat::types::constraints::CardConstraint;
#[cfg(feature = "sat")]
use rustsat::types::{TernaryVal, Var};
#[cfg(feature = "sat")]
use rustsat_cadical::CaDiCaL;

use crate::LeafKind;
use crate::k5::{Canon, canonical_eml, leaf_canon};
#[cfg(feature = "sat")]
use crate::{CnfStats, HASH_BITS};

/// Fourteen Catalan shapes for a K=9 EML tree. Variants are named by the
/// recursive split `(left_internal_count, right_internal_count)`, then by
/// the recursive sub-shape inside each branch.
///
/// Enumeration is lexicographic on `(left_internal_count, left_subshape,
/// right_subshape)`. Indices 0..14 align with `K9Shape::ALL`.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum K9Shape {
    // (left=0, right=3) — 5 shapes
    /// `EML(L0, EML(L1, EML(L2, EML(L3, L4))))` — fully right-skewed.
    R_RRR,
    /// `EML(L0, EML(L1, EML(EML(L2, L3), L4)))`.
    R_RLL,
    /// `EML(L0, EML(EML(L1, L2), EML(L3, L4)))`.
    R_BAL,
    /// `EML(L0, EML(EML(L1, EML(L2, L3)), L4))`.
    R_LRR,
    /// `EML(L0, EML(EML(EML(L1, L2), L3), L4))`.
    R_LLL,
    // (left=1, right=2) — 2 shapes
    /// `EML(EML(L0, L1), EML(L2, EML(L3, L4)))`.
    LR_R,
    /// `EML(EML(L0, L1), EML(EML(L2, L3), L4))`.
    LR_L,
    // (left=2, right=1) — 2 shapes
    /// `EML(EML(L0, EML(L1, L2)), EML(L3, L4))`.
    RL_R,
    /// `EML(EML(EML(L0, L1), L2), EML(L3, L4))`.
    LL_R,
    // (left=3, right=0) — 5 shapes
    /// `EML(EML(L0, EML(L1, EML(L2, L3))), L4)`.
    L_RRR,
    /// `EML(EML(L0, EML(EML(L1, L2), L3)), L4)`.
    L_RLL,
    /// `EML(EML(EML(L0, L1), EML(L2, L3)), L4)`.
    L_BAL,
    /// `EML(EML(EML(L0, EML(L1, L2)), L3), L4)`.
    L_LRR,
    /// `EML(EML(EML(EML(L0, L1), L2), L3), L4)` — fully left-skewed.
    L_LLL,
}

impl K9Shape {
    pub const ALL: [K9Shape; 14] = [
        K9Shape::R_RRR,
        K9Shape::R_RLL,
        K9Shape::R_BAL,
        K9Shape::R_LRR,
        K9Shape::R_LLL,
        K9Shape::LR_R,
        K9Shape::LR_L,
        K9Shape::RL_R,
        K9Shape::LL_R,
        K9Shape::L_RRR,
        K9Shape::L_RLL,
        K9Shape::L_BAL,
        K9Shape::L_LRR,
        K9Shape::L_LLL,
    ];
}

/// Build the canonical form of a K=9 tree with the given shape and five
/// leaves. Delegates to `k5::canonical_eml` for the internal rewrite
/// pipeline.
pub fn build_k9_canon(shape: K9Shape, leaves: [LeafKind; 5]) -> Canon {
    let a = leaf_canon(leaves[0]);
    let b = leaf_canon(leaves[1]);
    let c = leaf_canon(leaves[2]);
    let d = leaf_canon(leaves[3]);
    let e = leaf_canon(leaves[4]);
    match shape {
        // (left=0, right=3) — right child is one of the 5 K=7 shapes
        K9Shape::R_RRR => {
            // EML(L0, EML(L1, EML(L2, EML(L3, L4))))
            let n1 = canonical_eml(d, e);
            let n2 = canonical_eml(c, n1);
            let n3 = canonical_eml(b, n2);
            canonical_eml(a, n3)
        }
        K9Shape::R_RLL => {
            // EML(L0, EML(L1, EML(EML(L2, L3), L4)))
            let n1 = canonical_eml(c, d);
            let n2 = canonical_eml(n1, e);
            let n3 = canonical_eml(b, n2);
            canonical_eml(a, n3)
        }
        K9Shape::R_BAL => {
            // EML(L0, EML(EML(L1, L2), EML(L3, L4)))
            let n1 = canonical_eml(b, c);
            let n2 = canonical_eml(d, e);
            let n3 = canonical_eml(n1, n2);
            canonical_eml(a, n3)
        }
        K9Shape::R_LRR => {
            // EML(L0, EML(EML(L1, EML(L2, L3)), L4))
            let n1 = canonical_eml(c, d);
            let n2 = canonical_eml(b, n1);
            let n3 = canonical_eml(n2, e);
            canonical_eml(a, n3)
        }
        K9Shape::R_LLL => {
            // EML(L0, EML(EML(EML(L1, L2), L3), L4))
            let n1 = canonical_eml(b, c);
            let n2 = canonical_eml(n1, d);
            let n3 = canonical_eml(n2, e);
            canonical_eml(a, n3)
        }
        // (left=1, right=2) — left is K=3 EML(L0,L1), right is K=5
        K9Shape::LR_R => {
            // EML(EML(L0, L1), EML(L2, EML(L3, L4)))
            let nl = canonical_eml(a, b);
            let n1 = canonical_eml(d, e);
            let nr = canonical_eml(c, n1);
            canonical_eml(nl, nr)
        }
        K9Shape::LR_L => {
            // EML(EML(L0, L1), EML(EML(L2, L3), L4))
            let nl = canonical_eml(a, b);
            let n1 = canonical_eml(c, d);
            let nr = canonical_eml(n1, e);
            canonical_eml(nl, nr)
        }
        // (left=2, right=1) — left is K=5, right is K=3 EML(L3,L4)
        K9Shape::RL_R => {
            // EML(EML(L0, EML(L1, L2)), EML(L3, L4))
            let n1 = canonical_eml(b, c);
            let nl = canonical_eml(a, n1);
            let nr = canonical_eml(d, e);
            canonical_eml(nl, nr)
        }
        K9Shape::LL_R => {
            // EML(EML(EML(L0, L1), L2), EML(L3, L4))
            let n1 = canonical_eml(a, b);
            let nl = canonical_eml(n1, c);
            let nr = canonical_eml(d, e);
            canonical_eml(nl, nr)
        }
        // (left=3, right=0) — left is one of the 5 K=7 shapes, right is leaf
        K9Shape::L_RRR => {
            // EML(EML(L0, EML(L1, EML(L2, L3))), L4)
            let n1 = canonical_eml(c, d);
            let n2 = canonical_eml(b, n1);
            let nl = canonical_eml(a, n2);
            canonical_eml(nl, e)
        }
        K9Shape::L_RLL => {
            // EML(EML(L0, EML(EML(L1, L2), L3)), L4)
            let n1 = canonical_eml(b, c);
            let n2 = canonical_eml(n1, d);
            let nl = canonical_eml(a, n2);
            canonical_eml(nl, e)
        }
        K9Shape::L_BAL => {
            // EML(EML(EML(L0, L1), EML(L2, L3)), L4)
            let n1 = canonical_eml(a, b);
            let n2 = canonical_eml(c, d);
            let nl = canonical_eml(n1, n2);
            canonical_eml(nl, e)
        }
        K9Shape::L_LRR => {
            // EML(EML(EML(L0, EML(L1, L2)), L3), L4)
            let n1 = canonical_eml(b, c);
            let n2 = canonical_eml(a, n1);
            let nl = canonical_eml(n2, d);
            canonical_eml(nl, e)
        }
        K9Shape::L_LLL => {
            // EML(EML(EML(EML(L0, L1), L2), L3), L4)
            let n1 = canonical_eml(a, b);
            let n2 = canonical_eml(n1, c);
            let nl = canonical_eml(n2, d);
            canonical_eml(nl, e)
        }
    }
}

/// Polynomial-hash fingerprint of the canonical form for a K=9 (shape,
/// leaf-assignment) pair.
pub fn canonical_k9_hash(shape: K9Shape, leaves: [LeafKind; 5]) -> u64 {
    build_k9_canon(shape, leaves).hash()
}

// --- SAT encoding --------------------------------------------------------

/// Result of a K=9 synthesis solve.
#[cfg(feature = "sat")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct K9Solution {
    pub shape: K9Shape,
    pub leaves: [LeafKind; 5],
}

/// Choice literals returned to callers so they can decode the model.
#[cfg(feature = "sat")]
pub struct K9Choice {
    pub shape_choice: [Var; 14],
    pub leaf_choice: [[Var; 3]; 5],
    pub tree_hash: [Var; HASH_BITS],
}

/// Build the K=9 EML synthesis CNF.
#[cfg(feature = "sat")]
pub fn encode_k9_synthesis(target_hash: u64) -> (SatInstance<BasicVarManager>, K9Choice) {
    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();

    let shape_choice: [Var; 14] = std::array::from_fn(|_| instance.new_var());
    let leaf_choice: [[Var; 3]; 5] =
        std::array::from_fn(|_| std::array::from_fn(|_| instance.new_var()));
    let tree_hash: [Var; HASH_BITS] = std::array::from_fn(|_| instance.new_var());

    instance.add_card_constr(CardConstraint::new_eq(
        shape_choice.iter().map(|v| v.pos_lit()),
        1,
    ));
    for pos in 0..5 {
        instance.add_card_constr(CardConstraint::new_eq(
            leaf_choice[pos].iter().map(|v| v.pos_lit()),
            1,
        ));
    }

    // Pin tree_hash to the target constant.
    for (bit, var) in tree_hash.iter().enumerate() {
        let lit = if (target_hash >> bit) & 1 == 1 {
            var.pos_lit()
        } else {
            !var.pos_lit()
        };
        instance.add_unit(lit);
    }

    // For each (shape, l0..l4), pin tree_hash to the canonical-form hash:
    //   (shape ∧ l0 ∧ l1 ∧ l2 ∧ l3 ∧ l4) → (hash_var iff target_bit)
    // ≡  ¬shape ∨ ¬l0 ∨ ¬l1 ∨ ¬l2 ∨ ¬l3 ∨ ¬l4 ∨ (±hash_var)
    for (s_idx, &shape) in K9Shape::ALL.iter().enumerate() {
        let shape_lit = shape_choice[s_idx].pos_lit();
        for (l0_idx, &l0) in LeafKind::ALL.iter().enumerate() {
            for (l1_idx, &l1) in LeafKind::ALL.iter().enumerate() {
                for (l2_idx, &l2) in LeafKind::ALL.iter().enumerate() {
                    for (l3_idx, &l3) in LeafKind::ALL.iter().enumerate() {
                        for (l4_idx, &l4) in LeafKind::ALL.iter().enumerate() {
                            let combo_hash = canonical_k9_hash(shape, [l0, l1, l2, l3, l4]);
                            let l0_lit = leaf_choice[0][l0_idx].pos_lit();
                            let l1_lit = leaf_choice[1][l1_idx].pos_lit();
                            let l2_lit = leaf_choice[2][l2_idx].pos_lit();
                            let l3_lit = leaf_choice[3][l3_idx].pos_lit();
                            let l4_lit = leaf_choice[4][l4_idx].pos_lit();
                            for (bit, &hash_var) in tree_hash.iter().enumerate() {
                                let target_bit = (combo_hash >> bit) & 1 == 1;
                                let bit_lit = if target_bit {
                                    hash_var.pos_lit()
                                } else {
                                    !hash_var.pos_lit()
                                };
                                instance.add_clause(rustsat::clause![
                                    !shape_lit, !l0_lit, !l1_lit, !l2_lit, !l3_lit, !l4_lit,
                                    bit_lit
                                ]);
                            }
                        }
                    }
                }
            }
        }
    }

    (
        instance,
        K9Choice {
            shape_choice,
            leaf_choice,
            tree_hash,
        },
    )
}

/// Solve the K=9 synthesis instance for an arbitrary target hash.
#[cfg(feature = "sat")]
pub fn solve_k9_synthesis(target_hash: u64) -> Result<Option<K9Solution>> {
    let (instance, choice) = encode_k9_synthesis(target_hash);

    let cnf = instance.into_cnf().0;
    let mut solver = CaDiCaL::default();
    solver.add_cnf(cnf)?;

    match solver.solve()? {
        SolverResult::Sat => {
            let model = solver.full_solution()?;
            let mut shape = None;
            for (i, &s) in K9Shape::ALL.iter().enumerate() {
                if model[choice.shape_choice[i]] == TernaryVal::True {
                    shape = Some(s);
                    break;
                }
            }
            let shape = shape.ok_or_else(|| anyhow::anyhow!("no shape assigned"))?;
            let mut leaves = [LeafKind::One; 5];
            for (pos, slot) in choice.leaf_choice.iter().enumerate() {
                let mut found = None;
                for (i, &kind) in LeafKind::ALL.iter().enumerate() {
                    if model[slot[i]] == TernaryVal::True {
                        found = Some(kind);
                        break;
                    }
                }
                leaves[pos] =
                    found.ok_or_else(|| anyhow::anyhow!("no leaf assigned at position {pos}"))?;
            }
            Ok(Some(K9Solution { shape, leaves }))
        }
        SolverResult::Unsat => Ok(None),
        SolverResult::Interrupted => anyhow::bail!("solver returned Interrupted"),
    }
}

/// CNF size for a K=9 instance — independent of the target.
#[cfg(feature = "sat")]
pub fn k9_cnf_stats(target_hash: u64) -> CnfStats {
    let (instance, _) = encode_k9_synthesis(target_hash);
    let n_vars = instance.n_vars();
    let (cnf, _vm) = instance.into_cnf();
    CnfStats {
        n_vars,
        n_clauses: cnf.len(),
        // 1 shape exactly-one + 5 leaf-position exactly-one.
        n_cards: 6,
    }
}

/// Collect every hash in the K=9 canonical-hash set (3402 combinations
/// → fewer distinct hashes after canonicalization). Returned in
/// insertion order is not guaranteed; callers should sort if they need
/// determinism.
pub fn enumerate_k9_canonical_hashes() -> std::collections::HashSet<u64> {
    let mut set = std::collections::HashSet::new();
    for &shape in &K9Shape::ALL {
        for &l0 in &LeafKind::ALL {
            for &l1 in &LeafKind::ALL {
                for &l2 in &LeafKind::ALL {
                    for &l3 in &LeafKind::ALL {
                        for &l4 in &LeafKind::ALL {
                            set.insert(canonical_k9_hash(shape, [l0, l1, l2, l3, l4]));
                        }
                    }
                }
            }
        }
    }
    set
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_shapes_enumerated() {
        assert_eq!(K9Shape::ALL.len(), 14);
    }

    #[test]
    fn shape_constructors_are_distinct_for_distinct_inputs() {
        // Pick leaves that avoid Undef cascades (no NegInf on Ln-side
        // sub-expressions). With alternating One / Var0 the 14 shapes
        // build observably-different canonical ASTs.
        let leaves = [
            LeafKind::One,
            LeafKind::Var0,
            LeafKind::One,
            LeafKind::Var0,
            LeafKind::One,
        ];
        let mut canons = Vec::with_capacity(14);
        for &shape in &K9Shape::ALL {
            canons.push(build_k9_canon(shape, leaves));
        }
        // We don't require all 14 to be pairwise-distinct (canonicalization
        // can collapse some), but we do require at least 5 distinct ASTs —
        // structurally different shapes with no leaf-driven collapse should
        // not all reduce to the same thing.
        let unique: std::collections::HashSet<_> = canons.iter().collect();
        assert!(
            unique.len() >= 5,
            "expected ≥5 distinct canon ASTs across 14 shapes, got {}: {:?}",
            unique.len(),
            unique
        );
    }
}
