//! K=7 EML synthesis SAT encoding.
//!
//! A K=7 EML tree has 3 internal `EML` nodes and 4 leaves drawn from
//! `{One, Var0, NegInf}`. The five Catalan shapes for 3 internal binary
//! nodes are:
//!
//! 1. `EML(EML(EML(L0, L1), L2), L3)`             — fully left-skewed
//! 2. `EML(EML(L0, EML(L1, L2)), L3)`             — left-then-right
//! 3. `EML(EML(L0, L1), EML(L2, L3))`             — balanced
//! 4. `EML(L0, EML(EML(L1, L2), L3))`             — right-then-left
//! 5. `EML(L0, EML(L1, EML(L2, L3)))`             — fully right-skewed
//!
//! Total candidates: `5 * 3^4 = 405` trees. After applying
//! kernel-faithful canonicalization the count collapses to a few hundred
//! distinct hashes.
//!
//! The reference K=7 target from `bases/eml/reductions.csv:3`:
//!
//! ```text
//! ln  (EML (One) (EML (EML (One) (Var 0)) (One)))    shape 4, [One, One, Var0, One]
//! ```
//!
//! ## Strategy
//!
//! Reuses `k5.rs`'s `Canon` AST and `canonical_*` functions verbatim — the
//! K=5 implementation already included every two-level `Sub` rule from
//! `crates/gpu-search/src/theory/common/standard_rules.cuh` that can fire
//! on K=7 trees (`SubLnLn`, `SubXSubXY`, `SubXSubZeroY`, `SubSubXYSubXZ`,
//! `SubSubXYX`, `SubSubZeroYC`, `SubZeroSubZeroX`) plus the `Mul`, `Add`,
//! and `Recip` rules they cascade into. This module simply enumerates
//! the 5 shapes × 81 leaf assignments and reuses the same encoding
//! scaffolding as K=5.
//!
//! ## Encoding
//!
//! 1. Allocate 5 one-hot `shape_choice[0..5]` vars + exactly-one card.
//! 2. Allocate 4 × 3 leaf choice vars + exactly-one card per position.
//! 3. Allocate the 31-bit `tree_hash` bit-vector, pinned to `target_hash`.
//! 4. For each of the 5 × 81 = 405 (shape, l0..l3) combinations, emit a
//!    7-literal clause per bit:
//!    `(shape ∧ l0 ∧ l1 ∧ l2 ∧ l3) → (tree_hash[bit] iff target_bit)`.
//!
//! Predicted size: ~48 vars, ~12,600 clauses.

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

/// Five Catalan shapes for a K=7 EML tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum K7Shape {
    /// `EML(EML(EML(L0, L1), L2), L3)`.
    LeftLeftLeft,
    /// `EML(EML(L0, EML(L1, L2)), L3)`.
    LeftRight,
    /// `EML(EML(L0, L1), EML(L2, L3))`.
    Balanced,
    /// `EML(L0, EML(EML(L1, L2), L3))`.
    RightLeft,
    /// `EML(L0, EML(L1, EML(L2, L3)))`.
    RightRightRight,
}

impl K7Shape {
    pub const ALL: [K7Shape; 5] = [
        K7Shape::LeftLeftLeft,
        K7Shape::LeftRight,
        K7Shape::Balanced,
        K7Shape::RightLeft,
        K7Shape::RightRightRight,
    ];
}

/// Build the canonical form of a K=7 tree with the given shape and four
/// leaves. Delegates to `k5::canonical_eml` for the internal rewrite
/// pipeline.
pub fn build_k7_canon(
    shape: K7Shape,
    l0: LeafKind,
    l1: LeafKind,
    l2: LeafKind,
    l3: LeafKind,
) -> Canon {
    let (a, b, c, d) = (
        leaf_canon(l0),
        leaf_canon(l1),
        leaf_canon(l2),
        leaf_canon(l3),
    );
    match shape {
        K7Shape::LeftLeftLeft => {
            // EML(EML(EML(L0, L1), L2), L3)
            let n1 = canonical_eml(a, b);
            let n2 = canonical_eml(n1, c);
            canonical_eml(n2, d)
        }
        K7Shape::LeftRight => {
            // EML(EML(L0, EML(L1, L2)), L3)
            let n1 = canonical_eml(b, c);
            let n2 = canonical_eml(a, n1);
            canonical_eml(n2, d)
        }
        K7Shape::Balanced => {
            // EML(EML(L0, L1), EML(L2, L3))
            let n1 = canonical_eml(a, b);
            let n2 = canonical_eml(c, d);
            canonical_eml(n1, n2)
        }
        K7Shape::RightLeft => {
            // EML(L0, EML(EML(L1, L2), L3))
            let n1 = canonical_eml(b, c);
            let n2 = canonical_eml(n1, d);
            canonical_eml(a, n2)
        }
        K7Shape::RightRightRight => {
            // EML(L0, EML(L1, EML(L2, L3)))
            let n1 = canonical_eml(c, d);
            let n2 = canonical_eml(b, n1);
            canonical_eml(a, n2)
        }
    }
}

/// Polynomial-hash fingerprint of the canonical form for a K=7 (shape,
/// leaf-assignment) pair.
pub fn canonical_k7_hash(
    shape: K7Shape,
    l0: LeafKind,
    l1: LeafKind,
    l2: LeafKind,
    l3: LeafKind,
) -> u64 {
    build_k7_canon(shape, l0, l1, l2, l3).hash()
}

/// Canonical hash for the reference `ln` tree
/// `(EML (One) (EML (EML (One) (Var 0)) (One)))` (shape 4, [One, One, Var0, One]).
/// Should equal `Canon::Ln(Var0).hash()`.
pub fn target_ln_hash() -> u64 {
    canonical_k7_hash(
        K7Shape::RightLeft,
        LeafKind::One,
        LeafKind::One,
        LeafKind::Var0,
        LeafKind::One,
    )
}

// --- SAT encoding --------------------------------------------------------

/// Result of a K=7 synthesis solve.
#[cfg(feature = "sat")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct K7Solution {
    pub shape: K7Shape,
    pub leaves: [LeafKind; 4],
}

/// Choice literals returned to callers so they can decode the model.
#[cfg(feature = "sat")]
pub struct K7Choice {
    pub shape_choice: [Var; 5],     // one-hot over K7Shape::ALL
    pub leaf_choice: [[Var; 3]; 4], // leaf_choice[pos][leaf_kind_idx]
    pub tree_hash: [Var; HASH_BITS],
}

/// Build the K=7 EML synthesis CNF, mirroring `encode_k5_synthesis` but
/// with a 5-way one-hot shape selector and four leaf positions.
#[cfg(feature = "sat")]
pub fn encode_k7_synthesis(target_hash: u64) -> (SatInstance<BasicVarManager>, K7Choice) {
    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();

    let shape_choice: [Var; 5] = std::array::from_fn(|_| instance.new_var());
    let leaf_choice: [[Var; 3]; 4] =
        std::array::from_fn(|_| std::array::from_fn(|_| instance.new_var()));
    let tree_hash: [Var; HASH_BITS] = std::array::from_fn(|_| instance.new_var());

    // Exactly-one shape.
    instance.add_card_constr(CardConstraint::new_eq(
        shape_choice.iter().map(|v| v.pos_lit()),
        1,
    ));
    // Exactly-one leaf per position.
    for pos in 0..4 {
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

    // For each (shape, l0, l1, l2, l3), pin tree_hash to the canonical
    // form's hash via a 7-literal clause per bit:
    //
    //   (shape_lit ∧ l0_lit ∧ l1_lit ∧ l2_lit ∧ l3_lit) → (hash_var iff target_bit)
    // ≡ ¬shape ∨ ¬l0 ∨ ¬l1 ∨ ¬l2 ∨ ¬l3 ∨ (±hash_var)
    for (s_idx, &shape) in K7Shape::ALL.iter().enumerate() {
        let shape_lit = shape_choice[s_idx].pos_lit();
        for (l0_idx, &l0) in LeafKind::ALL.iter().enumerate() {
            for (l1_idx, &l1) in LeafKind::ALL.iter().enumerate() {
                for (l2_idx, &l2) in LeafKind::ALL.iter().enumerate() {
                    for (l3_idx, &l3) in LeafKind::ALL.iter().enumerate() {
                        let combo_hash = canonical_k7_hash(shape, l0, l1, l2, l3);
                        let l0_lit = leaf_choice[0][l0_idx].pos_lit();
                        let l1_lit = leaf_choice[1][l1_idx].pos_lit();
                        let l2_lit = leaf_choice[2][l2_idx].pos_lit();
                        let l3_lit = leaf_choice[3][l3_idx].pos_lit();
                        for (bit, &hash_var) in tree_hash.iter().enumerate() {
                            let target_bit = (combo_hash >> bit) & 1 == 1;
                            let bit_lit = if target_bit {
                                hash_var.pos_lit()
                            } else {
                                !hash_var.pos_lit()
                            };
                            instance.add_clause(rustsat::clause![
                                !shape_lit, !l0_lit, !l1_lit, !l2_lit, !l3_lit, bit_lit
                            ]);
                        }
                    }
                }
            }
        }
    }

    (
        instance,
        K7Choice {
            shape_choice,
            leaf_choice,
            tree_hash,
        },
    )
}

/// Solve the K=7 synthesis instance for an arbitrary target hash.
#[cfg(feature = "sat")]
pub fn solve_k7_synthesis(target_hash: u64) -> Result<Option<K7Solution>> {
    let (instance, choice) = encode_k7_synthesis(target_hash);

    let cnf = instance.into_cnf().0;
    let mut solver = CaDiCaL::default();
    solver.add_cnf(cnf)?;

    match solver.solve()? {
        SolverResult::Sat => {
            let model = solver.full_solution()?;
            let mut shape = None;
            for (i, &s) in K7Shape::ALL.iter().enumerate() {
                if model[choice.shape_choice[i]] == TernaryVal::True {
                    shape = Some(s);
                    break;
                }
            }
            let shape = shape.ok_or_else(|| anyhow::anyhow!("no shape assigned"))?;
            let mut leaves = [LeafKind::One; 4];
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
            Ok(Some(K7Solution { shape, leaves }))
        }
        SolverResult::Unsat => Ok(None),
        SolverResult::Interrupted => anyhow::bail!("solver returned Interrupted"),
    }
}

/// CNF size for a K=7 instance — independent of the target.
#[cfg(feature = "sat")]
pub fn k7_cnf_stats(target_hash: u64) -> CnfStats {
    let (instance, _) = encode_k7_synthesis(target_hash);
    let n_vars = instance.n_vars();
    let (cnf, _vm) = instance.into_cnf();
    CnfStats {
        n_vars,
        n_clauses: cnf.len(),
        // 1 shape exactly-one + 4 leaf-position exactly-one.
        n_cards: 5,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_reference_tree_canonicalizes_to_ln_var0() {
        // Shape 4 (RightLeft), leaves [One, One, Var0, One] is the
        // reference K=7 ln tree (EML(One, EML(EML(One, Var0), One))).
        let c = build_k7_canon(
            K7Shape::RightLeft,
            LeafKind::One,
            LeafKind::One,
            LeafKind::Var0,
            LeafKind::One,
        );
        assert_eq!(c, Canon::Ln(Box::new(Canon::Var0)));
    }

    #[test]
    fn target_ln_hash_matches_direct() {
        let direct = Canon::Ln(Box::new(Canon::Var0)).hash();
        assert_eq!(target_ln_hash(), direct);
    }
}
