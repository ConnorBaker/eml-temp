//! K=11 EML synthesis SAT encoding.
//!
//! A K=11 EML tree has 5 internal `EML` nodes and 6 leaves. K=11 is the
//! first K-layer at which the `bases/eml/reductions.csv` reference tree
//! uses **two variables** (`Var 0` and `Var 1` in the `sub` target), so
//! this module switches to the 4-element alphabet
//! `LeafKind::ALL_WITH_VAR1 = {One, Var0, Var1, NegInf}`.
//!
//! ## Reference target
//!
//! ```text
//! sub  11
//!   (EML (EML (One) (EML (EML (One) (Var 0)) (One)))
//!        (EML (Var 1) (One)))
//!   → (Sub (Var 0) (Var 1))
//! ```
//!
//! The outer EML has a K=7 left subtree (the `ln` reference shape with
//! leaves [One, One, Var0, One]) and a K=3 right subtree (with leaves
//! [Var1, One]) — split (3, 1) in `(left_internal_count, right_internal_count)`.
//!
//! ## Shape representation
//!
//! With C_5 = 42 shapes a hand-rolled enum is no longer ergonomic. We
//! use a single `u8` shape ID in `[0, 42)` and a **recursive Catalan
//! unranking** in `build_tree_from_id` to turn the ID into a tree. The
//! shape ID is enumerated lexicographically on
//! `(left_internal_count, left_subshape_id, right_subshape_id)`.
//!
//! ## Encoding stats (predicted)
//!
//! * 42 shapes × 4^6 = 172,032 candidates
//! * Implication clauses: 172,032 × 31 = 5,332,992
//! * Plus 31 hash unit clauses + 7 cardinality `Exactly(1)` (1 shape +
//!   6 leaf positions)
//! * `n_vars` ≈ 42 + 6*4 + 31 = 97 base vars (plus cardinality auxiliaries)
//!
//! This is ~50× the K=9 CNF size. CaDiCaL can handle multi-million-clause
//! instances comfortably, but CNF *construction* in Rust may take
//! seconds rather than milliseconds. The implementation streams clauses
//! straight into the `SatInstance` without intermediate allocation.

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

/// Catalan numbers C_0..C_8. C_5 = 42 (K=11), C_6 = 132 (K=13),
/// C_7 = 429 (K=15), C_8 = 1430 (K=17). Consulted by k11/k13/k15
/// during recursive sub-shape unranking; the K=17 entry is used by
/// the `k17_prune_audit` measurement test (no K=17 SAT encoder ships).
pub const CATALAN: [usize; 9] = [1, 1, 2, 5, 14, 42, 132, 429, 1430];

/// Five internal EML nodes → C_5 = 42 shapes.
pub const K11_INTERNAL: usize = 5;
pub const K11_SHAPES: usize = CATALAN[K11_INTERNAL];
pub const K11_LEAVES: usize = K11_INTERNAL + 1;
/// Four-element leaf alphabet used at K=11+ (adds `Var1`).
pub const K11_ALPHABET: usize = LeafKind::ALL_WITH_VAR1.len();

/// Build a canonical AST for a tree with `internal` internal EML nodes
/// and shape ID in `[0, CATALAN[internal])`. Consumes leaves from the
/// front of `leaves` and returns the remainder.
///
/// Shape enumeration is lexicographic on (left_internal_count,
/// left_subshape_id, right_subshape_id). At leaf positions
/// `(internal == 0)` we consume one leaf and return.
///
/// Public so K=13+ modules can reuse the same recursive enumeration.
pub fn build_tree_from_id<'a>(
    internal: usize,
    shape_id: usize,
    leaves: &'a [LeafKind],
) -> (Canon, &'a [LeafKind]) {
    if internal == 0 {
        assert!(!leaves.is_empty(), "ran out of leaves while building tree");
        return (leaf_canon(leaves[0]), &leaves[1..]);
    }
    let mut id = shape_id;
    for left_internal in 0..internal {
        let right_internal = internal - 1 - left_internal;
        let left_count = CATALAN[left_internal];
        let right_count = CATALAN[right_internal];
        let block = left_count * right_count;
        if id < block {
            let left_sub_id = id / right_count;
            let right_sub_id = id % right_count;
            let (left_tree, rest) = build_tree_from_id(left_internal, left_sub_id, leaves);
            let (right_tree, rest2) = build_tree_from_id(right_internal, right_sub_id, rest);
            return (canonical_eml(left_tree, right_tree), rest2);
        }
        id -= block;
    }
    panic!("shape_id {shape_id} out of range for internal={internal}");
}

/// Build the canonical form of a K=11 tree with the given shape ID and
/// six leaves.
pub fn build_k11_canon(shape_id: u8, leaves: [LeafKind; K11_LEAVES]) -> Canon {
    let (tree, rest) = build_tree_from_id(K11_INTERNAL, shape_id as usize, &leaves);
    assert!(rest.is_empty(), "leaves left over after K=11 build");
    tree
}

/// Polynomial hash for a K=11 (shape_id, leaves) combination.
pub fn canonical_k11_hash(shape_id: u8, leaves: [LeafKind; K11_LEAVES]) -> u64 {
    build_k11_canon(shape_id, leaves).hash()
}

/// Compute the shape ID for a (left_internal_count, left_subshape_id,
/// right_subshape_id) tuple in the recursive enumeration.
///
/// Public so K=13+ modules can compute reference shape IDs the same way.
pub fn shape_id_for_split(
    internal: usize,
    left_internal: usize,
    left_sub: usize,
    right_sub: usize,
) -> usize {
    let mut id = 0;
    for li in 0..left_internal {
        let ri = internal - 1 - li;
        id += CATALAN[li] * CATALAN[ri];
    }
    let right_count = CATALAN[internal - 1 - left_internal];
    id + left_sub * right_count + right_sub
}

/// Reference K=11 `sub` target shape ID + leaves.
///
/// The reference tree is `EML(K7_ln_tree, EML(Var1, One))`:
///
/// * Outer split: (left_internal=3, right_internal=1) — K=7 left, K=3 right
/// * Left K=7 subtree: shape "RightLeft" = `EML(L0, EML(EML(L1, L2), L3))`
///   with leaves [One, One, Var0, One]. In the recursive enumeration of
///   K=7 (internal=3): split (0, 2) covers indices [0, 2), so the
///   RightLeft variant (EML(L0, EML(EML(L1, L2), L3))) is split (0, 2)
///   with right_sub_id = left-heavy K=5 = 1 (since K=5 has 2 shapes:
///   sub_id=0 is right-heavy `EML(L0, EML(L1, L2))`, sub_id=1 is
///   left-heavy `EML(EML(L0, L1), L2)`).
/// * Right K=3 subtree: only 1 shape `EML(L4, L5)`, sub_id=0.
pub fn reference_sub_shape_id() -> u8 {
    // Left K=7 sub-shape ID for RightLeft = split (0, 2), right_sub = 1.
    // K=7 (internal=3) split (0, 2): id starts at 0, right_count = C_2 = 2,
    // left_sub = 0, right_sub = 1 → id = 0 + 0*2 + 1 = 1.
    let left_k7_sub_id = shape_id_for_split(3, 0, 0, 1);
    // Right K=3 (internal=1) only has 1 shape, sub_id = 0.
    let right_k3_sub_id = 0;
    // K=11 outer: split (3, 1).
    shape_id_for_split(K11_INTERNAL, 3, left_k7_sub_id, right_k3_sub_id) as u8
}

/// Reference K=11 `sub` target leaves (in tree-traversal order).
pub fn reference_sub_leaves() -> [LeafKind; K11_LEAVES] {
    [
        LeafKind::One,  // L0
        LeafKind::One,  // L1
        LeafKind::Var0, // L2
        LeafKind::One,  // L3
        LeafKind::Var1, // L4
        LeafKind::One,  // L5
    ]
}

/// Target hash for `Sub(Var0, Var1)` — the canonical form of the K=11
/// `sub` reference tree.
pub fn target_sub_hash() -> u64 {
    Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1)).hash()
}

// --- SAT encoding --------------------------------------------------------

/// Result of a K=11 synthesis solve.
#[cfg(feature = "sat")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct K11Solution {
    pub shape_id: u8,
    pub leaves: [LeafKind; K11_LEAVES],
}

/// Choice literals returned so callers can decode the model.
#[cfg(feature = "sat")]
pub struct K11Choice {
    pub shape_choice: [Var; K11_SHAPES],
    pub leaf_choice: [[Var; K11_ALPHABET]; K11_LEAVES],
    pub tree_hash: [Var; HASH_BITS],
}

/// Build the K=11 EML synthesis CNF.
#[cfg(feature = "sat")]
pub fn encode_k11_synthesis(target_hash: u64) -> (SatInstance<BasicVarManager>, K11Choice) {
    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();

    let shape_choice: [Var; K11_SHAPES] = std::array::from_fn(|_| instance.new_var());
    let leaf_choice: [[Var; K11_ALPHABET]; K11_LEAVES] =
        std::array::from_fn(|_| std::array::from_fn(|_| instance.new_var()));
    let tree_hash: [Var; HASH_BITS] = std::array::from_fn(|_| instance.new_var());

    instance.add_card_constr(CardConstraint::new_eq(
        shape_choice.iter().map(|v| v.pos_lit()),
        1,
    ));
    for pos in 0..K11_LEAVES {
        instance.add_card_constr(CardConstraint::new_eq(
            leaf_choice[pos].iter().map(|v| v.pos_lit()),
            1,
        ));
    }

    // Pin tree_hash to target.
    for (bit, var) in tree_hash.iter().enumerate() {
        let lit = if (target_hash >> bit) & 1 == 1 {
            var.pos_lit()
        } else {
            !var.pos_lit()
        };
        instance.add_unit(lit);
    }

    // 42 × 4^6 = 172,032 (shape, leaves) combinations × 31 bits each.
    let mut leaves = [LeafKind::One; K11_LEAVES];
    for s_idx in 0..K11_SHAPES {
        let shape_lit = shape_choice[s_idx].pos_lit();
        // Iterate all leaf assignments via odometer counter.
        let mut counter: usize = 0;
        loop {
            // Decode counter into leaves.
            let mut t = counter;
            for pos in 0..K11_LEAVES {
                leaves[pos] = LeafKind::ALL_WITH_VAR1[t % K11_ALPHABET];
                t /= K11_ALPHABET;
            }
            let combo_hash = canonical_k11_hash(s_idx as u8, leaves);
            // Build the choice-conjunction literals.
            let mut leaf_lits = [shape_lit.var().pos_lit(); K11_LEAVES + 1];
            leaf_lits[0] = shape_lit;
            for pos in 0..K11_LEAVES {
                let li = LeafKind::ALL_WITH_VAR1
                    .iter()
                    .position(|&k| k == leaves[pos])
                    .unwrap();
                leaf_lits[pos + 1] = leaf_choice[pos][li].pos_lit();
            }
            for (bit, &hash_var) in tree_hash.iter().enumerate() {
                let target_bit = (combo_hash >> bit) & 1 == 1;
                let bit_lit = if target_bit {
                    hash_var.pos_lit()
                } else {
                    !hash_var.pos_lit()
                };
                // (shape ∧ l0 ∧ l1 ∧ ... ∧ l5) → (±hash_var)
                // ≡ ¬shape ∨ ¬l0 ∨ ... ∨ ¬l5 ∨ ±hash_var
                instance.add_clause(rustsat::clause![
                    !leaf_lits[0],
                    !leaf_lits[1],
                    !leaf_lits[2],
                    !leaf_lits[3],
                    !leaf_lits[4],
                    !leaf_lits[5],
                    !leaf_lits[6],
                    bit_lit
                ]);
            }
            counter += 1;
            if counter == K11_ALPHABET.pow(K11_LEAVES as u32) {
                break;
            }
        }
    }

    (
        instance,
        K11Choice {
            shape_choice,
            leaf_choice,
            tree_hash,
        },
    )
}

/// Solve the K=11 synthesis instance for an arbitrary target hash.
#[cfg(feature = "sat")]
pub fn solve_k11_synthesis(target_hash: u64) -> Result<Option<K11Solution>> {
    let (instance, choice) = encode_k11_synthesis(target_hash);

    let cnf = instance.into_cnf().0;
    let mut solver = CaDiCaL::default();
    solver.add_cnf(cnf)?;

    match solver.solve()? {
        SolverResult::Sat => {
            let model = solver.full_solution()?;
            let mut shape_id = None;
            for i in 0..K11_SHAPES {
                if model[choice.shape_choice[i]] == TernaryVal::True {
                    shape_id = Some(i as u8);
                    break;
                }
            }
            let shape_id = shape_id.ok_or_else(|| anyhow::anyhow!("no shape assigned"))?;
            let mut leaves = [LeafKind::One; K11_LEAVES];
            for pos in 0..K11_LEAVES {
                let mut found = None;
                for (i, &kind) in LeafKind::ALL_WITH_VAR1.iter().enumerate() {
                    if model[choice.leaf_choice[pos][i]] == TernaryVal::True {
                        found = Some(kind);
                        break;
                    }
                }
                leaves[pos] =
                    found.ok_or_else(|| anyhow::anyhow!("no leaf assigned at position {pos}"))?;
            }
            Ok(Some(K11Solution { shape_id, leaves }))
        }
        SolverResult::Unsat => Ok(None),
        SolverResult::Interrupted => anyhow::bail!("solver returned Interrupted"),
    }
}

/// CNF size for a K=11 instance — independent of the target.
#[cfg(feature = "sat")]
pub fn k11_cnf_stats(target_hash: u64) -> CnfStats {
    let (instance, _) = encode_k11_synthesis(target_hash);
    let n_vars = instance.n_vars();
    let (cnf, _vm) = instance.into_cnf();
    CnfStats {
        n_vars,
        n_clauses: cnf.len(),
        n_cards: 1 + K11_LEAVES, // 1 shape exactly-one + 6 leaf-position exactly-one
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalan_table_correct() {
        assert_eq!(CATALAN, [1, 1, 2, 5, 14, 42, 132, 429, 1430]);
    }

    #[test]
    fn reference_sub_tree_canonicalizes_to_sub_var0_var1() {
        let c = build_k11_canon(reference_sub_shape_id(), reference_sub_leaves());
        assert_eq!(
            c,
            Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            "K=11 sub reference tree must canonicalize to Sub(Var0, Var1); got {c:?}"
        );
    }

    #[test]
    fn target_sub_hash_matches_direct() {
        let direct = Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1)).hash();
        assert_eq!(target_sub_hash(), direct);
    }
}
