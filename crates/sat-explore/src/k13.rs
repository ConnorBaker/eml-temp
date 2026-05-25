//! K=13 EML synthesis SAT encoding.
//!
//! A K=13 EML tree has 6 internal `EML` nodes (C_6 = 132 Catalan shapes)
//! and 7 leaves drawn from the 4-element alphabet `LeafKind::ALL_WITH_VAR1`.
//!
//! ## No reference target
//!
//! `bases/eml/reductions.csv` has **no K=13 entry**. The K-resolved
//! column jumps from K=11 (sub) to K=15 (add) — K=13 is a "gap" K-layer
//! similar to K=9. Validation is therefore by sample round-trip:
//! pick a structurally-rich K=13 tree, compute its canonical hash, ask
//! SAT to find any K=13 tree with that hash, confirm the returned tree
//! canonicalizes to the same `Canon` AST as the seed.
//!
//! ## Encoding stats (predicted)
//!
//! * 132 shapes × 4^7 leaves = 2,162,688 candidates
//! * Implication clauses: 2,162,688 × 31 = 67,043,328 (~67M)
//! * 1 shape exactly-one + 7 leaf-position exactly-one = 8 cardinality
//! * `n_vars` ≈ 132 + 7*4 + 31 = 191 base vars (plus cardinality auxiliaries)
//!
//! This is ~13× the K=11 CNF size. Memory budget: ~32 bytes/clause ×
//! 67M ≈ 2 GB. CNF construction in Rust is the rate-limiting cost
//! before CaDiCaL kicks in; expect a 10–15 minute end-to-end wall-clock.
//!
//! ## Why no full enumeration sweep
//!
//! Unlike k9, this module deliberately **does not** enumerate every
//! K=13 canonical hash for the test. Computing 2.16M canonical hashes
//! by recursive `canonical_eml` takes minutes by itself, on top of the
//! SAT solve. The collapse-ratio measurement can be re-run as a
//! standalone benchmark when needed; the integration test sticks to a
//! single SAT probe.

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
use crate::k5::Canon;
use crate::k11::{CATALAN, build_tree_from_id};
#[cfg(feature = "sat")]
use crate::{CnfStats, HASH_BITS};

/// Six internal EML nodes → C_6 = 132 shapes.
pub const K13_INTERNAL: usize = 6;
pub const K13_SHAPES: usize = CATALAN[K13_INTERNAL];
pub const K13_LEAVES: usize = K13_INTERNAL + 1;
pub const K13_ALPHABET: usize = LeafKind::ALL_WITH_VAR1.len();

/// Build the canonical form of a K=13 tree with the given shape ID and
/// seven leaves.
pub fn build_k13_canon(shape_id: u16, leaves: [LeafKind; K13_LEAVES]) -> Canon {
    let (tree, rest) = build_tree_from_id(K13_INTERNAL, shape_id as usize, &leaves);
    assert!(rest.is_empty(), "leaves left over after K=13 build");
    tree
}

/// Polynomial hash for a K=13 (shape_id, leaves) combination.
pub fn canonical_k13_hash(shape_id: u16, leaves: [LeafKind; K13_LEAVES]) -> u64 {
    build_k13_canon(shape_id, leaves).hash()
}

// --- SAT encoding --------------------------------------------------------

/// Result of a K=13 synthesis solve.
#[cfg(feature = "sat")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct K13Solution {
    pub shape_id: u16,
    pub leaves: [LeafKind; K13_LEAVES],
}

/// Choice literals returned so callers can decode the model.
#[cfg(feature = "sat")]
pub struct K13Choice {
    pub shape_choice: [Var; K13_SHAPES],
    pub leaf_choice: [[Var; K13_ALPHABET]; K13_LEAVES],
    pub tree_hash: [Var; HASH_BITS],
}

/// Build the K=13 EML synthesis CNF.
#[cfg(feature = "sat")]
pub fn encode_k13_synthesis(target_hash: u64) -> (SatInstance<BasicVarManager>, K13Choice) {
    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();

    let shape_choice: [Var; K13_SHAPES] = std::array::from_fn(|_| instance.new_var());
    let leaf_choice: [[Var; K13_ALPHABET]; K13_LEAVES] =
        std::array::from_fn(|_| std::array::from_fn(|_| instance.new_var()));
    let tree_hash: [Var; HASH_BITS] = std::array::from_fn(|_| instance.new_var());

    instance.add_card_constr(CardConstraint::new_eq(
        shape_choice.iter().map(|v| v.pos_lit()),
        1,
    ));
    for pos in 0..K13_LEAVES {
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

    // 132 × 4^7 = 2,162,688 (shape, leaves) combinations × 31 bits each.
    // Stream clauses via odometer leaf iteration to avoid 7-level nesting.
    let combos_per_shape = K13_ALPHABET.pow(K13_LEAVES as u32);
    let mut leaves = [LeafKind::One; K13_LEAVES];
    for s_idx in 0..K13_SHAPES {
        let shape_lit = shape_choice[s_idx].pos_lit();
        for counter in 0..combos_per_shape {
            let mut t = counter;
            for pos in 0..K13_LEAVES {
                leaves[pos] = LeafKind::ALL_WITH_VAR1[t % K13_ALPHABET];
                t /= K13_ALPHABET;
            }
            let combo_hash = canonical_k13_hash(s_idx as u16, leaves);
            // Build leaf choice literals.
            let mut leaf_lits = [shape_lit; K13_LEAVES];
            for pos in 0..K13_LEAVES {
                let li = LeafKind::ALL_WITH_VAR1
                    .iter()
                    .position(|&k| k == leaves[pos])
                    .unwrap();
                leaf_lits[pos] = leaf_choice[pos][li].pos_lit();
            }
            for (bit, &hash_var) in tree_hash.iter().enumerate() {
                let target_bit = (combo_hash >> bit) & 1 == 1;
                let bit_lit = if target_bit {
                    hash_var.pos_lit()
                } else {
                    !hash_var.pos_lit()
                };
                // 9-literal clause: ¬shape ∨ ¬l0 ∨ ... ∨ ¬l6 ∨ ±hash_var
                instance.add_clause(rustsat::clause![
                    !shape_lit,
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
        }
    }

    (
        instance,
        K13Choice {
            shape_choice,
            leaf_choice,
            tree_hash,
        },
    )
}

/// Build a shape-pinned K=13 CNF: omits implication clauses for shapes
/// other than `shape_id`, drops the shape `Exactly(1)` cardinality.
///
/// Round-13 item 6: per-shape parallel SAT. The unmodified
/// `encode_k13_synthesis` builds 67M clauses across 132 shapes; this
/// builds 1/132 of them (507,904 implication clauses) for a single
/// shape, enabling rayon-parallel search across shapes.
#[cfg(feature = "sat")]
pub fn encode_k13_for_shape(
    shape_id: u16,
    target_hash: u64,
) -> (SatInstance<BasicVarManager>, K13Choice) {
    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();

    let shape_choice: [Var; K13_SHAPES] = std::array::from_fn(|_| instance.new_var());
    let leaf_choice: [[Var; K13_ALPHABET]; K13_LEAVES] =
        std::array::from_fn(|_| std::array::from_fn(|_| instance.new_var()));
    let tree_hash: [Var; HASH_BITS] = std::array::from_fn(|_| instance.new_var());

    // Pin shape via unit clauses (no cardinality constraint needed since
    // we're only generating clauses for one shape; the other shape vars
    // are unconstrained but unused).
    instance.add_unit(shape_choice[shape_id as usize].pos_lit());

    for pos in 0..K13_LEAVES {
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

    // Only the implication clauses for this shape. Same per-leaf
    // odometer pattern as `encode_k13_synthesis`.
    let combos_per_shape = K13_ALPHABET.pow(K13_LEAVES as u32);
    let mut leaves = [LeafKind::One; K13_LEAVES];
    let s_idx = shape_id as usize;
    let shape_lit = shape_choice[s_idx].pos_lit();
    for counter in 0..combos_per_shape {
        let mut t = counter;
        for pos in 0..K13_LEAVES {
            leaves[pos] = LeafKind::ALL_WITH_VAR1[t % K13_ALPHABET];
            t /= K13_ALPHABET;
        }
        let combo_hash = canonical_k13_hash(s_idx as u16, leaves);
        let mut leaf_lits = [shape_lit; K13_LEAVES];
        for pos in 0..K13_LEAVES {
            let li = LeafKind::ALL_WITH_VAR1
                .iter()
                .position(|&k| k == leaves[pos])
                .unwrap();
            leaf_lits[pos] = leaf_choice[pos][li].pos_lit();
        }
        for (bit, &hash_var) in tree_hash.iter().enumerate() {
            let target_bit = (combo_hash >> bit) & 1 == 1;
            let bit_lit = if target_bit {
                hash_var.pos_lit()
            } else {
                !hash_var.pos_lit()
            };
            instance.add_clause(rustsat::clause![
                !shape_lit,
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
    }

    (
        instance,
        K13Choice {
            shape_choice,
            leaf_choice,
            tree_hash,
        },
    )
}

/// Solve the K=13 synthesis instance for an arbitrary target hash.
#[cfg(feature = "sat")]
pub fn solve_k13_synthesis(target_hash: u64) -> Result<Option<K13Solution>> {
    let (instance, choice) = encode_k13_synthesis(target_hash);

    let cnf = instance.into_cnf().0;
    let mut solver = CaDiCaL::default();
    solver.add_cnf(cnf)?;

    match solver.solve()? {
        SolverResult::Sat => {
            let model = solver.full_solution()?;
            let mut shape_id = None;
            for i in 0..K13_SHAPES {
                if model[choice.shape_choice[i]] == TernaryVal::True {
                    shape_id = Some(i as u16);
                    break;
                }
            }
            let shape_id = shape_id.ok_or_else(|| anyhow::anyhow!("no shape assigned"))?;
            let mut leaves = [LeafKind::One; K13_LEAVES];
            for pos in 0..K13_LEAVES {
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
            Ok(Some(K13Solution { shape_id, leaves }))
        }
        SolverResult::Unsat => Ok(None),
        SolverResult::Interrupted => anyhow::bail!("solver returned Interrupted"),
    }
}

/// CNF size for a K=13 instance — independent of the target.
#[cfg(feature = "sat")]
pub fn k13_cnf_stats(target_hash: u64) -> CnfStats {
    let (instance, _) = encode_k13_synthesis(target_hash);
    let n_vars = instance.n_vars();
    let (cnf, _vm) = instance.into_cnf();
    CnfStats {
        n_vars,
        n_clauses: cnf.len(),
        n_cards: 1 + K13_LEAVES,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_count_matches_catalan_table() {
        assert_eq!(K13_SHAPES, 132);
        assert_eq!(K13_LEAVES, 7);
    }

    #[test]
    fn sample_tree_builds_and_hashes() {
        // Pick a structurally-rich K=13 tree and verify build_k13_canon
        // doesn't panic for shape_id 0 + alternating leaves.
        let leaves = [
            LeafKind::One,
            LeafKind::Var0,
            LeafKind::One,
            LeafKind::Var1,
            LeafKind::One,
            LeafKind::Var0,
            LeafKind::One,
        ];
        let c = build_k13_canon(0, leaves);
        let h = c.hash();
        assert!(h < crate::POLY_MOD, "hash {h} out of range");
    }
}
