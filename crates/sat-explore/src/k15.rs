//! K=15 EML synthesis SAT encoding.
//!
//! Round-13 item 8: the first reductions.csv reference target since
//! K=11 is `add` at K=15 (`Add(Var0, Var1)`). Per round-12 §12.4,
//! K=15 case-split is the load-bearing measurement to confirm or
//! refute the round-9 §9.1 "K=15 cliff requires CNF arithmetic"
//! projection.
//!
//! K=15 has 7 internal EML nodes (C_7 = 429 Catalan shapes) and
//! 8 leaves from the 4-element alphabet `LeafKind::ALL_WITH_VAR1`.
//!
//! ## Reference target
//!
//! From `bases/eml/reductions.csv:6`:
//!
//! ```text
//! add  15
//!   (EML (EML (One) (EML (EML (One) (Var 0)) (One)))
//!        (EML (EML (NegInf) (EML (Var 1) (One))) (One)))
//!   → (Sub (Var 0) (Sub (Log (One)) (Var 1)))
//!   → (Add (Var 0) (Var 1))  [via SubXSubZeroY rule]
//! ```
//!
//! Outer EML has K=7 left + K=7 right = K=15. The left subtree is
//! the K=7 `ln` shape; the right subtree is also a K=7 shape with
//! NegInf at L4.
//!
//! ## Encoding stats (predicted)
//!
//! * 429 shapes × 4^8 = 28,114,944 candidates
//! * Implication clauses: 28,114,944 × 31 = 871,563,264 (~870M)
//! * Plus 31 hash unit clauses + 9 cardinality `Exactly(1)`
//! * `n_vars` ≈ 429 + 8*4 + 31 = 492 base vars
//!
//! Memory: ~870M clauses × ~32 B/clause ≈ 28 GB CNF storage (within
//! 94 GB host envelope but no longer trivial). PROJECTED 1–10 minute
//! CNF construction at K=13's ~10× per-K rate.

use std::collections::HashMap;
use std::sync::OnceLock;

#[cfg(feature = "sat")]
use anyhow::Result;
#[cfg(feature = "sat")]
use rustsat::instances::{BasicVarManager, SatInstance};
#[cfg(feature = "sat")]
use rustsat::solvers::{Solve, SolverResult};
#[cfg(feature = "sat")]
use rustsat::types::constraints::CardConstraint;
#[cfg(feature = "sat")]
use rustsat::types::{Cl, Lit, TernaryVal, Var};
#[cfg(feature = "sat")]
use rustsat_cadical::CaDiCaL;

use crate::LeafKind;
use crate::k5::{Canon, canonical_eml, leaf_canon};
use crate::k11::{CATALAN, build_tree_from_id, shape_id_for_split};
#[cfg(feature = "sat")]
use crate::{CnfStats, HASH_BITS};

/// Seven internal EML nodes → C_7 = 429 shapes.
pub const K15_INTERNAL: usize = 7;
pub const K15_SHAPES: usize = CATALAN[K15_INTERNAL];
pub const K15_LEAVES: usize = K15_INTERNAL + 1;
pub const K15_ALPHABET: usize = LeafKind::ALL_WITH_VAR1.len();

/// Build the canonical form of a K=15 tree.
pub fn build_k15_canon(shape_id: u16, leaves: [LeafKind; K15_LEAVES]) -> Canon {
    let (tree, rest) = build_tree_from_id(K15_INTERNAL, shape_id as usize, &leaves);
    assert!(rest.is_empty(), "leaves left over after K=15 build");
    tree
}

pub fn canonical_k15_hash(shape_id: u16, leaves: [LeafKind; K15_LEAVES]) -> u64 {
    build_k15_canon(shape_id, leaves).hash()
}

/// Reference K=15 `add` target shape ID.
///
/// The reference tree is `EML(K7_ln_tree, K7_neg_inv_tree)` where the
/// right subtree is `EML(EML(NegInf, EML(Var1, One)), One)` — a
/// shape (2, 0) K=7 form.
///
/// Outer K=15 split (3, 3): left K=7 ID = K=7 RightLeft = sub_id 1
/// (per `reference_sub_shape_id()` derivation in k11.rs).
/// Right K=7 subshape: `EML(EML(L4, EML(L5, L6)), L7)` = split (2, 0)
/// in K=7. K=7 splits: (0,2), (1,1), (2,0). The K=7 (2,0) block starts
/// at id 3 (after 2 + 1) and has size 2 (C_2 × C_0 = 2 × 1). Within
/// the block, left K=5 sub_id 0 = right-heavy `EML(L0, EML(L1, L2))`
/// for the right-K=7's left sub-tree. So K=7 right sub_id = 3 + 0*1 = 3.
pub fn reference_add_shape_id() -> u16 {
    // Left K=7 sub_id: RightLeft = 1.
    let left_k7_sub_id = shape_id_for_split(3, 0, 0, 1);
    // Right K=7 sub_id: split (2, 0), left K=5 right-heavy (sub_id 0).
    let right_k7_sub_id = shape_id_for_split(3, 2, 0, 0);
    // K=15 outer: split (3, 3).
    shape_id_for_split(K15_INTERNAL, 3, left_k7_sub_id, right_k7_sub_id) as u16
}

/// Reference K=15 `add` target leaves (tree-traversal order).
pub fn reference_add_leaves() -> [LeafKind; K15_LEAVES] {
    [
        LeafKind::One,    // L0 (left K=7's first leaf)
        LeafKind::One,    // L1
        LeafKind::Var0,   // L2
        LeafKind::One,    // L3
        LeafKind::NegInf, // L4 (right K=7's first leaf)
        LeafKind::Var1,   // L5
        LeafKind::One,    // L6
        LeafKind::One,    // L7
    ]
}

/// Target hash for `Add(Var0, Var1)` — the canonical form of the K=15
/// `add` reference tree after `SubXSubZeroY` collapse.
pub fn target_add_hash() -> u64 {
    Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1)).hash()
}

// --- SAT encoding --------------------------------------------------------

#[cfg(feature = "sat")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct K15Solution {
    pub shape_id: u16,
    pub leaves: [LeafKind; K15_LEAVES],
}

#[cfg(feature = "sat")]
pub struct K15Choice {
    pub shape_choice: [Var; K15_SHAPES],
    pub leaf_choice: [[Var; K15_ALPHABET]; K15_LEAVES],
    pub tree_hash: [Var; HASH_BITS],
}

#[cfg(feature = "sat")]
pub fn encode_k15_synthesis(target_hash: u64) -> (SatInstance<BasicVarManager>, K15Choice) {
    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();

    let shape_choice: [Var; K15_SHAPES] = std::array::from_fn(|_| instance.new_var());
    let leaf_choice: [[Var; K15_ALPHABET]; K15_LEAVES] =
        std::array::from_fn(|_| std::array::from_fn(|_| instance.new_var()));
    let tree_hash: [Var; HASH_BITS] = std::array::from_fn(|_| instance.new_var());

    instance.add_card_constr(CardConstraint::new_eq(
        shape_choice.iter().map(|v| v.pos_lit()),
        1,
    ));
    for pos in 0..K15_LEAVES {
        instance.add_card_constr(CardConstraint::new_eq(
            leaf_choice[pos].iter().map(|v| v.pos_lit()),
            1,
        ));
    }

    for (bit, var) in tree_hash.iter().enumerate() {
        let lit = if (target_hash >> bit) & 1 == 1 {
            var.pos_lit()
        } else {
            !var.pos_lit()
        };
        instance.add_unit(lit);
    }

    let combos_per_shape = K15_ALPHABET.pow(K15_LEAVES as u32);
    let mut leaves = [LeafKind::One; K15_LEAVES];
    for s_idx in 0..K15_SHAPES {
        let shape_lit = shape_choice[s_idx].pos_lit();
        for counter in 0..combos_per_shape {
            let mut t = counter;
            for pos in 0..K15_LEAVES {
                leaves[pos] = LeafKind::ALL_WITH_VAR1[t % K15_ALPHABET];
                t /= K15_ALPHABET;
            }
            let combo_hash = canonical_k15_hash(s_idx as u16, leaves);
            let mut leaf_lits = [shape_lit; K15_LEAVES];
            for pos in 0..K15_LEAVES {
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
                // 10-literal clause: ¬shape ∨ ¬l0 ∨ ... ∨ ¬l7 ∨ ±hash_var
                instance.add_clause(rustsat::clause![
                    !shape_lit,
                    !leaf_lits[0],
                    !leaf_lits[1],
                    !leaf_lits[2],
                    !leaf_lits[3],
                    !leaf_lits[4],
                    !leaf_lits[5],
                    !leaf_lits[6],
                    !leaf_lits[7],
                    bit_lit
                ]);
            }
        }
    }

    (
        instance,
        K15Choice {
            shape_choice,
            leaf_choice,
            tree_hash,
        },
    )
}

/// Build the SAT instance pinned to a single shape ID — only emits
/// the 4^8 × 31 = 2,031,616 implication clauses for that shape, plus
/// the 8 leaf Exactly-1 cardinality constraints and the 31 hash unit
/// clauses pinning `tree_hash` to `target_hash`. Mirrors
/// `encode_k13_for_shape` so the per-shape parallel pattern from
/// round-13 §13.6 extends cleanly to K=15.
///
/// Round-13 monolithic OOM postmortem: building all 429 shapes' worth
/// of clauses (~871M) inside a single `SatInstance` peaked at ~68 GB,
/// and the subsequent re-encode in `solve_k15_synthesis` blew past
/// the 121 GB host envelope. Per-shape encoding caps memory at
/// ~250 MB/thread.
#[cfg(feature = "sat")]
pub fn encode_k15_for_shape(
    shape_id: u16,
    target_hash: u64,
) -> (SatInstance<BasicVarManager>, K15Choice) {
    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();

    let shape_choice: [Var; K15_SHAPES] = std::array::from_fn(|_| instance.new_var());
    let leaf_choice: [[Var; K15_ALPHABET]; K15_LEAVES] =
        std::array::from_fn(|_| std::array::from_fn(|_| instance.new_var()));
    let tree_hash: [Var; HASH_BITS] = std::array::from_fn(|_| instance.new_var());

    // Pin shape via unit clause; other shape vars left unconstrained.
    instance.add_unit(shape_choice[shape_id as usize].pos_lit());

    for pos in 0..K15_LEAVES {
        instance.add_card_constr(CardConstraint::new_eq(
            leaf_choice[pos].iter().map(|v| v.pos_lit()),
            1,
        ));
    }

    for (bit, var) in tree_hash.iter().enumerate() {
        let lit = if (target_hash >> bit) & 1 == 1 {
            var.pos_lit()
        } else {
            !var.pos_lit()
        };
        instance.add_unit(lit);
    }

    let combos_per_shape = K15_ALPHABET.pow(K15_LEAVES as u32);
    let mut leaves = [LeafKind::One; K15_LEAVES];
    let s_idx = shape_id as usize;
    let shape_lit = shape_choice[s_idx].pos_lit();
    for counter in 0..combos_per_shape {
        let mut t = counter;
        for pos in 0..K15_LEAVES {
            leaves[pos] = LeafKind::ALL_WITH_VAR1[t % K15_ALPHABET];
            t /= K15_ALPHABET;
        }
        let combo_hash = canonical_k15_hash(s_idx as u16, leaves);
        let mut leaf_lits = [shape_lit; K15_LEAVES];
        for pos in 0..K15_LEAVES {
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
                !leaf_lits[7],
                bit_lit
            ]);
        }
    }

    (
        instance,
        K15Choice {
            shape_choice,
            leaf_choice,
            tree_hash,
        },
    )
}

// --- Items 8 + 31: subtree K-minimality + root-Undef prune ----------------
//
// Round-14 §13.11.17 verdict: subtree-K-minimality (Item 8) and
// root-Undef (Item 31) together filter ~94-100% of the 4^8 = 65,536
// combinations per shape at K=15.
//
// **Soundness.** Both filters assume `target` is K-minimal at K=15 (i.e.
// every K' < 15 is UNSAT for this target). Under that precondition:
//
// * If a proper subtree S has canonical form that first appears at
//   some K' < |S|, we could replace S with the syntactically smaller
//   K'-tree carrying the same canon, yielding a K<15 tree still
//   canonicalizing to `target` — contradiction. So every valid K=15
//   solution has all subtrees K-minimal at their slot K.
// * If the root canonicalizes to `Undef`, the combo cannot match any
//   non-Undef target.
//
// For the K=15-add target this precondition is established by the
// |R_k|/|M_k| inventory at K=11 (Sub(Var0,Var1) appears but Add(...)
// does not) and the K=13 round-trip.
//
// **Encoding shape.** Instead of emitting 31 implication clauses per
// (shape, leaves) combo, we emit:
// - One 9-literal **blocking clause** `!shape ∨ !l0..!l7` for any
//   combo that is filterable (non-K-min subtree, root Undef, or
//   simply non-matching canon).
// - **Nothing** for combos whose root canon equals `target` and whose
//   subtrees are all K-minimal. The 31 hash-bit unit clauses already
//   pin `tree_hash = target_hash`, so the solver finds the model by
//   choosing this combo's shape + leaves directly.

static CANON_SIZE_CLASS: OnceLock<HashMap<Canon, usize>> = OnceLock::new();
static CANON_SIZE_CLASS_THROUGH_K15: OnceLock<HashMap<Canon, usize>> = OnceLock::new();
static CANON_SIZE_CLASS_THROUGH_K17: OnceLock<HashMap<Canon, usize>> = OnceLock::new();

fn build_canon_size_class(ks: &[usize]) -> HashMap<Canon, usize> {
    let alpha = &LeafKind::ALL_WITH_VAR1;
    let alpha_len = alpha.len();
    let mut map: HashMap<Canon, usize> = HashMap::new();
    for &k in ks {
        let internal = (k - 1) / 2;
        let shapes = CATALAN[internal];
        let leaves_n = internal + 1;
        let combos = alpha_len.pow(leaves_n as u32);
        let mut leaf_seq = vec![LeafKind::One; leaves_n];
        for s_idx in 0..shapes {
            for counter in 0..combos {
                let mut t = counter;
                for pos in 0..leaves_n {
                    leaf_seq[pos] = alpha[t % alpha_len];
                    t /= alpha_len;
                }
                let (canon, rest) = build_tree_from_id(internal, s_idx, &leaf_seq);
                debug_assert!(rest.is_empty());
                map.entry(canon).or_insert(k);
            }
        }
    }
    map
}

/// Enumerate a single K layer in parallel, returning the union
/// across shapes as a fresh `HashMap<Canon, usize>` keyed on `k`.
/// Each rayon task owns its own per-shape `HashMap` and they're
/// merged in a tree-reduce — no shared mutable state during the
/// hot loop.
///
/// Used by `build_canon_size_class_parallel` to keep the K=17
/// layer (1430 shapes × 4^9 ≈ 375 M combos) within ~30–60 s of
/// wall-clock on the i9-13900K target. Sequential equivalent
/// would be ~6–7 minutes.
fn build_layer_parallel(k: usize) -> HashMap<Canon, usize> {
    use rayon::prelude::*;

    let alpha = &LeafKind::ALL_WITH_VAR1;
    let alpha_len = alpha.len();
    let internal = (k - 1) / 2;
    let shapes = CATALAN[internal];
    let leaves_n = internal + 1;
    let combos = alpha_len.pow(leaves_n as u32);

    (0..shapes)
        .into_par_iter()
        .fold(
            || HashMap::<Canon, usize>::new(),
            |mut acc, s_idx| {
                let mut leaf_seq = vec![LeafKind::One; leaves_n];
                for counter in 0..combos {
                    let mut t = counter;
                    for pos in 0..leaves_n {
                        leaf_seq[pos] = alpha[t % alpha_len];
                        t /= alpha_len;
                    }
                    let (canon, rest) = build_tree_from_id(internal, s_idx, &leaf_seq);
                    debug_assert!(rest.is_empty());
                    acc.entry(canon).or_insert(k);
                }
                acc
            },
        )
        .reduce(
            || HashMap::<Canon, usize>::new(),
            |mut a, b| {
                // Smaller map drains into the larger one to minimise
                // hashing work.
                let (mut keep, drain) = if a.len() >= b.len() { (a, b) } else { (b, a) };
                for (canon, kk) in drain {
                    keep.entry(canon).or_insert(kk);
                }
                a = keep;
                a
            },
        )
}

/// Parallel variant of `build_canon_size_class`: each K layer is
/// enumerated with rayon's shape-parallel fold/reduce. Earlier
/// layers' canons take precedence (so a canon first reachable at
/// K=11 keeps `k = 11` even when it also appears at K=13).
fn build_canon_size_class_parallel(ks: &[usize]) -> HashMap<Canon, usize> {
    let mut map: HashMap<Canon, usize> = HashMap::new();
    for &k in ks {
        let layer = build_layer_parallel(k);
        for (canon, kk) in layer {
            map.entry(canon).or_insert(kk);
        }
    }
    map
}

/// Lazy-built map: canonical form → smallest K at which it first
/// appears (K ∈ {1, 3, 5, 7, 9, 11, 13}).
///
/// First call enumerates ~2.5M combos (K=13 dominates) in ~3-4 s on
/// the i9-13900K target. Subsequent calls are HashMap lookups.
pub fn canon_size_class() -> &'static HashMap<Canon, usize> {
    CANON_SIZE_CLASS.get_or_init(|| build_canon_size_class(&[1usize, 3, 5, 7, 9, 11, 13]))
}

/// Lazy-built map: canonical form → smallest K at which it first
/// appears (K ∈ {1, 3, 5, 7, 9, 11, 13, 15}). Used by the K=17 prune
/// audit (`tests/k17_prune_audit.rs`) since proper subtrees of a K=17
/// tree can be K-minimal at K=15.
///
/// First call dominates on the K=15 layer (429 shapes × 4^8 ≈ 28 M
/// combos). On the i9-13900K target this takes ~30-60 s and peaks at
/// ~1-2 GB of HashMap memory. Subsequent calls return the cached map.
/// Kept as a separate `OnceLock` so existing K=15 code paths still
/// pay only the cheaper K≤13 build.
pub fn canon_size_class_through_k15() -> &'static HashMap<Canon, usize> {
    CANON_SIZE_CLASS_THROUGH_K15
        .get_or_init(|| build_canon_size_class(&[1usize, 3, 5, 7, 9, 11, 13, 15]))
}

/// Lazy-built map: canonical form → smallest K at which it first
/// appears (K ∈ {1, 3, 5, 7, 9, 11, 13, 15, 17}). Used by narrowing
/// tests with `K_target ≥ 17` that need to look up sub-canon
/// K-minimality at K=15 *or* K=17 (e.g. the K=17 Mul case-split where
/// the outer Sub admits both K=15 and K=17 immediate subtrees).
///
/// MEASURED 2026-05-24, i9-13900K (32 threads), via
/// `canon_size_class_k17_build`:
///
/// * Wall-clock: 338 s (~5.6 min) including all K∈{1..17} layers.
/// * Peak RSS: 91 GB (on the 94 GB host envelope).
/// * Total entries: 112,796,841 (canons across K∈{1..17}).
/// * K=17 layer alone: 103,019,380 first-at-K=17 canons.
///
/// The K=17 layer count is +12.7% over the GPU `|R_17|` anchor
/// (9.14×10⁷ from CLAUDE.md "Cross-doc consistency anchors") because
/// SAT-explore's `Canon` mirrors ONLY `kernel-faithful` rules whereas
/// the GPU image runs `kernel-faithful` + `kernel-approximate`; the
/// approximate rules' merges don't fire here, so more canons survive
/// as distinct.
///
/// Kept as a separate `OnceLock` so existing K≤15 code paths still
/// pay only the cheaper K≤15 build (~30–60 s, ~1–2 GB).
///
/// Note: the parallel builder
/// (`build_canon_size_class_parallel`) is only used by this entry
/// point; `canon_size_class` and `canon_size_class_through_k15`
/// keep their sequential builders to avoid perturbing their already-
/// measured first-build timings. New callers that don't already
/// cache one of the smaller variants and need K=17 should call this
/// one directly — it includes all the lower layers.
pub fn canon_size_class_through_k17() -> &'static HashMap<Canon, usize> {
    CANON_SIZE_CLASS_THROUGH_K17
        .get_or_init(|| build_canon_size_class_parallel(&[1usize, 3, 5, 7, 9, 11, 13, 15, 17]))
}

/// Recursive K-agnostic tree build that ALSO reports whether every
/// proper subtree's canonical form is K-minimal at its slot K.
/// `is_root=true` at the entry point skips the K-minimality check on
/// the root itself (we only filter on proper subtrees).
///
/// Public so the K=17 prune audit (`tests/k17_prune_audit.rs`) can
/// reuse the same walker with `internal=8` and the K-through-15
/// size-class map.
pub fn build_tree_with_subtree_check<'a>(
    internal: usize,
    shape_id: usize,
    leaves: &'a [LeafKind],
    size_class: &HashMap<Canon, usize>,
    is_root: bool,
) -> (Canon, &'a [LeafKind], bool) {
    if internal == 0 {
        let canon = leaf_canon(leaves[0]);
        return (canon, &leaves[1..], true);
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
            let (left_tree, rest, left_ok) = build_tree_with_subtree_check(
                left_internal,
                left_sub_id,
                leaves,
                size_class,
                false,
            );
            let (right_tree, rest2, right_ok) = build_tree_with_subtree_check(
                right_internal,
                right_sub_id,
                rest,
                size_class,
                false,
            );
            let canon = canonical_eml(left_tree, right_tree);
            let this_slot_k = 2 * internal + 1;
            let this_ok = if is_root {
                true
            } else {
                size_class.get(&canon).copied() == Some(this_slot_k)
            };
            return (canon, rest2, left_ok && right_ok && this_ok);
        }
        id -= block;
    }
    unreachable!("shape_id {shape_id} out of range for internal={internal}")
}

/// K=15 alias kept for the existing call site (and to localise the
/// "K=15 root, K=13 subtrees" invariant for readers of `k15.rs`).
fn build_k15_with_subtree_check<'a>(
    internal: usize,
    shape_id: usize,
    leaves: &'a [LeafKind],
    size_class: &HashMap<Canon, usize>,
    is_root: bool,
) -> (Canon, &'a [LeafKind], bool) {
    build_tree_with_subtree_check(internal, shape_id, leaves, size_class, is_root)
}

#[derive(Debug, Default, Clone, Copy)]
pub struct PruneStats {
    pub total: usize,
    pub pruned_subtree_nonmin: usize,
    pub pruned_root_undef: usize,
    pub pruned_hash_mismatch: usize,
    pub matching_kept: usize,
    pub blocking_emitted: usize,
}

/// Pruned variant of `encode_k15_for_shape` applying Items 8 + 31
/// from §13.11.17. See module comment for soundness argument and
/// encoding shape.
///
/// Takes `target` as a `Canon` (not just a hash) so the
/// matching/non-matching distinction is collision-resistant against
/// the 31-bit polynomial hash (~115k collisions at K=13 per the
/// §13.11.10 audit).
#[cfg(feature = "sat")]
pub fn encode_k15_for_shape_pruned(
    shape_id: u16,
    target: &Canon,
) -> (SatInstance<BasicVarManager>, K15Choice, PruneStats) {
    let target_hash = target.hash();
    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();
    let shape_choice: [Var; K15_SHAPES] = std::array::from_fn(|_| instance.new_var());
    let leaf_choice: [[Var; K15_ALPHABET]; K15_LEAVES] =
        std::array::from_fn(|_| std::array::from_fn(|_| instance.new_var()));
    let tree_hash: [Var; HASH_BITS] = std::array::from_fn(|_| instance.new_var());

    instance.add_unit(shape_choice[shape_id as usize].pos_lit());

    for pos in 0..K15_LEAVES {
        instance.add_card_constr(CardConstraint::new_eq(
            leaf_choice[pos].iter().map(|v| v.pos_lit()),
            1,
        ));
    }

    for (bit, var) in tree_hash.iter().enumerate() {
        let lit = if (target_hash >> bit) & 1 == 1 {
            var.pos_lit()
        } else {
            !var.pos_lit()
        };
        instance.add_unit(lit);
    }

    let size_class = canon_size_class();
    let combos_per_shape = K15_ALPHABET.pow(K15_LEAVES as u32);
    let mut leaves = [LeafKind::One; K15_LEAVES];
    let s_idx = shape_id as usize;
    let shape_lit = shape_choice[s_idx].pos_lit();

    let mut stats = PruneStats {
        total: combos_per_shape,
        ..PruneStats::default()
    };

    for counter in 0..combos_per_shape {
        let mut t = counter;
        for pos in 0..K15_LEAVES {
            leaves[pos] = LeafKind::ALL_WITH_VAR1[t % K15_ALPHABET];
            t /= K15_ALPHABET;
        }
        let (canon, rest, all_kmin) =
            build_k15_with_subtree_check(K15_INTERNAL, s_idx, &leaves, size_class, true);
        debug_assert!(rest.is_empty());

        let is_undef = matches!(canon, Canon::Undef);
        let matches_target = &canon == target;

        if all_kmin && matches_target && !is_undef {
            stats.matching_kept += 1;
            continue;
        }

        if !all_kmin {
            stats.pruned_subtree_nonmin += 1;
        } else if is_undef {
            stats.pruned_root_undef += 1;
        } else {
            stats.pruned_hash_mismatch += 1;
        }

        let mut leaf_lits = [shape_lit; K15_LEAVES];
        for pos in 0..K15_LEAVES {
            let li = LeafKind::ALL_WITH_VAR1
                .iter()
                .position(|&k| k == leaves[pos])
                .unwrap();
            leaf_lits[pos] = leaf_choice[pos][li].pos_lit();
        }
        instance.add_clause(rustsat::clause![
            !shape_lit,
            !leaf_lits[0],
            !leaf_lits[1],
            !leaf_lits[2],
            !leaf_lits[3],
            !leaf_lits[4],
            !leaf_lits[5],
            !leaf_lits[6],
            !leaf_lits[7]
        ]);
        stats.blocking_emitted += 1;
    }

    (
        instance,
        K15Choice {
            shape_choice,
            leaf_choice,
            tree_hash,
        },
        stats,
    )
}

#[cfg(feature = "sat")]
pub fn solve_k15_synthesis(target_hash: u64) -> Result<Option<K15Solution>> {
    let (instance, choice) = encode_k15_synthesis(target_hash);
    let cnf = instance.into_cnf().0;
    let mut solver = CaDiCaL::default();
    solver.add_cnf(cnf)?;
    match solver.solve()? {
        SolverResult::Sat => {
            let model = solver.full_solution()?;
            let mut shape_id = None;
            for i in 0..K15_SHAPES {
                if model[choice.shape_choice[i]] == TernaryVal::True {
                    shape_id = Some(i as u16);
                    break;
                }
            }
            let shape_id = shape_id.ok_or_else(|| anyhow::anyhow!("no shape assigned"))?;
            let mut leaves = [LeafKind::One; K15_LEAVES];
            for pos in 0..K15_LEAVES {
                let mut found = None;
                for (i, &kind) in LeafKind::ALL_WITH_VAR1.iter().enumerate() {
                    if model[choice.leaf_choice[pos][i]] == TernaryVal::True {
                        found = Some(kind);
                        break;
                    }
                }
                leaves[pos] = found.ok_or_else(|| anyhow::anyhow!("no leaf at position {pos}"))?;
            }
            Ok(Some(K15Solution { shape_id, leaves }))
        }
        SolverResult::Unsat => Ok(None),
        SolverResult::Interrupted => anyhow::bail!("solver returned Interrupted"),
    }
}

#[cfg(feature = "sat")]
pub fn k15_cnf_stats(target_hash: u64) -> CnfStats {
    let (instance, _) = encode_k15_synthesis(target_hash);
    let n_vars = instance.n_vars();
    let (cnf, _vm) = instance.into_cnf();
    CnfStats {
        n_vars,
        n_clauses: cnf.len(),
        n_cards: 1 + K15_LEAVES,
    }
}

// --- Stream-into-CaDiCaL encoding (round-14 #4) -------------------------
//
// Bypasses `SatInstance` and pushes clauses directly into the CaDiCaL
// solver via `Solve::add_clause_ref`. Avoids the 78 B/clause Rust-side
// per-clause overhead that caused the round-13 monolithic K=15 to OOM at
// ~68 GB. Reuses a single `Vec<Lit>` buffer across the 871 M-clause
// iteration so the only growing memory is CaDiCaL's own arena.
//
// Cardinality `Exactly(1)` is hand-encoded as `at-least-1` (one disjunctive
// clause) + pairwise `at-most-1` (`C(N,2)` binary clauses of negative
// literals). For N=429 (shape), pairwise is 91,807 clauses — small versus
// the 871 M implications.
//
// Var layout (zero-indexed):
//   [0,                       K15_SHAPES)         → shape_choice
//   [K15_SHAPES,              K15_SHAPES+32)      → leaf_choice (8 pos × 4 alphabet)
//   [K15_SHAPES+32,           K15_SHAPES+32+31)   → tree_hash
#[cfg(feature = "sat")]
const K15_SHAPE_VAR_BASE: u32 = 0;
#[cfg(feature = "sat")]
const K15_LEAF_VAR_BASE: u32 = K15_SHAPES as u32;
#[cfg(feature = "sat")]
const K15_HASH_VAR_BASE: u32 = K15_LEAF_VAR_BASE + (K15_LEAVES * K15_ALPHABET) as u32;

#[cfg(feature = "sat")]
fn shape_var(s: usize) -> Var {
    Var::new(K15_SHAPE_VAR_BASE + s as u32)
}
#[cfg(feature = "sat")]
fn leaf_var(pos: usize, alphabet_idx: usize) -> Var {
    Var::new(K15_LEAF_VAR_BASE + (pos * K15_ALPHABET + alphabet_idx) as u32)
}
#[cfg(feature = "sat")]
fn hash_var(bit: usize) -> Var {
    Var::new(K15_HASH_VAR_BASE + bit as u32)
}

/// Solve K=15 synthesis by streaming clauses directly into CaDiCaL.
/// Memory peak is bounded by CaDiCaL's internal arena rather than by
/// the Rust-side `SatInstance` representation, allowing monolithic
/// K=15 to fit on the 121 GB host envelope.
#[cfg(feature = "sat")]
pub fn solve_k15_streaming(target_hash: u64) -> Result<Option<K15Solution>> {
    let mut solver = CaDiCaL::default();
    let mut buf: Vec<Lit> = Vec::with_capacity(K15_SHAPES + 16);

    // Shape: at-least-1.
    buf.clear();
    for s in 0..K15_SHAPES {
        buf.push(shape_var(s).pos_lit());
    }
    solver.add_clause_ref(Cl::new(&buf[..]))?;

    // Shape: at-most-1 (pairwise).
    for i in 0..K15_SHAPES {
        let li = !shape_var(i).pos_lit();
        for j in (i + 1)..K15_SHAPES {
            let lj = !shape_var(j).pos_lit();
            solver.add_clause_ref(Cl::new(&[li, lj][..]))?;
        }
    }

    // Each leaf position: at-least-1 + at-most-1 (pairwise).
    for pos in 0..K15_LEAVES {
        buf.clear();
        for a in 0..K15_ALPHABET {
            buf.push(leaf_var(pos, a).pos_lit());
        }
        solver.add_clause_ref(Cl::new(&buf[..]))?;
        for i in 0..K15_ALPHABET {
            let li = !leaf_var(pos, i).pos_lit();
            for j in (i + 1)..K15_ALPHABET {
                let lj = !leaf_var(pos, j).pos_lit();
                solver.add_clause_ref(Cl::new(&[li, lj][..]))?;
            }
        }
    }

    // tree_hash pinned to target.
    for bit in 0..HASH_BITS {
        let v = hash_var(bit);
        let lit = if (target_hash >> bit) & 1 == 1 {
            v.pos_lit()
        } else {
            !v.pos_lit()
        };
        solver.add_clause_ref(Cl::new(&[lit][..]))?;
    }

    // Implication clauses — the 871 M-clause body.
    let combos_per_shape = K15_ALPHABET.pow(K15_LEAVES as u32);
    let mut leaves = [LeafKind::One; K15_LEAVES];
    buf.clear();
    buf.resize(10, Lit::positive(0)); // 10-lit fixed shape
    for s_idx in 0..K15_SHAPES {
        let neg_shape = !shape_var(s_idx).pos_lit();
        for counter in 0..combos_per_shape {
            let mut t = counter;
            for pos in 0..K15_LEAVES {
                leaves[pos] = LeafKind::ALL_WITH_VAR1[t % K15_ALPHABET];
                t /= K15_ALPHABET;
            }
            let combo_hash = canonical_k15_hash(s_idx as u16, leaves);

            buf[0] = neg_shape;
            for pos in 0..K15_LEAVES {
                let li = LeafKind::ALL_WITH_VAR1
                    .iter()
                    .position(|&k| k == leaves[pos])
                    .unwrap();
                buf[1 + pos] = !leaf_var(pos, li).pos_lit();
            }
            // 31 hash-bit implications, one clause each (vary only buf[9]).
            for bit in 0..HASH_BITS {
                let v = hash_var(bit);
                let target_bit = (combo_hash >> bit) & 1 == 1;
                buf[9] = if target_bit {
                    v.pos_lit()
                } else {
                    !v.pos_lit()
                };
                solver.add_clause_ref(Cl::new(&buf[..]))?;
            }
        }
    }

    match solver.solve()? {
        SolverResult::Sat => {
            let model = solver.full_solution()?;
            let mut shape_id = None;
            for s in 0..K15_SHAPES {
                if model[shape_var(s)] == TernaryVal::True {
                    shape_id = Some(s as u16);
                    break;
                }
            }
            let shape_id = shape_id.ok_or_else(|| anyhow::anyhow!("no shape assigned"))?;
            let mut leaves = [LeafKind::One; K15_LEAVES];
            for pos in 0..K15_LEAVES {
                let mut found = None;
                for (i, &kind) in LeafKind::ALL_WITH_VAR1.iter().enumerate() {
                    if model[leaf_var(pos, i)] == TernaryVal::True {
                        found = Some(kind);
                        break;
                    }
                }
                leaves[pos] = found.ok_or_else(|| anyhow::anyhow!("no leaf at position {pos}"))?;
            }
            Ok(Some(K15Solution { shape_id, leaves }))
        }
        SolverResult::Unsat => Ok(None),
        SolverResult::Interrupted => anyhow::bail!("solver returned Interrupted"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_count_matches_catalan() {
        assert_eq!(K15_SHAPES, 429);
        assert_eq!(K15_LEAVES, 8);
    }

    #[test]
    fn reference_add_tree_canonicalizes_to_add_var0_var1() {
        let c = build_k15_canon(reference_add_shape_id(), reference_add_leaves());
        assert_eq!(
            c,
            Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            "K=15 add reference tree must canonicalize to Add(Var0, Var1); got {c:?}"
        );
    }

    #[test]
    fn target_add_hash_matches_direct() {
        let direct = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1)).hash();
        assert_eq!(target_add_hash(), direct);
    }
}
