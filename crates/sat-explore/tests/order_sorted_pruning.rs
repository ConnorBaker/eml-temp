//! Item 31 — Order-sorted Undef pruning measurement.
//!
//! §13.5 measured outer-Sub-collapse at K=11: 64.85% non-Sub root, of which
//! 56.65pp (of all tuples) land in `Undef`. §13.11.15 survey item 31 cites
//! Meseguer/Skeirik (arXiv:1802.06493) order-sorted rewriting as a way to
//! forbid Undef-producing subtrees by sort restriction.
//!
//! Sort lattice for `Canon`:
//!
//! ```text
//!   Top
//!    ├── Defined  ── everything except Undef
//!    │     ├── Real (Zero, NegInf, Var0, Var1, Sub/Mul/Add/...)
//!    │     ├── NonNegative ⊃ Positive (One, Exp(x), Recip(positive))
//!    └── Undef    ── Undef sentinel only
//! ```
//!
//! Sub/Mul/Add/Exp/Ln/Recip child positions admit only `Defined`. Because
//! every kernel constructor propagates Undef upward (`SubUndefPropagation`,
//! `MulUndefPropagation`, `AddUndefPropagation`, `Exp(Undef)→Undef`, etc.),
//! the order-sorted prune is exactly "tuples whose canonical form contains
//! any Undef subterm at any depth".
//!
//! Composition with §13.11.3 lever 2 (subtree-K-minimality): `Undef` first
//! appears as a K=3 canonical form (via `Ln(NegInf)→Undef` →
//! `Sub(_, Undef)→Undef`). So a K=5+ proper subtree canonicalising to
//! `Undef` has `canon_size_class[Undef] = 3 ≠ slot_K`, and lever 2
//! prunes it already. This test reports the overlap and the Item 31
//! unique-gain fraction.
//!
//! Implementation note (option (c) pre-filter). Concretely: walk the
//! per-(shape, leaves) tuple via `build_tree_from_id`, run
//! `canonical_eml` bottom-up, drop the tuple before emitting any
//! `add_clause` if `contains_undef(canon)` (equivalently, the root is
//! `Canon::Undef`, since Undef propagates upward). Memoise on the
//! per-slot raw signature so repeated subtree shapes get a single decision.
//!
//! Run:
//!   nix develop .#cuda --command cargo test -p sat-explore --release \
//!       --test order_sorted_pruning -- --nocapture

use std::collections::{HashMap, HashSet};

use sat_explore::LeafKind;
use sat_explore::k5::{Canon, canonical_eml, leaf_canon};
use sat_explore::k11::CATALAN;

/// True iff `c` (or any of its proper subterms) is `Undef`.
fn contains_undef(c: &Canon) -> bool {
    match c {
        Canon::Undef => true,
        Canon::One | Canon::Var0 | Canon::Var1 | Canon::NegInf | Canon::PosInf | Canon::Zero => {
            false
        }
        Canon::Exp(x) | Canon::Ln(x) | Canon::Recip(x) => contains_undef(x),
        Canon::Sub(a, b) | Canon::Mul(a, b) | Canon::Add(a, b) => {
            contains_undef(a) || contains_undef(b)
        }
    }
}

/// Walk the recursive Catalan unranking, mirroring `build_tree_from_id`
/// but threading two extra flags: `any_undef` (any subterm canonicalises
/// to `Undef`) and `subtree_min_ok` (every proper subtree is K-minimal
/// per §13.11.6 lever 2).
fn walk(
    internal: usize,
    shape_id: usize,
    leaves: &[LeafKind],
    canon_size_class: &HashMap<Canon, usize>,
    is_root: bool,
) -> (Canon, usize, bool, bool) {
    if internal == 0 {
        // Leaves draw from {One, Var0, Var1, NegInf}: never Undef.
        let c = leaf_canon(leaves[0]);
        let min_ok = is_root || canon_size_class.get(&c).copied() == Some(1);
        return (c, 1, false, min_ok);
    }
    let mut id = shape_id;
    let mut consumed = 0usize;
    for left_internal in 0..internal {
        let right_internal = internal - 1 - left_internal;
        let block = CATALAN[left_internal] * CATALAN[right_internal];
        if id < block {
            let right_count = CATALAN[right_internal];
            let left_sub_id = id / right_count;
            let right_sub_id = id % right_count;
            let (lt, l_used, l_undef, l_min) =
                walk(left_internal, left_sub_id, leaves, canon_size_class, false);
            consumed += l_used;
            let (rt, r_used, r_undef, r_min) = walk(
                right_internal,
                right_sub_id,
                &leaves[consumed..],
                canon_size_class,
                false,
            );
            consumed += r_used;
            let canon = canonical_eml(lt, rt);
            // Undef propagates: l_undef || r_undef implies contains_undef(&canon).
            // We still call contains_undef defensively in case kernel rules
            // ever introduce Undef bottom-up from non-Undef inputs.
            let any_undef = l_undef || r_undef || contains_undef(&canon);
            let this_slot_k = 2 * internal + 1;
            let this_ok = is_root || canon_size_class.get(&canon).copied() == Some(this_slot_k);
            return (canon, consumed, any_undef, l_min && r_min && this_ok);
        }
        id -= block;
    }
    panic!("shape_id {shape_id} out of range for internal={internal}");
}

#[derive(Default, Debug)]
struct Stats {
    total: usize,
    root_undef: usize,
    subtree_undef: usize,
    subtree_min_ok: usize,
    both_prune: usize,
    undef_only: usize,
    lever2_only: usize,
    neither: usize,
}

fn classify_one(
    internal: usize,
    shape_id: usize,
    leaves: &[LeafKind],
    canon_size_class: &HashMap<Canon, usize>,
    out: &mut Stats,
) {
    let (canon, used, any_undef, min_ok) = walk(internal, shape_id, leaves, canon_size_class, true);
    debug_assert_eq!(used, leaves.len());
    out.total += 1;
    if matches!(canon, Canon::Undef) {
        out.root_undef += 1;
    }
    if any_undef {
        out.subtree_undef += 1;
    }
    if min_ok {
        out.subtree_min_ok += 1;
    }
    let lever2_prunes = !min_ok;
    match (any_undef, lever2_prunes) {
        (true, true) => out.both_prune += 1,
        (true, false) => out.undef_only += 1,
        (false, true) => out.lever2_only += 1,
        (false, false) => out.neither += 1,
    }
}

/// Build `canon_size_class[c] = smallest K at which c appears as a
/// canonical form`, for K ∈ {1, 3, ..., k_max}.
fn build_canon_size_class(k_max: usize, alpha: &[LeafKind]) -> HashMap<Canon, usize> {
    let mut cls: HashMap<Canon, usize> = HashMap::new();
    let alpha_len = alpha.len();
    let mut k = 1usize;
    while k <= k_max {
        let internal = (k - 1) / 2;
        let shapes = CATALAN[internal];
        let leaves_n = internal + 1;
        let combos = alpha_len.pow(leaves_n as u32);
        let mut distinct: HashSet<Canon> = HashSet::new();
        let mut leaf_seq = vec![LeafKind::One; leaves_n];
        for s_idx in 0..shapes {
            for counter in 0..combos {
                let mut t = counter;
                for pos in 0..leaves_n {
                    leaf_seq[pos] = alpha[t % alpha_len];
                    t /= alpha_len;
                }
                let (c, used, _, _) = walk(internal, s_idx, &leaf_seq, &cls, true);
                debug_assert_eq!(used, leaves_n);
                distinct.insert(c);
            }
        }
        for c in distinct {
            cls.entry(c).or_insert(k);
        }
        k += 2;
    }
    cls
}

fn enumerate_stats(k: usize, alpha: &[LeafKind]) -> Stats {
    let cls = build_canon_size_class(k.saturating_sub(2).max(1), alpha);
    let internal = (k - 1) / 2;
    let shapes = CATALAN[internal];
    let leaves_n = internal + 1;
    let alpha_len = alpha.len();
    let combos = alpha_len.pow(leaves_n as u32);
    let mut stats = Stats::default();
    let mut leaf_seq = vec![LeafKind::One; leaves_n];
    for s_idx in 0..shapes {
        for counter in 0..combos {
            let mut t = counter;
            for pos in 0..leaves_n {
                leaf_seq[pos] = alpha[t % alpha_len];
                t /= alpha_len;
            }
            classify_one(internal, s_idx, &leaf_seq, &cls, &mut stats);
        }
    }
    stats
}

fn report(label: &str, k: usize, s: &Stats) {
    let pct = |n: usize| 100.0 * n as f64 / s.total as f64;
    eprintln!("=== {label} (K={k}) ===");
    eprintln!("  total tuples:           {:>10}", s.total);
    eprintln!(
        "  root-Undef:             {:>10}  ({:>5.2}%)   §13.5 anchor cell",
        s.root_undef,
        pct(s.root_undef)
    );
    eprintln!(
        "  any-subtree-Undef:      {:>10}  ({:>5.2}%)   Item 31 pre-filter",
        s.subtree_undef,
        pct(s.subtree_undef)
    );
    eprintln!(
        "  lever-2 pruned:         {:>10}  ({:>5.2}%)   1 - subtree_min%",
        s.total - s.subtree_min_ok,
        pct(s.total - s.subtree_min_ok)
    );
    eprintln!(
        "  pruned by BOTH:         {:>10}  ({:>5.2}%)",
        s.both_prune,
        pct(s.both_prune)
    );
    eprintln!(
        "  pruned ONLY by Item 31: {:>10}  ({:>5.2}%)   = Item 31 unique gain",
        s.undef_only,
        pct(s.undef_only)
    );
    eprintln!(
        "  pruned ONLY by lever 2: {:>10}  ({:>5.2}%)",
        s.lever2_only,
        pct(s.lever2_only)
    );
    eprintln!(
        "  survives BOTH:          {:>10}  ({:>5.2}%)",
        s.neither,
        pct(s.neither)
    );
    eprintln!();
}

#[test]
fn order_sorted_pruning_k11() {
    let alpha = &LeafKind::ALL_WITH_VAR1;
    let s = enumerate_stats(11, alpha);
    report("K=11 order-sorted Undef pruning", 11, &s);

    // §13.5 anchor: root-Undef at K=11 was 56.65%. Drift here ⇒ canonical
    // rules diverged from the §13.5 commit.
    let root_pct = 100.0 * s.root_undef as f64 / s.total as f64;
    assert!(
        (root_pct - 56.65).abs() < 0.5,
        "K=11 root-Undef {root_pct} not within 0.5pp of §13.5 anchor 56.65%"
    );
    // Sanity: root-Undef ⇒ any-subtree-Undef.
    assert!(s.subtree_undef >= s.root_undef);
    assert_eq!(s.total, 172_032);
}

#[test]
fn order_sorted_pruning_k13() {
    let alpha = &LeafKind::ALL_WITH_VAR1;
    let s = enumerate_stats(13, alpha);
    report("K=13 order-sorted Undef pruning", 13, &s);
    assert_eq!(s.total, 132 * 4usize.pow(7));
    assert!(s.subtree_undef >= s.root_undef);
}

#[test]
fn order_sorted_pruning_summary_table() {
    let alpha = &LeafKind::ALL_WITH_VAR1;
    eprintln!();
    eprintln!("=== Item 31 cross-K summary ===");
    eprintln!(
        "{:>4} | {:>9} | {:>9} | {:>9} | {:>9} | {:>12}",
        "K", "total", "root_und%", "any_und%", "lev2_prn%", "Item31_only%"
    );
    eprintln!("{}", "-".repeat(72));
    for &k in &[5usize, 7, 9, 11, 13] {
        let s = enumerate_stats(k, alpha);
        let pct = |n: usize| 100.0 * n as f64 / s.total as f64;
        eprintln!(
            "{:>4} | {:>9} | {:>8.2}% | {:>8.2}% | {:>8.2}% | {:>11.2}%",
            k,
            s.total,
            pct(s.root_undef),
            pct(s.subtree_undef),
            pct(s.total - s.subtree_min_ok),
            pct(s.undef_only)
        );
    }
    eprintln!();
    eprintln!("Column legend:");
    eprintln!("  root_und%     root-only Undef collapse (matches §13.5 column)");
    eprintln!("  any_und%      any-subtree Undef contamination (Item 31 prune)");
    eprintln!("  lev2_prn%     lever-2 subtree-K-minimality prune rate");
    eprintln!("  Item31_only%  tuples pruned by Item 31 but NOT by lever 2");
    eprintln!();
}
