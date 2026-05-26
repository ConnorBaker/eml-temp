//! Round-14 §13.11 measurement — `|R_k|`, `|M_k|`, and subtree-K-minimal
//! candidate fractions for k ∈ {1, 3, 5, 7, 9, 11}.
//!
//! Question this answers: how much of the K=15 SAT encoding's 28,114,944
//! (shape, leaves) candidate space is structurally redundant under
//! subtree K-minimality (§13.11.3)?
//!
//! The "subtree-K-minimal" check walks the *raw shape* recursively so
//! each subtree is paired with its slot's nominal K. A subtree is
//! K-minimal at slot K iff its canonical form first appeared at K — i.e.
//! it lives in M_K := R_K ∖ ⋃_{K' < K} R_{K'}. A tuple is subtree-K-
//! minimal iff every proper subtree (every recursive `EML` slot, not
//! including the root) passes the check.
//!
//! Enumerates K=11 in <1 s on the i9-13900K via `build_tree_from_id`
//! over the 4-element `ALL_WITH_VAR1` alphabet.

use std::collections::{HashMap, HashSet};

use sat_explore::LeafKind;
use sat_explore::k5::{Canon, canonical_eml, leaf_canon};
use sat_explore::k11::CATALAN;

// ---- Item 13 (§13.11 follow-on): operator-count + Sub-depth profile ----
//
// Counts each Canon constructor's occurrence per form, plus the deepest
// chain of nested Sub nodes per form. Used to characterize whether
// EML's K-minimal forms are "Sub-heavy non-commutative" (the §13.11.12
// hypothesis) or have meaningful structure in the Add/Mul/Exp/Ln/Recip
// sub-vocabularies that current levers don't exploit.

#[derive(Default, Clone, Copy)]
struct OpCounts {
    leaves: u32, // One, Var0, Var1, NegInf, Zero, Undef
    exp: u32,
    ln: u32,
    recip: u32,
    sub: u32,
    mul: u32,
    add: u32,
    max_sub_chain: u32, // longest run of nested Sub nodes
}

fn op_counts(c: &Canon) -> OpCounts {
    fn rec(c: &Canon, in_sub_chain: u32, out: &mut OpCounts) {
        match c {
            Canon::One
            | Canon::Var0
            | Canon::Var1
            | Canon::NegInf
            | Canon::PosInf
            | Canon::Zero
            | Canon::Undef => out.leaves += 1,
            Canon::Exp(x) => {
                out.exp += 1;
                rec(x, 0, out);
            }
            Canon::Ln(x) => {
                out.ln += 1;
                rec(x, 0, out);
            }
            Canon::Recip(x) => {
                out.recip += 1;
                rec(x, 0, out);
            }
            Canon::Sub(a, b) => {
                out.sub += 1;
                let new_chain = in_sub_chain + 1;
                if new_chain > out.max_sub_chain {
                    out.max_sub_chain = new_chain;
                }
                rec(a, new_chain, out);
                rec(b, new_chain, out);
            }
            Canon::Mul(a, b) => {
                out.mul += 1;
                rec(a, 0, out);
                rec(b, 0, out);
            }
            Canon::Add(a, b) => {
                out.add += 1;
                rec(a, 0, out);
                rec(b, 0, out);
            }
        }
    }
    let mut counts = OpCounts::default();
    rec(c, 0, &mut counts);
    counts
}

#[test]
fn r_k_operator_profile() {
    use std::collections::HashSet;
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;

    eprintln!("=== Item 13: per-K operator-count and Sub-depth profile ===");
    eprintln!();
    eprintln!(
        "{:>4} | {:>9} | {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} | {:>9} {:>9} {:>9}",
        "K",
        "|R_k|",
        "%exp",
        "%ln",
        "%rcp",
        "%sub",
        "%mul",
        "%add",
        "max_sub",
        "avg_sub",
        "avg_lvs"
    );
    eprintln!(
        "{}",
        "----------+---------+-----------------------------------+-----------+---------+---------"
    );

    for &k in &[1usize, 3, 5, 7, 9, 11, 13] {
        let internal = (k - 1) / 2;
        let shapes = CATALAN[internal];
        let leaves_n = internal + 1;
        let alpha_len = alpha.len();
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
                let (canon, rest, _) =
                    build_with_minimality(internal, s_idx, &leaf_seq, &Default::default(), true);
                debug_assert!(rest.is_empty());
                distinct.insert(canon);
            }
        }
        let r_k = distinct.len() as f64;
        if r_k == 0.0 {
            continue;
        }

        let mut has_exp = 0u32;
        let mut has_ln = 0u32;
        let mut has_recip = 0u32;
        let mut has_sub = 0u32;
        let mut has_mul = 0u32;
        let mut has_add = 0u32;
        let mut max_sub_overall = 0u32;
        let mut total_sub = 0u64;
        let mut total_leaves = 0u64;
        for canon in &distinct {
            let c = op_counts(canon);
            if c.exp > 0 {
                has_exp += 1;
            }
            if c.ln > 0 {
                has_ln += 1;
            }
            if c.recip > 0 {
                has_recip += 1;
            }
            if c.sub > 0 {
                has_sub += 1;
            }
            if c.mul > 0 {
                has_mul += 1;
            }
            if c.add > 0 {
                has_add += 1;
            }
            if c.max_sub_chain > max_sub_overall {
                max_sub_overall = c.max_sub_chain;
            }
            total_sub += c.sub as u64;
            total_leaves += c.leaves as u64;
        }
        let pct = |n: u32| -> String { format!("{:>4.1}%", (n as f64 / r_k) * 100.0) };
        eprintln!(
            "{:>4} | {:>9} | {} {} {} {} {} {} | {:>9} | {:>9.2} | {:>9.2}",
            k,
            distinct.len(),
            pct(has_exp),
            pct(has_ln),
            pct(has_recip),
            pct(has_sub),
            pct(has_mul),
            pct(has_add),
            max_sub_overall,
            total_sub as f64 / r_k,
            total_leaves as f64 / r_k,
        );
    }
    eprintln!();
    eprintln!("Column legend:");
    eprintln!("  %op: fraction of distinct canonical forms containing at least one op");
    eprintln!("  max_sub: longest nested-Sub chain across all forms at this K");
    eprintln!("  avg_sub / avg_lvs: mean Sub-node count / leaf count per form");
}

// ---- Item 13b: root-operator distribution ----
// Operator-class filtering (potential Lever 6) only saves search work
// when the target's root operator is rare AS A ROOT, not merely rare
// anywhere in the form. This pass reports the per-K histogram of which
// constructor sits at the canonical-form root.

fn root_tag(c: &Canon) -> &'static str {
    match c {
        Canon::One => "One",
        Canon::Var0 => "Var0",
        Canon::Var1 => "Var1",
        Canon::NegInf => "NegInf",
        Canon::PosInf => "PosInf",
        Canon::Zero => "Zero",
        Canon::Undef => "Undef",
        Canon::Exp(_) => "Exp",
        Canon::Ln(_) => "Ln",
        Canon::Recip(_) => "Recip",
        Canon::Sub(_, _) => "Sub",
        Canon::Mul(_, _) => "Mul",
        Canon::Add(_, _) => "Add",
    }
}

#[test]
fn r_k_root_operator_distribution() {
    use std::collections::{BTreeMap, HashSet};
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;

    let tags = [
        "One", "Var0", "Var1", "NegInf", "Zero", "Undef", "Exp", "Ln", "Recip", "Sub", "Mul", "Add",
    ];
    eprintln!("=== Item 13b: root-operator distribution per K ===");
    eprintln!();
    eprint!("{:>4} | {:>9} |", "K", "|R_k|");
    for t in &tags {
        eprint!(" {:>7}", t);
    }
    eprintln!();
    eprintln!("{:->4} | {:->9} | {}", "", "", "-".repeat(tags.len() * 8));

    for &k in &[1usize, 3, 5, 7, 9, 11, 13] {
        let internal = (k - 1) / 2;
        let shapes = CATALAN[internal];
        let leaves_n = internal + 1;
        let alpha_len = alpha.len();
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
                let (canon, rest, _) =
                    build_with_minimality(internal, s_idx, &leaf_seq, &Default::default(), true);
                debug_assert!(rest.is_empty());
                distinct.insert(canon);
            }
        }
        let mut hist: BTreeMap<&'static str, u32> = BTreeMap::new();
        for canon in &distinct {
            *hist.entry(root_tag(canon)).or_insert(0) += 1;
        }
        let total = distinct.len() as f64;
        eprint!("{:>4} | {:>9} |", k, distinct.len());
        for t in &tags {
            let n = hist.get(t).copied().unwrap_or(0);
            let pct = (n as f64 / total) * 100.0;
            // Show count when pct <0.05 so rare classes don't all read 0.0%.
            if pct < 0.05 && n > 0 {
                eprint!(" {:>7}", format!("#{}", n));
            } else {
                eprint!(" {:>6.2}%", pct);
            }
        }
        eprintln!();
    }
    eprintln!();
    eprintln!("Row interpretation: each cell shows the percentage of |R_k| whose");
    eprintln!("CANONICAL ROOT is the column's constructor (#N = absolute count for");
    eprintln!("classes <0.05%). Sum per row is 100% (rounding aside).");
}

/// Walk shape recursively, returning the resulting canonical form, the
/// remaining leaves slice, and whether *every proper subtree's*
/// canonical form lives in `canon_size_class` with key equal to its
/// slot's nominal K (= `2 * internal + 1`).
///
/// `is_root = true` skips the K-minimality check on this level — only
/// proper subtrees count.
fn build_with_minimality<'a>(
    internal: usize,
    shape_id: usize,
    leaves: &'a [LeafKind],
    canon_size_class: &HashMap<Canon, usize>,
    is_root: bool,
) -> (Canon, &'a [LeafKind], bool) {
    if internal == 0 {
        let canon = leaf_canon(leaves[0]);
        // A leaf is always K=1-minimal: leaves are atoms. The check at
        // the parent's slot K must still pass against canon_size_class.
        let minimal = if is_root {
            true
        } else {
            canon_size_class.get(&canon).copied() == Some(1)
        };
        return (canon, &leaves[1..], minimal);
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
            let (left_tree, rest, left_ok) =
                build_with_minimality(left_internal, left_sub_id, leaves, canon_size_class, false);
            let (right_tree, rest2, right_ok) =
                build_with_minimality(right_internal, right_sub_id, rest, canon_size_class, false);
            let canon = canonical_eml(left_tree, right_tree);
            // Check K-minimality at *this* level only if non-root.
            let this_slot_k = 2 * internal + 1;
            let this_ok = if is_root {
                true
            } else {
                canon_size_class.get(&canon).copied() == Some(this_slot_k)
            };
            return (canon, rest2, left_ok && right_ok && this_ok);
        }
        id -= block;
    }
    panic!("shape_id {shape_id} out of range for internal={internal}");
}

fn enumerate_at(
    internal: usize,
    alphabet: &[LeafKind],
    canon_size_class: &HashMap<Canon, usize>,
) -> (Vec<Canon>, usize) {
    let shapes = CATALAN[internal];
    let leaves_n = internal + 1;
    let alpha = alphabet.len();
    let combos = alpha.pow(leaves_n as u32);
    let mut all_canons = Vec::with_capacity(shapes * combos);
    let mut minimal_count = 0usize;
    let mut leaf_seq = vec![LeafKind::One; leaves_n];
    for s_idx in 0..shapes {
        for counter in 0..combos {
            let mut t = counter;
            for pos in 0..leaves_n {
                leaf_seq[pos] = alphabet[t % alpha];
                t /= alpha;
            }
            let (canon, rest, subtree_minimal) =
                build_with_minimality(internal, s_idx, &leaf_seq, canon_size_class, true);
            assert!(rest.is_empty());
            all_canons.push(canon);
            if subtree_minimal {
                minimal_count += 1;
            }
        }
    }
    (all_canons, minimal_count)
}

#[test]
fn r_k_and_m_k_inventory() {
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;

    // canon_size_class[c] = smallest K at which `c` is reachable as a
    // canonical form. Built up across the K layers.
    let mut canon_size_class: HashMap<Canon, usize> = HashMap::new();

    eprintln!("=== Round-14 §13.11 |R_k| / |M_k| inventory ===");
    eprintln!(
        "{:>4} {:>10} {:>10} {:>10} {:>10} {:>15}",
        "K", "raw_k", "|R_k|", "|M_k|", "collapse", "subtree-min%"
    );

    for &k in &[1usize, 3, 5, 7, 9, 11, 13] {
        let internal = (k - 1) / 2;
        let (raw_canons, minimal_count) = enumerate_at(internal, alpha, &canon_size_class);
        let raw_k = raw_canons.len();
        let distinct: HashSet<Canon> = raw_canons.iter().cloned().collect();
        let r_k = distinct.len();
        let m_k = distinct
            .iter()
            .filter(|c| !canon_size_class.contains_key(c))
            .count();
        let collapse = r_k - m_k;
        let min_pct = (minimal_count as f64 / raw_k as f64) * 100.0;
        eprintln!(
            "{:>4} {:>10} {:>10} {:>10} {:>10} {:>14.1}%",
            k, raw_k, r_k, m_k, collapse, min_pct
        );

        for c in distinct {
            canon_size_class.entry(c).or_insert(k);
        }
    }
}
