//! Verification of the polynomial-hash collision-resistance assumption.
//!
//! The 31-bit hash space is 2^31 - 1 = 2,147,483,647. By the birthday
//! bound, expected collision pairs in `n` items is `n²/(2 · 2^31)`.
//!
//!   K   | |R_k| measured | expected coll. pairs | expected colliding forms
//!   ----+---------------+----------------------+-------------------------
//!   11  |    72,946     |   ~1.24             |   ~2-3
//!   13  |   795,592     |   ~147              |   ~290
//!   15  |    ~8,000,000 |   ~14,900           |   ~30,000 (projected)
//!
//! This test enumerates R_k canonical forms for k ∈ {1,3,5,7,9,11,13},
//! reports the actual collision count (distinct forms sharing a hash),
//! and flags whether the K=15 add target hash (88,661,007) participates
//! in a known-K collision.

use std::collections::HashMap;
use std::collections::HashSet;

use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{CATALAN, build_tree_from_id};

fn enumerate_distinct_at(internal: usize, alphabet: &[LeafKind]) -> HashSet<Canon> {
    let shapes = CATALAN[internal];
    let leaves_n = internal + 1;
    let alpha = alphabet.len();
    let combos = alpha.pow(leaves_n as u32);
    let mut out: HashSet<Canon> = HashSet::new();
    let mut leaf_seq = vec![LeafKind::One; leaves_n];
    for s_idx in 0..shapes {
        for counter in 0..combos {
            let mut t = counter;
            for pos in 0..leaves_n {
                leaf_seq[pos] = alphabet[t % alpha];
                t /= alpha;
            }
            let (canon, rest) = build_tree_from_id(internal, s_idx, &leaf_seq);
            debug_assert!(rest.is_empty());
            out.insert(canon);
        }
    }
    out
}

#[test]
fn hash_collision_inventory() {
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    // K=15 add target hash (verified by add_commute_probe.rs).
    let k15_add_target_hash: u64 = 88_661_007;

    eprintln!("=== Polynomial-hash collision audit ===");
    eprintln!();
    eprintln!(
        "{:>4} | {:>9} | {:>11} | {:>12} | {:>15} | {:>11}",
        "K", "|R_k|", "expected", "actual_pairs", "colliding_forms", "tgt_hash?"
    );
    eprintln!("{}", "-".repeat(80));

    let mut union: HashSet<Canon> = HashSet::new();

    for &k in &[1usize, 3, 5, 7, 9, 11, 13] {
        let internal = (k - 1) / 2;
        let distinct = enumerate_distinct_at(internal, alpha);

        // Bucket forms by hash to count collisions
        let mut by_hash: HashMap<u64, Vec<&Canon>> = HashMap::new();
        for c in &distinct {
            by_hash.entry(c.hash()).or_default().push(c);
        }
        let mut colliding_pairs = 0usize;
        let mut colliding_forms = 0usize;
        for forms in by_hash.values() {
            if forms.len() >= 2 {
                colliding_pairs += forms.len() * (forms.len() - 1) / 2;
                colliding_forms += forms.len();
            }
        }
        // K=15 add target hash collision check (within R_k).
        let target_collisions = by_hash
            .get(&k15_add_target_hash)
            .map(|v| v.len())
            .unwrap_or(0);
        let n = distinct.len() as f64;
        let expected = n * n / (2.0 * ((1u64 << 31) as f64));
        eprintln!(
            "{:>4} | {:>9} | {:>11.2} | {:>12} | {:>15} | {:>11}",
            k,
            distinct.len(),
            expected,
            colliding_pairs,
            colliding_forms,
            if target_collisions > 0 {
                format!("{} forms", target_collisions)
            } else {
                "0".to_string()
            }
        );
        union.extend(distinct);
    }

    eprintln!();
    eprintln!(
        "Aggregate over R_1 ∪ R_3 ∪ ... ∪ R_13: |union| = {}",
        union.len()
    );
    let mut by_hash_union: HashMap<u64, Vec<&Canon>> = HashMap::new();
    for c in &union {
        by_hash_union.entry(c.hash()).or_default().push(c);
    }
    let mut union_pairs = 0usize;
    for forms in by_hash_union.values() {
        if forms.len() >= 2 {
            union_pairs += forms.len() * (forms.len() - 1) / 2;
        }
    }
    let union_n = union.len() as f64;
    let union_expected = union_n * union_n / (2.0 * ((1u64 << 31) as f64));
    eprintln!(
        "  expected union collisions: {:.2}; actual: {}",
        union_expected, union_pairs
    );
    eprintln!();
    eprintln!(
        "Target-hash specific: K=15 add target = Add(Var0, Var1), hash {}",
        k15_add_target_hash
    );
    let target_forms = by_hash_union.get(&k15_add_target_hash);
    match target_forms {
        Some(forms) if forms.len() > 1 => {
            eprintln!(
                "  WARNING: {} distinct canonical forms share this hash:",
                forms.len()
            );
            for f in forms {
                eprintln!("    {:?}", f);
            }
        }
        Some(_) => eprintln!("  exactly 1 form at this hash (the target itself)"),
        None => eprintln!("  no R_k≤13 form at this hash"),
    }
}
