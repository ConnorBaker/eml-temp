//! K=17 extension of the §13.11.18 Items 8 + 31 prune-ratio audit.
//!
//! This test does NOT build a K=17 SAT encoder and does NOT solve
//! anything; the goal is to measure how the K=15 prune ladder's filter
//! ratios scale into the K=17 regime — i.e. is the constant-factor
//! speedup at K=15 (~23.5× from 96.77% body-clause reduction) likely
//! to be 50-100× at K=17, or does it degrade?
//!
//! Setup
//! -----
//!
//! * K=17 internals n = 8, Catalan C_8 = 1430 shapes.
//! * Leaves per K=17 tree = 9, alphabet `ALL_WITH_VAR1` (size 4) →
//!   4^9 = 262 144 combos per shape, or 374 865 920 raw combos total.
//! * Target: `Mul(Var0, Var1)` (per `CLAUDE.md` K-results table:
//!   `x*y` is K=17 minimal under the extended-real EML semantics).
//! * Subtree size-class map covers K ∈ {1, 3, 5, 7, 9, 11, 13, 15}
//!   via `canon_size_class_through_k15()`.
//! * Walker: the generic `build_tree_with_subtree_check` from
//!   `k15.rs`, parameterised on `internal = 8`.
//!
//! The non-ignored `k17_prune_quick_sample` probes 3 shapes (~30 s
//! wall-clock after the K=15 pre-compute) so a regression in the
//! audit logic surfaces in normal `cargo test`. The ignored
//! `k17_prune_stratified_sample` walks ~50 stratified shapes
//! (~5-15 min after pre-compute) and prints the K=15-vs-K=17
//! comparison table.

use std::time::Instant;

use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::CATALAN;
use sat_explore::k15::{PruneStats, build_tree_with_subtree_check, canon_size_class_through_k15};

/// K=17 has 8 internal EML nodes → C_8 = 1430 shapes.
const K17_INTERNAL: usize = 8;
const K17_SHAPES: usize = 1430;
const K17_LEAVES: usize = K17_INTERNAL + 1;
const K17_ALPHABET: usize = LeafKind::ALL_WITH_VAR1.len();

/// Run the K=17 prune audit over a single shape and accumulate stats.
fn audit_one_shape_k17(
    shape_id: u16,
    target: &Canon,
    size_class: &std::collections::HashMap<Canon, usize>,
) -> PruneStats {
    let combos_per_shape = K17_ALPHABET.pow(K17_LEAVES as u32);
    let mut leaves = [LeafKind::One; K17_LEAVES];
    let mut stats = PruneStats {
        total: combos_per_shape,
        ..PruneStats::default()
    };

    for counter in 0..combos_per_shape {
        let mut t = counter;
        for pos in 0..K17_LEAVES {
            leaves[pos] = LeafKind::ALL_WITH_VAR1[t % K17_ALPHABET];
            t /= K17_ALPHABET;
        }
        let (canon, rest, all_kmin) = build_tree_with_subtree_check(
            K17_INTERNAL,
            shape_id as usize,
            &leaves,
            size_class,
            true,
        );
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
        stats.blocking_emitted += 1;
    }

    stats
}

fn sum_stats(a: &PruneStats, b: &PruneStats) -> PruneStats {
    PruneStats {
        total: a.total + b.total,
        pruned_subtree_nonmin: a.pruned_subtree_nonmin + b.pruned_subtree_nonmin,
        pruned_root_undef: a.pruned_root_undef + b.pruned_root_undef,
        pruned_hash_mismatch: a.pruned_hash_mismatch + b.pruned_hash_mismatch,
        matching_kept: a.matching_kept + b.matching_kept,
        blocking_emitted: a.blocking_emitted + b.blocking_emitted,
    }
}

/// Number of hash-bit implication clauses emitted per (shape, combo) by
/// the baseline encoder. Matches `HASH_BITS = 31` in `lib.rs` and the
/// `baseline_per_shape = combos * 31` accounting in `k15_prune_audit.rs`.
const BASELINE_CLAUSES_PER_COMBO: usize = 31;

fn report_aggregate(label: &str, agg: &PruneStats) {
    let pct = |n: usize| -> f64 {
        if agg.total == 0 {
            0.0
        } else {
            100.0 * n as f64 / agg.total as f64
        }
    };
    let baseline_clauses = agg.total * BASELINE_CLAUSES_PER_COMBO;
    let body_reduction = if baseline_clauses == 0 {
        0.0
    } else {
        100.0 * (1.0 - agg.blocking_emitted as f64 / baseline_clauses as f64)
    };
    eprintln!("=== {label} ===");
    eprintln!("  total combos:           {:>14}", agg.total);
    eprintln!(
        "  pruned subtree-non-min: {:>14}  ({:>6.3}%)",
        agg.pruned_subtree_nonmin,
        pct(agg.pruned_subtree_nonmin)
    );
    eprintln!(
        "  pruned root-Undef:      {:>14}  ({:>6.3}%)",
        agg.pruned_root_undef,
        pct(agg.pruned_root_undef)
    );
    eprintln!(
        "  pruned hash-mismatch:   {:>14}  ({:>6.3}%)",
        agg.pruned_hash_mismatch,
        pct(agg.pruned_hash_mismatch)
    );
    eprintln!(
        "  matching kept:          {:>14}  ({:>8.5}%)",
        agg.matching_kept,
        pct(agg.matching_kept)
    );
    eprintln!("  baseline body-clauses:  {:>14}", baseline_clauses);
    eprintln!(
        "  blocking emitted:       {:>14}  ({:>6.3}% body-clause reduction)",
        agg.blocking_emitted, body_reduction
    );
}

#[test]
fn k17_shape_count_matches_catalan() {
    assert_eq!(K17_SHAPES, CATALAN[K17_INTERNAL]);
    assert_eq!(K17_SHAPES, 1430);
}

/// 3-shape sanity probe (~30 s + ~30-60 s for the K=15 pre-compute).
/// Catches regressions in `build_tree_with_subtree_check` or the
/// `canon_size_class_through_k15` cache without running the full
/// stratified sweep.
#[test]
fn k17_prune_quick_sample() {
    let target = Canon::Mul(Box::new(Canon::Var0), Box::new(Canon::Var1));

    let t_init = Instant::now();
    let size_class = canon_size_class_through_k15();
    let init_secs = t_init.elapsed().as_secs_f64();
    eprintln!(
        "canon_size_class_through_k15 first-build: {:.2} s ({} distinct canons)",
        init_secs,
        size_class.len(),
    );

    // Three representative shape IDs spread across [0, 1430).
    let sample_ids: Vec<u16> = vec![0, 715, 1429];

    let mut agg = PruneStats::default();
    for &shape_id in &sample_ids {
        let t = Instant::now();
        let s = audit_one_shape_k17(shape_id, &target, size_class);
        let elapsed = t.elapsed().as_secs_f64();
        eprintln!(
            "  shape={:>5} elapsed={:>5.2}s subtree={} undef={} hashmiss={} kept={}",
            shape_id,
            elapsed,
            s.pruned_subtree_nonmin,
            s.pruned_root_undef,
            s.pruned_hash_mismatch,
            s.matching_kept,
        );
        agg = sum_stats(&agg, &s);
    }

    report_aggregate("K=17 quick-sample (3 shapes)", &agg);

    // Sanity bounds. We expect aggressive subtree-nonmin filtering at
    // K=17 (the K=15 layer alone adds ~10 M new canons, so most subtrees
    // hit a K' < 17 size class). Use a soft floor of 95% body-clause
    // reduction at the 31× baseline.
    let baseline_clauses = agg.total * BASELINE_CLAUSES_PER_COMBO;
    let body_reduction = 100.0 * (1.0 - agg.blocking_emitted as f64 / baseline_clauses as f64);
    assert!(
        body_reduction >= 95.0,
        "K=17 prune-quick-sample expected ≥95% body-clause reduction; got {body_reduction:.3}%"
    );
}

/// Stratified-sample K=17 audit across the full 1430-shape space.
/// Tallies Items 8 (subtree-non-K-min) + 31 (root-Undef) + hash-mismatch
/// + matching-kept across ~50 evenly-spaced shapes and prints the
/// K=15-vs-K=17 ratio comparison.
///
/// Wall-clock: roughly 5-15 minutes after the ~30-60 s K=15 pre-compute,
/// scaling linearly with the sample size.
#[test]
#[ignore = "scans 50 K=17 shapes (~5-15 min); run with --ignored"]
fn k17_prune_stratified_sample() {
    let target = Canon::Mul(Box::new(Canon::Var0), Box::new(Canon::Var1));

    eprintln!("=== K=17 §13.11.18 follow-on: Items 8 + 31 prune-ratio audit ===");
    eprintln!();
    eprintln!(
        "Target: Mul(Var0, Var1), shapes={K17_SHAPES}, leaves/shape={K17_LEAVES}, combos/shape={}",
        K17_ALPHABET.pow(K17_LEAVES as u32),
    );
    eprintln!();

    let t_init = Instant::now();
    let size_class = canon_size_class_through_k15();
    let init_secs = t_init.elapsed().as_secs_f64();
    eprintln!(
        "canon_size_class_through_k15 first-build: {:.2} s ({} distinct canons in K∈{{1..15}})",
        init_secs,
        size_class.len(),
    );
    eprintln!();

    // 50 evenly-spaced shape IDs across [0, 1430). Stride = 1430/50 ≈ 28.6;
    // use 1430/50 = 28 with the final shape pinned to 1429 to cover the tail.
    let target_n: usize = 50;
    let stride = (K17_SHAPES + target_n - 1) / target_n;
    let mut sample_ids: Vec<u16> = (0..K17_SHAPES).step_by(stride).map(|i| i as u16).collect();
    if *sample_ids.last().unwrap() != (K17_SHAPES - 1) as u16 {
        sample_ids.push((K17_SHAPES - 1) as u16);
    }
    eprintln!("Sampling {} shapes (stride {})", sample_ids.len(), stride);
    eprintln!();

    eprintln!(
        "{:>5} | {:>8} | {:>9} {:>8} {:>9} | {:>5}",
        "shape", "time(s)", "subtree", "undef", "hashmiss", "kept"
    );
    eprintln!("{}", "-".repeat(5 + 3 + 8 + 3 + 9 + 1 + 8 + 1 + 9 + 3 + 5));

    let mut agg = PruneStats::default();
    let t_total = Instant::now();
    for &shape_id in &sample_ids {
        let t = Instant::now();
        let s = audit_one_shape_k17(shape_id, &target, size_class);
        let elapsed = t.elapsed().as_secs_f64();
        eprintln!(
            "{:>5} | {:>8.2} | {:>9} {:>8} {:>9} | {:>5}",
            shape_id,
            elapsed,
            s.pruned_subtree_nonmin,
            s.pruned_root_undef,
            s.pruned_hash_mismatch,
            s.matching_kept,
        );
        agg = sum_stats(&agg, &s);
    }
    let total_secs = t_total.elapsed().as_secs_f64();
    eprintln!();
    eprintln!(
        "Wall-clock for {} shapes: {:.1} s ({:.2} s/shape)",
        sample_ids.len(),
        total_secs,
        total_secs / sample_ids.len() as f64,
    );
    eprintln!();

    report_aggregate("K=17 stratified sample", &agg);
    eprintln!();

    // K=15 reference values from the §13.11.18-implementation measurement
    // recorded in the prompt (see also `tests/k15_prune_audit.rs`):
    //   subtree-non-K-min: 62.94%
    //   root-Undef:         4.93%
    //   hash-mismatch:     32.13%
    //   matching kept:      ~0.00003%
    //   body-clause reduction: 96.774%
    let k15_subtree = 62.94_f64;
    let k15_undef = 4.93_f64;
    let k15_hashmiss = 32.13_f64;
    let k15_kept = 0.00003_f64;
    let k15_reduction = 96.774_f64;

    let pct = |n: usize| 100.0 * n as f64 / agg.total as f64;
    let k17_subtree = pct(agg.pruned_subtree_nonmin);
    let k17_undef = pct(agg.pruned_root_undef);
    let k17_hashmiss = pct(agg.pruned_hash_mismatch);
    let k17_kept = pct(agg.matching_kept);
    let baseline_clauses = agg.total * BASELINE_CLAUSES_PER_COMBO;
    let k17_reduction = 100.0 * (1.0 - agg.blocking_emitted as f64 / baseline_clauses as f64);

    eprintln!("=== K=15 vs K=17 filter-ratio comparison ===");
    eprintln!(
        "{:<28} | {:>10} | {:>10} | {:>10}",
        "category", "K=15 (%)", "K=17 (%)", "delta (pp)"
    );
    eprintln!("{}", "-".repeat(28 + 3 + 10 + 3 + 10 + 3 + 10));
    let row = |name: &str, a: f64, b: f64| {
        eprintln!(
            "{:<28} | {:>10.4} | {:>10.4} | {:>+10.4}",
            name,
            a,
            b,
            b - a
        );
    };
    row("Item 8 subtree-non-K-min", k15_subtree, k17_subtree);
    row("Item 31 root-Undef", k15_undef, k17_undef);
    row("Hash-mismatch (free)", k15_hashmiss, k17_hashmiss);
    row("Matching kept", k15_kept, k17_kept);
    row("Body-clause reduction", k15_reduction, k17_reduction);

    eprintln!();
    eprintln!(
        "If `1 - reduction` shrinks ~k× from K=15 to K=17, the prune's\n\
         constant-factor speedup likewise grows ~k× (assuming SAT-solve\n\
         wall-clock is roughly proportional to body-clause count)."
    );
    let k15_residual = 1.0 - k15_reduction / 100.0;
    let k17_residual = 1.0 - k17_reduction / 100.0;
    let factor = if k17_residual > 0.0 {
        k15_residual / k17_residual
    } else {
        f64::INFINITY
    };
    eprintln!(
        "K=15 residual ({:.4}%) / K=17 residual ({:.4}%) = {:.2}× implied speedup ratio.",
        k15_residual * 100.0,
        k17_residual * 100.0,
        factor,
    );

    // Sanity floors: at K=17 we expect MORE filtering than K=15, not
    // less, because (a) Item 8's size_class is now richer (covers K=15)
    // and (b) Mul(Var0,Var1) is rarer in R_17 than Add(Var0,Var1) is in
    // R_15. Use a soft floor of 95% body-clause reduction.
    assert!(
        k17_reduction >= 95.0,
        "K=17 stratified sample expected ≥95% body-clause reduction; got {k17_reduction:.3}%"
    );
}
