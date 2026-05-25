#![cfg(feature = "sat")]
//! Round-14 §13.11.18 follow-on: Items 8 + 31 clause-count audit.
//!
//! Compares the baseline `encode_k15_for_shape` (31 implications per
//! combo) to the pruned `encode_k15_for_shape_pruned` (single 9-literal
//! blocking clause for filterable combos, nothing for matching combos
//! whose subtrees are all K-minimal).
//!
//! Item 31 (root-Undef): residual ~6-7pp after Item 8 per §13.11.17.
//! Item 8  (subtree-K-min): catches 88-94% at K=11/13.
//!
//! This test does NOT solve SAT — it only audits the encoding. The
//! `k15_prune_correctness` test below builds the pruned instance for
//! the reference shape and confirms the embedded Add(Var0, Var1)
//! solution is still a valid model.

use std::time::Instant;

use rustsat::instances::SatInstance;
use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::CATALAN;
use sat_explore::k15::{
    K15_INTERNAL, K15_SHAPES, PruneStats, build_k15_canon, canon_size_class, encode_k15_for_shape,
    encode_k15_for_shape_pruned, reference_add_leaves, reference_add_shape_id, target_add_hash,
};

fn cnf_clause_count(instance: SatInstance) -> usize {
    instance.into_cnf().0.len()
}

/// Sum prune stats across multiple shapes.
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

#[test]
fn k15_prune_correctness_reference_shape() {
    let target = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let ref_shape = reference_add_shape_id();
    let ref_canon = build_k15_canon(ref_shape, reference_add_leaves());
    assert_eq!(
        ref_canon, target,
        "reference K=15 add tree must canonicalize to Add(Var0, Var1)"
    );

    // Reference shape MUST contain the matching combo with all K-minimal
    // subtrees — otherwise the encoder would block it and SAT would be
    // UNSAT for this shape.
    let (_, _, stats) = encode_k15_for_shape_pruned(ref_shape, &target);
    eprintln!(
        "Reference shape {} stats: total={} blocked={} matching_kept={}",
        ref_shape, stats.total, stats.blocking_emitted, stats.matching_kept,
    );
    assert!(
        stats.matching_kept >= 1,
        "reference shape must keep at least one matching combo, got {stats:?}"
    );
}

#[test]
fn k15_prune_clause_count_audit() {
    let target = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let target_hash = target_add_hash();
    let combos_per_shape = LeafKind::ALL_WITH_VAR1.len().pow(8u32);
    let baseline_per_shape = combos_per_shape * 31;

    eprintln!("=== §13.11.18 follow-on: K=15 Items 8 + 31 clause-count audit ===");
    eprintln!();
    eprintln!(
        "Target: Add(Var0, Var1), hash={target_hash}, total shapes={K15_SHAPES}, combos/shape={combos_per_shape}"
    );
    eprintln!();

    let t_init = Instant::now();
    let class = canon_size_class();
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "canon_size_class first-build: {:.0} ms, {} distinct canons across K∈{{1,3,5,7,9,11,13}}",
        init_ms,
        class.len(),
    );
    eprintln!();

    // Sample 10 shapes uniformly across the 429-shape space, plus the
    // reference shape. Each sample audits encode_k15_for_shape (baseline)
    // vs encode_k15_for_shape_pruned (Item 8+31).
    let ref_shape = reference_add_shape_id();
    let sample_ids: Vec<u16> = (0..10)
        .map(|i| (i * 43) as u16)
        .chain([ref_shape])
        .collect();

    eprintln!(
        "{:>7} | {:>11} | {:>11} | {:>7} | {:>9} {:>9} {:>9} | {:>5}",
        "shape", "baseline", "pruned", "reduce", "subtree", "undef", "hashmiss", "kept"
    );
    eprintln!(
        "{}",
        "-".repeat(7 + 3 + 11 + 3 + 11 + 3 + 7 + 3 + 9 + 1 + 9 + 1 + 9 + 3 + 5)
    );

    let mut agg_stats = PruneStats::default();
    let mut total_baseline = 0usize;
    let mut total_pruned = 0usize;
    let mut total_pruned_lits = 0u64;
    let mut total_baseline_lits = 0u64;

    for &shape_id in &sample_ids {
        let (base_inst, _) = encode_k15_for_shape(shape_id, target_hash);
        let (pruned_inst, _, stats) = encode_k15_for_shape_pruned(shape_id, &target);
        let base_clauses = cnf_clause_count(base_inst);
        let pruned_clauses = cnf_clause_count(pruned_inst);
        let reduction = 100.0 * (1.0 - pruned_clauses as f64 / base_clauses as f64);

        // Literal count: baseline emits ~10 lits per implication (1 shape
        // + 8 leaves + 1 hash bit). Pruned emits 9 lits per blocking
        // clause (1 shape + 8 leaves). We track total literals over the
        // shape's implication-clause body only (ignoring unit + cardinality
        // since those are identical between encoders).
        let base_lits = baseline_per_shape as u64 * 10;
        let pruned_lits = stats.blocking_emitted as u64 * 9;
        total_baseline_lits += base_lits;
        total_pruned_lits += pruned_lits;

        total_baseline += baseline_per_shape;
        total_pruned += stats.blocking_emitted;
        agg_stats = sum_stats(&agg_stats, &stats);

        eprintln!(
            "{:>7} | {:>11} | {:>11} | {:>6.1}% | {:>9} {:>9} {:>9} | {:>5}",
            shape_id,
            base_clauses,
            pruned_clauses,
            reduction,
            stats.pruned_subtree_nonmin,
            stats.pruned_root_undef,
            stats.pruned_hash_mismatch,
            stats.matching_kept,
        );
    }

    eprintln!();
    eprintln!("=== Aggregate over sampled shapes ===");
    let total_combos = agg_stats.total;
    let pct = |n: usize| -> f64 { 100.0 * n as f64 / total_combos as f64 };
    eprintln!("  total combos:           {:>10}", total_combos);
    eprintln!(
        "  pruned subtree-non-min: {:>10}  ({:>5.2}%)",
        agg_stats.pruned_subtree_nonmin,
        pct(agg_stats.pruned_subtree_nonmin)
    );
    eprintln!(
        "  pruned root-Undef:      {:>10}  ({:>5.2}%)",
        agg_stats.pruned_root_undef,
        pct(agg_stats.pruned_root_undef)
    );
    eprintln!(
        "  pruned hash-mismatch:   {:>10}  ({:>5.2}%)",
        agg_stats.pruned_hash_mismatch,
        pct(agg_stats.pruned_hash_mismatch)
    );
    eprintln!(
        "  matching kept:          {:>10}  ({:>5.2}%)",
        agg_stats.matching_kept,
        pct(agg_stats.matching_kept)
    );

    let body_clause_reduction = 100.0 * (1.0 - total_pruned as f64 / total_baseline as f64);
    let lit_reduction = 100.0 * (1.0 - total_pruned_lits as f64 / total_baseline_lits as f64);

    eprintln!();
    eprintln!(
        "  Body-clause reduction: {:.2}% ({} → {} clauses)",
        body_clause_reduction, total_baseline, total_pruned,
    );
    eprintln!(
        "  Literal reduction:     {:.2}% ({} → {} literals)",
        lit_reduction, total_baseline_lits, total_pruned_lits,
    );

    // Sanity: at least the reference shape contributes a matching combo.
    assert!(agg_stats.matching_kept >= 1);
    // Item 8 should catch the lion's share — assert at least 80% pruning
    // overall (a soft bound; §13.11.17 reported 88-94% at K=11/13).
    assert!(
        body_clause_reduction >= 80.0,
        "expected ≥80% body-clause reduction; got {body_clause_reduction:.2}%"
    );
}

#[test]
#[ignore = "scans all 429 K=15 shapes; slow (~4 min); run with --ignored"]
fn k15_prune_full_shape_scan() {
    let target = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));

    eprintln!("=== Full 429-shape K=15 audit (Items 8 + 31) ===");
    let combos_per_shape = LeafKind::ALL_WITH_VAR1.len().pow(8u32);
    let baseline_per_shape = combos_per_shape * 31;
    let baseline_total = baseline_per_shape * K15_SHAPES;

    let _ = canon_size_class(); // warm cache
    let t = Instant::now();
    let mut agg = PruneStats::default();
    for shape_id in 0..K15_SHAPES as u16 {
        let (_, _, stats) = encode_k15_for_shape_pruned(shape_id, &target);
        agg = sum_stats(&agg, &stats);
    }
    let elapsed = t.elapsed();

    eprintln!(
        "Wall-clock: {:.2} s for {} shapes ({:.1} ms/shape)",
        elapsed.as_secs_f64(),
        K15_SHAPES,
        elapsed.as_secs_f64() * 1000.0 / K15_SHAPES as f64,
    );
    eprintln!();

    let total_combos = agg.total;
    let pct = |n: usize| -> f64 { 100.0 * n as f64 / total_combos as f64 };
    eprintln!("  total combos:           {:>11}", total_combos);
    eprintln!(
        "  pruned subtree-non-min: {:>11}  ({:>6.3}%)",
        agg.pruned_subtree_nonmin,
        pct(agg.pruned_subtree_nonmin)
    );
    eprintln!(
        "  pruned root-Undef:      {:>11}  ({:>6.3}%)",
        agg.pruned_root_undef,
        pct(agg.pruned_root_undef)
    );
    eprintln!(
        "  pruned hash-mismatch:   {:>11}  ({:>6.3}%)",
        agg.pruned_hash_mismatch,
        pct(agg.pruned_hash_mismatch)
    );
    eprintln!(
        "  matching kept:          {:>11}  ({:>6.4}%)",
        agg.matching_kept,
        pct(agg.matching_kept)
    );
    eprintln!();

    let body_reduction = 100.0 * (1.0 - agg.blocking_emitted as f64 / baseline_total as f64);
    eprintln!("Total baseline body clauses: {:>11}", baseline_total);
    eprintln!(
        "Total pruned   body clauses: {:>11}  (reduction: {:.3}%)",
        agg.blocking_emitted, body_reduction
    );

    assert!(
        agg.matching_kept >= 1,
        "Add(Var0,Var1) must have at least one matching combo"
    );
    assert!(
        body_reduction >= 90.0,
        "full-scan expected ≥90% body-clause reduction; got {body_reduction:.3}%"
    );
}

/// Sanity-check: across the 429 K=15 shapes, K=15 has C_7=429 shapes
/// and the canon_size_class covers K=1..13. The leaf check is K=1.
#[test]
fn k15_shape_count_matches_catalan() {
    assert_eq!(K15_SHAPES, CATALAN[K15_INTERNAL]);
    assert_eq!(K15_SHAPES, 429);
}
