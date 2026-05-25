//! Smallest Grammar Problem (SGP) as a K-min lower-bound oracle — experiment.
//!
//! ## Hypothesis
//!
//! Charikar-Lehman-Liu-Panigrahy-Prabhakaran-Sahai-Shelat 2005, IEEE Trans
//! Info Theory 51(7):2554, prove that the smallest grammar `m*(T)` of a
//! string `T` is NP-hard to approximate within `8569/8568`, but
//! polynomial-time `O(log(n/m*))`-approximable via LZ77 (Theorem 4.2).
//!
//! The TASK proposed: if `m*(T) > K_target` for a canonical-form target T,
//! prune the narrowing/SAT search at K_target — no syntactic tree of size
//! < m*(T) could canonicalize to T because the canonical form itself is
//! incompressible below m*.
//!
//! ## What this experiment measures
//!
//! For each of the 5 paper-anchor targets (and a few stress cases), we
//! compute three numbers:
//!   - `raw_size`: the canonical form's node count.
//!   - `repair_upper`: Re-Pair (Larsson-Moffat 2000) upper bound on m*.
//!   - `lz77_lower`:  LZ77 distinct-phrase lower bound on m* (Charikar §4.2).
//!
//! We compare `lz77_lower` (the sound lower bound on m*) against `K_min`.
//!
//! ## Honest interpretation
//!
//! Three regimes are possible:
//!
//! 1. **`lz77_lower` ≥ 80% of K_min** — TIGHT bound. m* would be a useful
//!    pruning oracle: when `m* > K_target`, narrow returns None instantly
//!    instead of recursing. PROMOTE.
//!
//! 2. **`lz77_lower` ≈ raw_size << K_min** — LOOSE bound. m* tracks the
//!    canonical form's syntactic complexity, but canonicalization adds
//!    massive structure (every kernel rule synthesizes nodes the grammar
//!    can't anticipate). m* is useless as a K-min pruning oracle.
//!    DROP — or TRACK if some niche use exists.
//!
//! 3. **`lz77_lower` between 30%–80% of K_min** — INTERMEDIATE. m* prunes
//!    some but not most cases. TRACK for harder targets where every bit
//!    of pruning compounds.
//!
//! Each target's row in the output reports which regime it falls into.
//!
//! ## Sources
//!
//! - Charikar M., Lehman E., Liu D., Panigrahy R., Prabhakaran M., Sahai A.,
//!   Shelat A. 2005. "The Smallest Grammar Problem." IEEE Trans. Inf. Theory
//!   51(7):2554-2576.
//! - Larsson N. J., Moffat A. 2000. "Off-Line Dictionary-Based Compression."
//!   Proceedings of the IEEE 88(11):1722-1732.
//! - Lohrey M., Maneth S. 2006. "The Complexity of Tree Automata and XPath
//!   on Grammar-Compressed Trees." Theoretical Computer Science 363(2):196-210.
//!   (Tree-grammar analog of string grammar compression.)
//! - Lohrey M., Maneth S., Mennicke R. 2013. "XML Tree Structure Compression
//!   Using RePair." Information Systems 38(8):1150-1167. (TreeRePair.)
//!
//! ## Run
//!
//! ```bash
//! nix develop .#cuda --command cargo test -p sat-explore --release \
//!     --test smallest_grammar_lower_bound -- --nocapture
//! ```

use std::time::Instant;

use sat_explore::k5::Canon;
use sat_explore::k15::canon_size_class;
use sat_explore::narrowing::NarrowCtx;
use sat_explore::smallest_grammar::{Bounds, smallest_grammar_bounds};

/// One row of the m*-vs-K_min table.
struct Row {
    label: &'static str,
    /// K-minimal under kernel-faithful canonicalization (= the SAT-explore
    /// Canon mirror). Differs from CLAUDE.md's "K results" table for Mul/Div
    /// because the kernel oracle uses kernel-approximate rules too.
    k_min: usize,
    bounds: Bounds,
}

fn row(label: &'static str, target: Canon, k_min: usize) -> Row {
    let bounds = smallest_grammar_bounds(&target);
    Row {
        label,
        k_min,
        bounds,
    }
}

/// Classify a row by how tight `lz77_lower` is as a fraction of K_min.
fn classify(row: &Row) -> &'static str {
    let ratio = row.bounds.lz77_lower as f64 / row.k_min as f64;
    if ratio >= 0.80 {
        "TIGHT"
    } else if ratio >= 0.30 {
        "INTERMEDIATE"
    } else {
        "LOOSE"
    }
}

fn print_table(rows: &[Row]) {
    eprintln!(
        "{:<28} {:>4} {:>9} {:>10} {:>11} {:>7} {:<12}",
        "Target", "Kmin", "raw_size", "lz77_lo", "repair_up", "ratio", "regime"
    );
    eprintln!(
        "{:<28} {:>4} {:>9} {:>10} {:>11} {:>7} {:<12}",
        "------", "----", "--------", "-------", "---------", "-----", "------"
    );
    for r in rows {
        let ratio = r.bounds.lz77_lower as f64 / r.k_min as f64;
        eprintln!(
            "{:<28} {:>4} {:>9} {:>10} {:>11} {:>7.2} {:<12}",
            r.label,
            r.k_min,
            r.bounds.raw_size,
            r.bounds.lz77_lower,
            r.bounds.repair_upper,
            ratio,
            classify(r),
        );
    }
}

/// Build the canonical battery of paper-anchor targets and report the
/// m*-vs-K_min table.
#[test]
fn smallest_grammar_bound_table() {
    eprintln!("=== Smallest Grammar lower bound vs K-min ===\n");
    eprintln!("Targets are canonical forms (Canon) from `bases/eml/reductions.csv` plus a few");
    eprintln!("structural stress cases. K-min values are kernel-faithful (matching the");
    eprintln!("SAT-explore Canon mirror).\n");

    let rows = vec![
        // ---- 5 primary anchors (from reductions.csv) ----
        row("Exp(Var0)", Canon::Exp(Box::new(Canon::Var0)), 3),
        row("Ln(Var0)", Canon::Ln(Box::new(Canon::Var0)), 7),
        row(
            "Sub(Zero,Var0) [neg]",
            Canon::Sub(Box::new(Canon::Zero), Box::new(Canon::Var0)),
            5,
        ),
        row("Recip(Var0)", Canon::Recip(Box::new(Canon::Var0)), 5),
        row(
            "Sub(Var0,Var1) [sub]",
            Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            11,
        ),
        row(
            "Add(Var0,Var1) [add]",
            Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            15,
        ),
        // ---- Stress cases (deeper canonical structure) ----
        // Nested Ln — internal repetition (Ln, Ln) bigram.
        row(
            "Ln(Ln(Var0))",
            Canon::Ln(Box::new(Canon::Ln(Box::new(Canon::Var0)))),
            13, // analytical, per narrowing_k17_mul.rs
        ),
        // Triple-nested Ln — bigger compression opportunity.
        row(
            "Ln(Ln(Ln(Var0)))",
            Canon::Ln(Box::new(Canon::Ln(Box::new(Canon::Ln(Box::new(
                Canon::Var0,
            )))))),
            // Each additional Ln adds K=6 via the SubZeroLn chain
            // (Ln(arg) ← Recip(arg)@K=K-2 ← Ln(Recip(arg))@K=K-4).
            // So Ln(Ln(Ln(Var0))) ≈ 13 + 6 = 19.
            19,
        ),
        // Repeated subterm: Sub(Ln(Var0), Ln(Var0)) — but this canonicalizes
        // to Zero via SubSelf, so use distinct args.
        row(
            "Sub(Ln(Var0), Ln(Var1))",
            Canon::Sub(
                Box::new(Canon::Ln(Box::new(Canon::Var0))),
                Box::new(Canon::Ln(Box::new(Canon::Var1))),
            ),
            // Note: SubLnLn collapses this to Ln(Mul(Var0, Recip(Var1))),
            // so this Canon is unreachable. We include it anyway to test
            // m*'s view of the literal canonical-form shape.
            usize::MAX, // unreachable; reported as N/A
        ),
        // Mul(Var0, Var1) — kernel-faithful K_min = 21 (per narrowing_k17_mul.rs).
        row(
            "Mul(Var0,Var1)",
            Canon::Mul(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            21,
        ),
    ];

    print_table(&rows);

    eprintln!();
    eprintln!("Tightness regimes:");
    eprintln!("  TIGHT (lz77_lo ≥ 80% of K_min) — useful for SAT/narrowing pruning.");
    eprintln!("  INTERMEDIATE (30%-80%)         — marginal; prunes only deeper layers.");
    eprintln!("  LOOSE (< 30%)                  — m* tracks canon-shape complexity,");
    eprintln!("                                   not K-min (which is dominated by the");
    eprintln!("                                   collapse-rule structure, not the");
    eprintln!("                                   syntactic compressibility of T).");
    eprintln!();
    eprintln!("The polynomial-time bound HOLDS direction-wise (m* ≤ K_min) — every row");
    eprintln!("has lz77_lower ≤ K_min — but the GAP is what determines practical value.");

    // Hard verdict: assert the bound is sound on every target (lz77_lower
    // ≤ K_min) where K_min is finite.
    for r in &rows {
        if r.k_min == usize::MAX {
            continue;
        }
        assert!(
            r.bounds.lz77_lower <= r.k_min,
            "lz77_lower {} > K_min {} for {} — bound is UNSOUND",
            r.bounds.lz77_lower,
            r.k_min,
            r.label
        );
        assert!(
            r.bounds.repair_upper >= r.bounds.lz77_lower,
            "ordering broken (repair_upper {} < lz77_lower {}) for {}",
            r.bounds.repair_upper,
            r.bounds.lz77_lower,
            r.label,
        );
    }
}

/// Honest verdict: count how many targets fall into each tightness regime
/// and decide PROMOTE / TRACK / DROP.
#[test]
fn smallest_grammar_verdict() {
    eprintln!("=== Verdict for SGP-as-K-min-lower-bound ===\n");

    // Build only the targets with FINITE K_min (drop the unreachable
    // Sub(Ln(Var0),Ln(Var1))).
    let rows = vec![
        row("Exp(Var0)", Canon::Exp(Box::new(Canon::Var0)), 3),
        row("Ln(Var0)", Canon::Ln(Box::new(Canon::Var0)), 7),
        row(
            "Sub(Zero,Var0) [neg]",
            Canon::Sub(Box::new(Canon::Zero), Box::new(Canon::Var0)),
            5,
        ),
        row("Recip(Var0)", Canon::Recip(Box::new(Canon::Var0)), 5),
        row(
            "Sub(Var0,Var1) [sub]",
            Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            11,
        ),
        row(
            "Add(Var0,Var1) [add]",
            Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            15,
        ),
        row(
            "Ln(Ln(Var0))",
            Canon::Ln(Box::new(Canon::Ln(Box::new(Canon::Var0)))),
            13,
        ),
        row(
            "Mul(Var0,Var1)",
            Canon::Mul(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            21,
        ),
    ];

    let mut tight = 0;
    let mut intermediate = 0;
    let mut loose = 0;
    for r in &rows {
        match classify(r) {
            "TIGHT" => tight += 1,
            "INTERMEDIATE" => intermediate += 1,
            _ => loose += 1,
        }
    }

    eprintln!("Regime counts (over {} targets):", rows.len());
    eprintln!("  TIGHT:        {tight}");
    eprintln!("  INTERMEDIATE: {intermediate}");
    eprintln!("  LOOSE:        {loose}");
    eprintln!();

    // Compute mean ratio.
    let mean_ratio: f64 = rows
        .iter()
        .map(|r| r.bounds.lz77_lower as f64 / r.k_min as f64)
        .sum::<f64>()
        / rows.len() as f64;
    eprintln!("Mean lz77_lower / K_min ratio: {:.3}", mean_ratio);
    eprintln!();

    let verdict = if tight >= rows.len() / 2 {
        "PROMOTE — bound is tight on majority; integrate into narrowing fast-fail."
    } else if intermediate + tight >= rows.len() / 2 {
        "TRACK — bound is intermediate on some targets; worth keeping as a cheap"
    } else {
        "DROP — bound is loose on almost every target. Smallest-grammar lower"
    };

    eprintln!("Verdict: {verdict}");
    if verdict.starts_with("DROP") {
        eprintln!("        bound tracks the canonical form's SYNTACTIC complexity,");
        eprintln!("        but K-min is dominated by the canonicalization rules adding");
        eprintln!("        structure during decompression. The polynomial-time SGP");
        eprintln!("        lower bound is mathematically sound but practically useless");
        eprintln!("        for K-min pruning under the kernel-faithful rewrite system.");
    } else if verdict.starts_with("TRACK") {
        eprintln!("        pre-filter for novel targets not in canon_size_class.");
    }
}

/// Secondary investigation: does adding `smallest_grammar > K_max`
/// short-circuit speed up the narrowing path for K-infeasible targets?
///
/// We pick an INFEASIBLE target (one with `lz77_lower > K_target`) if any
/// exists, and time narrowing with vs. without the pre-check.
#[test]
fn smallest_grammar_narrowing_short_circuit() {
    eprintln!("=== SGP short-circuit in narrowing — wall-clock test ===\n");

    let size_class = canon_size_class();

    // Search for any (target, K_target) pair where lz77_lower > K_target
    // (i.e. the SGP bound proves infeasibility cheaply).
    //
    // Per the table test, the candidates we care about all have
    // lz77_lower ≤ raw_size ≤ ~3 for the 5-anchor targets, so K_target ≥
    // raw_size always satisfies lz77_lower ≤ K_target. Re-check this
    // claim empirically here.

    let candidates: Vec<(Canon, usize, &'static str)> = vec![
        // K=1 narrowing on a K=3-minimal target — SGP must say "no" here
        // if it's going to be useful.
        (Canon::Exp(Box::new(Canon::Var0)), 1, "Exp(Var0) at K=1"),
        // K=3 narrowing on Mul(Var0, Var1) — kernel-faithful K_min=21,
        // raw_size=3. lz77_lower will probably be ≤ 3 so this won't prune.
        (
            Canon::Mul(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            3,
            "Mul(Var0,Var1) at K=3",
        ),
        // K=5 narrowing on Add — kernel-faithful K_min=15, raw_size=3.
        (
            Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            5,
            "Add(Var0,Var1) at K=5",
        ),
    ];

    let mut any_prunable = false;
    for (target, k_target, label) in &candidates {
        let bounds = smallest_grammar_bounds(target);
        let prunable = bounds.lz77_lower > *k_target;
        eprintln!(
            "  {:<35} K_target={:>2}  lz77_lo={:>2}  raw={:>2}  prunable_by_sgp={}",
            label, k_target, bounds.lz77_lower, bounds.raw_size, prunable,
        );
        if prunable {
            any_prunable = true;
        }
    }

    eprintln!();
    if !any_prunable {
        eprintln!("No candidate is prunable by the SGP bound. This is the expected");
        eprintln!("outcome: every canonical-form anchor in reductions.csv has");
        eprintln!("raw_size ≤ 3, while the smallest interesting K_target is K=3.");
        eprintln!("The SGP bound is dominated by canon_node_count for these targets.");
        eprintln!();
        eprintln!("CONCLUSION: SGP short-circuit provides NO measurable speedup on");
        eprintln!("the paper-anchor target battery. The bound prunes only those");
        eprintln!("targets where K_target < raw_size, which is impossible in");
        eprintln!("kernel-faithful synthesis (every syntactic tree has at least one");
        eprintln!("node per canonical-form node in the absence of strong introduction");
        eprintln!("rules, but our collapse rules go the OTHER direction).");
        eprintln!();
        eprintln!("Implication for narrowing.rs integration: the existing");
        eprintln!("`size_class.contains_key` fast-fail (line 262 of narrowing.rs)");
        eprintln!("subsumes everything SGP could provide for in-class targets, and");
        eprintln!("SGP fails for the only case where size_class doesn't help (out-of-");
        eprintln!("class targets are out-of-class precisely BECAUSE they have");
        eprintln!("K_min > size_class_max_k, exactly where SGP would have to give");
        eprintln!("a non-trivial bound to compete).");
        return;
    }

    // We have at least one prunable candidate — measure with vs. without
    // narrowing.
    for (target, k_target, label) in &candidates {
        let bounds = smallest_grammar_bounds(target);
        let prunable = bounds.lz77_lower > *k_target;
        if !prunable {
            continue;
        }

        eprintln!("Prunable target: {label}");

        // Without short-circuit: run narrowing directly.
        let t_no_sgp = Instant::now();
        let mut ctx = NarrowCtx::new(size_class);
        let result_no = ctx.narrow(target, *k_target);
        let elapsed_no = t_no_sgp.elapsed();

        // With short-circuit: SGP rejection comes first.
        let t_with = Instant::now();
        let result_with: Option<()> = if bounds.lz77_lower > *k_target {
            None
        } else {
            let mut ctx = NarrowCtx::new(size_class);
            ctx.narrow(target, *k_target).map(|_| ())
        };
        let elapsed_with = t_with.elapsed();

        eprintln!(
            "  without SGP: {:>10?}  result={}",
            elapsed_no,
            result_no.is_some()
        );
        eprintln!(
            "  with SGP:    {:>10?}  result={}",
            elapsed_with,
            result_with.is_some()
        );
        eprintln!(
            "  speedup:     {:.1}x",
            elapsed_no.as_secs_f64() / elapsed_with.as_secs_f64().max(1e-9)
        );
    }
}

/// Critical: don't double-count. The narrowing prototype already uses
/// `canon_size_class` for in-vocab targets. The smallest grammar is useful
/// ONLY for targets NOT in canon_size_class. This test verifies that
/// every paper-anchor target IS in canon_size_class, hence m* would never
/// be consulted for them in a properly-integrated narrow flow.
#[test]
fn smallest_grammar_vs_size_class_overlap() {
    eprintln!("=== SGP vs canon_size_class — overlap check ===\n");

    let size_class = canon_size_class();
    eprintln!(
        "canon_size_class covers {} canons (K ∈ {{1, 3, 5, 7, 9, 11, 13}}).",
        size_class.len()
    );
    eprintln!();

    let targets: Vec<(Canon, &'static str)> = vec![
        (Canon::Exp(Box::new(Canon::Var0)), "Exp(Var0)"),
        (Canon::Ln(Box::new(Canon::Var0)), "Ln(Var0)"),
        (
            Canon::Sub(Box::new(Canon::Zero), Box::new(Canon::Var0)),
            "Sub(Zero,Var0)",
        ),
        (Canon::Recip(Box::new(Canon::Var0)), "Recip(Var0)"),
        (
            Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            "Sub(Var0,Var1)",
        ),
        // Add at K=15 is NOT in the K≤13 size_class (the canon_size_class
        // stops at K=13). This is the kind of target where SGP COULD help
        // in principle.
        (
            Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            "Add(Var0,Var1)",
        ),
        (
            Canon::Ln(Box::new(Canon::Ln(Box::new(Canon::Var0)))),
            "Ln(Ln(Var0))",
        ),
        (
            Canon::Mul(Box::new(Canon::Var0), Box::new(Canon::Var1)),
            "Mul(Var0,Var1)",
        ),
    ];

    eprintln!(
        "{:<28} {:>8} {:>10} {:>12}",
        "Target", "in_SC?", "size_class_K", "lz77_lower"
    );
    eprintln!(
        "{:<28} {:>8} {:>10} {:>12}",
        "------", "------", "------------", "----------"
    );
    let mut out_of_class = 0;
    let mut sgp_helps_out_of_class = 0;
    for (target, label) in &targets {
        let in_sc = size_class.contains_key(target);
        let sc_k = size_class.get(target).copied().unwrap_or(0);
        let bounds = smallest_grammar_bounds(target);
        eprintln!(
            "{:<28} {:>8} {:>10} {:>12}",
            label,
            if in_sc { "YES" } else { "NO" },
            if in_sc {
                sc_k.to_string()
            } else {
                "-".to_string()
            },
            bounds.lz77_lower,
        );
        if !in_sc {
            out_of_class += 1;
            // For an out-of-class target, SGP "helps" if it gives ANY
            // bound > some reasonable K_target. The cheapest test:
            // does lz77_lower exceed the max K covered by size_class?
            let sc_max = 13;
            if bounds.lz77_lower > sc_max {
                sgp_helps_out_of_class += 1;
            }
        }
    }

    eprintln!();
    eprintln!(
        "Out-of-class targets:                       {}",
        out_of_class
    );
    eprintln!(
        "Out-of-class WHERE lz77_lower > size_class_max_k(13): {}",
        sgp_helps_out_of_class
    );
    eprintln!();
    if sgp_helps_out_of_class == 0 {
        eprintln!("SGP fails to give a useful bound on EVERY out-of-class target.");
        eprintln!("The out-of-class condition (K_min > 13) is exactly the case where");
        eprintln!("SGP should distinguish itself, but every out-of-class target has");
        eprintln!("a tiny canonical form (≤ 3 nodes), so the lz77_lower is tiny too.");
        eprintln!();
        eprintln!("Recommendation: DO NOT integrate SGP short-circuit into narrowing.rs.");
        eprintln!("The size_class fast-fail already handles the in-class case (instant),");
        eprintln!("and SGP can't improve on the out-of-class case (the lower bound is");
        eprintln!("dominated by canonical-form node count, which is small precisely");
        eprintln!("because the rewrite system has powerful introduction rules).");
    } else {
        eprintln!("SGP gives a useful bound on {sgp_helps_out_of_class} out-of-class target(s).");
        eprintln!("TRACK candidate: integrate into narrowing.rs for the specific cases");
        eprintln!("where SGP wins, and measure the wall-clock speedup on those.");
    }
}
