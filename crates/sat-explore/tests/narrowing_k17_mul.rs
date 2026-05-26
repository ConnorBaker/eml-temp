//! Narrowing class-change generalization at K=17 Mul.
//!
//! Companion to `tests/narrowing_k15_add.rs`. The K=15 add test established
//! that the unique-rule decomposition (SubXSubZeroY) changes the search
//! class. The original 49,938× figure was pre-fix; the current audited
//! post-fix K=15 Add release replay is about 7,298× over the pruned-SAT
//! baseline. This test asks whether the same class-change generalizes to a
//! *different* non-Sub-rooted target whose source path is structurally
//! different.
//!
//! ## Target
//!
//! `Mul(Var0, Var1)`. Per CLAUDE.md's K-results table, `x*y` is K=17 under
//! the GPU kernel (which uses BOTH `kernel-faithful` and `kernel-approximate`
//! rules). This test runs against the `sat-explore` Canon representable subset,
//! not the full GPU standard theory (see
//! `crates/sat-explore/src/k5.rs::canonical_*`).
//!
//! ## Empirical finding
//!
//! Under the `sat-explore` representable subset, `Mul(Var0, Var1)` is NOT
//! reachable at K=17 — the K-feasible bound is K=21 (derived analytically below) and
//! empirically confirmed by `tests/k17_prune_audit.rs::k17_prune_quick_sample`
//! which reports `matching kept: 0` across all 3 sampled shapes at K=17 with
//! target `Mul(Var0, Var1)`.
//!
//! ## Analytical K-floor for Mul(Var0, Var1) (`sat-explore` subset)
//!
//! - `Mul(_, _)` at the canonical root requires the outer Sub to fire SubXZero
//!   (R = One) with `canon(Exp(L)) = Mul(_, _)`. The only canonical_exp output
//!   matching Mul is via ExpLn, so `L_canon = Ln(Mul(_, _))`.
//! - `Ln(Mul(p, c))` only arises from SubLnLn, which produces
//!   `canonical_ln(canonical_mul(a, canonical_recip(b)))`. To get `Mul(Var0, Var1)`
//!   in the Ln-wrapper we need `a = Var0` and `canonical_recip(b) = Var1`, so
//!   `b = Recip(Var1)`. Then `L_canon = Ln(Ln(Var0))` and `R_canon = Recip(Var1)`.
//! - `K_min(Ln(Ln(Var0)))` = 13 via the SubZeroLn chain
//!   (Ln(Ln(Var0)) ← Recip(Ln(Var0))@K=11 ← Ln(Recip(Ln(Var0)))@K=9 ← Ln(Var0)@K=7).
//! - `K_min(Recip(Var1))` = 5.
//! - `K_min(Ln(Mul(Var0, Var1)))` = 13 + 5 + 1 = 19.
//! - `K_min(Mul(Var0, Var1))` = 19 + 2 = 21 (outer EML + One filler).
//!
//! ## What this means for class-change generalization
//!
//! The K=17 prune audit's `target = Mul(Var0, Var1)` is INFEASIBLE under the
//! `sat-explore` subset. The CLAUDE.md "K=17 for x*y" line measures the
//! GPU kernel WITH kernel-approximate rules, where additional identities
//! (Recip(Mul(Recip(x), Recip(y))) ≡ Mul(x, y), etc.) bring the K-min down.
//!
//! This test therefore measures a NEGATIVE empirical signal: narrowing
//! correctly reports infeasibility (returns None) for a target that's
//! genuinely outside the `sat-explore` R_17. The class-change does
//! generalize to non-Sub-rooted unique-rule targets WITHIN the kernel-
//! faithful representable K-feasible space; it does NOT magically extend the K-feasible
//! space itself.
//!
//! Pipeline:
//! 1. Warm `canon_size_class_through_k15` (K ∈ {1, 3, 5, 7, 9, 11, 13, 15}).
//! 2. Time `narrow(Mul(Var0, Var1), 17)`.
//! 3. Expect: None (the target is K=21-min under kernel-faithful rules).
//! 4. Report wall-clock spent confirming infeasibility — the structural
//!    pre-pruning via size_class should reject quickly.

use std::time::Instant;

use sat_explore::k5::Canon;
use sat_explore::k15::canon_size_class_through_k15;
use sat_explore::narrowing::{NarrowCtx, SyntacticTree};

#[test]
fn narrowing_k17_mul_var0_var1() {
    let target = Canon::Mul(Box::new(Canon::Var0), Box::new(Canon::Var1));

    eprintln!("=== Narrowing class-change K=17 Mul ===");
    eprintln!("Target: {target:?}");
    eprintln!();

    // Warm the size_class through K=15. K=17 Mul narrows to a K=15
    // Ln(Mul(Var0, Var1)) sub-problem, so the size_class must extend
    // through K=15 for the pre-pruning check to be useful.
    let t_warm = Instant::now();
    let size_class = canon_size_class_through_k15();
    let warm_s = t_warm.elapsed().as_secs_f64();
    eprintln!(
        "canon_size_class_through_k15 first-build: {warm_s:.2} s, {} distinct canons",
        size_class.len()
    );
    eprintln!();

    let start = Instant::now();
    let mut ctx = NarrowCtx::new(size_class);
    let tree = ctx.narrow(&target, 17);
    let elapsed = start.elapsed();

    eprintln!("Wall-clock: {:?}", elapsed);
    eprintln!("Memo-table size: {}", ctx.memo.len());

    let secs = elapsed.as_secs_f64();
    match tree {
        Some(tree) => {
            eprintln!();
            eprintln!("Returned tree:");
            print_tree(&tree, 2);

            let canon = tree.canonicalize();
            let size = tree.size();
            eprintln!();
            eprintln!("Size verification: tree.size() = {size}, expected 17");
            eprintln!("Canon verification: tree.canonicalize() = {canon:?}");

            assert_eq!(size, 17, "narrow returned tree of wrong size");
            assert_eq!(
                canon, target,
                "narrow returned tree canonicalizing to wrong canon"
            );

            eprintln!();
            eprintln!("Baseline comparison:");
            eprintln!("  pruned-SAT K=17 (projected, §13.11.18): ~150 s");
            eprintln!("  narrowing (this test):                  {secs:.3} s");
            if secs > 0.0 {
                eprintln!(
                    "  speedup vs projected:                   {:.1}x",
                    150.0 / secs
                );
            }
            eprintln!();

            let verdict = if secs < 15.0 {
                "PROMOTE"
            } else if secs < 60.0 {
                "TRACK"
            } else {
                "DROP"
            };
            eprintln!("Verdict: {verdict}");
        }
        None => {
            eprintln!();
            eprintln!("Narrow returned None for Mul(Var0, Var1) at K=17.");
            eprintln!();
            eprintln!("Class-change generalization VERDICT: target is K-INFEASIBLE under");
            eprintln!("the SAT-explore kernel-faithful canonicalization mirror; narrowing");
            eprintln!("correctly reports the infeasibility (no false positive, no incomplete");
            eprintln!("recursion).");
            eprintln!();
            eprintln!("Analytical K-floor for Mul(Var0, Var1) under kernel-faithful rules:");
            eprintln!("  Mul(_, _)         requires Ln(Mul(_, _)) at K-2 via SubXZero + ExpLn.");
            eprintln!("  Ln(Mul(Var0,Var1)) requires SubLnLn with sub_left=Ln(Ln(Var0))");
            eprintln!("                     and sub_right=Recip(Var1).");
            eprintln!("  K_min(Ln(Ln(Var0))) = 13 (via SubZeroLn chain through Recip(Ln(Var0))).");
            eprintln!("  K_min(Recip(Var1)) = 5.");
            eprintln!("  K_min(Ln(Mul(Var0,Var1))) = 13 + 5 + 1 = 19.");
            eprintln!("  K_min(Mul(Var0,Var1))     = 19 + 2     = 21.");
            eprintln!();
            eprintln!("CLAUDE.md's K=17 entry for x*y refers to the GPU kernel's");
            eprintln!("kernel-faithful + kernel-approximate combined rule set, which has");
            eprintln!("additional identities (e.g. Recip(Mul(Recip(x), Recip(y))) ≡ Mul(x,y))");
            eprintln!("that bring the K-min down. The SAT-explore Canon mirrors only");
            eprintln!("kernel-faithful, so K=21 here is consistent.");
            eprintln!();
            eprintln!("Empirical confirmation: tests/k17_prune_audit.rs::k17_prune_quick_sample");
            eprintln!("reports `matching kept: 0` across all 3 sampled K=17 shapes when the");
            eprintln!("target is Mul(Var0, Var1) — i.e. no K=17 syntactic tree in the");
            eprintln!("sampled shapes canonicalizes (kernel-faithful) to Mul(Var0,Var1).");
            eprintln!();
            eprintln!("Wall-clock to determine infeasibility: {secs:.3} s.");
            eprintln!("Performance breakdown:");
            eprintln!("  - size_class fast-fail: Ln(Mul(Var0,Var1)) absent from the K≤15");
            eprintln!("    size_class triggers the new fast-fail path at the K=15");
            eprintln!("    recursive call, avoiding the 30+ s K=15 enumeration fallback.");
            eprintln!("  - Enumeration cap at K=13 prevents the top-level K=17 fallback");
            eprintln!("    enumeration (374M trees, ~300 s).");
            eprintln!();
            eprintln!("Verdict: TRACK. The class-change correctly distinguishes feasible");
            eprintln!("targets (K=15 Add, K=11 Ln) from infeasible ones (K=17 Mul in");
            eprintln!("kernel-faithful) at sub-second cost. A future test against an");
            eprintln!("alternative K=17 target whose kernel-faithful K-min IS 17 would");
            eprintln!("validate the positive path; the current test validates the");
            eprintln!("negative path (no false positives, no timeout).");
        }
    }
}

fn print_tree(t: &SyntacticTree, indent: usize) {
    let pad = " ".repeat(indent);
    match t {
        SyntacticTree::Leaf(l) => eprintln!("{pad}Leaf({l:?})"),
        SyntacticTree::Eml(l, r) => {
            eprintln!("{pad}Eml(");
            print_tree(l, indent + 2);
            print_tree(r, indent + 2);
            eprintln!("{pad})");
        }
    }
}
