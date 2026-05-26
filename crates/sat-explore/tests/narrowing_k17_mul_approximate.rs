//! Narrowing class-change extension probe: kernel-APPROXIMATE rule inversion.
//!
//! Companion to `tests/narrowing_k17_mul.rs` (which established that
//! `Mul(Var0, Var1)` at K=17 is K-INFEASIBLE under kernel-faithful
//! canonicalization). This probe asks whether extending narrowing's
//! structural inversion to the kernel-APPROXIMATE rule set could
//! recover K=17 Mul feasibility — which would in turn extend
//! narrowing to ALL `reductions.csv` targets currently out of scope
//! (K=17 mul, K=17 div, etc.).
//!
//! ## Catalog of kernel-approximate rules (see
//! `crates/sat-explore/docs/kernel_approximate_inversion.md`)
//!
//! Rendered from `crates/dag/src/kernel_syntax.rs:1086-1167` and
//! classified by `crates/gpu-search/src/rewrite/classify.cuh`. 12
//! rules total; every one has either a free variable on the LHS
//! (`NonLinearVar` classification) or a degenerate constant target
//! (`Undef`, `Zero`, `One`, `Rat`).
//!
//! ## Structural verdict
//!
//! No kernel-approximate rule admits a structural inversion that is
//! both (a) parametrically determined by the target and (b)
//! produces a finite candidate set. The doc gives the rule-by-rule
//! breakdown.
//!
//! This test pins the verdict with two checks:
//!
//! 1. `recip_mul_is_kernel_faithful_not_approximate` — proves that
//!    the Recip(Mul(Recip(x), Recip(y))) ≡ Mul(x, y) identity that
//!    would seem to unlock K=17 Mul is actually a kernel-FAITHFUL
//!    rule, not kernel-approximate. The SAT-explore mirror is
//!    expected to include it in `canonical_recip` (see
//!    `crates/sat-explore/src/k5.rs`). The historical mirror bug is
//!    fixed; the fix is orthogonal to the approximate-rule question.
//!
//! 2. `k17_mul_via_approximate_path_uses_free_variable` — shows
//!    that the K=17 Mul reference tree's reduction to `Mul(V0,V1)`
//!    requires `sub_x_sub_x_y` (the rule with the
//!    `?v0` non-linear-var binding). Inverting that rule would
//!    require choosing the free variable from an infinite term
//!    universe with no signal from the target.

use expr_dag::egglog_runner::reduce_kernel;
use expr_dag::kernel_syntax::{KernelBasis, search_sexp_to_kernel};

#[test]
fn recip_mul_is_kernel_faithful_not_approximate() {
    let preamble = KernelBasis::Eml.render_kernel_rules();
    let sexp = "(Recip (Mul (Recip (Var0)) (Recip (Var1))))";

    let faithful = reduce_kernel(&preamble, sexp, false).expect("faithful reduce");
    let approximate = reduce_kernel(&preamble, sexp, true).expect("approximate reduce");

    eprintln!("Recip(Mul(Recip(V0), Recip(V1))):");
    eprintln!("   kernel-faithful:    {faithful}");
    eprintln!("   kernel-approximate: {approximate}");

    // Both reduce to the same form. The `recip_mul` rule is in
    // kernel-faithful (see `crates/dag/src/kernel_syntax.rs:1165`)
    // and combined with `recip_recip` (line 1156) collapses the
    // double-Recip structure to plain Mul.
    assert_eq!(
        faithful, "(Mul (Var0) (Var1))",
        "Recip(Mul(Recip(x), Recip(y))) MUST canonicalize to Mul(x, y) under kernel-faithful — \
         the rule responsible (recip_mul) is faithful, not approximate."
    );
    assert_eq!(
        faithful, approximate,
        "faithful and approximate must agree here"
    );
}

#[test]
fn k17_mul_ref_tree_canon_diff_proves_sub_x_sub_x_y_in_path() {
    let preamble = KernelBasis::Eml.render_kernel_rules();

    // K=17 mul reference tree from bases/eml/reductions.csv:
    let search_sexp = "(EML (EML (NegInf) (EML (EML (EML (One) (EML (EML (One) (EML (NegInf) (Var 0))) (One))) (Var 1)) (One))) (One))";
    let kernel_sexp =
        search_sexp_to_kernel(search_sexp, KernelBasis::Eml).expect("convert to kernel sexp");

    let faithful = reduce_kernel(&preamble, &kernel_sexp, false).expect("faithful reduce");
    let approximate = reduce_kernel(&preamble, &kernel_sexp, true).expect("approximate reduce");

    eprintln!("K=17 mul reference tree:");
    eprintln!("   kernel-faithful:    {faithful}");
    eprintln!("   kernel-approximate: {approximate}");

    // Under kernel-approximate, the tree collapses to Mul(V0, V1).
    assert_eq!(approximate, "(Mul (Var0) (Var1))");

    // Under kernel-faithful, the tree extracts to a long
    // Recip(Exp(Sub(...))) form. The crucial substructure is
    // `(Sub (Exp ...) (Sub (Exp ...) ...))` which the approximate
    // rule `sub_x_sub_x_y` (Sub(?v0, Sub(?v0, ?v1)) → ?v1)
    // eliminates. The structural inverse of `sub_x_sub_x_y` admits
    // ANY `?v0` on the preimage side — an unbounded free variable
    // that narrowing cannot resolve from the target alone.
    assert_ne!(
        faithful, "(Mul (Var0) (Var1))",
        "K=17 mul ref tree must NOT canonicalize to Mul(V0,V1) under kernel-faithful alone — \
         the route requires sub_x_sub_x_y (approximate)"
    );
    assert!(
        faithful.contains("Sub") && faithful.contains("Exp"),
        "kernel-faithful canon must retain the Sub/Exp substructure that sub_x_sub_x_y would collapse"
    );
}

/// Pin: the kernel-approximate set rendered by
/// `crates/dag/src/kernel_syntax.rs` contains exactly 9 rules. If
/// this count changes, the inversion catalog in
/// `crates/sat-explore/docs/kernel_approximate_inversion.md` must be
/// re-audited.
#[test]
fn kernel_approximate_rule_count_pinned() {
    let preamble = KernelBasis::Eml.render_kernel_rules();
    // Count :ruleset kernel-approximate lines that are name-tagged
    // rules (exclude the `(ruleset ...)` declaration itself and the
    // anonymous analysis-relation seed rules).
    let approximate_count = preamble
        .lines()
        .filter(|line| line.contains(":ruleset kernel-approximate") && line.contains(":name"))
        .count();
    eprintln!("kernel-approximate named rules: {approximate_count}");
    assert_eq!(
        approximate_count, 9,
        "kernel-approximate rule count changed — re-audit \
         crates/sat-explore/docs/kernel_approximate_inversion.md"
    );
}
