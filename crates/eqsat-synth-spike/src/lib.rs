//! Reverse equality saturation as a K-minimal synthesis primitive.
//!
//! See `docs/research/k_minimal_synthesis_strategies.md` §8.8 for the
//! design rationale. This crate is a calibration spike: we measure
//! what K* the budget reaches when running a forward+reverse equality
//! saturation that knows about both the canonical kernel vocabulary
//! and an `(EML Expr Expr)` constructor with `:cost 1`.
//!
//! The fundamental hypothesis is that, given:
//!   - the existing kernel-faithful rule set (the ~50 rules in
//!     `crates/gpu-search/src/theory/common/standard_rules.cuh`,
//!     mirrored in `crates/dag/src/kernel_syntax.rs`),
//!   - a small set of inverse rules (the inverses of the structural
//!     `LnExp`/`ExpLn`/`SubLnLn` rules),
//!   - and a faithful fold `(Sub (Exp ?x) (Ln ?y)) → (EML ?x ?y)`,
//! reverse equality saturation can synthesise an EML tree for a
//! given target kernel expression if you give it enough e-graph
//! budget. The extraction cost model (`EML :cost 1`, all kernel
//! constructors `:cost 0 :unextractable`) picks the shortest EML
//! tree if any was reached.
//!
//! The output of interest is the **K*(B) calibration curve**: at
//! e-graph node budget B, what is the K of the smallest EML tree
//! that extraction returns?

use egglog::EGraph;
use egglog::scheduler::{Matches, Scheduler};

/// Reverse-eqsat-only ruleset; deliberately tiny.
///
/// These are the inverse rules that build kernel structure on top
/// of existing expressions so the EML fold rule can match.
///
/// The naïve inverse `?x → (Ln (Exp ?x))` is well-defined but
/// useless on its own: it adds `Ln`/`Exp` wrappers but never builds
/// the `(Sub (Exp _) (Ln _))` skeleton the fold rule needs. The
/// inverses below specifically target that skeleton.
///
/// They are aggressively gated: each rule only fires when the
/// e-graph already contains a constructor that could be matched by
/// the corresponding forward rule. This bounds growth — each reverse
/// rule produces at most O(existing e-class count) new e-nodes per
/// step instead of unboundedly many fresh skeleton candidates.
pub const REVERSE_RULES: &str = r#"
;; ============================================================
;; Reverse rules. See module-doc above for the design rationale.
;; ============================================================

;; --- Inverse of `sub_x_zero`: ?x ≡ (Sub ?x 0)  GATED ON ?x = Exp(_) ---
;;
;; The forward rule `Sub(?x, 0) → ?x` simplifies away `Sub`. The
;; raw inverse would explode (every e-class would gain a Sub).
;; We gate it on the LHS being `Exp(_)` — the only EML left child.
;; That keeps the e-graph growth bounded to one new Sub per Exp.
(rule ((= ex (Exp ?inner)) (HasFp ex))
      ((union ex (Sub ex (Rat (bigrat (bigint 0) (bigint 1))))))
      :ruleset reverse :name "rev_sub_x_zero_from_exp")

;; --- Inverse of `ln_one`: 0 ≡ (Ln 1)  FIRES ONCE PER e-graph ---
;;
;; Builds the (Ln 1) ≡ 0 link. Cheap: only adds (Ln (Rat 1/1)) once.
;; This is the only path that produces `Ln(1)` from a `0` so the
;; fold's `(Ln ?b)` slot has a `Ln`-headed match.
;;
;; Egglog can't run empty-LHS rules (divides by zero), so we gate
;; on the trivial existence of the `Rat 0/1` e-class, which the
;; faithful HasFp seeding ensures is always there once any
;; expression has been canonicalised.
(rule ((= z (Rat (bigrat (bigint 0) (bigint 1)))))
      ((union z (Ln (Rat (bigrat (bigint 1) (bigint 1))))))
      :ruleset reverse :name "rev_ln_one")

;; --- Inverse of `ln_neginf`: (Undef) ≡ (Ln (NegInf))   ALWAYS ON ---
;;
;; Needed for K=5 neg, which builds via NegInf in the EML left slot.
;; Actually NOT — see K=5 path below; (NegInf) is the EML left arg
;; and doesn't need Ln. Kept here only as a placeholder if a later
;; rule needs the bridge.
;;
;; Commented out: produces an Undef e-class that pollutes
;; downstream reasoning. Re-enable only if K=5 specifically needs it.
;;
;; (rule ()
;;       ((union (Undef) (Ln (NegInf))))
;;       :ruleset reverse :name "rev_ln_neginf")

;; --- Inverse of `exp_neginf`: 0 ≡ (Exp (NegInf))   GATED ---
;;
;; Bridges (NegInf)-headed leaves to `Exp(_)` so the EML left slot
;; can be filled when the search-basis form uses NegInf as a leaf.
;; Gated on existing 0-class as for rev_ln_one.
(rule ((= z (Rat (bigrat (bigint 0) (bigint 1)))))
      ((union z (Exp (NegInf))))
      :ruleset reverse :name "rev_exp_neginf")

;; --- Inverse of `ln_exp`: ?x ≡ (Ln (Exp ?x))  GATED ON existing Sub ---
;;
;; For the right child of EML we need `Ln(?b)`. The faithful
;; rule produces `Ln(?b)` only if we have a `Sub(?a, ?b)` where
;; `?b` is already an `Exp(_)` or `Rat(1/1)` — but generally we
;; want to bridge an arbitrary leaf to a `Ln(Exp(_))` form.
;;
;; Gated on the LHS being a Sub right-child: this rule only fires
;; on `?x` that appears as the second argument of a Sub, which is
;; the position the fold needs `Ln(?b)` in.
(rule ((= s (Sub ?a ?b)) (HasFp s))
      ((union ?b (Ln (Exp ?b))))
      :ruleset reverse :name "rev_ln_exp_for_sub_rhs")

;; --- Inverse of `sub_zero_ln`: (Ln (Recip ?v)) ≡ (Sub 0 (Ln ?v))  ALWAYS ON ---
;;
;; The faithful rule collapses `Sub(0, Ln v)` to `Ln(Recip v)`.
;; Reversed, this lets a `Ln(Recip _)` term decompose into a Sub
;; of two Ln nodes — possibly feeding the EML fold pattern.
(rule ((= e (Ln (Recip ?v))) (HasFp e))
      ((union e (Sub (Rat (bigrat (bigint 0) (bigint 1))) (Ln ?v))))
      :ruleset reverse :name "rev_sub_zero_ln")

;; --- Bridge for K=7: ?x ≡ (Sub (Exp (Rat 1/1)) (Sub (Exp (Rat 1/1)) ?x)) ---
;;
;; This is the rule that potentially unlocks K=7 (target `Ln(Var0)`).
;; The forward chain has `Sub(?a, Sub(?a, ?b)) → ?b` (`sub_x_sub_x_y`,
;; an approximate rule). Reversed, this tells us that any `?x` is
;; equal to `Sub(?a, Sub(?a, ?x))` for any `?a` — in particular for
;; `?a = Exp(1)`. Combined with the EML fold this produces a
;; two-level EML tree for any `Ln(?x)`.
;;
;; This rule is gated on `?x = Ln(_)` because we only want to apply
;; it where the resulting Sub-skeleton has a chance to fold to EML:
;; the outer Sub's RHS needs to head with Ln (which `Sub(Exp(1), ?x)`
;; reduces to `Sub(Exp(1), Ln(_))` after `ln_exp` re-canonicalises).
;;
;; SOUNDNESS: `Sub(?a, Sub(?a, ?x)) = ?x` is the `sub_x_sub_x_y`
;; approximate rule. It's sound on finite values; the EML domain
;; restricts to extended reals, so we accept this as an approximate
;; equivalence in line with the kernel-approximate ruleset.
(rule ((= ln_x (Ln ?x)) (HasFp ln_x) (HasFp ?x))
      ((let e1 (Exp (Rat (bigrat (bigint 1) (bigint 1)))))
       (union ln_x (Sub e1 (Sub e1 ln_x))))
      :ruleset reverse :name "rev_sub_x_sub_x_y_for_ln")
"#;

/// A reverse-eqsat preamble for the EML basis (max 2 variables).
///
/// This is a complete egglog program: datatype declarations, rule
/// declarations, and the schedule. The caller injects the target
/// expression with `(let $target ...)` and then runs the schedule.
///
/// Built as a single string so it's easy to inspect / dump for the
/// experimental report. The preamble does NOT include the rules
/// from the `kernel_syntax` module because that machinery declares
/// constructors WITHOUT `:cost 0 :unextractable` — and we need that
/// to make extraction pick the EML constructor over the kernel
/// expansion.
pub const REVERSE_EQSAT_PREAMBLE: &str = r#"
;; ============================================================
;; Reverse equality saturation preamble (EML, 2 variables).
;;
;; This is a self-contained egglog program. It mirrors enough of
;; the kernel-faithful rule set from
;; `crates/dag/src/kernel_syntax.rs::render_kernel_rules_for_vars`
;; to canonicalise targets toward EML, plus a small set of inverse
;; rules and a single EML constructor.
;;
;; Cost model:
;;   - `EML` has :cost 1; every EML application adds 1 to the
;;     extracted term's cost.
;;   - All kernel constructors are :cost 0 :unextractable so they
;;     contribute zero cost and are NEVER extracted. Extraction
;;     thus fails (returns the EML constructor's smallest cost
;;     term) if no EML wrapping was found in the e-class.
;; ============================================================

;; ---- Data ----
;;
;; Leaves (`Rat`, `Var0`, `Var1`, `NegInf`, `PosInf`, `Undef`) are
;; extractable but ZERO-cost — they're the leaves of an EML tree.
;; Composite kernel constructors (`Add`, `Sub`, `Mul`, `Ln`, `Exp`,
;; `Recip`) are :unextractable so the extractor refuses to use
;; them — if you want a non-leaf term you must wrap it in EML.
;;
;; EML has :cost 1. So any extracted term's cost is the number of
;; EML applications. If a target's e-class never gets unioned with
;; an EML term, extraction returns just a leaf (which is wrong for
;; non-trivial targets but at least won't EXTRACT_FAILED on
;; well-formed inputs).
(datatype Expr
  (Rat BigRat)
  (Var0)
  (Var1)
  (Undef)
  (NegInf)
  (PosInf)
  (Add  Expr Expr :unextractable)
  (Sub  Expr Expr :unextractable)
  (Mul  Expr Expr :unextractable)
  (Ln   Expr      :unextractable)
  (Exp  Expr      :unextractable)
  (Recip Expr     :unextractable)
  (EML  Expr Expr :cost 1))

;; ---- HasFp: "we've already seen this expression" ----
;;
;; This relation gates the reverse rules so they only fire on
;; e-classes that already exist. Without it, the rewrite
;;   (rewrite ?x (Ln (Exp ?x)))
;; runs unboundedly because every fresh expression is a new ?x.
;; HasFp is seeded by user input and propagated only through the
;; faithful (top-down) analysis.
(relation HasFp (Expr))

;; ---- Rulesets ----
(ruleset faithful)
(ruleset reverse)
(ruleset fold)

;; ---- HasFp propagation (faithful, always-on) ----
;;
;; Whenever the seed expression or any rewrite output references a
;; subexpression, mark it as HasFp. This is a structural-occurrence
;; analysis, not a value analysis: HasFp e ⇐ e appears somewhere in
;; the e-graph after a Rat/Var leaf or a constructor application.
(rule ((= e (Rat ?r)))    ((HasFp e)) :ruleset faithful)
(rule ((= e (Var0)))      ((HasFp e)) :ruleset faithful)
(rule ((= e (Var1)))      ((HasFp e)) :ruleset faithful)
(rule ((= e (Undef)))     ((HasFp e)) :ruleset faithful)
(rule ((= e (NegInf)))    ((HasFp e)) :ruleset faithful)
(rule ((= e (PosInf)))    ((HasFp e)) :ruleset faithful)
(rule ((= e (Add ?a ?b))) ((HasFp e) (HasFp ?a) (HasFp ?b)) :ruleset faithful)
(rule ((= e (Sub ?a ?b))) ((HasFp e) (HasFp ?a) (HasFp ?b)) :ruleset faithful)
(rule ((= e (Mul ?a ?b))) ((HasFp e) (HasFp ?a) (HasFp ?b)) :ruleset faithful)
(rule ((= e (Ln ?a)))     ((HasFp e) (HasFp ?a)) :ruleset faithful)
(rule ((= e (Exp ?a)))    ((HasFp e) (HasFp ?a)) :ruleset faithful)
(rule ((= e (Recip ?a)))  ((HasFp e) (HasFp ?a)) :ruleset faithful)
(rule ((= e (EML ?a ?b))) ((HasFp e) (HasFp ?a) (HasFp ?b)) :ruleset faithful)

;; ---- Faithful kernel rules (subset, mirrored from kernel_syntax) ----
;;
;; This is NOT the full ~50 rule set from the audit pipeline. The
;; rules below are the ones that matter for collapsing EML
;; expansions back to compact form: enough to recognise that
;; `Sub(Exp x, Ln 1) = Sub(Exp x, 0) = Exp x` so the target form is
;; reachable from the EML representation, and vice versa.

(rule ((= e (Ln (Exp ?x))))    ((union e ?x))                                   :ruleset faithful :name "ln_exp")
(rule ((= e (Exp (Ln ?x))))    ((union e ?x))                                   :ruleset faithful :name "exp_ln")
(rule ((= e (Ln (Rat (bigrat (bigint 1) (bigint 1))))))
      ((union e (Rat (bigrat (bigint 0) (bigint 1)))))                          :ruleset faithful :name "ln_one")
(rule ((= e (Exp (Rat (bigrat (bigint 0) (bigint 1))))))
      ((union e (Rat (bigrat (bigint 1) (bigint 1)))))                          :ruleset faithful :name "exp_zero")
(rule ((= e (Exp (NegInf))))
      ((union e (Rat (bigrat (bigint 0) (bigint 1)))))                          :ruleset faithful :name "exp_neginf")
(rule ((= e (Ln (NegInf))))    ((union e (Undef)))                              :ruleset faithful :name "ln_neginf")
(rule ((= e (Sub ?x (Rat (bigrat (bigint 0) (bigint 1))))))
      ((union e ?x))                                                            :ruleset faithful :name "sub_x_zero")
(rule ((= e (Sub (Ln ?a) (Ln ?b))))
      ((union e (Ln (Mul ?a (Recip ?b)))))                                      :ruleset faithful :name "sub_ln_ln")
(rule ((= e (Sub (Rat (bigrat (bigint 0) (bigint 1))) (Ln ?v))))
      ((union e (Ln (Recip ?v))))                                               :ruleset faithful :name "sub_zero_ln")
(rule ((= e (Recip (Recip ?x)))) ((union e ?x))                                 :ruleset faithful :name "recip_recip")
(rule ((= e (Recip (Rat (bigrat (bigint 1) (bigint 1))))))
      ((union e (Rat (bigrat (bigint 1) (bigint 1)))))                          :ruleset faithful :name "recip_one")

;; ---- Faithful fold: this is the rule that ties everything together ----
;;
;; When the e-graph has BOTH a Sub of Exp/Ln AND something that
;; canonicalises to it, mark the e-class with an EML constructor.
;; Crucially, this rule is one-directional: we add EML applications
;; without subsuming the original Sub(Exp(_), Ln(_)) form. That way
;; the kernel constructors are still present for further rewriting,
;; but extraction prefers the EML wrapping.
(rule ((= e (Sub (Exp ?a) (Ln ?b)))
       (HasFp ?a) (HasFp ?b))
      ((union e (EML ?a ?b)))
      :ruleset fold :name "fold_eml")
"#;

/// Reverse-eqsat parameters.
#[derive(Clone, Copy, Debug)]
pub struct CalibrationConfig {
    /// Cap on the per-rule per-step match count (drops excess matches).
    pub matches_per_rule: usize,
    /// Cap on total e-graph tuples; the loop bails out once exceeded.
    pub node_budget: usize,
    /// Maximum top-level iterations of the schedule. Each iteration
    /// alternates `faithful` to fixpoint, one `reverse` step, then
    /// `fold` to fixpoint.
    pub max_iterations: usize,
}

impl CalibrationConfig {
    pub const fn new(matches_per_rule: usize, node_budget: usize, max_iterations: usize) -> Self {
        Self {
            matches_per_rule,
            node_budget,
            max_iterations,
        }
    }
}

/// Bounds match selection per rule per step.
///
/// `BoundedScheduler` only filters which matches get chosen; it
/// doesn't stop the global iteration. We additionally check
/// `egraph.num_tuples()` between rounds to bail out before OOM.
#[derive(Clone)]
struct BoundedScheduler {
    max_matches_per_rule: usize,
}

impl Scheduler for BoundedScheduler {
    fn filter_matches(&mut self, _rule: &str, _ruleset: &str, matches: &mut Matches) -> bool {
        let n = matches.match_size();
        if n <= self.max_matches_per_rule {
            matches.choose_all();
        } else {
            for i in 0..self.max_matches_per_rule {
                matches.choose(i);
            }
        }
        true
    }
}

/// Result of one reverse-saturation run.
#[derive(Clone, Debug)]
pub struct CalibrationResult {
    pub iterations_done: usize,
    pub final_tuples: usize,
    pub extracted: Option<String>,
    pub extracted_cost: Option<i64>,
    /// E-graph size snapshots after each iteration.
    pub size_trace: Vec<usize>,
}

/// Run reverse equality saturation on `target_sexp` and try to
/// extract `$target`. Returns the calibration result.
pub fn run_reverse_eqsat(
    target_sexp: &str,
    config: CalibrationConfig,
) -> Result<CalibrationResult, String> {
    let mut egraph = EGraph::default();
    egraph.seminaive = true;

    // 1. Load the preamble (datatype + rule set, no schedule).
    let cmds = egraph
        .parse_program(None, REVERSE_EQSAT_PREAMBLE)
        .map_err(|e| format!("parse preamble: {e}"))?;
    egraph
        .run_program(cmds)
        .map_err(|e| format!("load preamble: {e}"))?;

    // 2. Load the reverse rules separately so we can disable them
    //    easily for ablation (not exercised yet, but the structure is
    //    here for future work).
    let cmds = egraph
        .parse_program(None, REVERSE_RULES)
        .map_err(|e| format!("parse reverse rules: {e}"))?;
    egraph
        .run_program(cmds)
        .map_err(|e| format!("load reverse rules: {e}"))?;

    // 3. Inject the target expression.
    let inject = format!("(let $target {target_sexp})");
    let cmds = egraph
        .parse_program(None, &inject)
        .map_err(|e| format!("parse inject: {e}"))?;
    egraph
        .run_program(cmds)
        .map_err(|e| format!("inject target: {e}"))?;

    // 4. Schedule: alternate faithful-to-fixpoint, one reverse step,
    //    and fold-to-fixpoint, capped at config.max_iterations.
    let sched_id = egraph.add_scheduler(Box::new(BoundedScheduler {
        max_matches_per_rule: config.matches_per_rule,
    }));

    let mut size_trace = Vec::with_capacity(config.max_iterations);
    let mut iterations_done = 0;
    for iteration in 0..config.max_iterations {
        // Faithful to fixpoint (bounded).
        for _ in 0..16 {
            let step = egraph
                .step_rules_with_scheduler(sched_id, "faithful")
                .map_err(|e| format!("faithful step: {e}"))?;
            if !step.updated {
                break;
            }
        }

        // Fold to fixpoint (cheap, makes EML constructors).
        for _ in 0..4 {
            let step = egraph
                .step_rules_with_scheduler(sched_id, "fold")
                .map_err(|e| format!("fold step: {e}"))?;
            if !step.updated {
                break;
            }
        }

        let pre_reverse_size = egraph.num_tuples();
        size_trace.push(pre_reverse_size);
        iterations_done = iteration + 1;

        if pre_reverse_size >= config.node_budget {
            break;
        }

        // One reverse step. This is the move that grows the e-graph.
        let step = egraph
            .step_rules_with_scheduler(sched_id, "reverse")
            .map_err(|e| format!("reverse step: {e}"))?;
        if !step.updated {
            // No reverse rule fired and faithful was already a
            // fixpoint -> nothing more to do.
            break;
        }
    }

    // Final faithful + fold pass to clean up.
    for _ in 0..16 {
        let step = egraph
            .step_rules_with_scheduler(sched_id, "faithful")
            .map_err(|e| format!("final faithful step: {e}"))?;
        if !step.updated {
            break;
        }
    }
    for _ in 0..4 {
        let step = egraph
            .step_rules_with_scheduler(sched_id, "fold")
            .map_err(|e| format!("final fold step: {e}"))?;
        if !step.updated {
            break;
        }
    }

    let final_tuples = egraph.num_tuples();

    // 5. Try to extract the target as a low-cost term. With all
    //    kernel constructors at :cost 0 :unextractable, if any EML
    //    constructor was unioned into the target's e-class the
    //    extractor will return it.
    let extract_cmds = egraph
        .parse_program(None, "(extract $target)")
        .map_err(|e| format!("parse extract: {e}"))?;
    let extract_result = egraph.run_program(extract_cmds);

    let (extracted, extracted_cost) = match extract_result {
        Ok(outputs) => {
            let extracted = outputs.last().map(|o| o.to_string().trim().to_string());
            // The extract command doesn't directly report cost; we
            // approximate by counting EML constructors in the string.
            let cost = extracted.as_ref().map(|s| count_eml_constructors(s) as i64);
            (extracted, cost)
        }
        Err(err) => {
            // Extraction failure typically means there was NO
            // extractable term in the e-class. Record the error
            // text for the report.
            (Some(format!("EXTRACT_FAILED: {err}")), None)
        }
    };

    Ok(CalibrationResult {
        iterations_done,
        final_tuples,
        extracted,
        extracted_cost,
        size_trace,
    })
}

/// Count the number of `(EML ` substrings in an extracted s-expr.
/// This is the synthesised tree's K (number of EML applications);
/// real K-minimum reported in `reductions.csv` is `2 * num_EML + 1`
/// for binary EML targets.
pub fn count_eml_constructors(s: &str) -> usize {
    s.match_indices("(EML ").count()
}

/// Convert a count of EML applications to the search-basis K.
///
/// For EML with arity 2 every constructor adds 2 to the leaf-count
/// (each EML has 2 children). K is 2N+1 where N is the number of
/// EML applications -- the +1 accounts for the single root leaf
/// when N=0 (degenerate trivial subtree).
pub fn eml_count_to_k(n: usize) -> usize {
    2 * n + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sanity: preamble parses without errors.
    #[test]
    fn preamble_parses() {
        let mut egraph = EGraph::default();
        let cmds = egraph
            .parse_program(None, REVERSE_EQSAT_PREAMBLE)
            .expect("parse preamble");
        egraph.run_program(cmds).expect("run preamble");
        let cmds = egraph
            .parse_program(None, REVERSE_RULES)
            .expect("parse reverse rules");
        egraph.run_program(cmds).expect("run reverse rules");
    }

    /// EML reduction: if we seed `(EML (Var0) (Rat 1/1))` directly
    /// it should extract back as the same EML term.
    #[test]
    fn direct_eml_seed_extracts_eml() {
        let result = run_reverse_eqsat(
            "(EML (Var0) (Rat (bigrat (bigint 1) (bigint 1))))",
            CalibrationConfig::new(1024, 100_000, 16),
        )
        .expect("run");
        let extracted = result.extracted.expect("extracted").clone();
        assert!(
            extracted.contains("(EML"),
            "expected EML constructor in extraction, got: {extracted}"
        );
        assert_eq!(result.extracted_cost, Some(1));
    }

    /// K=3 exp target: kernel form `(Exp (Var0))` should be reachable
    /// from EML form `(EML (Var0) (One))` because
    ///   (EML x y) = (Sub (Exp x) (Ln y))
    ///   (EML (Var0) 1) = (Sub (Exp (Var0)) (Ln 1)) = (Sub (Exp (Var0)) 0) = (Exp (Var0))
    /// going forward. Reverse saturation should find this.
    ///
    /// If this test fails, the inverse rule set or the fold rule is
    /// broken — without K=3 reachable, the technique cannot work at
    /// any K. This is the smallest non-trivial calibration point.
    #[test]
    fn k3_exp_target_reached_at_modest_budget() {
        let result = run_reverse_eqsat("(Exp (Var0))", CalibrationConfig::new(1024, 200_000, 32))
            .expect("run");
        let extracted = result.extracted.as_deref().unwrap_or("<none>").to_string();
        eprintln!(
            "K=3 exp run: iters={} tuples={} extracted={extracted}",
            result.iterations_done, result.final_tuples
        );
        // We expect extraction to succeed and contain an EML
        // constructor, indicating reverse saturation found
        // (EML (Var0) 1) as a representative of the seeded e-class.
        assert!(
            extracted.contains("(EML"),
            "expected EML constructor in extraction, got: {extracted}"
        );
        // K=3 in EML terms is exactly 1 EML application.
        assert_eq!(
            result.extracted_cost,
            Some(1),
            "expected cost=1 (one EML application = K=3), got cost={:?}",
            result.extracted_cost
        );
    }

    /// K=5 neg: kernel form `(Sub 0 (Var0))` should extract as
    /// `(EML (NegInf) (EML (Var0) (One)))`. This is two EML
    /// applications (cost=2).
    ///
    /// The kernel form `(Sub 0 (Var0))` here is the simplified form;
    /// the search-basis form `(Sub (Log (One)) (Var 0))` would
    /// kernel-convert to `(Sub (Ln (Rat 1/1)) (Var0))` which faithful
    /// rules reduce to `(Sub (Rat 0/1) (Var0))`. Either way works as
    /// a seed.
    #[test]
    fn k5_neg_target_reached_at_modest_budget() {
        // Modest budget — K=5 neg saturates in only ~2 iterations at
        // matches_per_rule=64 / 5k tuples.
        let result = run_reverse_eqsat(
            "(Sub (Rat (bigrat (bigint 0) (bigint 1))) (Var0))",
            CalibrationConfig::new(64, 5_000, 4),
        )
        .expect("run");
        let extracted = result.extracted.as_deref().unwrap_or("<none>").to_string();
        eprintln!(
            "K=5 neg run: iters={} tuples={} extracted={extracted}",
            result.iterations_done, result.final_tuples
        );
        assert!(
            extracted.contains("(EML"),
            "expected EML constructor in extraction, got: {extracted}"
        );
        // K=5 = 2 EML applications.
        assert_eq!(
            result.extracted_cost,
            Some(2),
            "expected cost=2 (two EML applications = K=5), got cost={:?}",
            result.extracted_cost
        );
    }

    /// K=7 ln: kernel form `(Ln (Var0))` should extract as
    /// `(EML (One) (EML (EML (One) (Var 0)) (One)))`. Three EML
    /// applications (cost=3).
    #[test]
    fn k7_ln_target_reached_at_modest_budget() {
        let result = run_reverse_eqsat("(Ln (Var0))", CalibrationConfig::new(1024, 200_000, 32))
            .expect("run");
        let extracted = result.extracted.as_deref().unwrap_or("<none>").to_string();
        eprintln!(
            "K=7 ln run: iters={} tuples={} extracted={extracted}",
            result.iterations_done, result.final_tuples
        );
        assert!(
            extracted.contains("(EML"),
            "expected EML constructor in extraction, got: {extracted}"
        );
        // K=7 = 3 EML applications.
        assert_eq!(
            result.extracted_cost,
            Some(3),
            "expected cost=3 (three EML applications = K=7), got cost={:?}",
            result.extracted_cost
        );
    }

    /// K=11 sub: kernel form `(Sub (Var0) (Var1))` should extract as
    /// a 5-EML tree.
    ///
    /// The reference shape from `reductions.csv`:
    ///   (EML (EML (One) (EML (EML (One) (Var 0)) (One)))
    ///        (EML (Var 1) (One)))
    /// = 5 EML applications.
    ///
    /// This test documents the **upper cliff** of the technique: if
    /// it fails (likely), the result is recorded for the calibration
    /// report. Marked `#[ignore]` so it doesn't gate CI — invoke with
    /// `cargo test -p eqsat-synth-spike -- --ignored` to measure.
    #[test]
    #[ignore = "K=11 calibration probe — may fail / time out; that's the expected outcome"]
    fn k11_sub_target_calibration_probe() {
        let result = run_reverse_eqsat(
            "(Sub (Var0) (Var1))",
            CalibrationConfig::new(2048, 1_000_000, 64),
        )
        .expect("run");
        let extracted = result.extracted.as_deref().unwrap_or("<none>").to_string();
        eprintln!(
            "K=11 sub probe: iters={} tuples={} cost={:?} extracted={extracted}",
            result.iterations_done, result.final_tuples, result.extracted_cost,
        );
        // No assertion: this is a calibration probe.
    }
}
