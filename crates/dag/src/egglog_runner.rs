//! Shared egglog runner for generated kernel rules.

use egglog::EGraph;
use egglog::scheduler::{Matches, Scheduler, SchedulerId};

/// A scheduler that limits matches per rule per step.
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

/// Run a kernel-rendered rule schedule.
///
/// The C++ `EgglogRuleRenderer` emits two rulesets:
/// `kernel-faithful` for rules whose egglog translation exactly matches
/// the kernel rule semantics, and `kernel-approximate` for rules that are
/// still mathematically useful but whose egglog execution model is not a
/// perfect mirror of pool-handle matching or overflow. The TT audit uses
/// both today so it behaves like the existing EML audit: an equivalence
/// oracle that finds missed symbolic merges, not a proof that every merge
/// is reachable by the runtime's ordered first-match pass.
fn run_kernel_schedule(
    egraph: &mut EGraph,
    sched_id: SchedulerId,
    include_approximate: bool,
) -> Result<(), String> {
    for _ in 0..30 {
        let faithful = egraph
            .step_rules_with_scheduler(sched_id, "kernel-faithful")
            .map_err(|e| format!("kernel-faithful: {e}"))?;
        let approximate = if include_approximate {
            egraph
                .step_rules_with_scheduler(sched_id, "kernel-approximate")
                .map_err(|e| format!("kernel-approximate: {e}"))?
                .updated
        } else {
            false
        };
        if !faithful.updated && !approximate {
            break;
        }
    }
    Ok(())
}

/// Print e-graph size stats (enabled by EGRAPH_STATS=1 env var).
fn log_stats(egraph: &EGraph, label: &str) {
    if std::env::var("EGRAPH_STATS").is_ok() {
        let n = egraph.num_tuples();
        eprintln!("[stats] {label}: {n} tuples");
    }
}

/// Reduce with the generated kernel-rendered rulesets.
pub fn reduce_kernel(
    preamble: &str,
    sexp: &str,
    include_approximate: bool,
) -> Result<String, String> {
    let mut egraph = EGraph::default();
    egraph.seminaive = true;

    // Load rules
    let commands = egraph
        .parse_program(None, preamble)
        .map_err(|e| format!("parse rules: {e}"))?;
    egraph
        .run_program(commands)
        .map_err(|e| format!("load rules: {e}"))?;

    // Inject candidate
    let commands = egraph
        .parse_program(None, &format!("(let $candidate {sexp})"))
        .map_err(|e| format!("parse inject: {e}"))?;
    egraph
        .run_program(commands)
        .map_err(|e| format!("inject: {e}"))?;

    // Run schedule with bounded scheduler
    let sched_id = egraph.add_scheduler(Box::new(BoundedScheduler {
        max_matches_per_rule: 100,
    }));

    log_stats(&egraph, "input");
    run_kernel_schedule(&mut egraph, sched_id, include_approximate)?;
    log_stats(&egraph, "after kernel rules");

    // Extract
    let commands = egraph
        .parse_program(None, "(extract $candidate)")
        .map_err(|e| format!("parse extract: {e}"))?;
    let outputs = egraph
        .run_program(commands)
        .map_err(|e| format!("extract: {e}"))?;

    outputs
        .last()
        .map(|o| o.to_string().trim().to_string())
        .ok_or_else(|| "no output from extract".to_string())
}

/// Return whether two kernel expressions end up in the same e-class under the
/// generated kernel rule schedule.
pub fn kernel_equivalent(
    preamble: &str,
    lhs: &str,
    rhs: &str,
    include_approximate: bool,
) -> Result<bool, String> {
    Ok(kernel_equivalence_mismatches(
        preamble,
        &[(lhs.to_owned(), rhs.to_owned())],
        include_approximate,
    )?
    .is_empty())
}

/// Return the indices of kernel expression pairs that do not end up in the same
/// e-class under the generated kernel rule schedule.
pub fn kernel_equivalence_mismatches(
    preamble: &str,
    pairs: &[(String, String)],
    include_approximate: bool,
) -> Result<Vec<usize>, String> {
    let mut egraph = EGraph::default();
    egraph.seminaive = true;

    let commands = egraph
        .parse_program(None, preamble)
        .map_err(|e| format!("parse rules: {e}"))?;
    egraph
        .run_program(commands)
        .map_err(|e| format!("load rules: {e}"))?;

    let mut inject = String::new();
    for (idx, (lhs, rhs)) in pairs.iter().enumerate() {
        inject.push_str(&format!("(let $lhs{idx} {lhs}) (let $rhs{idx} {rhs})\n"));
    }
    let commands = egraph
        .parse_program(None, &inject)
        .map_err(|e| format!("parse inject: {e}"))?;
    egraph
        .run_program(commands)
        .map_err(|e| format!("inject: {e}"))?;

    let sched_id = egraph.add_scheduler(Box::new(BoundedScheduler {
        max_matches_per_rule: pairs.len().saturating_mul(16).max(16),
    }));
    run_kernel_schedule(&mut egraph, sched_id, include_approximate)?;

    let mut mismatches = Vec::new();
    collect_equivalence_mismatches(&mut egraph, 0, pairs.len(), &mut mismatches)?;
    Ok(mismatches)
}

fn collect_equivalence_mismatches(
    egraph: &mut EGraph,
    start: usize,
    end: usize,
    mismatches: &mut Vec<usize>,
) -> Result<(), String> {
    if start == end {
        return Ok(());
    }

    let mut checks = String::new();
    for idx in start..end {
        checks.push_str(&format!("(check (= $lhs{idx} $rhs{idx}))\n"));
    }
    let commands = egraph
        .parse_program(None, &checks)
        .map_err(|e| format!("parse equality checks {start}..{end}: {e}"))?;
    if egraph.run_program(commands).is_ok() {
        return Ok(());
    }

    if end - start == 1 {
        mismatches.push(start);
        return Ok(());
    }

    let mid = start + (end - start) / 2;
    collect_equivalence_mismatches(egraph, start, mid, mismatches)?;
    collect_equivalence_mismatches(egraph, mid, end, mismatches)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel_syntax::KernelBasis;

    fn assert_kernel_reduces_to(
        basis: KernelBasis,
        input: &str,
        expected: &str,
        include_approximate: bool,
    ) {
        let preamble = basis.render_kernel_rules();
        let result = reduce_kernel(&preamble, input, include_approximate).unwrap();
        assert_eq!(
            result, expected,
            "\n  input:    {input}\n  expected: {expected}\n  got:      {result}"
        );
    }

    #[test]
    fn faithful_kernel_rule_reduces_ln_exp() {
        assert_kernel_reduces_to(KernelBasis::Eml, "(Ln (Exp (Var0)))", "(Var0)", false);
    }

    #[test]
    fn approximate_kernel_rules_are_explicitly_toggled() {
        let preamble = KernelBasis::Eml.render_kernel_rules();
        let input = "(Sub (Var0) (Var0))";
        let faithful = reduce_kernel(&preamble, input, false).unwrap();
        assert_eq!(faithful, input);

        let approximate = reduce_kernel(&preamble, input, true).unwrap();
        assert_eq!(
            approximate, "(Rat (bigrat (from-string \"0\") (from-string \"1\")))",
            "sub_self should only fire when kernel-approximate is included"
        );
    }

    #[test]
    fn kernel_equivalent_reports_rule_reachability() {
        let preamble = KernelBasis::Eml.render_kernel_rules();
        assert!(kernel_equivalent(&preamble, "(Ln (Exp (Var0)))", "(Var0)", false).unwrap());
        assert!(
            kernel_equivalent(
                &preamble,
                "(Add (Exp (Var0)) (Var1))",
                "(Add (Var1) (Exp (Var0)))",
                false
            )
            .unwrap()
        );
        assert!(
            kernel_equivalent(
                &preamble,
                "(Mul (Exp (Var0)) (Var1))",
                "(Mul (Var1) (Exp (Var0)))",
                false
            )
            .unwrap()
        );
        assert!(
            !kernel_equivalent(
                &preamble,
                "(Sub (Var0) (Var0))",
                "(Rat (bigrat (bigint 0) (bigint 1)))",
                false
            )
            .unwrap()
        );
        assert!(
            kernel_equivalent(
                &preamble,
                "(Sub (Var0) (Var0))",
                "(Rat (bigrat (bigint 0) (bigint 1)))",
                true
            )
            .unwrap()
        );
    }

    /// Soundness pin: form 537 of EML R_7 (the audit's first non-trivial
    /// `ln` hit). Expanded from witness, this is
    ///   eml(NegInf, eml(eml(NegInf, Var0), 1))
    /// = exp(-inf) - ln(exp(exp(-inf)-ln(Var0)) - ln(1))
    /// = -ln(exp(-ln(Var0)) - 0)
    /// = -ln(1/Var0)
    /// = ln(Var0)
    ///
    /// A previous experiment (multiset-wrapping `MulSet({Rat 1, x})` with a
    /// loose `mul_set_inverse_cancel` rule) erroneously unified Var0 with
    /// Rat 1 here because `multiset-contains` matched the same e-class for
    /// both ?recip_x and ?x bindings after `recip_one` collapsed
    /// Recip(Rat 1) into Rat 1's class. The current direct-pattern
    /// `mul_inverse_cancel` does NOT have this bug because the pattern
    /// `(Mul ?v0 (Recip ?v0))` requires the same e-class to literally
    /// occupy both positions in the Mul enode, which doesn't happen in
    /// this form. This test guards against any future re-introduction.
    #[test]
    fn form_537_reduces_to_ln_var0_not_var0() {
        let preamble = KernelBasis::Eml.render_kernel_rules();
        let sexp = "(Sub (Exp (NegInf)) (Ln (Sub (Exp (Sub (Exp (NegInf)) (Ln (Var0)))) (Ln (Rat (bigrat (bigint 1) (bigint 1)))))))";
        let r = reduce_kernel(&preamble, sexp, true).expect("reduce");
        assert_eq!(r, "(Ln (Var0))");
    }

    /// Direct check: `(Var0)` and `(Ln (Var0))` MUST NOT end up unified
    /// in the e-class when reducing form 537. Equating them is unsound.
    #[test]
    fn form_537_does_not_unify_var0_with_ln_var0() {
        let preamble = KernelBasis::Eml.render_kernel_rules();
        let mut egraph = EGraph::default();
        egraph.seminaive = true;

        let cmds = egraph
            .parse_program(None, &preamble)
            .expect("parse preamble");
        egraph.run_program(cmds).expect("load preamble");

        let inject = "(let $form (Sub (Exp (NegInf)) (Ln (Sub (Exp (Sub (Exp (NegInf)) (Ln (Var0)))) (Ln (Rat (bigrat (bigint 1) (bigint 1)))))))) \
                      (let $not_var0 (Var0))";
        let cmds = egraph.parse_program(None, inject).expect("parse inject");
        egraph.run_program(cmds).expect("inject candidates");

        let sched_id = egraph.add_scheduler(Box::new(BoundedScheduler {
            max_matches_per_rule: 100,
        }));
        run_kernel_schedule(&mut egraph, sched_id, true).expect("saturate");

        let check_var0 = egraph
            .parse_program(None, "(check (= $form $not_var0))")
            .expect("parse");
        assert!(
            egraph.run_program(check_var0).is_err(),
            "form 537 must not unify with (Var0) — that would be unsound"
        );
    }
}
