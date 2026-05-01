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
}
