//! Shared egglog runner: load rules, inject expression, run bounded schedule, extract.

use egglog::EGraph;
use egglog::scheduler::{Matches, Scheduler, SchedulerId};

use crate::Base;
use crate::cost::CostModel;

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

/// Assemble the egglog preamble: datatype + rule files.
pub fn assemble_preamble(base: &dyn Base, cost_model: &CostModel, rule_files: &[String]) -> String {
    let mut program = cost_model.to_egglog_datatype(&base.egglog_constructors());
    for path in rule_files {
        let rules = std::fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("Error reading {path}: {e}");
            std::process::exit(1);
        });
        program.push('\n');
        program.push_str(&rules);
    }
    program
}

/// Saturate the analysis ruleset (up to `limit` steps).
fn saturate_analysis(egraph: &mut EGraph, limit: usize) -> Result<(), String> {
    for _ in 0..limit {
        let r = egraph
            .step_rules("analysis")
            .map_err(|e| format!("analysis: {e}"))?;
        if !r.updated {
            break;
        }
    }
    Ok(())
}

/// Run the standard schedule: analysis → lower → collapse → simplify → explore.
fn run_standard_schedule(egraph: &mut EGraph, sched_id: SchedulerId) -> Result<(), String> {
    for _ in 0..10 {
        saturate_analysis(egraph, 100)?;
        egraph
            .step_rules("lower")
            .map_err(|e| format!("lower: {e}"))?;
        egraph
            .step_rules("collapse")
            .map_err(|e| format!("collapse: {e}"))?;
        for _ in 0..3 {
            let r = egraph
                .step_rules_with_scheduler(sched_id, "simplify")
                .map_err(|e| format!("simplify: {e}"))?;
            if !r.updated {
                break;
            }
        }
        egraph
            .step_rules_with_scheduler(sched_id, "explore")
            .map_err(|e| format!("explore: {e}"))?;
        saturate_analysis(egraph, 100)?;
    }
    Ok(())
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

/// Phase-separated schedule (eggcc-inspired).
///
/// Prevents the cascade: arith creates Divs → lower converts Divs to
/// Exp(Sub(Log,Log)) → Exp collapse creates more Sub/Add → arith sees
/// more Div targets → repeat. Phase separation breaks step arith→lower.
///
/// Phase 1 (arith + simplify + explore, NO lowering):
///   Term-growing rules (Div distribution, fraction inversion) run alongside
///   simplify. NOTE: Phase 1 is NOT "no Exp/Log" — simplify creates Exp/Log
///   from EML expansion, hyp definitions, etc. The key invariant is that
///   without lowering, new Divs created by arith don't become Exp/Log nodes.
///
/// Phase 2 (lower + analysis + collapse):
///   Converts arithmetic to Exp/Log. Runs until convergence or max iterations.
///
/// Phase 3 (simplify + collapse + explore, NO lowering, NO arith):
///   Exp/Log identities run on a stable set of nodes. The One = Exp($Zero)
///   merge from Phase 2 means Div(One, Exp(x)) matches Div(Exp(a), Exp(b)),
///   but without arith creating new Divs, this doesn't cascade.
fn run_phased_schedule(egraph: &mut EGraph, sched_id: SchedulerId) -> Result<(), String> {
    log_stats(egraph, "input");
    // Phase 1: Arithmetic simplification (no lowering).
    // Capped at 5 iterations. Key simplifications (Div(a,a)→One,
    // factoring, etc.) happen by iter 2-3. Iterations 4+ mostly add
    // alternative representations that Phase 2 lowering blows up.
    // Measured: 10 iterations → 15K tuples → Phase 2 1.3M.
    //           3 iterations → 326 tuples → Phase 2 1.7K.
    for p1_iter in 0..5 {
        saturate_analysis(egraph, 100)?;
        for _ in 0..3 {
            let r = egraph
                .step_rules_with_scheduler(sched_id, "arith")
                .map_err(|e| format!("arith: {e}"))?;
            if !r.updated {
                break;
            }
        }
        for _ in 0..3 {
            let r = egraph
                .step_rules_with_scheduler(sched_id, "simplify")
                .map_err(|e| format!("simplify p1: {e}"))?;
            if !r.updated {
                break;
            }
        }
        egraph
            .step_rules_with_scheduler(sched_id, "explore")
            .map_err(|e| format!("explore p1: {e}"))?;
        log_stats(egraph, &format!("phase 1 iter {p1_iter}"));
    }

    log_stats(egraph, "after phase 1");
    // Phase 2: Lower arithmetic to Exp/Log (with convergence check)
    for _ in 0..10 {
        let r = egraph
            .step_rules("lower")
            .map_err(|e| format!("lower: {e}"))?;
        saturate_analysis(egraph, 100)?;
        let r2 = egraph
            .step_rules("collapse")
            .map_err(|e| format!("collapse p2: {e}"))?;
        if !r.updated && !r2.updated {
            break;
        }
    }

    log_stats(egraph, "after phase 2");
    // Phase 3: Transcendental simplification (no lowering, no arith).
    // Limited to 3 iterations. With 130 bidirectional simplify rules,
    // the e-graph grows superlinearly each iteration (~2x per iter).
    // 3 iterations is enough to find most identities while keeping the
    // e-graph manageable (observed: 113→499 at iter 2 vs 59K at iter 9).
    for i in 0..3 {
        saturate_analysis(egraph, 100)?;
        egraph
            .step_rules("collapse")
            .map_err(|e| format!("collapse p3: {e}"))?;
        for _ in 0..3 {
            let r = egraph
                .step_rules_with_scheduler(sched_id, "simplify")
                .map_err(|e| format!("simplify p3: {e}"))?;
            if !r.updated {
                break;
            }
        }
        egraph
            .step_rules_with_scheduler(sched_id, "explore")
            .map_err(|e| format!("explore p3: {e}"))?;
        saturate_analysis(egraph, 100)?;
        log_stats(egraph, &format!("phase 3 iter {i}"));
    }
    Ok(())
}

/// Check if the preamble defines the arith ruleset (phase-separated mode).
fn has_arith(preamble: &str) -> bool {
    preamble.contains("(ruleset arith)")
}

fn has_kernel_rulesets(preamble: &str) -> bool {
    preamble.contains("(ruleset kernel-faithful)")
}

/// Print e-graph size stats (enabled by EGRAPH_STATS=1 env var).
fn log_stats(egraph: &EGraph, label: &str) {
    if std::env::var("EGRAPH_STATS").is_ok() {
        let n = egraph.num_tuples();
        eprintln!("[stats] {label}: {n} tuples");
    }
}

enum ScheduleKind {
    Auto,
    Kernel { include_approximate: bool },
}

fn reduce_with_schedule(
    preamble: &str,
    sexp: &str,
    schedule: ScheduleKind,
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

    match schedule {
        ScheduleKind::Auto if has_kernel_rulesets(preamble) => {
            run_kernel_schedule(&mut egraph, sched_id, true)?;
        }
        ScheduleKind::Auto if has_arith(preamble) => {
            run_phased_schedule(&mut egraph, sched_id)?;
        }
        ScheduleKind::Auto => {
            run_standard_schedule(&mut egraph, sched_id)?;
        }
        ScheduleKind::Kernel {
            include_approximate,
        } => {
            run_kernel_schedule(&mut egraph, sched_id, include_approximate)?;
        }
    }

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

/// Load rules, inject an S-expression, run the appropriate bounded schedule,
/// and extract. Returns the extracted S-expression as a string.
pub fn reduce(preamble: &str, sexp: &str) -> Result<String, String> {
    reduce_with_schedule(preamble, sexp, ScheduleKind::Auto)
}

/// Reduce with the kernel-rendered rulesets only.
pub fn reduce_kernel(
    preamble: &str,
    sexp: &str,
    include_approximate: bool,
) -> Result<String, String> {
    reduce_with_schedule(
        preamble,
        sexp,
        ScheduleKind::Kernel {
            include_approximate,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Load the EML rule files and build a preamble for testing.
    /// Uses CARGO_WORKSPACE_DIR to find rule files relative to workspace root.
    fn eml_preamble() -> String {
        // Tests run from crate directory; rule files are at workspace root.
        let ws = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let eml = crate::Eml;
        let cost_model = crate::cost::CostModel::uniform();
        let rule_files: Vec<String> = [
            "bases/reduce_common.egg",
            "bases/reduce_herbie_safe.egg",
            "bases/eml/rules.egg",
        ]
        .iter()
        .map(|s| ws.join(s).to_string_lossy().into_owned())
        .collect();
        assemble_preamble(&eml, &cost_model, &rule_files)
    }

    fn assert_reduces_to(input: &str, expected: &str) {
        let preamble = eml_preamble();
        let result = reduce(&preamble, input).unwrap();
        assert_eq!(
            result, expected,
            "\n  input:    {input}\n  expected: {expected}\n  got:      {result}"
        );
    }

    // ── Identity: expressions that should not change ──────────────────────

    #[test]
    fn eml_identity() {
        assert_reduces_to("(EML (Var 0) (Var 1))", "(EML (Var 0) (Var 1))");
    }

    #[test]
    fn add_identity() {
        assert_reduces_to("(Add (Var 0) (Var 1))", "(Add (Var 0) (Var 1))");
    }

    #[test]
    fn mul_identity() {
        assert_reduces_to("(Mul (Var 0) (Var 1))", "(Mul (Var 0) (Var 1))");
    }

    #[test]
    fn neg_identity() {
        assert_reduces_to("(Neg (Var 0))", "(Neg (Var 0))");
    }

    #[test]
    fn div_identity() {
        assert_reduces_to("(Div (Var 0) (Var 1))", "(Div (Var 0) (Var 1))");
    }

    // ── EML lowering: Sub(Exp, Log) → EML ────────────────────────────────

    #[test]
    fn sub_exp_log_to_eml() {
        assert_reduces_to("(Sub (Exp (Var 0)) (Log (Var 1)))", "(EML (Var 0) (Var 1))");
    }

    #[test]
    fn sub_exp_add_log_mul_to_eml() {
        assert_reduces_to(
            "(Sub (Exp (Add (Var 0) (Var 1))) (Log (Mul (Var 0) (Var 1))))",
            "(EML (Add (Var 0) (Var 1)) (Mul (Var 0) (Var 1)))",
        );
    }

    // ── EML witnesses: Exp and Log as EML trees ──────────────────────────

    #[test]
    fn eml_exp_witness() {
        // eml(x, 1) = exp(x) - ln(1) = exp(x) - 0 = exp(x)
        assert_reduces_to(
            "(EML (EML (Var 0) (Var 1)) (One))",
            "(Exp (EML (Var 0) (Var 1)))",
        );
    }

    #[test]
    fn eml_log_witness() {
        // eml(1, eml(eml(1, x), 1)) = exp(1) - ln(eml(eml(1,x),1))
        //                            = e - ln(exp(eml(1,x))) = e - eml(1,x) = e - (e - ln(x)) = ln(x)
        assert_reduces_to(
            "(EML (One) (EML (EML (One) (Var 0)) (One)))",
            "(Log (Var 0))",
        );
    }

    // ── Regression: expressions that previously caused false merges ──────

    #[test]
    fn no_false_merge_exp_var() {
        // Exp(x) should stay as Exp(x), not collapse to One or anything else
        assert_reduces_to("(Exp (Var 0))", "(Exp (Var 0))");
    }

    #[test]
    fn no_false_merge_log_var() {
        assert_reduces_to("(Log (Var 0))", "(Log (Var 0))");
    }

    #[test]
    fn no_false_merge_div_add_sub() {
        // Div(Add(x,y), Sub(x,y)) should not false-merge to One
        assert_reduces_to(
            "(Div (Add (Var 0) (Var 1)) (Sub (Var 0) (Var 1)))",
            "(Div (Add (Var 0) (Var 1)) (Sub (Var 0) (Var 1)))",
        );
    }

    // ── Simplification: expressions that should reduce ───────────────────

    #[test]
    fn mul_div_reciprocal_to_one() {
        // (x/y) * (y/x) = 1
        assert_reduces_to("(Mul (Div (Var 0) (Var 1)) (Div (Var 1) (Var 0)))", "(One)");
    }
}
