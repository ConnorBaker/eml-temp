//! Shared egglog runner: load rules, inject expression, run bounded schedule, extract.

use egglog::EGraph;
use egglog::scheduler::{Matches, Scheduler};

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

/// Load rules, inject an S-expression, run the bounded schedule, extract.
/// Returns the extracted S-expression as a string.
pub fn reduce(preamble: &str, sexp: &str) -> Result<String, String> {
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

    for _ in 0..10 {
        // saturate analysis
        for _ in 0..100 {
            let r = egraph
                .step_rules("analysis")
                .map_err(|e| format!("analysis: {e}"))?;
            if !r.updated {
                break;
            }
        }
        // lower + collapse (1 iteration each)
        let _ = egraph.step_rules("lower");
        let _ = egraph.step_rules("collapse");
        // bounded simplify
        for _ in 0..3 {
            let r = egraph
                .step_rules_with_scheduler(sched_id, "simplify")
                .map_err(|e| format!("simplify: {e}"))?;
            if !r.updated {
                break;
            }
        }
        // bounded explore (commutativity/associativity)
        let _ = egraph.step_rules_with_scheduler(sched_id, "explore");
        // saturate analysis again
        for _ in 0..100 {
            let r = egraph
                .step_rules("analysis")
                .map_err(|e| format!("analysis: {e}"))?;
            if !r.updated {
                break;
            }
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
