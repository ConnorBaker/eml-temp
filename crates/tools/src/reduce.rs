//! The `reduce` subcommand: reduce an S-expression using egglog rewrite rules.
//!
//! Uses egglog's Rust API with a bounded scheduler to prevent e-graph explosion
//! from commutativity/associativity rules.

use anyhow::Result;
use egglog::scheduler::{Matches, Scheduler};
use expr_dag::Base;
use expr_dag::cost::CostModel;

/// A scheduler that limits the total number of matches applied per rule per step.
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
            // Only apply the first N matches
            for i in 0..self.max_matches_per_rule {
                matches.choose(i);
            }
        }
        true
    }
}

pub fn cmd_reduce(
    base: &dyn Base,
    cost_model: &CostModel,
    rule_files: &[String],
    expr: Option<&str>,
) -> Result<()> {
    let mut preamble = cost_model.to_egglog_datatype(&base.egglog_constructors());
    for path in rule_files {
        let rules =
            std::fs::read_to_string(path).map_err(|e| anyhow::anyhow!("reading {path}: {e}"))?;
        preamble.push('\n');
        preamble.push_str(&rules);
    }

    let sexp = match expr {
        Some(e) => e.to_string(),
        None => {
            let mut buf = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)?;
            buf.trim().to_string()
        }
    };

    let mut egraph = egglog::EGraph::default();
    egraph.seminaive = true;

    // Load rules
    let commands = egraph
        .parse_program(None, &preamble)
        .map_err(|e| anyhow::anyhow!("parse: {e}"))?;
    egraph
        .run_program(commands)
        .map_err(|e| anyhow::anyhow!("load rules: {e}"))?;

    // Inject candidate
    let commands = egraph
        .parse_program(None, &format!("(let $candidate {sexp})"))
        .map_err(|e| anyhow::anyhow!("parse inject: {e}"))?;
    egraph
        .run_program(commands)
        .map_err(|e| anyhow::anyhow!("inject: {e}"))?;

    // Run schedule with bounded scheduler
    let sched_id = egraph.add_scheduler(Box::new(BoundedScheduler {
        max_matches_per_rule: 100,
    }));

    for _ in 0..10 {
        // saturate analysis (convergent, safe)
        for _ in 0..100 {
            let r = egraph.step_rules("analysis")?;
            if !r.updated {
                break;
            }
        }
        egraph.step_rules("lower")?;
        egraph.step_rules("collapse")?;
        // bounded simplify
        for _ in 0..3 {
            let r = egraph.step_rules_with_scheduler(sched_id, "simplify")?;
            if !r.updated {
                break;
            }
        }
        // bounded explore (commutativity/associativity)
        let _ = egraph.step_rules_with_scheduler(sched_id, "explore");
        // saturate analysis again
        for _ in 0..100 {
            let r = egraph.step_rules("analysis")?;
            if !r.updated {
                break;
            }
        }
    }

    // Extract
    let commands = egraph
        .parse_program(None, "(extract $candidate)")
        .map_err(|e| anyhow::anyhow!("parse extract: {e}"))?;
    let outputs = egraph
        .run_program(commands)
        .map_err(|e| anyhow::anyhow!("extract: {e}"))?;

    if let Some(result) = outputs.last() {
        println!("{result}");
    }
    Ok(())
}
