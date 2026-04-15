//! The `reduce` subcommand: reduce an S-expression using egglog rewrite rules.

use anyhow::{Context, Result};
use expr_dag::Base;
use expr_dag::cost::CostModel;

use crate::run_egglog;

pub fn cmd_reduce(
    base: &dyn Base,
    cost_model: &CostModel,
    common_rules_path: &str,
    base_rules_path: &str,
    expr: Option<&str>,
) -> Result<()> {
    let common_rules = std::fs::read_to_string(common_rules_path)
        .with_context(|| format!("reading {common_rules_path}"))?;
    let base_rules = std::fs::read_to_string(base_rules_path)
        .with_context(|| format!("reading {base_rules_path}"))?;

    let datatype = cost_model.to_egglog_datatype(&base.egglog_constructors());

    let sexp = match expr {
        Some(e) => e.to_string(),
        None => {
            let mut buf = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)?;
            buf.trim().to_string()
        }
    };

    let program = format!(
        "{datatype}\n{common_rules}\n{base_rules}\n\
         (let $candidate {sexp})\n\
         (run-schedule (repeat 20 \
             (seq (saturate analysis) \
                  (repeat 1 lower) \
                  (repeat 1 collapse) \
                  (saturate simplify) \
                  (saturate analysis))))\n\
         (extract $candidate)"
    );

    let (_eg, outputs) = run_egglog(&program)?;
    if let Some(result) = outputs.last() {
        println!("{result}");
    }
    Ok(())
}
