//! The `reduce` subcommand.

use anyhow::Result;
use expr_dag::Base;
use expr_dag::cost::CostModel;
use expr_dag::egglog_runner;

pub fn cmd_reduce(
    base: &dyn Base,
    cost_model: &CostModel,
    rule_files: &[String],
    expr: Option<&str>,
) -> Result<()> {
    if rule_files.is_empty() {
        anyhow::bail!(
            "rewrite-tools reduce is the legacy/custom reducer and requires explicit --rules; \
             use `tree-search reduce --base {}` for the generated kernel-rule oracle",
            base.name()
        );
    }
    let preamble = egglog_runner::assemble_preamble(base, cost_model, rule_files);

    let sexp = match expr {
        Some(e) => e.to_string(),
        None => {
            let mut buf = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)?;
            buf.trim().to_string()
        }
    };

    let result =
        egglog_runner::reduce(&preamble, &sexp).map_err(|e| anyhow::anyhow!("reduce: {e}"))?;
    println!("{result}");
    Ok(())
}
