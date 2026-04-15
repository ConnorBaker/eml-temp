//! The `reduce` subcommand: reduce an S-expression using egglog rewrite rules.

use anyhow::Result;
use expr_dag::Base;
use expr_dag::cost::CostModel;

use crate::run_egglog;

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

    let program = format!(
        "{preamble}\n\
         (let $candidate {sexp})\n\
         (run-schedule (repeat 10 \
             (seq (saturate analysis) \
                  (repeat 1 lower) \
                  (repeat 1 collapse) \
                  (saturate simplify) \
                  (repeat 1 explore) \
                  (saturate analysis))))\n\
         (extract $candidate)"
    );

    let (_eg, outputs) = run_egglog(&program)?;
    if let Some(result) = outputs.last() {
        println!("{result}");
    }
    Ok(())
}
