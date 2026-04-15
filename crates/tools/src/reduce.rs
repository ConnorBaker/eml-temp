//! The `reduce` subcommand: reduce an S-expression using egglog rewrite rules.

use anyhow::{Context, Result};

use crate::run_egglog;

pub fn cmd_reduce(rules_path: &str, expr: Option<&str>) -> Result<()> {
    let rules =
        std::fs::read_to_string(rules_path).with_context(|| format!("reading {rules_path}"))?;

    let sexp = match expr {
        Some(e) => e.to_string(),
        None => {
            let mut buf = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf)?;
            buf.trim().to_string()
        }
    };

    let program = format!(
        "{rules}\n(let $candidate {sexp})\n\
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
