//! The `smoke` subcommand: load egglog layer, extract targets, count K.

use anyhow::{Context, Result};

use crate::run_egglog;

/// Count nodes in the {One, EML, Var} basis.
fn count_k(s: &str) -> usize {
    s.split_whitespace()
        .map(|t| t.replace(['(', ')'], ""))
        .filter(|t| t == "One" || t == "EML" || t.starts_with("Var"))
        .count()
}

/// Check if extraction result contains only pure {One, Var, EML} nodes.
fn is_pure(s: &str) -> bool {
    let impure = [
        "Exp ", "Log ", "Neg ", "Add ", "Sub ", "Mul ", "Div ", "Inv ", "Half ", "NegInf", "PosInf",
    ];
    !impure.iter().any(|node| s.contains(node))
}

pub fn cmd_smoke(layer_path: &str, targets_path: Option<&str>) -> Result<()> {
    let layer =
        std::fs::read_to_string(layer_path).with_context(|| format!("reading {layer_path}"))?;

    let (mut egraph, _) = run_egglog(&layer)?;
    let tuples = egraph.num_tuples();
    eprintln!("Loaded {layer_path}: {tuples} tuples");

    let targets_path = match targets_path {
        Some(p) => p,
        None => {
            return Ok(());
        }
    };

    let targets_csv =
        std::fs::read_to_string(targets_path).with_context(|| format!("reading {targets_path}"))?;

    println!("{:<15} {:<8} {:<6} {:<25}", "Target", "K", "Pure", "Status");
    println!("{}", "-".repeat(60));

    for line in targets_csv.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 2 {
            continue;
        }
        let name = cols[0].trim();
        let extract_expr = cols[1].trim();
        let expected_k: Option<usize> = cols.get(2).and_then(|s| s.trim().parse().ok());

        let extract_cmd = format!("(extract {extract_expr})");
        let commands = egraph
            .parse_program(None, &extract_cmd)
            .map_err(|e| anyhow::anyhow!("parse error for {name}: {e}"))?;
        let outputs = egraph
            .run_program(commands)
            .map_err(|e| anyhow::anyhow!("run error for {name}: {e}"))?;

        let result = outputs.first().map(|o| o.to_string()).unwrap_or_default();
        let k = count_k(&result);
        let pure = is_pure(&result);

        let status = match expected_k {
            Some(ek) if k == ek => "= expected".to_string(),
            Some(ek) if k < ek => format!("< expected ({k} vs {ek})"),
            Some(ek) => format!("> expected ({k} vs {ek})"),
            None => format!("K={k}"),
        };

        println!(
            "{:<15} K={:<5} {:<6} {}",
            name,
            k,
            if pure { "yes" } else { "NO" },
            status
        );
    }

    Ok(())
}
