//! EML tools --- reduce, smoke, and survey using egglog directly.

mod reduce;
mod smoke;

use anyhow::Result;
use clap::{Parser, Subcommand};
use egglog::EGraph;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(name = "eml-tools", about = "EML superoptimizer tools")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Reduce an S-expression using egglog rewrite rules.
    Reduce {
        /// Path to .egg rules file
        rules: String,
        /// S-expression to reduce (reads from stdin if not provided)
        #[arg(short, long)]
        expr: Option<String>,
    },
    /// Run benchmark: load egglog layer, extract targets, count K.
    Smoke {
        /// Path to .egg layer file
        layer: String,
        /// Path to targets CSV (name,extract_expr,expected_k)
        #[arg(short, long)]
        targets: Option<String>,
    },
}

fn run_egglog(program: &str) -> Result<(EGraph, Vec<String>)> {
    let mut egraph = EGraph::default();
    egraph.seminaive = true;
    let commands = egraph
        .parse_program(None, program)
        .map_err(|e| anyhow::anyhow!("parse error: {e}"))?;
    let outputs = egraph
        .run_program(commands)
        .map_err(|e| anyhow::anyhow!("run error: {e}"))?;
    let strs: Vec<String> = outputs.iter().map(|o| o.to_string()).collect();
    Ok((egraph, strs))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.command {
        Commands::Reduce { rules, expr } => reduce::cmd_reduce(rules, expr.as_deref()),
        Commands::Smoke { layer, targets } => smoke::cmd_smoke(layer, targets.as_deref()),
    }
}
