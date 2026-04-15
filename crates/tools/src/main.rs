//! Rewrite tools — reduce and smoke using egglog directly.

mod reduce;
mod smoke;

use anyhow::Result;
use clap::{Parser, Subcommand};
use egglog::EGraph;
use expr_dag::{Base, Eml};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn resolve_base(name: &str) -> Box<dyn Base> {
    match name {
        "eml" => Box::new(Eml),
        _ => {
            eprintln!("Unknown base: {name}. Available: eml");
            std::process::exit(1);
        }
    }
}

#[derive(Parser)]
#[command(
    name = "rewrite-tools",
    about = "Rewrite tools for Sheffer-complete bases"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Reduce an S-expression using egglog rewrite rules.
    Reduce {
        /// Base function
        #[arg(long, default_value = "eml")]
        base: String,
        /// Cost model: uniform, cpu, gpu_f64, gpu_f32_fast
        #[arg(long, default_value = "uniform")]
        cost: String,
        /// Path to common rules file
        #[arg(long, default_value = "bases/reduce_common.egg")]
        common_rules: String,
        /// Path to base-specific rules file
        #[arg(long, default_value = "bases/eml/rules.egg")]
        base_rules: String,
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

pub fn run_egglog(program: &str) -> Result<(EGraph, Vec<String>)> {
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
        Commands::Reduce {
            base,
            cost,
            common_rules,
            base_rules,
            expr,
        } => {
            let base = resolve_base(base);
            let cost_model =
                expr_dag::cost::resolve_cost_model(cost).map_err(|e| anyhow::anyhow!(e))?;
            reduce::cmd_reduce(
                base.as_ref(),
                &cost_model,
                common_rules,
                base_rules,
                expr.as_deref(),
            )
        }
        Commands::Smoke { layer, targets } => smoke::cmd_smoke(layer, targets.as_deref()),
    }
}
