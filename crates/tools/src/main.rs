//! Rewrite tools — reduce and smoke using egglog directly.

mod basis_design;
mod reduce;
mod smoke;
mod survey;

use anyhow::Result;
use clap::{Parser, Subcommand};
use egglog::EGraph;
use expr_dag::Base;
use tree_search::basis::{self, SearchBasis};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn resolve_base(name: &str) -> Box<dyn Base> {
    basis::resolve_base(name).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    })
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
        /// Legacy/custom rule files to load (order matters). For the
        /// modern generated kernel-rule reducer, use
        /// `tree-search reduce` instead.
        #[arg(long, num_args = 1..)]
        rules: Vec<String>,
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
    /// Regenerate normalized survey artifacts for cost models.
    Survey {
        /// Which survey target(s) to regenerate
        #[arg(long, value_enum, default_value_t = survey::SurveyTarget::All)]
        target: survey::SurveyTarget,
        /// Output JSON artifact
        #[arg(long, default_value = "survey/cost_models.json")]
        out: String,
        /// CUDA architecture to pass to nvcc when surveying the GPU
        #[arg(long, default_value = "sm_89")]
        gpu_arch: String,
    },
    /// Verify a candidate basis covers a target-operation set via
    /// egglog saturation. See `basis_design.rs` for details.
    BasisDesign {
        /// Base function: eml | tt
        #[arg(long, default_value = "eml")]
        base: String,
        /// Cost model: uniform, cpu, gpu_f64, gpu_f32_fast. Ignored
        /// when `--prefer-basis` is set (which constructs a
        /// dedicated basis-preferring model).
        #[arg(long, default_value = "uniform")]
        cost: String,
        /// Build a cost model that makes basis ops / basis leaves /
        /// `Var` / `BigRat` cheap and everything else expensive.
        /// Egglog's extractor then prefers all-basis extractions
        /// whenever an e-class contains any — which is the
        /// definition of "covers" the tool wants. Strongly
        /// recommended for coverage checks; without it, the default
        /// cost model's extraction can prefer a short non-basis
        /// form over a long basis-only form in the SAME e-class,
        /// misreporting "covered" bases as uncovered.
        #[arg(long)]
        prefer_basis: bool,
        /// Legacy/custom rule files to load (in order). Pass the EML trio
        /// explicitly for historical Herbie-style coverage experiments:
        /// reduce_common.egg, reduce_herbie_safe.egg, bases/eml/rules.egg.
        #[arg(long, num_args = 1..)]
        rules: Vec<String>,
        /// JSON target list: `{"targets": [{"name": "exp", "defn": "(Exp (Var 0))"}, …]}`.
        #[arg(long)]
        targets: String,
        /// Basis operators that may appear in a covering extraction.
        /// Defaults to the selected base's search atom.
        #[arg(long, num_args = 1..)]
        basis_ops: Vec<String>,
        /// Basis leaves that may appear in a covering extraction.
        /// Defaults to the selected base's minimal search leaves.
        #[arg(long, num_args = 1..)]
        basis_leaves: Vec<String>,
        /// Output path for the JSON report. Defaults to stdout.
        #[arg(long)]
        out: Option<String>,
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
            rules,
            expr,
        } => {
            let base = resolve_base(base);
            let cost_model =
                expr_dag::cost::resolve_cost_model(cost).map_err(|e| anyhow::anyhow!(e))?;
            reduce::cmd_reduce(base.as_ref(), &cost_model, rules, expr.as_deref())
        }
        Commands::Smoke { layer, targets } => smoke::cmd_smoke(layer, targets.as_deref()),
        Commands::Survey {
            target,
            out,
            gpu_arch,
        } => survey::cmd_survey(*target, out, gpu_arch),
        Commands::BasisDesign {
            base,
            cost,
            prefer_basis,
            rules,
            targets,
            basis_ops,
            basis_leaves,
            out,
        } => {
            let basis = SearchBasis::parse(base).map_err(|e| anyhow::anyhow!(e))?;
            let base = basis.boxed_base();
            let basis_ops = default_if_empty(basis_ops, basis.default_basis_ops());
            let basis_leaves = default_if_empty(basis_leaves, basis.default_basis_leaves());
            let cost_model = if *prefer_basis {
                basis_design::prefer_basis_cost_model(&basis_ops, &basis_leaves)
            } else {
                expr_dag::cost::resolve_cost_model(cost).map_err(|e| anyhow::anyhow!(e))?
            };
            let targets_path = std::path::PathBuf::from(targets);
            let out_path = out.as_ref().map(std::path::PathBuf::from);
            let params = basis_design::BasisDesignParams {
                base: base.as_ref(),
                cost_model: &cost_model,
                rule_files: rules,
                targets_path: &targets_path,
                basis_ops: &basis_ops,
                basis_leaves: &basis_leaves,
                out_path: out_path.as_deref(),
            };
            basis_design::cmd_basis_design(&params)
        }
    }
}

fn default_if_empty(values: &[String], default: &[&str]) -> Vec<String> {
    if values.is_empty() {
        default.iter().map(|value| (*value).to_string()).collect()
    } else {
        values.to_vec()
    }
}
