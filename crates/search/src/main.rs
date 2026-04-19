//! K-minimal tree search and benchmark generation.

mod bench;
mod codegen;
mod enumerate;
mod generate;
mod targets;

use clap::{Parser, Subcommand};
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
    name = "tree-search",
    about = "K-minimal tree search for Sheffer-complete bases"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Search for K-minimal trees.
    Search {
        /// Maximum K value to search
        #[arg(default_value = "15")]
        max_k: u32,
        /// Target function
        #[arg(default_value = "add")]
        target: String,
        /// Base function
        #[arg(long, default_value = "eml")]
        base: String,
        /// Output: csv or c
        #[arg(long, default_value = "csv")]
        output: String,
        /// Use GPU term-rewriting kernel (requires --features gpu)
        #[arg(long)]
        gpu: bool,
        /// Print per-rule firing counts from device stderr. Requires
        /// the gpu-search crate built with --features rule-tracing;
        /// otherwise prints a hint and runs search normally.
        #[arg(long)]
        trace_rules: bool,
    },
    /// Benchmark GPU kernel: wall-clock timing + ncu profiling.
    Bench {
        /// Target function
        #[arg(default_value = "mul")]
        target: String,
        /// Maximum K value
        #[arg(long, default_value = "17")]
        max_k: u32,
        /// Number of wall-clock runs
        #[arg(long, default_value = "3")]
        runs: u32,
        /// Skip ncu profiling (wall-clock only)
        #[arg(long)]
        no_profile: bool,
        /// Path for ncu report output
        #[arg(long)]
        report: Option<String>,
        /// Baseline ncu report for comparison
        #[arg(long)]
        baseline: Option<String>,
    },
    /// Generate reductions.csv and bench_c files for a base.
    Generate {
        /// Base function
        #[arg(long, default_value = "eml")]
        base: String,
        /// Cost model: uniform, cpu, gpu_f64, gpu_f32_fast
        #[arg(long, default_value = "uniform")]
        cost: String,
        /// Rule files to load (order matters; loaded after the generated datatype)
        #[arg(long, num_args = 1..)]
        rules: Vec<String>,
        /// Output directory for bench_c files
        #[arg(long)]
        bench_dir: String,
        /// Output path for reductions.csv
        #[arg(long)]
        reductions: String,
        /// Targets to generate (comma-separated, or "all")
        #[arg(long, default_value = "all")]
        targets: String,
        /// Max K per target
        #[arg(long, default_value = "15")]
        max_k: u32,
        /// Use GPU for search (requires --features gpu)
        #[arg(long)]
        gpu: bool,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Search {
            max_k,
            target,
            base,
            output,
            gpu,
            trace_rules,
        } => {
            if trace_rules {
                eprintln!(
                    "# --trace-rules: CUDA device printf routes to stdout when the\n\
                     # gpu-search crate is built with --features rule-tracing. Pipe\n\
                     # stdout through `gpu_search::rule_tracing::parse_rule_firings`\n\
                     # for aggregation.\n\
                     # Example shell pipeline:\n\
                     #   tree-search search {max_k} {target} --base {base} --gpu > trace.log\n\
                     #   grep 'rule fired:' trace.log | sort | uniq -c | sort -rn\n\
                     # Rebuild with rule-tracing:\n\
                     #   cargo build --release -p tree-search --features rule-tracing"
                );
            }
            let base_obj = resolve_base(&base);
            let target_def = targets::get_target(&target).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            generate::cmd_search(base_obj.as_ref(), &target_def, max_k, &output, &target, gpu);
        }
        Commands::Bench {
            target,
            max_k,
            runs,
            no_profile,
            report,
            baseline,
        } => {
            bench::run_bench(
                &target,
                max_k,
                runs,
                !no_profile,
                report.as_deref().map(std::path::Path::new),
                baseline.as_deref().map(std::path::Path::new),
            );
        }
        Commands::Generate {
            base,
            cost,
            rules,
            bench_dir,
            reductions,
            targets: target_list,
            max_k,
            gpu,
        } => {
            let base = resolve_base(&base);
            let cost_model = expr_dag::cost::resolve_cost_model(&cost).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            generate::cmd_generate(
                base.as_ref(),
                &cost_model,
                &rules,
                &bench_dir,
                &reductions,
                &target_list,
                max_k,
                gpu,
            );
        }
    }
}
