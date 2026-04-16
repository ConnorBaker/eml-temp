//! K-minimal tree search and benchmark generation.

mod analyze;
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
        /// Use GPU f32 filter for search (requires --features gpu)
        #[arg(long)]
        gpu: bool,
        /// Use GPU term-rewriting kernel (requires --features gpu, zero false positives)
        #[arg(long)]
        gpu_rewrite: bool,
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
    /// Analyze GPU filter false positive rates.
    Analyze {
        /// K value to analyze
        #[arg(default_value = "9")]
        k: u32,
        /// Target function
        #[arg(default_value = "mul")]
        target: String,
        /// Base function
        #[arg(long, default_value = "eml")]
        base: String,
        /// Epsilon tolerance for f32 filter
        #[arg(long, default_value = "1e-5")]
        epsilon: f32,
        /// Sweep K from 1 to k (summary table)
        #[arg(long)]
        sweep: bool,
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
            gpu_rewrite,
        } => {
            let base = resolve_base(&base);
            let target_def = targets::get_target(&target).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            #[cfg(feature = "gpu")]
            if gpu_rewrite {
                let catalan = crate::enumerate::catalan_table(20);
                eprintln!(
                    "Search (rewrite): base={}, target={}, max_k={}",
                    base.name(),
                    target_def.desc,
                    max_k
                );
                let start = std::time::Instant::now();
                let mut hits = Vec::new();
                for k in (1..=max_k).step_by(2) {
                    match gpu_search::gpu_search_rewrite_at_k(
                        k,
                        base.as_ref(),
                        &target,
                        target_def.binary,
                        &catalan,
                    ) {
                        Ok(h) => hits.extend(h),
                        Err(e) => {
                            eprintln!("  GPU rewrite failed ({e}), stopping");
                            break;
                        }
                    }
                }
                eprintln!("Time: {:.2?}, Hits: {}", start.elapsed(), hits.len());
                println!("k,sexp");
                for (sexp, k) in &hits {
                    println!("{k},{sexp}");
                }
                return;
            }
            #[cfg(not(feature = "gpu"))]
            if gpu_rewrite {
                eprintln!("GPU rewrite requires --features gpu");
                std::process::exit(1);
            }
            generate::cmd_search(base.as_ref(), &target_def, max_k, &output, &target, gpu);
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
        Commands::Analyze {
            k,
            target,
            base,
            epsilon,
            sweep,
        } => {
            let base = resolve_base(&base);
            analyze::cmd_analyze(base.as_ref(), &target, k, epsilon, sweep);
        }
    }
}
