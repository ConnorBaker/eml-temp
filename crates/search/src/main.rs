//! K-minimal tree search and benchmark generation.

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
    },
    /// Generate reductions.csv and bench_c files for a base.
    Generate {
        /// Base function
        #[arg(long, default_value = "eml")]
        base: String,
        /// Path to egglog rules file for reduction
        #[arg(long)]
        rules: String,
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
        } => {
            let base = resolve_base(&base);
            let target_def = targets::get_target(&target).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            generate::cmd_search(base.as_ref(), &target_def, max_k, &output, &target);
        }
        Commands::Generate {
            base,
            rules,
            bench_dir,
            reductions,
            targets: target_list,
            max_k,
        } => {
            let base = resolve_base(&base);
            generate::cmd_generate(
                base.as_ref(),
                &rules,
                &bench_dir,
                &reductions,
                &target_list,
                max_k,
            );
        }
    }
}
