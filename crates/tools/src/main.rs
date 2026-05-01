//! Offline tooling for hardware cost-model surveys.

mod survey;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[derive(Parser)]
#[command(
    name = "rewrite-tools",
    about = "Offline hardware survey tools for generated search bases"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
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
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.command {
        Commands::Survey {
            target,
            out,
            gpu_arch,
        } => survey::cmd_survey(*target, out, gpu_arch),
    }
}
