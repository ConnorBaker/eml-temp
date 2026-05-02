//! Offline tooling for hardware cost-model surveys.

mod basis_explore;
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
    /// Emit, build, and optionally profile programmatic AOT basis candidates.
    BasisExplore {
        /// Candidate basis to emit.
        #[arg(long, value_enum, default_value_t = basis_explore::BasisCandidate::Eml)]
        candidate: basis_explore::BasisCandidate,
        /// Output directory for generated registries and isolated cargo artifacts.
        #[arg(long, default_value = "target/basis-explore")]
        out_dir: String,
        /// CUDA architecture for exact-arch CUBIN assembly.
        #[arg(long, default_value = "sm_89")]
        cuda_arch: String,
        /// Search/frontier target used by generated profiling commands.
        #[arg(long, default_value = "mul")]
        target: String,
        /// Wall-clock runs passed to `tree-search bench`.
        #[arg(long, default_value_t = 3)]
        runs: u32,
        /// Build the generated registry with `nix develop .#cuda`.
        #[arg(long)]
        run_build: bool,
        /// Run search/pilot NCU benchmarks after building.
        #[arg(long)]
        run_profile: bool,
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
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.command {
        Commands::BasisExplore {
            candidate,
            out_dir,
            cuda_arch,
            target,
            runs,
            run_build,
            run_profile,
        } => basis_explore::cmd_basis_explore(basis_explore::BasisExploreConfig {
            candidate: *candidate,
            out_dir,
            cuda_arch,
            target,
            runs: *runs,
            run_build: *run_build,
            run_profile: *run_profile,
        }),
        Commands::Survey {
            target,
            out,
            gpu_arch,
        } => survey::cmd_survey(*target, out, gpu_arch),
    }
}
