//! Programmatic AOT basis-exploration harness.
//!
//! This command intentionally emits Rust registry source and rebuilds the
//! existing binaries. It does not load basis definitions at runtime.

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use expr_dag::kernel_syntax::{BasisSpecDraft, OwnedBasisExpr, render_basis_registry};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
#[clap(rename_all = "kebab-case")]
pub enum BasisCandidate {
    /// Checked-in EML baseline.
    Eml,
    /// Checked-in TT baseline.
    Tt,
    /// Binary candidate using only Mul and Recip over arguments.
    CheapRatio,
    /// Binary candidate close to EML but with Recip instead of Sub.
    ExpLogRatio,
    /// Emit all built-in candidates into one registry.
    All,
}

pub struct BasisExploreConfig<'a> {
    pub candidate: BasisCandidate,
    pub out_dir: &'a str,
    pub cuda_arch: &'a str,
    pub target: &'a str,
    pub runs: u32,
    pub run_build: bool,
    pub run_profile: bool,
}

struct CandidateBasis {
    rust_ident: &'static str,
    name: &'static str,
    sexp_tag: &'static str,
    arity: u32,
    max_vars: usize,
    search_target_vars: Vec<usize>,
    pilot_target_vars: Vec<usize>,
    operator: OwnedBasisExpr,
    undef_propagates_left: bool,
    profile_k: u32,
}

impl CandidateBasis {
    fn draft(&self) -> BasisSpecDraft<'_> {
        BasisSpecDraft {
            rust_ident: self.rust_ident,
            name: self.name,
            sexp_tag: self.sexp_tag,
            arity: self.arity,
            max_vars: self.max_vars,
            search_kernel_target_vars: &self.search_target_vars,
            pilot_kernel_target_vars: &self.pilot_target_vars,
            operator: &self.operator,
            undef_propagates_left: self.undef_propagates_left,
            profile_k: self.profile_k,
        }
    }
}

pub fn cmd_basis_explore(cfg: BasisExploreConfig<'_>) -> Result<()> {
    let invocation_dir = std::env::current_dir().context("current directory")?;
    let workspace = workspace_root()?;
    let candidates = selected_candidates(cfg.candidate);
    let slug = candidate_slug(cfg.candidate);
    let out_dir = absolute_or_join(&invocation_dir, Path::new(cfg.out_dir)).join(slug);
    let registry_path = out_dir.join("basis_registry.rs");
    let cargo_target_dir = out_dir.join("cargo");

    fs::create_dir_all(&out_dir)
        .with_context(|| format!("create output directory {}", out_dir.display()))?;

    let drafts = candidates
        .iter()
        .map(CandidateBasis::draft)
        .collect::<Vec<_>>();
    let registry = render_basis_registry(&drafts)
        .map_err(anyhow::Error::msg)
        .context("render generated basis registry")?;
    fs::write(&registry_path, registry)
        .with_context(|| format!("write {}", registry_path.display()))?;

    println!("registry={}", registry_path.display());
    println!("cargo_target_dir={}", cargo_target_dir.display());
    print_build_command(&workspace, &registry_path, &cargo_target_dir, cfg.cuda_arch);
    print_profile_commands(
        &workspace,
        &candidates,
        &cargo_target_dir,
        cfg.target,
        cfg.runs,
    );

    if cfg.run_build || cfg.run_profile {
        run_build(&workspace, &registry_path, &cargo_target_dir, cfg.cuda_arch)?;
    }
    if cfg.run_profile {
        run_registry_report(&workspace, &cargo_target_dir)?;
        for candidate in &candidates {
            run_profile_commands(
                &workspace,
                &cargo_target_dir,
                candidate,
                cfg.target,
                cfg.runs,
            )?;
        }
    }

    Ok(())
}

fn selected_candidates(candidate: BasisCandidate) -> Vec<CandidateBasis> {
    match candidate {
        BasisCandidate::Eml => vec![eml()],
        BasisCandidate::Tt => vec![tt()],
        BasisCandidate::CheapRatio => vec![cheap_ratio()],
        BasisCandidate::ExpLogRatio => vec![exp_log_ratio()],
        BasisCandidate::All => vec![eml(), tt(), cheap_ratio(), exp_log_ratio()],
    }
}

fn candidate_slug(candidate: BasisCandidate) -> &'static str {
    match candidate {
        BasisCandidate::Eml => "eml",
        BasisCandidate::Tt => "tt",
        BasisCandidate::CheapRatio => "cheap-ratio",
        BasisCandidate::ExpLogRatio => "exp-log-ratio",
        BasisCandidate::All => "all",
    }
}

fn eml() -> CandidateBasis {
    CandidateBasis {
        rust_ident: "Eml",
        name: "eml",
        sexp_tag: "EML",
        arity: 2,
        max_vars: 2,
        search_target_vars: vec![1, 2],
        pilot_target_vars: vec![1, 2],
        operator: OwnedBasisExpr::sub(
            OwnedBasisExpr::exp(OwnedBasisExpr::arg(0)),
            OwnedBasisExpr::ln(OwnedBasisExpr::arg(1)),
        ),
        undef_propagates_left: true,
        profile_k: 17,
    }
}

fn tt() -> CandidateBasis {
    CandidateBasis {
        rust_ident: "Tt",
        name: "tt",
        sexp_tag: "T",
        arity: 3,
        max_vars: 3,
        search_target_vars: vec![1, 2],
        pilot_target_vars: vec![1, 2, 3],
        operator: OwnedBasisExpr::mul(
            OwnedBasisExpr::mul(
                OwnedBasisExpr::exp(OwnedBasisExpr::arg(0)),
                OwnedBasisExpr::recip(OwnedBasisExpr::exp(OwnedBasisExpr::arg(1))),
            ),
            OwnedBasisExpr::mul(
                OwnedBasisExpr::ln(OwnedBasisExpr::arg(2)),
                OwnedBasisExpr::recip(OwnedBasisExpr::ln(OwnedBasisExpr::arg(0))),
            ),
        ),
        undef_propagates_left: true,
        profile_k: 13,
    }
}

fn cheap_ratio() -> CandidateBasis {
    CandidateBasis {
        rust_ident: "CheapRatio",
        name: "cheap_ratio",
        sexp_tag: "CheapRatio",
        arity: 2,
        max_vars: 2,
        search_target_vars: vec![1, 2],
        pilot_target_vars: vec![1, 2],
        operator: OwnedBasisExpr::mul(
            OwnedBasisExpr::arg(0),
            OwnedBasisExpr::recip(OwnedBasisExpr::arg(1)),
        ),
        undef_propagates_left: false,
        profile_k: 9,
    }
}

fn exp_log_ratio() -> CandidateBasis {
    CandidateBasis {
        rust_ident: "ExpLogRatio",
        name: "exp_log_ratio",
        sexp_tag: "ExpLogRatio",
        arity: 2,
        max_vars: 2,
        search_target_vars: vec![1, 2],
        pilot_target_vars: vec![1, 2],
        operator: OwnedBasisExpr::mul(
            OwnedBasisExpr::exp(OwnedBasisExpr::arg(0)),
            OwnedBasisExpr::recip(OwnedBasisExpr::ln(OwnedBasisExpr::arg(1))),
        ),
        undef_propagates_left: false,
        profile_k: 9,
    }
}

fn print_build_command(
    workspace: &Path,
    registry_path: &Path,
    cargo_target_dir: &Path,
    cuda_arch: &str,
) {
    println!();
    println!("# Build exact-arch AOT CUDA images");
    println!(
        "cd {} && KERNEL_BASIS_REGISTRY_RS={} CARGO_TARGET_DIR={} CUDA_ARCH={} \\",
        shell_quote(workspace),
        shell_quote(registry_path),
        shell_quote(cargo_target_dir),
        shell_quote_str(cuda_arch),
    );
    println!("  nix develop .#cuda --command cargo build --release -p tree-search --features gpu");
}

fn print_profile_commands(
    workspace: &Path,
    candidates: &[CandidateBasis],
    cargo_target_dir: &Path,
    target: &str,
    runs: u32,
) {
    let bin = tree_search_bin(cargo_target_dir);
    let nix_bin = format!(
        "cd {} && nix develop .#cuda --command {}",
        shell_quote(workspace),
        shell_quote(&bin)
    );
    println!();
    println!("# Inspect compiled registry");
    println!("{nix_bin} basis --base all");
    println!();
    println!("# Profile generated search/pilot kernels");
    for candidate in candidates {
        println!(
            "{nix_bin} bench {target} --base {} --kernel search --max-k {} --runs {runs}",
            candidate.name, candidate.profile_k,
        );
        for &target_vars in &candidate.pilot_target_vars {
            println!(
                "{nix_bin} bench {target} --base {} --kernel pilot --target-vars {target_vars} --max-k {} --runs {runs}",
                candidate.name, candidate.profile_k,
            );
        }
    }
}

fn run_build(
    workspace: &Path,
    registry_path: &Path,
    cargo_target_dir: &Path,
    cuda_arch: &str,
) -> Result<()> {
    let abs_registry = absolute_path(registry_path)?;
    let abs_target = absolute_or_join(workspace, cargo_target_dir);
    let status = Command::new("nix")
        .current_dir(workspace)
        .env("KERNEL_BASIS_REGISTRY_RS", &abs_registry)
        .env("CARGO_TARGET_DIR", &abs_target)
        .env("CUDA_ARCH", cuda_arch)
        .args([
            "develop",
            ".#cuda",
            "--command",
            "cargo",
            "build",
            "--release",
            "-p",
            "tree-search",
            "--features",
            "gpu",
        ])
        .status()
        .context("spawn cargo build through nix")?;
    if !status.success() {
        bail!("candidate build failed with status {status}");
    }
    Ok(())
}

fn run_registry_report(workspace: &Path, cargo_target_dir: &Path) -> Result<()> {
    let bin = absolute_or_join(workspace, &tree_search_bin(cargo_target_dir));
    let status = Command::new("nix")
        .current_dir(workspace)
        .args(["develop", ".#cuda", "--command"])
        .arg(&bin)
        .args(["basis", "--base", "all"])
        .status()
        .with_context(|| format!("spawn {} through nix", bin.display()))?;
    if !status.success() {
        bail!("{} basis failed with status {status}", bin.display());
    }
    Ok(())
}

fn run_profile_commands(
    workspace: &Path,
    cargo_target_dir: &Path,
    candidate: &CandidateBasis,
    target: &str,
    runs: u32,
) -> Result<()> {
    let bin = absolute_or_join(workspace, &tree_search_bin(cargo_target_dir));
    run_bench(
        workspace,
        &bin,
        target,
        candidate.name,
        "search",
        None,
        candidate.profile_k,
        runs,
    )?;
    for &target_vars in &candidate.pilot_target_vars {
        run_bench(
            workspace,
            &bin,
            target,
            candidate.name,
            "pilot",
            Some(target_vars),
            candidate.profile_k,
            runs,
        )?;
    }
    Ok(())
}

fn run_bench(
    workspace: &Path,
    bin: &Path,
    target: &str,
    basis: &str,
    kernel: &str,
    target_vars: Option<usize>,
    max_k: u32,
    runs: u32,
) -> Result<()> {
    let mut cmd = Command::new("nix");
    cmd.current_dir(workspace)
        .args(["develop", ".#cuda", "--command"])
        .arg(bin)
        .args([
            "bench",
            target,
            "--base",
            basis,
            "--kernel",
            kernel,
            "--max-k",
            &max_k.to_string(),
            "--runs",
            &runs.to_string(),
        ]);
    let target_vars_string;
    if let Some(target_vars) = target_vars {
        target_vars_string = target_vars.to_string();
        cmd.args(["--target-vars", &target_vars_string]);
    }
    let status = cmd
        .status()
        .with_context(|| format!("spawn {} bench", bin.display()))?;
    if !status.success() {
        bail!("{basis} {kernel} bench failed with status {status}");
    }
    Ok(())
}

fn tree_search_bin(cargo_target_dir: &Path) -> PathBuf {
    cargo_target_dir.join("release").join("tree-search")
}

fn absolute_path(path: &Path) -> Result<PathBuf> {
    path.canonicalize()
        .with_context(|| format!("canonicalize {}", path.display()))
}

fn absolute_or_join(workspace: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        workspace.join(path)
    }
}

fn workspace_root() -> Result<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .with_context(|| format!("resolve workspace root from {}", manifest_dir.display()))
}

fn shell_quote(path: &Path) -> String {
    shell_quote_str(path.as_os_str().to_string_lossy().as_ref())
}

fn shell_quote_str(value: &str) -> String {
    if value.bytes().all(|byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'/' | b'.' | b'_' | b'-' | b'+')
    }) {
        value.to_string()
    } else {
        format!("'{}'", value.replace('\'', "'\\''"))
    }
}
