//! Programmatic AOT basis-exploration harness.
//!
//! This command intentionally emits Rust registry source and rebuilds the
//! existing binaries. It does not load basis definitions at runtime.

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use expr_dag::cost::CostModel;
use expr_dag::kernel_syntax::{
    BasisExprSource, BasisSpecDraft, OwnedBasisExpr, render_basis_registry,
};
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
    /// Algebraic-only control using only Mul and Recip over arguments.
    CheapRatio,
    /// Exp-only one-generator control using a cheap field delta.
    ExpDelta,
    /// Log-only one-generator control for log-base/rate transforms.
    LogRatio,
    /// Exp/Log additive bridge, close to EML with the opposite sign.
    ExpLogSum,
    /// Exp/Log multiplicative bridge.
    ExpLogProduct,
    /// Exp/Log quotient bridge.
    ExpLogRatio,
    /// Power bridge: exp(a * ln(b)).
    PowBridge,
    /// Common exp/log bridge: ln(exp(a) + exp(b)).
    LogSumExp,
    /// Ternary power bridge with a cheap divisor.
    PowRatio,
    /// Expm1/log1p additive bridge.
    Expm1Log1pSum,
    /// Expm1/log1p multiplicative bridge.
    Expm1Log1pProduct,
    /// Hyperbolic/inverse-hyperbolic bridge: sinh(a) * atanh(b).
    SinhAtanhProduct,
    /// Tanh/log1p bridge.
    TanhLog1pProduct,
    /// Softplus/log quotient bridge.
    SoftplusLogRatio,
    /// Power bridge using log1p: exp(a * ln(1 + b)).
    PowLog1pBridge,
    /// Emit all built-in non-control candidates into one registry.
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
    print_candidate_summary(&candidates);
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
        BasisCandidate::ExpDelta => vec![exp_delta()],
        BasisCandidate::LogRatio => vec![log_ratio()],
        BasisCandidate::ExpLogSum => vec![exp_log_sum()],
        BasisCandidate::ExpLogProduct => vec![exp_log_product()],
        BasisCandidate::ExpLogRatio => vec![exp_log_ratio()],
        BasisCandidate::PowBridge => vec![pow_bridge()],
        BasisCandidate::LogSumExp => vec![log_sum_exp()],
        BasisCandidate::PowRatio => vec![pow_ratio()],
        BasisCandidate::Expm1Log1pSum => vec![expm1_log1p_sum()],
        BasisCandidate::Expm1Log1pProduct => vec![expm1_log1p_product()],
        BasisCandidate::SinhAtanhProduct => vec![sinh_atanh_product()],
        BasisCandidate::TanhLog1pProduct => vec![tanh_log1p_product()],
        BasisCandidate::SoftplusLogRatio => vec![softplus_log_ratio()],
        BasisCandidate::PowLog1pBridge => vec![pow_log1p_bridge()],
        BasisCandidate::All => all_candidates(),
    }
}

fn all_candidates() -> Vec<CandidateBasis> {
    vec![
        eml(),
        tt(),
        exp_log_sum(),
        exp_log_product(),
        exp_log_ratio(),
        pow_bridge(),
        log_sum_exp(),
        pow_ratio(),
        expm1_log1p_sum(),
        expm1_log1p_product(),
        sinh_atanh_product(),
        tanh_log1p_product(),
        softplus_log_ratio(),
        pow_log1p_bridge(),
    ]
}

fn candidate_slug(candidate: BasisCandidate) -> &'static str {
    match candidate {
        BasisCandidate::Eml => "eml",
        BasisCandidate::Tt => "tt",
        BasisCandidate::CheapRatio => "cheap-ratio",
        BasisCandidate::ExpDelta => "exp-delta",
        BasisCandidate::LogRatio => "log-ratio",
        BasisCandidate::ExpLogSum => "exp-log-sum",
        BasisCandidate::ExpLogProduct => "exp-log-product",
        BasisCandidate::ExpLogRatio => "exp-log-ratio",
        BasisCandidate::PowBridge => "pow-bridge",
        BasisCandidate::LogSumExp => "log-sum-exp",
        BasisCandidate::PowRatio => "pow-ratio",
        BasisCandidate::Expm1Log1pSum => "expm1-log1p-sum",
        BasisCandidate::Expm1Log1pProduct => "expm1-log1p-product",
        BasisCandidate::SinhAtanhProduct => "sinh-atanh-product",
        BasisCandidate::TanhLog1pProduct => "tanh-log1p-product",
        BasisCandidate::SoftplusLogRatio => "softplus-log-ratio",
        BasisCandidate::PowLog1pBridge => "pow-log1p-bridge",
        BasisCandidate::All => "all",
    }
}

fn eml() -> CandidateBasis {
    binary_candidate(
        "Eml",
        "eml",
        "EML",
        OwnedBasisExpr::sub(exp(arg(0)), ln(arg(1))),
        17,
    )
}

fn tt() -> CandidateBasis {
    nary_candidate(
        "Tt",
        "tt",
        "T",
        3,
        3,
        vec![1, 2],
        vec![1, 2, 3],
        OwnedBasisExpr::mul(
            OwnedBasisExpr::mul(exp(arg(0)), recip(exp(arg(1)))),
            OwnedBasisExpr::mul(ln(arg(2)), recip(ln(arg(0)))),
        ),
        13,
    )
}

fn cheap_ratio() -> CandidateBasis {
    binary_candidate(
        "CheapRatio",
        "cheap_ratio",
        "CheapRatio",
        OwnedBasisExpr::mul(arg(0), recip(arg(1))),
        9,
    )
}

fn exp_delta() -> CandidateBasis {
    binary_candidate(
        "ExpDelta",
        "exp_delta",
        "ExpDelta",
        exp(OwnedBasisExpr::sub(arg(0), arg(1))),
        9,
    )
}

fn log_ratio() -> CandidateBasis {
    binary_candidate(
        "LogRatio",
        "log_ratio",
        "LogRatio",
        OwnedBasisExpr::mul(ln(arg(0)), recip(ln(arg(1)))),
        9,
    )
}

fn exp_log_sum() -> CandidateBasis {
    binary_candidate(
        "ExpLogSum",
        "exp_log_sum",
        "ExpLogSum",
        OwnedBasisExpr::add(exp(arg(0)), ln(arg(1))),
        9,
    )
}

fn expm1_log1p_sum() -> CandidateBasis {
    binary_candidate(
        "Expm1Log1pSum",
        "expm1_log1p_sum",
        "Expm1Log1pSum",
        add(expm1(arg(0)), log1p(arg(1))),
        9,
    )
}

fn expm1_log1p_product() -> CandidateBasis {
    binary_candidate(
        "Expm1Log1pProduct",
        "expm1_log1p_product",
        "Expm1Log1pProduct",
        mul(expm1(arg(0)), log1p(arg(1))),
        9,
    )
}

fn sinh_atanh_product() -> CandidateBasis {
    binary_candidate(
        "SinhAtanhProduct",
        "sinh_atanh_product",
        "SinhAtanhProduct",
        mul(sinh(arg(0)), atanh(arg(1))),
        9,
    )
}

fn tanh_log1p_product() -> CandidateBasis {
    binary_candidate(
        "TanhLog1pProduct",
        "tanh_log1p_product",
        "TanhLog1pProduct",
        mul(tanh(arg(0)), log1p(arg(1))),
        9,
    )
}

fn softplus_log_ratio() -> CandidateBasis {
    binary_candidate(
        "SoftplusLogRatio",
        "softplus_log_ratio",
        "SoftplusLogRatio",
        mul(softplus(arg(0)), recip(ln(arg(1)))),
        9,
    )
}

fn pow_log1p_bridge() -> CandidateBasis {
    binary_candidate(
        "PowLog1pBridge",
        "pow_log1p_bridge",
        "PowLog1pBridge",
        exp(mul(arg(0), log1p(arg(1)))),
        9,
    )
}

fn exp_log_product() -> CandidateBasis {
    binary_candidate(
        "ExpLogProduct",
        "exp_log_product",
        "ExpLogProduct",
        OwnedBasisExpr::mul(exp(arg(0)), ln(arg(1))),
        9,
    )
}

fn exp_log_ratio() -> CandidateBasis {
    binary_candidate(
        "ExpLogRatio",
        "exp_log_ratio",
        "ExpLogRatio",
        OwnedBasisExpr::mul(exp(arg(0)), recip(ln(arg(1)))),
        9,
    )
}

fn pow_bridge() -> CandidateBasis {
    binary_candidate(
        "PowBridge",
        "pow_bridge",
        "PowBridge",
        exp(OwnedBasisExpr::mul(arg(0), ln(arg(1)))),
        9,
    )
}

fn log_sum_exp() -> CandidateBasis {
    binary_candidate(
        "LogSumExp",
        "log_sum_exp",
        "LogSumExp",
        ln(OwnedBasisExpr::add(exp(arg(0)), exp(arg(1)))),
        9,
    )
}

fn pow_ratio() -> CandidateBasis {
    nary_candidate(
        "PowRatio",
        "pow_ratio",
        "PowRatio",
        3,
        3,
        vec![1, 2],
        vec![1, 2, 3],
        OwnedBasisExpr::mul(exp(OwnedBasisExpr::mul(arg(0), ln(arg(1)))), recip(arg(2))),
        13,
    )
}

fn binary_candidate(
    rust_ident: &'static str,
    name: &'static str,
    sexp_tag: &'static str,
    operator: OwnedBasisExpr,
    profile_k: u32,
) -> CandidateBasis {
    nary_candidate(
        rust_ident,
        name,
        sexp_tag,
        2,
        2,
        vec![1, 2],
        vec![1, 2],
        operator,
        profile_k,
    )
}

fn nary_candidate(
    rust_ident: &'static str,
    name: &'static str,
    sexp_tag: &'static str,
    arity: u32,
    max_vars: usize,
    search_target_vars: Vec<usize>,
    pilot_target_vars: Vec<usize>,
    operator: OwnedBasisExpr,
    profile_k: u32,
) -> CandidateBasis {
    // The canonical basis vocabulary is strict in Undef, so Arg0 occurrence is
    // enough to enable left-Undef search pruning for generated experiments.
    let undef_propagates_left = basis_expr_contains_arg(&operator, 0);
    CandidateBasis {
        rust_ident,
        name,
        sexp_tag,
        arity,
        max_vars,
        search_target_vars,
        pilot_target_vars,
        operator,
        undef_propagates_left,
        profile_k,
    }
}

fn basis_expr_contains_arg(expr: &OwnedBasisExpr, idx: u8) -> bool {
    match expr {
        OwnedBasisExpr::Arg(arg_idx) => *arg_idx == idx,
        OwnedBasisExpr::Rat(_)
        | OwnedBasisExpr::NegInf
        | OwnedBasisExpr::PosInf
        | OwnedBasisExpr::Undef => false,
        OwnedBasisExpr::Exp(child) | OwnedBasisExpr::Ln(child) | OwnedBasisExpr::Recip(child) => {
            basis_expr_contains_arg(child, idx)
        }
        OwnedBasisExpr::Add(left, right)
        | OwnedBasisExpr::Sub(left, right)
        | OwnedBasisExpr::Mul(left, right) => {
            basis_expr_contains_arg(left, idx) || basis_expr_contains_arg(right, idx)
        }
    }
}

#[cfg(test)]
fn basis_expr_contains_exp(expr: &OwnedBasisExpr) -> bool {
    match expr {
        OwnedBasisExpr::Exp(_) => true,
        OwnedBasisExpr::Arg(_)
        | OwnedBasisExpr::Rat(_)
        | OwnedBasisExpr::NegInf
        | OwnedBasisExpr::PosInf
        | OwnedBasisExpr::Undef => false,
        OwnedBasisExpr::Ln(child) | OwnedBasisExpr::Recip(child) => basis_expr_contains_exp(child),
        OwnedBasisExpr::Add(left, right)
        | OwnedBasisExpr::Sub(left, right)
        | OwnedBasisExpr::Mul(left, right) => {
            basis_expr_contains_exp(left) || basis_expr_contains_exp(right)
        }
    }
}

#[cfg(test)]
fn basis_expr_contains_ln(expr: &OwnedBasisExpr) -> bool {
    match expr {
        OwnedBasisExpr::Ln(_) => true,
        OwnedBasisExpr::Arg(_)
        | OwnedBasisExpr::Rat(_)
        | OwnedBasisExpr::NegInf
        | OwnedBasisExpr::PosInf
        | OwnedBasisExpr::Undef => false,
        OwnedBasisExpr::Exp(child) | OwnedBasisExpr::Recip(child) => basis_expr_contains_ln(child),
        OwnedBasisExpr::Add(left, right)
        | OwnedBasisExpr::Sub(left, right)
        | OwnedBasisExpr::Mul(left, right) => {
            basis_expr_contains_ln(left) || basis_expr_contains_ln(right)
        }
    }
}

fn arg(idx: u8) -> OwnedBasisExpr {
    OwnedBasisExpr::arg(idx)
}

fn rat(value: i8) -> OwnedBasisExpr {
    OwnedBasisExpr::rat(value)
}

fn one() -> OwnedBasisExpr {
    rat(1)
}

fn two() -> OwnedBasisExpr {
    rat(2)
}

fn exp(child: OwnedBasisExpr) -> OwnedBasisExpr {
    OwnedBasisExpr::exp(child)
}

fn ln(child: OwnedBasisExpr) -> OwnedBasisExpr {
    OwnedBasisExpr::ln(child)
}

fn recip(child: OwnedBasisExpr) -> OwnedBasisExpr {
    OwnedBasisExpr::recip(child)
}

fn add(left: OwnedBasisExpr, right: OwnedBasisExpr) -> OwnedBasisExpr {
    OwnedBasisExpr::add(left, right)
}

fn sub(left: OwnedBasisExpr, right: OwnedBasisExpr) -> OwnedBasisExpr {
    OwnedBasisExpr::sub(left, right)
}

fn mul(left: OwnedBasisExpr, right: OwnedBasisExpr) -> OwnedBasisExpr {
    OwnedBasisExpr::mul(left, right)
}

fn half() -> OwnedBasisExpr {
    recip(two())
}

fn expm1(child: OwnedBasisExpr) -> OwnedBasisExpr {
    sub(exp(child), one())
}

fn log1p(child: OwnedBasisExpr) -> OwnedBasisExpr {
    ln(add(one(), child))
}

fn sinh(child: OwnedBasisExpr) -> OwnedBasisExpr {
    mul(sub(exp(child.clone()), recip(exp(child))), half())
}

fn atanh(child: OwnedBasisExpr) -> OwnedBasisExpr {
    mul(
        sub(ln(add(one(), child.clone())), ln(sub(one(), child))),
        half(),
    )
}

fn tanh(child: OwnedBasisExpr) -> OwnedBasisExpr {
    let scaled = mul(two(), child);
    let numerator = sub(exp(scaled.clone()), one());
    let denominator = add(exp(scaled), one());
    mul(numerator, recip(denominator))
}

fn softplus(child: OwnedBasisExpr) -> OwnedBasisExpr {
    ln(add(one(), exp(child)))
}

fn print_candidate_summary(candidates: &[CandidateBasis]) {
    let cpu = CostModel::cpu_instructions();
    let gpu_f64 = CostModel::gpu_f64_instructions();
    let gpu_f32_fast = CostModel::gpu_f32_fast();

    println!();
    println!("# Static operator costs");
    println!(
        "# {:<22} {:>5} {:>12} {:>8} {:>8}  operator",
        "basis", "arity", "gpu_f32fast", "gpu_f64", "cpu"
    );
    for candidate in candidates {
        println!(
            "# {:<22} {:>5} {:>12} {:>8} {:>8}  {}",
            candidate.name,
            candidate.arity,
            basis_expr_cost(&candidate.operator, &gpu_f32_fast),
            basis_expr_cost(&candidate.operator, &gpu_f64),
            basis_expr_cost(&candidate.operator, &cpu),
            candidate.operator.to_registry_dsl()
        );
    }
    println!(
        "# Costs are survey-derived static expression costs, not wall-clock or latency predictions."
    );
}

fn basis_expr_cost(expr: &OwnedBasisExpr, model: &CostModel) -> u32 {
    match expr {
        OwnedBasisExpr::Arg(_) => model.cost("Var"),
        OwnedBasisExpr::Rat(_) => model.cost("Rat"),
        OwnedBasisExpr::NegInf => model.cost("NegInf"),
        OwnedBasisExpr::PosInf => model.cost("PosInf"),
        OwnedBasisExpr::Undef => model.cost("Undef"),
        OwnedBasisExpr::Exp(child) => model
            .cost("Exp")
            .saturating_add(basis_expr_cost(child, model)),
        OwnedBasisExpr::Ln(child) => model
            .cost("Ln")
            .saturating_add(basis_expr_cost(child, model)),
        OwnedBasisExpr::Recip(child) => model
            .cost("Recip")
            .saturating_add(basis_expr_cost(child, model)),
        OwnedBasisExpr::Add(left, right) => model
            .cost("Add")
            .saturating_add(basis_expr_cost(left, model))
            .saturating_add(basis_expr_cost(right, model)),
        OwnedBasisExpr::Sub(left, right) => model
            .cost("Sub")
            .saturating_add(basis_expr_cost(left, model))
            .saturating_add(basis_expr_cost(right, model)),
        OwnedBasisExpr::Mul(left, right) => model
            .cost("Mul")
            .saturating_add(basis_expr_cost(left, model))
            .saturating_add(basis_expr_cost(right, model)),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_candidate_names_and_tags_are_unique() {
        let candidates = all_candidates();
        let mut names = std::collections::BTreeSet::new();
        let mut tags = std::collections::BTreeSet::new();
        let mut idents = std::collections::BTreeSet::new();

        for candidate in &candidates {
            assert!(names.insert(candidate.name), "duplicate {}", candidate.name);
            assert!(
                tags.insert(candidate.sexp_tag),
                "duplicate {}",
                candidate.sexp_tag
            );
            assert!(
                idents.insert(candidate.rust_ident),
                "duplicate {}",
                candidate.rust_ident
            );
        }
    }

    #[test]
    fn all_candidates_render_to_aot_registry() {
        let candidates = all_candidates();
        let drafts = candidates
            .iter()
            .map(CandidateBasis::draft)
            .collect::<Vec<_>>();
        let registry = render_basis_registry(&drafts).unwrap();

        for candidate in candidates {
            assert!(registry.contains(candidate.rust_ident));
            assert!(registry.contains(candidate.name));
            assert!(registry.contains(candidate.sexp_tag));
        }
        assert!(registry.contains("operator: (Exp (Mul (Arg 0) (Ln (Arg 1))))"));
        assert!(registry.contains("operator: (Ln (Add (Exp (Arg 0)) (Exp (Arg 1))))"));
    }

    #[test]
    fn static_costs_use_generated_hardware_models() {
        let gpu = CostModel::gpu_f32_fast();

        assert_eq!(basis_expr_cost(&cheap_ratio().operator, &gpu), 7);
        assert_eq!(basis_expr_cost(&exp_delta().operator, &gpu), 6);
        assert_eq!(basis_expr_cost(&pow_bridge().operator, &gpu), 11);
        assert_eq!(basis_expr_cost(&log_sum_exp().operator, &gpu), 16);
        assert_eq!(basis_expr_cost(&pow_ratio().operator, &gpu), 18);
        assert_eq!(basis_expr_cost(&expm1_log1p_sum().operator, &gpu), 13);
        assert_eq!(basis_expr_cost(&expm1_log1p_product().operator, &gpu), 13);
        assert_eq!(basis_expr_cost(&sinh_atanh_product().operator, &gpu), 45);
        assert_eq!(basis_expr_cost(&tanh_log1p_product().operator, &gpu), 28);
        assert_eq!(basis_expr_cost(&softplus_log_ratio().operator, &gpu), 23);
        assert_eq!(basis_expr_cost(&pow_log1p_bridge().operator, &gpu), 12);
    }

    #[test]
    fn promoted_candidates_have_exp_and_log_generators() {
        for candidate in all_candidates() {
            assert!(
                basis_expr_contains_exp(&candidate.operator),
                "{} should contain an exp-generator",
                candidate.name
            );
            assert!(
                basis_expr_contains_ln(&candidate.operator),
                "{} should contain a log-generator",
                candidate.name
            );
        }

        assert!(!basis_expr_contains_exp(&cheap_ratio().operator));
        assert!(!basis_expr_contains_ln(&cheap_ratio().operator));
        assert!(basis_expr_contains_exp(&exp_delta().operator));
        assert!(!basis_expr_contains_ln(&exp_delta().operator));
        assert!(!basis_expr_contains_exp(&log_ratio().operator));
        assert!(basis_expr_contains_ln(&log_ratio().operator));
    }

    #[test]
    fn undef_left_propagation_is_derived_from_operator_shape() {
        for candidate in all_candidates() {
            assert!(
                candidate.undef_propagates_left,
                "{} should propagate left Undef",
                candidate.name
            );
        }

        let ignores_left = nary_candidate(
            "RightOnly",
            "right_only",
            "RightOnly",
            2,
            2,
            vec![1, 2],
            vec![1, 2],
            arg(1),
            9,
        );
        assert!(!ignores_left.undef_propagates_left);
    }
}
