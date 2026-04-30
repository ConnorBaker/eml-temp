//! Shared target metadata for CPU search and GPU rewrite manifests.

use crate::{DagOps, NodeId};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TargetKind {
    Exp,
    Ln,
    Neg,
    Recip,
    Sub,
    Add,
    Mul,
    Div,
    Sqr,
    Half,
    Sqrt,
}

/// Kernel-vocabulary expression for GPU-search targets.
///
/// This is deliberately limited to the canonical-form operators the GPU
/// kernels can construct for rewrite/search target checks. CPU-only targets
/// such as `sqrt` have no kernel expression.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelTargetExpr {
    Var(u8),
    Rat(i8),
    Exp(&'static KernelTargetExpr),
    Ln(&'static KernelTargetExpr),
    Recip(&'static KernelTargetExpr),
    Sub(&'static KernelTargetExpr, &'static KernelTargetExpr),
    Add(&'static KernelTargetExpr, &'static KernelTargetExpr),
    Mul(&'static KernelTargetExpr, &'static KernelTargetExpr),
}

impl KernelTargetExpr {
    pub fn target_vars(self) -> usize {
        match self {
            Self::Var(idx) => idx as usize + 1,
            Self::Rat(_) => 0,
            Self::Exp(child) | Self::Ln(child) | Self::Recip(child) => child.target_vars(),
            Self::Sub(left, right) | Self::Add(left, right) | Self::Mul(left, right) => {
                left.target_vars().max(right.target_vars())
            }
        }
    }

    pub fn eval<D: DagOps + ?Sized>(self, dag: &mut D, vars: &[NodeId]) -> NodeId {
        match self {
            Self::Var(idx) => vars[idx as usize],
            Self::Rat(value) => dag.rat(value as i64, 1),
            Self::Exp(child) => {
                let child = child.eval(dag, vars);
                dag.exp(child)
            }
            Self::Ln(child) => {
                let child = child.eval(dag, vars);
                dag.ln(child)
            }
            Self::Recip(child) => {
                let child = child.eval(dag, vars);
                kernel_recip(dag, child)
            }
            Self::Sub(left, right) => {
                let left = left.eval(dag, vars);
                let right = right.eval(dag, vars);
                dag.sub(left, right)
            }
            Self::Add(left, right) => {
                let left = left.eval(dag, vars);
                let right = right.eval(dag, vars);
                kernel_add(dag, left, right)
            }
            Self::Mul(left, right) => {
                let left = left.eval(dag, vars);
                let right = right.eval(dag, vars);
                kernel_mul(dag, left, right)
            }
        }
    }
}

fn kernel_neg<D: DagOps + ?Sized>(dag: &mut D, x: NodeId) -> NodeId {
    let zero = dag.rat(0, 1);
    dag.sub(zero, x)
}

fn kernel_add<D: DagOps + ?Sized>(dag: &mut D, x: NodeId, y: NodeId) -> NodeId {
    let neg_y = kernel_neg(dag, y);
    dag.sub(x, neg_y)
}

fn kernel_mul<D: DagOps + ?Sized>(dag: &mut D, x: NodeId, y: NodeId) -> NodeId {
    let ln_x = dag.ln(x);
    let ln_y = dag.ln(y);
    let sum = kernel_add(dag, ln_x, ln_y);
    dag.exp(sum)
}

fn kernel_recip<D: DagOps + ?Sized>(dag: &mut D, x: NodeId) -> NodeId {
    let ln_x = dag.ln(x);
    let neg_ln_x = kernel_neg(dag, ln_x);
    dag.exp(neg_ln_x)
}

static VAR0_EXPR: KernelTargetExpr = KernelTargetExpr::Var(0);
static VAR1_EXPR: KernelTargetExpr = KernelTargetExpr::Var(1);
static ZERO_EXPR: KernelTargetExpr = KernelTargetExpr::Rat(0);

static TARGET_EXP_EXPR: KernelTargetExpr = KernelTargetExpr::Exp(&VAR0_EXPR);
static TARGET_LN_EXPR: KernelTargetExpr = KernelTargetExpr::Ln(&VAR0_EXPR);
static TARGET_NEG_EXPR: KernelTargetExpr = KernelTargetExpr::Sub(&ZERO_EXPR, &VAR0_EXPR);
static TARGET_RECIP_EXPR: KernelTargetExpr = KernelTargetExpr::Recip(&VAR0_EXPR);
static TARGET_SUB_EXPR: KernelTargetExpr = KernelTargetExpr::Sub(&VAR0_EXPR, &VAR1_EXPR);
static TARGET_ADD_EXPR: KernelTargetExpr = KernelTargetExpr::Add(&VAR0_EXPR, &VAR1_EXPR);
static TARGET_MUL_EXPR: KernelTargetExpr = KernelTargetExpr::Mul(&VAR0_EXPR, &VAR1_EXPR);
static TARGET_DIV_RECIP_Y_EXPR: KernelTargetExpr = KernelTargetExpr::Recip(&VAR1_EXPR);
static TARGET_DIV_EXPR: KernelTargetExpr =
    KernelTargetExpr::Mul(&VAR0_EXPR, &TARGET_DIV_RECIP_Y_EXPR);
static TARGET_SQR_EXPR: KernelTargetExpr = KernelTargetExpr::Mul(&VAR0_EXPR, &VAR0_EXPR);

impl TargetKind {
    pub const ALL: [Self; 11] = [
        Self::Exp,
        Self::Ln,
        Self::Neg,
        Self::Recip,
        Self::Sub,
        Self::Add,
        Self::Mul,
        Self::Div,
        Self::Sqr,
        Self::Half,
        Self::Sqrt,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Exp => "exp",
            Self::Ln => "ln",
            Self::Neg => "neg",
            Self::Recip => "recip",
            Self::Sub => "sub",
            Self::Add => "add",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Sqr => "sqr",
            Self::Half => "half",
            Self::Sqrt => "sqrt",
        }
    }

    pub const fn desc(self) -> &'static str {
        match self {
            Self::Exp => "exp(x)",
            Self::Ln => "ln(x)",
            Self::Neg => "-x",
            Self::Recip => "1/x",
            Self::Sub => "x - y",
            Self::Add => "x + y",
            Self::Mul => "x * y",
            Self::Div => "x / y",
            Self::Sqr => "x^2",
            Self::Half => "x/2",
            Self::Sqrt => "sqrt(x)",
        }
    }

    pub const fn c_expr(self) -> &'static str {
        match self {
            Self::Exp => "exp(x)",
            Self::Ln => "log(x)",
            Self::Neg => "(-x)",
            Self::Recip => "(1.0 / x)",
            Self::Sub => "x - y",
            Self::Add => "x + y",
            Self::Mul => "x * y",
            Self::Div => "x / y",
            Self::Sqr => "(x * x)",
            Self::Half => "(x / 2.0)",
            Self::Sqrt => "sqrt(x)",
        }
    }

    pub fn kernel_expr(self) -> Option<&'static KernelTargetExpr> {
        match self {
            Self::Exp => Some(&TARGET_EXP_EXPR),
            Self::Ln => Some(&TARGET_LN_EXPR),
            Self::Neg => Some(&TARGET_NEG_EXPR),
            Self::Recip => Some(&TARGET_RECIP_EXPR),
            Self::Sub => Some(&TARGET_SUB_EXPR),
            Self::Add => Some(&TARGET_ADD_EXPR),
            Self::Mul => Some(&TARGET_MUL_EXPR),
            Self::Div => Some(&TARGET_DIV_EXPR),
            Self::Sqr => Some(&TARGET_SQR_EXPR),
            Self::Half | Self::Sqrt => None,
        }
    }

    pub fn gpu_supported(self) -> bool {
        self.kernel_expr().is_some()
    }

    pub fn target_vars(self) -> usize {
        if let Some(expr) = self.kernel_expr() {
            return expr.target_vars();
        }
        match self {
            Self::Half | Self::Sqrt => 1,
            _ => unreachable!("GPU target {} missing kernel expression", self.name()),
        }
    }
}

pub const TARGET_CATALOG: &[TargetKind] = &TargetKind::ALL;

pub fn get(name: &str) -> Option<TargetKind> {
    TARGET_CATALOG
        .iter()
        .copied()
        .find(|entry| entry.name() == name)
}

pub fn names() -> impl Iterator<Item = &'static str> {
    TARGET_CATALOG.iter().copied().map(TargetKind::name)
}

pub fn names_csv() -> String {
    names().collect::<Vec<_>>().join(", ")
}

pub fn gpu_rewrite_targets() -> impl Iterator<Item = TargetKind> {
    TARGET_CATALOG
        .iter()
        .copied()
        .filter(|entry| entry.gpu_supported())
}

pub fn gpu_rewrite_names_csv() -> String {
    gpu_rewrite_targets()
        .map(|entry| entry.name())
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn catalog_cache_fingerprint() -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in TARGET_CATALOG_SOURCE.as_bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

const TARGET_CATALOG_SOURCE: &str = include_str!("target_catalog.rs");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_has_unique_names_and_valid_vars() {
        for (idx, entry) in TARGET_CATALOG.iter().enumerate() {
            assert!(!entry.name().is_empty(), "{entry:?}");
            assert!(!entry.desc().is_empty(), "{}", entry.name());
            assert!(!entry.c_expr().is_empty(), "{}", entry.name());
            assert!(entry.target_vars() > 0, "{}", entry.name());
            if entry.gpu_supported() {
                let expr = entry.kernel_expr().unwrap_or_else(|| {
                    panic!("GPU target {} missing kernel expression", entry.name())
                });
                assert_eq!(expr.target_vars(), entry.target_vars(), "{}", entry.name());
            } else {
                assert!(
                    entry.kernel_expr().is_none(),
                    "CPU-only target {} should not expose a kernel expression",
                    entry.name()
                );
            }
            assert!(
                !TARGET_CATALOG[..idx]
                    .iter()
                    .any(|prev| prev.name() == entry.name()),
                "duplicate target {}",
                entry.name()
            );
        }
        for kind in TargetKind::ALL {
            assert!(
                get(kind.name()).is_some_and(|entry| entry == kind),
                "target kind {} missing from catalog",
                kind.name()
            );
        }
    }

    #[test]
    fn gpu_subset_is_prefix_stable_for_generated_cuda_tuple() {
        let names: Vec<_> = gpu_rewrite_targets().map(|entry| entry.name()).collect();
        assert_eq!(
            names,
            [
                "exp", "ln", "neg", "recip", "sub", "add", "mul", "div", "sqr"
            ]
        );
    }
}
