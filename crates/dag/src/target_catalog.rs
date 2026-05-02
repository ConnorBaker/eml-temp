//! Shared target metadata for CPU search and GPU rewrite manifests.

use crate::{DagOps, NodeId};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct TargetKind {
    index: u8,
}

impl TargetKind {
    pub const fn from_index(index: u8) -> Self {
        Self { index }
    }

    pub const fn index(self) -> usize {
        self.index as usize
    }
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

pub trait KernelTargetExprSource: std::fmt::Debug {
    fn target_vars(&self) -> usize;
    fn to_registry_dsl(&self) -> String;
}

/// Owned target-expression tree for programmatic target/basis exploration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OwnedKernelTargetExpr {
    Var(u8),
    Rat(i8),
    Exp(Box<OwnedKernelTargetExpr>),
    Ln(Box<OwnedKernelTargetExpr>),
    Recip(Box<OwnedKernelTargetExpr>),
    Sub(Box<OwnedKernelTargetExpr>, Box<OwnedKernelTargetExpr>),
    Add(Box<OwnedKernelTargetExpr>, Box<OwnedKernelTargetExpr>),
    Mul(Box<OwnedKernelTargetExpr>, Box<OwnedKernelTargetExpr>),
}

impl OwnedKernelTargetExpr {
    pub fn var(idx: u8) -> Self {
        Self::Var(idx)
    }

    pub fn rat(value: i8) -> Self {
        Self::Rat(value)
    }

    pub fn exp(child: Self) -> Self {
        Self::Exp(Box::new(child))
    }

    pub fn ln(child: Self) -> Self {
        Self::Ln(Box::new(child))
    }

    pub fn recip(child: Self) -> Self {
        Self::Recip(Box::new(child))
    }

    pub fn sub(left: Self, right: Self) -> Self {
        Self::Sub(Box::new(left), Box::new(right))
    }

    pub fn add(left: Self, right: Self) -> Self {
        Self::Add(Box::new(left), Box::new(right))
    }

    pub fn mul(left: Self, right: Self) -> Self {
        Self::Mul(Box::new(left), Box::new(right))
    }
}

impl From<KernelTargetExpr> for OwnedKernelTargetExpr {
    fn from(expr: KernelTargetExpr) -> Self {
        match expr {
            KernelTargetExpr::Var(idx) => Self::Var(idx),
            KernelTargetExpr::Rat(value) => Self::Rat(value),
            KernelTargetExpr::Exp(child) => Self::exp((*child).into()),
            KernelTargetExpr::Ln(child) => Self::ln((*child).into()),
            KernelTargetExpr::Recip(child) => Self::recip((*child).into()),
            KernelTargetExpr::Sub(left, right) => Self::sub((*left).into(), (*right).into()),
            KernelTargetExpr::Add(left, right) => Self::add((*left).into(), (*right).into()),
            KernelTargetExpr::Mul(left, right) => Self::mul((*left).into(), (*right).into()),
        }
    }
}

impl KernelTargetExprSource for KernelTargetExpr {
    fn target_vars(&self) -> usize {
        (*self).target_vars()
    }

    fn to_registry_dsl(&self) -> String {
        (*self).to_registry_dsl()
    }
}

impl KernelTargetExprSource for OwnedKernelTargetExpr {
    fn target_vars(&self) -> usize {
        match self {
            Self::Var(idx) => *idx as usize + 1,
            Self::Rat(_) => 0,
            Self::Exp(child) | Self::Ln(child) | Self::Recip(child) => child.target_vars(),
            Self::Sub(left, right) | Self::Add(left, right) | Self::Mul(left, right) => {
                left.target_vars().max(right.target_vars())
            }
        }
    }

    fn to_registry_dsl(&self) -> String {
        match self {
            Self::Var(idx) => format!("(Var {idx})"),
            Self::Rat(value) => format!("(Rat {value})"),
            Self::Exp(child) => format!("(Exp {})", child.to_registry_dsl()),
            Self::Ln(child) => format!("(Ln {})", child.to_registry_dsl()),
            Self::Recip(child) => format!("(Recip {})", child.to_registry_dsl()),
            Self::Sub(left, right) => {
                format!(
                    "(Sub {} {})",
                    left.to_registry_dsl(),
                    right.to_registry_dsl()
                )
            }
            Self::Add(left, right) => {
                format!(
                    "(Add {} {})",
                    left.to_registry_dsl(),
                    right.to_registry_dsl()
                )
            }
            Self::Mul(left, right) => {
                format!(
                    "(Mul {} {})",
                    left.to_registry_dsl(),
                    right.to_registry_dsl()
                )
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelTargetUnaryOp {
    Exp,
    Ln,
    Recip,
}

impl KernelTargetUnaryOp {
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::Exp => "exp",
            Self::Ln => "ln",
            Self::Recip => "recip",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelTargetBinaryOp {
    Sub,
    Add,
    Mul,
}

impl KernelTargetBinaryOp {
    pub const fn kernel_name(self) -> &'static str {
        match self {
            Self::Sub => "sub",
            Self::Add => "add",
            Self::Mul => "mul",
        }
    }

    pub const fn is_commutative(self) -> bool {
        match self {
            Self::Sub => false,
            Self::Add | Self::Mul => true,
        }
    }
}

pub trait KernelTargetExprFolder {
    type Output;

    fn var(&mut self, idx: u8) -> Self::Output;
    fn rat(&mut self, value: i8) -> Self::Output;
    fn unary(&mut self, op: KernelTargetUnaryOp, child: Self::Output) -> Self::Output;
    fn binary(
        &mut self,
        op: KernelTargetBinaryOp,
        left: Self::Output,
        right: Self::Output,
    ) -> Self::Output;
}

impl KernelTargetExpr {
    pub fn fold<F: KernelTargetExprFolder + ?Sized>(self, folder: &mut F) -> F::Output {
        match self {
            Self::Var(idx) => folder.var(idx),
            Self::Rat(value) => folder.rat(value),
            Self::Exp(child) => {
                let child = child.fold(folder);
                folder.unary(KernelTargetUnaryOp::Exp, child)
            }
            Self::Ln(child) => {
                let child = child.fold(folder);
                folder.unary(KernelTargetUnaryOp::Ln, child)
            }
            Self::Recip(child) => {
                let child = child.fold(folder);
                folder.unary(KernelTargetUnaryOp::Recip, child)
            }
            Self::Sub(left, right) => {
                let left = left.fold(folder);
                let right = right.fold(folder);
                folder.binary(KernelTargetBinaryOp::Sub, left, right)
            }
            Self::Add(left, right) => {
                let left = left.fold(folder);
                let right = right.fold(folder);
                folder.binary(KernelTargetBinaryOp::Add, left, right)
            }
            Self::Mul(left, right) => {
                let left = left.fold(folder);
                let right = right.fold(folder);
                folder.binary(KernelTargetBinaryOp::Mul, left, right)
            }
        }
    }

    pub fn target_vars(self) -> usize {
        self.fold(&mut TargetVarCountFolder)
    }

    pub fn to_registry_dsl(self) -> String {
        match self {
            Self::Var(idx) => format!("(Var {idx})"),
            Self::Rat(value) => format!("(Rat {value})"),
            Self::Exp(child) => format!("(Exp {})", child.to_registry_dsl()),
            Self::Ln(child) => format!("(Ln {})", child.to_registry_dsl()),
            Self::Recip(child) => format!("(Recip {})", child.to_registry_dsl()),
            Self::Sub(left, right) => {
                format!(
                    "(Sub {} {})",
                    left.to_registry_dsl(),
                    right.to_registry_dsl()
                )
            }
            Self::Add(left, right) => {
                format!(
                    "(Add {} {})",
                    left.to_registry_dsl(),
                    right.to_registry_dsl()
                )
            }
            Self::Mul(left, right) => {
                format!(
                    "(Mul {} {})",
                    left.to_registry_dsl(),
                    right.to_registry_dsl()
                )
            }
        }
    }

    pub fn eval<D: DagOps + ?Sized>(self, dag: &mut D, vars: &[NodeId]) -> NodeId {
        self.fold(&mut EvalFolder { dag, vars })
    }
}

struct TargetVarCountFolder;

impl KernelTargetExprFolder for TargetVarCountFolder {
    type Output = usize;

    fn var(&mut self, idx: u8) -> Self::Output {
        idx as usize + 1
    }

    fn rat(&mut self, _value: i8) -> Self::Output {
        0
    }

    fn unary(&mut self, _op: KernelTargetUnaryOp, child: Self::Output) -> Self::Output {
        child
    }

    fn binary(
        &mut self,
        _op: KernelTargetBinaryOp,
        left: Self::Output,
        right: Self::Output,
    ) -> Self::Output {
        left.max(right)
    }
}

struct EvalFolder<'a, D: DagOps + ?Sized> {
    dag: &'a mut D,
    vars: &'a [NodeId],
}

impl<D: DagOps + ?Sized> KernelTargetExprFolder for EvalFolder<'_, D> {
    type Output = NodeId;

    fn var(&mut self, idx: u8) -> Self::Output {
        self.vars[idx as usize]
    }

    fn rat(&mut self, value: i8) -> Self::Output {
        self.dag.rat(value as i64, 1)
    }

    fn unary(&mut self, op: KernelTargetUnaryOp, child: Self::Output) -> Self::Output {
        match op {
            KernelTargetUnaryOp::Exp => self.dag.exp(child),
            KernelTargetUnaryOp::Ln => self.dag.ln(child),
            KernelTargetUnaryOp::Recip => kernel_recip(self.dag, child),
        }
    }

    fn binary(
        &mut self,
        op: KernelTargetBinaryOp,
        left: Self::Output,
        right: Self::Output,
    ) -> Self::Output {
        match op {
            KernelTargetBinaryOp::Sub => self.dag.sub(left, right),
            KernelTargetBinaryOp::Add => kernel_add(self.dag, left, right),
            KernelTargetBinaryOp::Mul => kernel_mul(self.dag, left, right),
        }
    }
}

#[inline]
pub fn kernel_neg<D: DagOps + ?Sized>(dag: &mut D, x: NodeId) -> NodeId {
    let zero = dag.rat(0, 1);
    dag.sub(zero, x)
}

#[inline]
pub fn kernel_add<D: DagOps + ?Sized>(dag: &mut D, x: NodeId, y: NodeId) -> NodeId {
    let neg_y = kernel_neg(dag, y);
    dag.sub(x, neg_y)
}

#[inline]
pub fn kernel_mul<D: DagOps + ?Sized>(dag: &mut D, x: NodeId, y: NodeId) -> NodeId {
    let ln_x = dag.ln(x);
    let ln_y = dag.ln(y);
    let sum = kernel_add(dag, ln_x, ln_y);
    dag.exp(sum)
}

#[inline]
pub fn kernel_recip<D: DagOps + ?Sized>(dag: &mut D, x: NodeId) -> NodeId {
    let ln_x = dag.ln(x);
    let neg_ln_x = kernel_neg(dag, ln_x);
    dag.exp(neg_ln_x)
}

/// A generated target entry. Entries are emitted by the target registry copied
/// by `expr-dag`'s build script. Kernel targets feed CPU monomorphization,
/// CUDA target builders, frontier target fingerprints, and benchmark routing.
#[derive(Clone, Copy, Debug)]
pub struct TargetSpec {
    pub kind: TargetKind,
    pub rust_ident: &'static str,
    pub name: &'static str,
    pub desc: &'static str,
    pub c_expr: &'static str,
    pub target_vars: usize,
    pub eval_points: &'static [&'static [(i64, u64)]],
    pub kernel_expr: Option<&'static KernelTargetExpr>,
    pub expected_rats: &'static [(i64, u64)],
}

impl TargetSpec {
    pub fn gpu_supported(self) -> bool {
        self.kernel_expr.is_some()
    }
}

/// Programmatic target declaration used by exploration tools that emit an AOT
/// registry for `KERNEL_TARGET_REGISTRY_RS`.
#[derive(Clone, Copy, Debug)]
pub struct TargetSpecDraft<'a> {
    pub rust_ident: &'a str,
    pub name: &'a str,
    pub desc: &'a str,
    pub c_expr: &'a str,
    pub target_vars: usize,
    pub eval_points: &'a [&'a [(i64, u64)]],
    pub kernel_expr: Option<&'a dyn KernelTargetExprSource>,
    pub expected_rats: &'a [(i64, u64)],
}

pub fn render_target_registry(entries: &[TargetSpecDraft<'_>]) -> Result<String, String> {
    if entries.is_empty() {
        return Err("target registry must contain at least one target".to_string());
    }
    validate_target_drafts(entries)?;
    let expected = entries
        .iter()
        .map(|entry| entry.name)
        .collect::<Vec<_>>()
        .join(" | ");
    let mut out = String::new();
    out.push_str("target_registry! {\n");
    out.push_str(&format!("    expected: {expected:?};\n"));
    out.push_str("    entries: [\n");
    for (idx, entry) in entries.iter().enumerate() {
        out.push_str("        (\n");
        out.push_str(&format!("            {},\n", entry.rust_ident));
        out.push_str(&format!("            {idx},\n"));
        out.push_str(&format!("            name: {:?},\n", entry.name));
        out.push_str(&format!("            desc: {:?},\n", entry.desc));
        out.push_str(&format!("            c_expr: {:?},\n", entry.c_expr));
        out.push_str(&format!(
            "            target_vars: {},\n",
            entry.target_vars
        ));
        out.push_str(&format!(
            "            eval_points: {},\n",
            render_eval_points(entry.eval_points)
        ));
        match entry.kernel_expr {
            Some(expr) => out.push_str(&format!(
                "            kernel_expr: {},\n",
                expr.to_registry_dsl()
            )),
            None => out.push_str("            kernel_expr: none,\n"),
        }
        out.push_str(&format!(
            "            expected_rats: {},\n",
            render_rat_array(entry.expected_rats)
        ));
        out.push_str("        ),\n");
    }
    out.push_str("    ];\n");
    out.push_str("}\n");
    Ok(out)
}

fn validate_target_drafts(entries: &[TargetSpecDraft<'_>]) -> Result<(), String> {
    let mut rust_idents = BTreeSet::new();
    let mut names = BTreeSet::new();
    for entry in entries {
        validate_target_draft(entry)?;
        if !rust_idents.insert(entry.rust_ident) {
            return Err(format!(
                "duplicate target Rust identifier {:?}",
                entry.rust_ident
            ));
        }
        if !names.insert(entry.name) {
            return Err(format!("duplicate target name {:?}", entry.name));
        }
    }
    Ok(())
}

fn validate_target_draft(entry: &TargetSpecDraft<'_>) -> Result<(), String> {
    if !is_ascii_identifier(entry.rust_ident) {
        return Err(format!(
            "target '{}' has invalid Rust identifier {:?}",
            entry.name, entry.rust_ident
        ));
    }
    if !is_ascii_identifier(entry.name) {
        return Err(format!(
            "target '{}' has invalid C/kernel identifier {:?}",
            entry.name, entry.name
        ));
    }
    if entry.target_vars == 0 {
        return Err(format!("target '{}' has zero target_vars", entry.name));
    }
    if entry.eval_points.is_empty() {
        return Err(format!("target '{}' has no evaluation points", entry.name));
    }
    for point in entry.eval_points {
        if point.len() != entry.target_vars {
            return Err(format!(
                "target '{}' eval-point arity {} does not match target_vars={}",
                entry.name,
                point.len(),
                entry.target_vars
            ));
        }
        if point.iter().any(|&(_, den)| den == 0) {
            return Err(format!(
                "target '{}' has an eval point with denominator 0",
                entry.name
            ));
        }
    }
    match entry.kernel_expr {
        Some(expr) => {
            if expr.target_vars() != entry.target_vars {
                return Err(format!(
                    "target '{}' kernel expression uses {} variables but target_vars={}",
                    entry.name,
                    expr.target_vars(),
                    entry.target_vars
                ));
            }
            if !entry.expected_rats.is_empty() {
                return Err(format!(
                    "target '{}' should not provide expected_rats when kernel_expr is present",
                    entry.name
                ));
            }
        }
        None => {
            if entry.expected_rats.len() != entry.eval_points.len() {
                return Err(format!(
                    "target '{}' expected_rats length {} does not match eval point count {}",
                    entry.name,
                    entry.expected_rats.len(),
                    entry.eval_points.len()
                ));
            }
            if entry.expected_rats.iter().any(|&(_, den)| den == 0) {
                return Err(format!(
                    "target '{}' has an expected rational with denominator 0",
                    entry.name
                ));
            }
        }
    }
    Ok(())
}

fn is_ascii_identifier(value: &str) -> bool {
    value
        .chars()
        .next()
        .is_some_and(|ch| ch == '_' || ch.is_ascii_alphabetic())
        && value
            .chars()
            .all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

fn render_eval_points(points: &[&[(i64, u64)]]) -> String {
    let rows = points
        .iter()
        .map(|point| render_rat_array(point))
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{rows}]")
}

fn render_rat_array(values: &[(i64, u64)]) -> String {
    let rows = values
        .iter()
        .map(|(num, den)| format!("({num}, {den})"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{rows}]")
}

macro_rules! kernel_target_expr_ast {
    ((Var $idx:literal)) => {
        KernelTargetExpr::Var($idx)
    };
    ((Rat $value:literal)) => {
        KernelTargetExpr::Rat($value)
    };
    ((Exp $child:tt)) => {
        KernelTargetExpr::Exp(&kernel_target_expr_ast!($child))
    };
    ((Ln $child:tt)) => {
        KernelTargetExpr::Ln(&kernel_target_expr_ast!($child))
    };
    ((Recip $child:tt)) => {
        KernelTargetExpr::Recip(&kernel_target_expr_ast!($child))
    };
    ((Sub $left:tt $right:tt)) => {
        KernelTargetExpr::Sub(
            &kernel_target_expr_ast!($left),
            &kernel_target_expr_ast!($right),
        )
    };
    ((Add $left:tt $right:tt)) => {
        KernelTargetExpr::Add(
            &kernel_target_expr_ast!($left),
            &kernel_target_expr_ast!($right),
        )
    };
    ((Mul $left:tt $right:tt)) => {
        KernelTargetExpr::Mul(
            &kernel_target_expr_ast!($left),
            &kernel_target_expr_ast!($right),
        )
    };
}

macro_rules! kernel_target_expr_option {
    (none) => {
        None
    };
    ($expr:tt) => {
        Some(&kernel_target_expr_ast!($expr))
    };
}

macro_rules! target_eval_point {
    ([$(($num:expr, $den:expr)),* $(,)?]) => {
        &[$(($num as i64, $den as u64)),*]
    };
}

macro_rules! target_expected_rats {
    ([$(($num:expr, $den:expr)),* $(,)?]) => {
        &[$(($num as i64, $den as u64)),*]
    };
}

macro_rules! target_registry {
    (
        expected: $expected:literal;
        entries: [
            $(
                (
                    $ident:ident,
                    $idx:literal,
                    name: $name:literal,
                    desc: $desc:literal,
                    c_expr: $c_expr:literal,
                    target_vars: $target_vars:literal,
                    eval_points: [$($eval_point:tt),+ $(,)?],
                    kernel_expr: $kernel_expr:tt,
                    expected_rats: $expected_rats:tt $(,)?
                )
            ),+ $(,)?
        ];
    ) => {
        const _: () = {
            let mut expected_idx = 0usize;
            $(
                assert!($target_vars > 0, "target target_vars must be nonzero");
                assert!(
                    $idx == expected_idx,
                    "target registry indices must be dense and ordered"
                );
                expected_idx += 1;
            )+
            let _ = expected_idx;
        };

        impl TargetKind {
            $(
                #[allow(non_upper_case_globals)]
                pub const $ident: Self = Self::from_index($idx);
            )+

            pub const ALL: &'static [Self] = &[$(Self::$ident),+];
            pub const EXPECTED: &'static str = $expected;
        }

        static TARGET_SPECS: &[TargetSpec] = &[
            $(
                TargetSpec {
                    kind: TargetKind::$ident,
                    rust_ident: stringify!($ident),
                    name: $name,
                    desc: $desc,
                    c_expr: $c_expr,
                    target_vars: $target_vars,
                    eval_points: &[$(target_eval_point!($eval_point)),+],
                    kernel_expr: kernel_target_expr_option!($kernel_expr),
                    expected_rats: target_expected_rats!($expected_rats),
                }
            ),+
        ];
    };
}

include!(concat!(env!("OUT_DIR"), "/target_registry_generated.rs"));

impl TargetKind {
    pub fn parse_name(name: &str) -> Result<Self, String> {
        get(name).ok_or_else(|| format!("unknown target '{name}'; expected {}", Self::EXPECTED))
    }

    pub fn spec(self) -> &'static TargetSpec {
        let spec = TARGET_SPECS
            .get(self.index())
            .unwrap_or_else(|| panic!("invalid target index {}", self.index()));
        assert_eq!(
            spec.kind, self,
            "target registry index drift: requested {:?}, found {:?}",
            self, spec.kind
        );
        spec
    }

    pub fn rust_ident(self) -> &'static str {
        self.spec().rust_ident
    }

    pub fn name(self) -> &'static str {
        self.spec().name
    }

    pub fn desc(self) -> &'static str {
        self.spec().desc
    }

    pub fn c_expr(self) -> &'static str {
        self.spec().c_expr
    }

    pub fn kernel_expr(self) -> Option<&'static KernelTargetExpr> {
        self.spec().kernel_expr
    }

    pub fn expected_rats(self) -> &'static [(i64, u64)] {
        self.spec().expected_rats
    }

    pub fn eval_points(self) -> &'static [&'static [(i64, u64)]] {
        self.spec().eval_points
    }

    pub fn gpu_supported(self) -> bool {
        self.spec().gpu_supported()
    }

    pub fn target_vars(self) -> usize {
        self.spec().target_vars
    }
}

pub const TARGET_CATALOG: &[TargetKind] = TargetKind::ALL;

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
    for source in [TARGET_CATALOG_SOURCE, TARGET_REGISTRY_SOURCE] {
        for &byte in source.as_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

const TARGET_CATALOG_SOURCE: &str = include_str!("target_catalog.rs");
const TARGET_REGISTRY_SOURCE: &str =
    include_str!(concat!(env!("OUT_DIR"), "/target_registry_generated.rs"));

#[cfg(test)]
mod tests {
    use super::*;

    struct TraceFolder;

    impl KernelTargetExprFolder for TraceFolder {
        type Output = String;

        fn var(&mut self, idx: u8) -> Self::Output {
            format!("var{idx}")
        }

        fn rat(&mut self, value: i8) -> Self::Output {
            format!("rat{value}")
        }

        fn unary(&mut self, op: KernelTargetUnaryOp, child: Self::Output) -> Self::Output {
            format!("{}({child})", op.kernel_name())
        }

        fn binary(
            &mut self,
            op: KernelTargetBinaryOp,
            left: Self::Output,
            right: Self::Output,
        ) -> Self::Output {
            format!("{}({left},{right})", op.kernel_name())
        }
    }

    #[test]
    fn catalog_has_unique_names_and_valid_vars() {
        assert_eq!(TARGET_SPECS.len(), TargetKind::ALL.len());
        for (idx, entry) in TARGET_CATALOG.iter().copied().enumerate() {
            assert_eq!(
                entry.index(),
                idx,
                "target registry index must match catalog order"
            );
            assert!(!entry.name().is_empty(), "{entry:?}");
            assert!(!entry.desc().is_empty(), "{}", entry.name());
            assert!(!entry.c_expr().is_empty(), "{}", entry.name());
            assert!(entry.target_vars() > 0, "{}", entry.name());
            assert!(!entry.eval_points().is_empty(), "{}", entry.name());
            for point in entry.eval_points() {
                assert_eq!(point.len(), entry.target_vars(), "{}", entry.name());
                assert!(
                    point.iter().all(|&(_, den)| den != 0),
                    "{} has an eval point with denominator 0",
                    entry.name()
                );
            }
            if entry.gpu_supported() {
                let expr = entry.kernel_expr().unwrap_or_else(|| {
                    panic!("GPU target {} missing kernel expression", entry.name())
                });
                assert_eq!(expr.target_vars(), entry.target_vars(), "{}", entry.name());
                assert!(
                    entry.expected_rats().is_empty(),
                    "GPU target {} should compute expected values from kernel expression",
                    entry.name()
                );
            } else {
                assert!(
                    entry.kernel_expr().is_none(),
                    "CPU-only target {} should not expose a kernel expression",
                    entry.name()
                );
                assert_eq!(
                    entry.expected_rats().len(),
                    entry.eval_points().len(),
                    "{}",
                    entry.name()
                );
                assert!(
                    entry.expected_rats().iter().all(|&(_, den)| den != 0),
                    "{} has an expected rational with denominator 0",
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
        for &kind in TargetKind::ALL {
            assert!(
                get(kind.name()).is_some_and(|entry| entry == kind),
                "target kind {} missing from catalog",
                kind.name()
            );
        }
    }

    #[test]
    fn target_expected_names_follow_catalog_order() {
        let expected = names().collect::<Vec<_>>().join(" | ");
        assert_eq!(TargetKind::EXPECTED, expected);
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

    #[test]
    fn kernel_target_expr_fold_covers_all_operator_shapes() {
        static RAT_TWO: KernelTargetExpr = KernelTargetExpr::Rat(2);
        static RAT_NEG_THREE: KernelTargetExpr = KernelTargetExpr::Rat(-3);
        static VAR0_EXPR: KernelTargetExpr = KernelTargetExpr::Var(0);
        static VAR1_EXPR: KernelTargetExpr = KernelTargetExpr::Var(1);
        static EXP_VAR0: KernelTargetExpr = KernelTargetExpr::Exp(&VAR0_EXPR);
        static LN_VAR1: KernelTargetExpr = KernelTargetExpr::Ln(&VAR1_EXPR);
        static SUB_EXP_LN: KernelTargetExpr = KernelTargetExpr::Sub(&EXP_VAR0, &LN_VAR1);
        static RECIP_TWO: KernelTargetExpr = KernelTargetExpr::Recip(&RAT_TWO);
        static MUL_RATS: KernelTargetExpr = KernelTargetExpr::Mul(&RECIP_TWO, &RAT_NEG_THREE);
        static ALL_OPS: KernelTargetExpr = KernelTargetExpr::Add(&SUB_EXP_LN, &MUL_RATS);

        assert_eq!(
            ALL_OPS.fold(&mut TraceFolder),
            "add(sub(exp(var0),ln(var1)),mul(recip(rat2),rat-3))"
        );
        assert_eq!(ALL_OPS.target_vars(), 2);
    }

    #[test]
    fn kernel_target_op_metadata_is_canonical() {
        assert_eq!(KernelTargetUnaryOp::Exp.kernel_name(), "exp");
        assert_eq!(KernelTargetUnaryOp::Ln.kernel_name(), "ln");
        assert_eq!(KernelTargetUnaryOp::Recip.kernel_name(), "recip");
        assert_eq!(KernelTargetBinaryOp::Sub.kernel_name(), "sub");
        assert_eq!(KernelTargetBinaryOp::Add.kernel_name(), "add");
        assert_eq!(KernelTargetBinaryOp::Mul.kernel_name(), "mul");
        assert!(!KernelTargetBinaryOp::Sub.is_commutative());
        assert!(KernelTargetBinaryOp::Add.is_commutative());
        assert!(KernelTargetBinaryOp::Mul.is_commutative());
    }

    #[test]
    fn programmatic_target_renderer_emits_registry_source() {
        let point0: &[(i64, u64)] = &[(2, 1), (3, 1), (5, 1)];
        let point1: &[(i64, u64)] = &[(7, 1), (11, 1), (13, 1)];
        let expr = OwnedKernelTargetExpr::add(
            OwnedKernelTargetExpr::var(0),
            OwnedKernelTargetExpr::mul(
                OwnedKernelTargetExpr::var(1),
                OwnedKernelTargetExpr::var(2),
            ),
        );
        let registry = render_target_registry(&[TargetSpecDraft {
            rust_ident: "TrialTarget",
            name: "trial_target",
            desc: "x + y*z",
            c_expr: "x + y * z",
            target_vars: 3,
            eval_points: &[point0, point1],
            kernel_expr: Some(&expr),
            expected_rats: &[],
        }])
        .unwrap();

        assert!(registry.contains("TrialTarget,"));
        assert!(registry.contains("target_vars: 3"));
        assert!(registry.contains("kernel_expr: (Add (Var 0) (Mul (Var 1) (Var 2)))"));
    }

    #[test]
    fn programmatic_target_renderer_rejects_drift_prone_metadata() {
        let point: &[(i64, u64)] = &[(2, 1)];
        let expr = OwnedKernelTargetExpr::var(1);
        let err = render_target_registry(&[TargetSpecDraft {
            rust_ident: "Bad",
            name: "bad",
            desc: "bad",
            c_expr: "bad",
            target_vars: 1,
            eval_points: &[point],
            kernel_expr: Some(&expr),
            expected_rats: &[],
        }])
        .unwrap_err();
        assert!(err.contains("uses 2 variables"));

        let err = render_target_registry(&[TargetSpecDraft {
            rust_ident: "Bad",
            name: "bad",
            desc: "bad",
            c_expr: "bad",
            target_vars: 1,
            eval_points: &[point],
            kernel_expr: None,
            expected_rats: &[],
        }])
        .unwrap_err();
        assert!(err.contains("expected_rats length"));

        let err = render_target_registry(&[TargetSpecDraft {
            rust_ident: "Bad",
            name: "bad",
            desc: "bad",
            c_expr: "bad",
            target_vars: 1,
            eval_points: &[&[(2, 0)]],
            kernel_expr: Some(&OwnedKernelTargetExpr::var(0)),
            expected_rats: &[],
        }])
        .unwrap_err();
        assert!(err.contains("denominator 0"));
    }
}
