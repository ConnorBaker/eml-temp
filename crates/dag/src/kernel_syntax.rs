//! Shared kernel-vocabulary S-expression helpers.

use crate::sexp::{Sexp, atom, list, parse};
use crate::{DagOps, NodeId, target_catalog};
use std::collections::BTreeSet;

pub const WITNESS_LEAF_PREFIX_LEN: usize = 4;
pub const WITNESS_MAX_VAR_COUNT: usize = 128 - WITNESS_LEAF_PREFIX_LEN;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct KernelBasis {
    index: u8,
}

impl KernelBasis {
    pub const fn from_index(index: u8) -> Self {
        Self { index }
    }

    pub const fn index(self) -> usize {
        self.index as usize
    }

    pub const fn index_u8(self) -> u8 {
        self.index
    }
}

/// Basis-operator expression over the canonical kernel vocabulary.
///
/// This is the Rust-side seed of the AOT basis-generation path: a basis
/// declares its search operator once as an AST over `Arg(i)` plus the
/// canonical `{Exp, Ln, Recip, Add, Sub, Mul}` vocabulary. Callers can render
/// it to kernel S-expressions or evaluate it directly into a `DagOps` DAG.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BasisExpr {
    Arg(u8),
    Rat(i8),
    NegInf,
    PosInf,
    Undef,
    Exp(&'static BasisExpr),
    Ln(&'static BasisExpr),
    Recip(&'static BasisExpr),
    Add(&'static BasisExpr, &'static BasisExpr),
    Sub(&'static BasisExpr, &'static BasisExpr),
    Mul(&'static BasisExpr, &'static BasisExpr),
}

pub trait BasisExprSource: std::fmt::Debug {
    fn max_arg(&self) -> Option<u8>;
    fn to_registry_dsl(&self) -> String;
}

/// Owned basis-expression tree for programmatic basis exploration.
///
/// Checked-in/AOT registries still compile to [`BasisExpr`] values with
/// static children. Exploration code can build candidate operators with this
/// owned form, pass references to [`BasisSpecDraft`], and emit registry source
/// without leaking temporary AST nodes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OwnedBasisExpr {
    Arg(u8),
    Rat(i8),
    NegInf,
    PosInf,
    Undef,
    Exp(Box<OwnedBasisExpr>),
    Ln(Box<OwnedBasisExpr>),
    Recip(Box<OwnedBasisExpr>),
    Add(Box<OwnedBasisExpr>, Box<OwnedBasisExpr>),
    Sub(Box<OwnedBasisExpr>, Box<OwnedBasisExpr>),
    Mul(Box<OwnedBasisExpr>, Box<OwnedBasisExpr>),
}

impl OwnedBasisExpr {
    pub fn arg(idx: u8) -> Self {
        Self::Arg(idx)
    }

    pub fn rat(value: i8) -> Self {
        Self::Rat(value)
    }

    pub fn neginf() -> Self {
        Self::NegInf
    }

    pub fn posinf() -> Self {
        Self::PosInf
    }

    pub fn undef() -> Self {
        Self::Undef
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

    pub fn add(left: Self, right: Self) -> Self {
        Self::Add(Box::new(left), Box::new(right))
    }

    pub fn sub(left: Self, right: Self) -> Self {
        Self::Sub(Box::new(left), Box::new(right))
    }

    pub fn mul(left: Self, right: Self) -> Self {
        Self::Mul(Box::new(left), Box::new(right))
    }
}

impl From<BasisExpr> for OwnedBasisExpr {
    fn from(expr: BasisExpr) -> Self {
        match expr {
            BasisExpr::Arg(idx) => Self::Arg(idx),
            BasisExpr::Rat(value) => Self::Rat(value),
            BasisExpr::NegInf => Self::NegInf,
            BasisExpr::PosInf => Self::PosInf,
            BasisExpr::Undef => Self::Undef,
            BasisExpr::Exp(child) => Self::exp((*child).into()),
            BasisExpr::Ln(child) => Self::ln((*child).into()),
            BasisExpr::Recip(child) => Self::recip((*child).into()),
            BasisExpr::Add(left, right) => Self::add((*left).into(), (*right).into()),
            BasisExpr::Sub(left, right) => Self::sub((*left).into(), (*right).into()),
            BasisExpr::Mul(left, right) => Self::mul((*left).into(), (*right).into()),
        }
    }
}

impl BasisExprSource for BasisExpr {
    fn max_arg(&self) -> Option<u8> {
        (*self).max_arg()
    }

    fn to_registry_dsl(&self) -> String {
        (*self).to_registry_dsl()
    }
}

impl BasisExprSource for OwnedBasisExpr {
    fn max_arg(&self) -> Option<u8> {
        match self {
            Self::Arg(idx) => Some(*idx),
            Self::Rat(_) | Self::NegInf | Self::PosInf | Self::Undef => None,
            Self::Exp(child) | Self::Ln(child) | Self::Recip(child) => child.max_arg(),
            Self::Add(left, right) | Self::Sub(left, right) | Self::Mul(left, right) => {
                max_optional_arg(left.max_arg(), right.max_arg())
            }
        }
    }

    fn to_registry_dsl(&self) -> String {
        match self {
            Self::Arg(idx) => format!("(Arg {idx})"),
            Self::Rat(value) => format!("(Rat {value})"),
            Self::NegInf => "(NegInf)".to_string(),
            Self::PosInf => "(PosInf)".to_string(),
            Self::Undef => "(Undef)".to_string(),
            Self::Exp(child) => format!("(Exp {})", child.to_registry_dsl()),
            Self::Ln(child) => format!("(Ln {})", child.to_registry_dsl()),
            Self::Recip(child) => format!("(Recip {})", child.to_registry_dsl()),
            Self::Add(left, right) => {
                format!(
                    "(Add {} {})",
                    left.to_registry_dsl(),
                    right.to_registry_dsl()
                )
            }
            Self::Sub(left, right) => {
                format!(
                    "(Sub {} {})",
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

/// Evaluator backend for [`BasisExpr`].
///
/// The AST traversal lives in [`BasisExpr::eval_with`]; each consumer supplies
/// only the primitive operations for its canonical pool/DAG. This keeps
/// generated-basis operator handling in one place while still letting hot paths
/// use their own specialized storage.
pub trait BasisExprEvaluator {
    type Output: Copy;

    fn arg(&mut self, idx: u8) -> Result<Self::Output, String>;
    fn rat(&mut self, value: i8) -> Result<Self::Output, String>;
    fn neginf(&mut self) -> Result<Self::Output, String>;
    fn posinf(&mut self) -> Result<Self::Output, String>;
    fn undef(&mut self) -> Result<Self::Output, String>;
    fn exp(&mut self, child: Self::Output) -> Result<Self::Output, String>;
    fn ln(&mut self, child: Self::Output) -> Result<Self::Output, String>;
    fn recip(&mut self, child: Self::Output) -> Result<Self::Output, String>;
    fn add(&mut self, left: Self::Output, right: Self::Output) -> Result<Self::Output, String>;
    fn sub(&mut self, left: Self::Output, right: Self::Output) -> Result<Self::Output, String>;
    fn mul(&mut self, left: Self::Output, right: Self::Output) -> Result<Self::Output, String>;
}

struct DagBasisExprEvaluator<'a, D: DagOps + ?Sized> {
    dag: &'a mut D,
    args: &'a [NodeId],
}

impl<D: DagOps + ?Sized> BasisExprEvaluator for DagBasisExprEvaluator<'_, D> {
    type Output = NodeId;

    fn arg(&mut self, idx: u8) -> Result<Self::Output, String> {
        self.args
            .get(idx as usize)
            .copied()
            .ok_or_else(|| format!("basis operator referenced missing Arg{idx}"))
    }

    fn rat(&mut self, value: i8) -> Result<Self::Output, String> {
        Ok(self.dag.rat(value as i64, 1))
    }

    fn neginf(&mut self) -> Result<Self::Output, String> {
        Ok(self.dag.neginf())
    }

    fn posinf(&mut self) -> Result<Self::Output, String> {
        Ok(self.dag.posinf())
    }

    fn undef(&mut self) -> Result<Self::Output, String> {
        Ok(self.dag.undef())
    }

    fn exp(&mut self, child: Self::Output) -> Result<Self::Output, String> {
        Ok(self.dag.exp(child))
    }

    fn ln(&mut self, child: Self::Output) -> Result<Self::Output, String> {
        Ok(self.dag.ln(child))
    }

    fn recip(&mut self, child: Self::Output) -> Result<Self::Output, String> {
        Ok(target_catalog::kernel_recip(self.dag, child))
    }

    fn add(&mut self, left: Self::Output, right: Self::Output) -> Result<Self::Output, String> {
        Ok(target_catalog::kernel_add(self.dag, left, right))
    }

    fn sub(&mut self, left: Self::Output, right: Self::Output) -> Result<Self::Output, String> {
        Ok(self.dag.sub(left, right))
    }

    fn mul(&mut self, left: Self::Output, right: Self::Output) -> Result<Self::Output, String> {
        Ok(target_catalog::kernel_mul(self.dag, left, right))
    }
}

impl BasisExpr {
    pub fn eval_with<E: BasisExprEvaluator>(self, evaluator: &mut E) -> Result<E::Output, String> {
        match self {
            Self::Arg(idx) => evaluator.arg(idx),
            Self::Rat(value) => evaluator.rat(value),
            Self::NegInf => evaluator.neginf(),
            Self::PosInf => evaluator.posinf(),
            Self::Undef => evaluator.undef(),
            Self::Exp(child) => {
                let child = child.eval_with(evaluator)?;
                evaluator.exp(child)
            }
            Self::Ln(child) => {
                let child = child.eval_with(evaluator)?;
                evaluator.ln(child)
            }
            Self::Recip(child) => {
                let child = child.eval_with(evaluator)?;
                evaluator.recip(child)
            }
            Self::Add(left, right) => {
                let left = left.eval_with(evaluator)?;
                let right = right.eval_with(evaluator)?;
                evaluator.add(left, right)
            }
            Self::Sub(left, right) => {
                let left = left.eval_with(evaluator)?;
                let right = right.eval_with(evaluator)?;
                evaluator.sub(left, right)
            }
            Self::Mul(left, right) => {
                let left = left.eval_with(evaluator)?;
                let right = right.eval_with(evaluator)?;
                evaluator.mul(left, right)
            }
        }
    }

    pub fn eval<D: DagOps + ?Sized>(self, dag: &mut D, args: &[NodeId]) -> Result<NodeId, String> {
        self.eval_with(&mut DagBasisExprEvaluator { dag, args })
    }

    pub fn to_kernel_sexp(self, args: &[Sexp]) -> Result<Sexp, String> {
        match self {
            Self::Arg(idx) => args
                .get(idx as usize)
                .cloned()
                .ok_or_else(|| format!("basis operator referenced missing Arg{idx}")),
            Self::Rat(value) => Ok(kernel_rat(value as i64, 1)),
            Self::NegInf => Ok(list([atom("NegInf")])),
            Self::PosInf => Ok(list([atom("PosInf")])),
            Self::Undef => Ok(list([atom("Undef")])),
            Self::Exp(child) => Ok(list([atom("Exp"), child.to_kernel_sexp(args)?])),
            Self::Ln(child) => Ok(list([atom("Ln"), child.to_kernel_sexp(args)?])),
            Self::Recip(child) => Ok(list([atom("Recip"), child.to_kernel_sexp(args)?])),
            Self::Add(left, right) => Ok(list([
                atom("Add"),
                left.to_kernel_sexp(args)?,
                right.to_kernel_sexp(args)?,
            ])),
            Self::Sub(left, right) => Ok(list([
                atom("Sub"),
                left.to_kernel_sexp(args)?,
                right.to_kernel_sexp(args)?,
            ])),
            Self::Mul(left, right) => Ok(list([
                atom("Mul"),
                left.to_kernel_sexp(args)?,
                right.to_kernel_sexp(args)?,
            ])),
        }
    }

    pub fn to_c_expr(self, args: &[String]) -> Result<String, String> {
        match self {
            Self::Arg(idx) => args
                .get(idx as usize)
                .cloned()
                .ok_or_else(|| format!("basis operator referenced missing Arg{idx}")),
            Self::Rat(value) => Ok(format!("{value}.0")),
            Self::NegInf => Ok("(-INFINITY)".to_string()),
            Self::PosInf => Ok("INFINITY".to_string()),
            Self::Undef => Ok("NAN".to_string()),
            Self::Exp(child) => Ok(format!("exp({})", child.to_c_expr(args)?)),
            Self::Ln(child) => Ok(format!("log({})", child.to_c_expr(args)?)),
            Self::Recip(child) => Ok(format!("(1.0 / ({}))", child.to_c_expr(args)?)),
            Self::Add(left, right) => Ok(format!(
                "({} + {})",
                left.to_c_expr(args)?,
                right.to_c_expr(args)?
            )),
            Self::Sub(left, right) => Ok(format!(
                "({} - {})",
                left.to_c_expr(args)?,
                right.to_c_expr(args)?
            )),
            Self::Mul(left, right) => Ok(format!(
                "({} * {})",
                left.to_c_expr(args)?,
                right.to_c_expr(args)?
            )),
        }
    }

    pub const fn max_arg(self) -> Option<u8> {
        match self {
            Self::Arg(idx) => Some(idx),
            Self::Rat(_) | Self::NegInf | Self::PosInf | Self::Undef => None,
            Self::Exp(child) | Self::Ln(child) | Self::Recip(child) => (*child).max_arg(),
            Self::Add(left, right) | Self::Sub(left, right) | Self::Mul(left, right) => {
                max_optional_arg((*left).max_arg(), (*right).max_arg())
            }
        }
    }

    pub fn to_registry_dsl(self) -> String {
        match self {
            Self::Arg(idx) => format!("(Arg {idx})"),
            Self::Rat(value) => format!("(Rat {value})"),
            Self::NegInf => "(NegInf)".to_string(),
            Self::PosInf => "(PosInf)".to_string(),
            Self::Undef => "(Undef)".to_string(),
            Self::Exp(child) => format!("(Exp {})", child.to_registry_dsl()),
            Self::Ln(child) => format!("(Ln {})", child.to_registry_dsl()),
            Self::Recip(child) => format!("(Recip {})", child.to_registry_dsl()),
            Self::Add(left, right) => {
                format!(
                    "(Add {} {})",
                    left.to_registry_dsl(),
                    right.to_registry_dsl()
                )
            }
            Self::Sub(left, right) => {
                format!(
                    "(Sub {} {})",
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

const fn max_optional_arg(left: Option<u8>, right: Option<u8>) -> Option<u8> {
    match (left, right) {
        (Some(left), Some(right)) => {
            if left >= right {
                Some(left)
            } else {
                Some(right)
            }
        }
        (Some(left), None) => Some(left),
        (None, Some(right)) => Some(right),
        (None, None) => None,
    }
}

/// Declarative basis metadata used by Rust-side search, reduction, and CUDA
/// build manifests. Entries are emitted by the AOT basis registry generated at
/// build time.
#[derive(Clone, Copy, Debug)]
pub struct BasisSpec {
    pub basis: KernelBasis,
    pub rust_ident: &'static str,
    pub name: &'static str,
    pub sexp_tag: &'static str,
    pub arity: u32,
    pub max_vars: usize,
    pub search_kernel_target_vars: &'static [usize],
    pub pilot_kernel_target_vars: &'static [usize],
    pub operator: &'static BasisExpr,
    pub undef_propagates_left: bool,
    pub profile_k: u32,
}

impl BasisSpec {
    pub fn matches_sexp_tag(self, tag: &str) -> bool {
        self.sexp_tag == tag
    }
}

/// Programmatic basis declaration used by exploration tools that emit an AOT
/// registry for `KERNEL_BASIS_REGISTRY_RS`.
///
/// This is deliberately Rust data, not a config-file schema. Exploration code
/// can enumerate, filter, and rank candidate [`BasisExpr`] values using normal
/// Rust, then call [`render_basis_registry`] to produce the source file consumed
/// by `expr-dag`'s build script. Use [`OwnedBasisExpr`] when the candidate
/// operator is assembled dynamically.
#[derive(Clone, Copy, Debug)]
pub struct BasisSpecDraft<'a> {
    pub rust_ident: &'a str,
    pub name: &'a str,
    pub sexp_tag: &'a str,
    pub arity: u32,
    pub max_vars: usize,
    pub search_kernel_target_vars: &'a [usize],
    pub pilot_kernel_target_vars: &'a [usize],
    pub operator: &'a dyn BasisExprSource,
    pub undef_propagates_left: bool,
    pub profile_k: u32,
}

pub fn render_basis_registry(entries: &[BasisSpecDraft<'_>]) -> Result<String, String> {
    if entries.is_empty() {
        return Err("basis registry must contain at least one basis".to_string());
    }
    validate_basis_drafts(entries)?;
    let expected = entries
        .iter()
        .map(|entry| entry.name)
        .collect::<Vec<_>>()
        .join(" | ");
    let mut out = String::new();
    out.push_str("basis_registry! {\n");
    out.push_str(&format!("    expected: {expected:?};\n"));
    out.push_str("    entries: [\n");
    for (idx, entry) in entries.iter().enumerate() {
        out.push_str("        (\n");
        out.push_str(&format!("            {},\n", entry.rust_ident));
        out.push_str(&format!("            {idx},\n"));
        out.push_str(&format!("            name: {:?},\n", entry.name));
        out.push_str(&format!("            sexp_tag: {:?},\n", entry.sexp_tag));
        out.push_str(&format!("            arity: {},\n", entry.arity));
        out.push_str(&format!("            max_vars: {},\n", entry.max_vars));
        out.push_str(&format!(
            "            search_kernel_target_vars: {},\n",
            render_usize_array(entry.search_kernel_target_vars)
        ));
        out.push_str(&format!(
            "            pilot_kernel_target_vars: {},\n",
            render_usize_array(entry.pilot_kernel_target_vars)
        ));
        out.push_str(&format!(
            "            operator: {},\n",
            entry.operator.to_registry_dsl()
        ));
        out.push_str(&format!(
            "            undef_propagates_left: {},\n",
            entry.undef_propagates_left
        ));
        out.push_str(&format!("            profile_k: {},\n", entry.profile_k));
        out.push_str("        ),\n");
    }
    out.push_str("    ];\n");
    out.push_str("}\n");
    Ok(out)
}

fn validate_basis_drafts(entries: &[BasisSpecDraft<'_>]) -> Result<(), String> {
    let mut rust_idents = BTreeSet::new();
    let mut names = BTreeSet::new();
    let mut sexp_tags = BTreeSet::new();
    for entry in entries {
        validate_basis_draft(entry)?;
        if !rust_idents.insert(entry.rust_ident) {
            return Err(format!(
                "duplicate basis Rust identifier {:?}",
                entry.rust_ident
            ));
        }
        if !names.insert(entry.name) {
            return Err(format!("duplicate basis name {:?}", entry.name));
        }
        if !sexp_tags.insert(entry.sexp_tag) {
            return Err(format!(
                "duplicate basis S-expression tag {:?}",
                entry.sexp_tag
            ));
        }
    }
    Ok(())
}

fn validate_basis_draft(entry: &BasisSpecDraft<'_>) -> Result<(), String> {
    if entry.arity < 2 {
        return Err(format!("basis '{}' has arity < 2", entry.name));
    }
    if !is_ascii_identifier(entry.rust_ident) {
        return Err(format!(
            "basis '{}' has invalid Rust identifier {:?}",
            entry.name, entry.rust_ident
        ));
    }
    if !is_ascii_identifier(entry.name) {
        return Err(format!(
            "basis '{}' has invalid C/kernel identifier {:?}",
            entry.name, entry.name
        ));
    }
    if !is_sexp_atom(entry.sexp_tag) {
        return Err(format!(
            "basis '{}' has invalid S-expression tag {:?}",
            entry.name, entry.sexp_tag
        ));
    }
    if let Some(max_arg) = entry.operator.max_arg() {
        if max_arg as usize >= entry.arity as usize {
            return Err(format!(
                "basis '{}' operator references Arg{max_arg}, beyond arity {}",
                entry.name, entry.arity
            ));
        }
    }
    if entry.max_vars < entry.arity as usize {
        return Err(format!(
            "basis '{}' max_vars={} is smaller than arity={}",
            entry.name, entry.max_vars, entry.arity
        ));
    }
    if entry.max_vars > WITNESS_MAX_VAR_COUNT {
        return Err(format!(
            "basis '{}' max_vars={} exceeds the concrete witness alphabet limit of {}",
            entry.name, entry.max_vars, WITNESS_MAX_VAR_COUNT
        ));
    }
    validate_target_var_list(entry, "search", entry.search_kernel_target_vars)?;
    validate_target_var_list(entry, "pilot", entry.pilot_kernel_target_vars)?;
    if entry.profile_k < 1 || (entry.profile_k - 1) % entry.arity != 0 {
        return Err(format!(
            "basis '{}' profile_k={} is not valid for arity {}; valid K satisfy K = {}*n + 1",
            entry.name, entry.profile_k, entry.arity, entry.arity
        ));
    }
    Ok(())
}

fn validate_target_var_list(
    entry: &BasisSpecDraft<'_>,
    label: &str,
    target_vars_list: &[usize],
) -> Result<(), String> {
    let mut seen = BTreeSet::new();
    for target_vars in target_vars_list {
        if *target_vars == 0 {
            return Err(format!(
                "basis '{}' has a zero target-var count in {label} kernel specialization list",
                entry.name,
            ));
        }
        if *target_vars > entry.max_vars {
            return Err(format!(
                "basis '{}' {label} target_vars={} exceeds max_vars={}",
                entry.name, target_vars, entry.max_vars,
            ));
        }
        if !seen.insert(*target_vars) {
            return Err(format!(
                "basis '{}' repeats {label} target_vars={}",
                entry.name, target_vars
            ));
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

fn is_sexp_atom(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|ch| !ch.is_ascii_whitespace() && !matches!(ch, '(' | ')' | '"'))
}

fn render_usize_array(values: &[usize]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

macro_rules! basis_expr_ast {
    ((Arg $idx:literal)) => {
        BasisExpr::Arg($idx)
    };
    ((Rat $value:literal)) => {
        BasisExpr::Rat($value)
    };
    ((NegInf)) => {
        BasisExpr::NegInf
    };
    ((PosInf)) => {
        BasisExpr::PosInf
    };
    ((Undef)) => {
        BasisExpr::Undef
    };
    ((Exp $child:tt)) => {
        BasisExpr::Exp(&basis_expr_ast!($child))
    };
    ((Ln $child:tt)) => {
        BasisExpr::Ln(&basis_expr_ast!($child))
    };
    ((Recip $child:tt)) => {
        BasisExpr::Recip(&basis_expr_ast!($child))
    };
    ((Add $left:tt $right:tt)) => {
        BasisExpr::Add(&basis_expr_ast!($left), &basis_expr_ast!($right))
    };
    ((Sub $left:tt $right:tt)) => {
        BasisExpr::Sub(&basis_expr_ast!($left), &basis_expr_ast!($right))
    };
    ((Mul $left:tt $right:tt)) => {
        BasisExpr::Mul(&basis_expr_ast!($left), &basis_expr_ast!($right))
    };
}

macro_rules! basis_registry {
    (
        expected: $expected:literal;
        entries: [
            $(
                (
                    $ident:ident,
                    $idx:literal,
                    name: $name:literal,
                    sexp_tag: $sexp_tag:literal,
                    arity: $arity:literal,
                    max_vars: $max_vars:literal,
                    search_kernel_target_vars: [$($search_kernel_target_var:literal),* $(,)?],
                    pilot_kernel_target_vars: [$($pilot_kernel_target_var:literal),* $(,)?],
                    operator: $operator:tt,
                    undef_propagates_left: $undef_propagates_left:literal,
                    profile_k: $profile_k:literal $(,)?
                )
            ),+ $(,)?
        ];
    ) => {
        const _: () = {
            $(
                assert!($arity >= 2, "basis arity must be at least 2");
                assert!($max_vars >= $arity, "basis max_vars must be at least arity");
                assert!(
                    $max_vars <= WITNESS_MAX_VAR_COUNT,
                    "basis max_vars exceeds concrete witness alphabet limit"
                );
                match basis_expr_ast!($operator).max_arg() {
                    Some(max_arg) => assert!(
                        max_arg < $arity,
                        "basis operator references an argument beyond arity"
                    ),
                    None => {}
                }
                $(
                    assert!(
                        $search_kernel_target_var > 0,
                        "basis search target-var count must be nonzero"
                    );
                    assert!(
                        $search_kernel_target_var <= $max_vars,
                        "basis search target-var count exceeds max_vars"
                    );
                )*
                $(
                    assert!(
                        $pilot_kernel_target_var > 0,
                        "basis pilot target-var count must be nonzero"
                    );
                    assert!(
                        $pilot_kernel_target_var <= $max_vars,
                        "basis pilot target-var count exceeds max_vars"
                    );
                )*
            )+
        };

        impl KernelBasis {
            $(
                #[allow(non_upper_case_globals)]
                pub const $ident: Self = Self::from_index($idx);
            )+

            pub const ALL: &'static [Self] = &[$(Self::$ident),+];
            pub const EXPECTED: &'static str = $expected;
        }

        static BASIS_SPECS: &[BasisSpec] = &[
            $(
                BasisSpec {
                    basis: KernelBasis::$ident,
                    rust_ident: stringify!($ident),
                    name: $name,
                    sexp_tag: $sexp_tag,
                    arity: $arity,
                    max_vars: $max_vars,
                    search_kernel_target_vars: &[$($search_kernel_target_var),*],
                    pilot_kernel_target_vars: &[$($pilot_kernel_target_var),*],
                    operator: &basis_expr_ast!($operator),
                    undef_propagates_left: $undef_propagates_left,
                    profile_k: $profile_k,
                }
            ),+
        ];
    };
}

include!(concat!(env!("OUT_DIR"), "/basis_registry_generated.rs"));

impl KernelBasis {
    pub fn parse_name(name: &str) -> Result<Self, String> {
        Self::ALL
            .iter()
            .copied()
            .find(|basis| basis.as_str() == name)
            .ok_or_else(|| format!("unknown kernel basis '{name}'; expected {}", Self::EXPECTED))
    }

    pub fn from_sexp_tag(tag: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|basis| basis.matches_sexp_tag(tag))
    }

    pub fn spec(self) -> &'static BasisSpec {
        let spec = BASIS_SPECS
            .get(self.index())
            .unwrap_or_else(|| panic!("invalid kernel basis index {}", self.index()));
        assert_eq!(
            spec.basis, self,
            "basis registry index drift: requested {:?}, found {:?}",
            self, spec.basis
        );
        spec
    }

    pub fn matches_sexp_tag(self, tag: &str) -> bool {
        self.spec().matches_sexp_tag(tag)
    }

    pub fn eval_operator<D: DagOps + ?Sized>(self, dag: &mut D, children: &[NodeId]) -> NodeId {
        assert_eq!(
            children.len(),
            self.arity() as usize,
            "basis {} expects {} operands, got {}",
            self.as_str(),
            self.arity(),
            children.len()
        );
        self.spec()
            .operator
            .eval(dag, children)
            .unwrap_or_else(|e| panic!("invalid {} basis operator: {e}", self.as_str()))
    }

    pub fn checked_operator_sexp(self, children: &[Sexp]) -> Result<Sexp, String> {
        if children.len() != self.arity() as usize {
            return Err(format!(
                "basis {} expects {} kernel operands, got {}",
                self.as_str(),
                self.arity(),
                children.len()
            ));
        }
        self.spec().operator.to_kernel_sexp(children)
    }

    pub fn as_str(self) -> &'static str {
        self.spec().name
    }

    pub fn rust_ident(self) -> &'static str {
        self.spec().rust_ident
    }

    pub fn max_vars(self) -> usize {
        self.spec().max_vars
    }

    pub fn arity(self) -> u32 {
        self.spec().arity
    }

    pub fn sexp_tag(self) -> &'static str {
        self.spec().sexp_tag
    }

    pub fn c_template(self) -> String {
        let mut out = String::new();
        out.push_str(self.as_str());
        out.push('(');
        for idx in 0..self.arity() {
            if idx > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("{{{idx}}}"));
        }
        out.push(')');
        out
    }

    pub fn operator_formula(self) -> String {
        let args = (0..self.arity())
            .map(|idx| format!("x{idx}"))
            .collect::<Vec<_>>();
        self.spec()
            .operator
            .to_c_expr(&args)
            .unwrap_or_else(|err| panic!("invalid {} operator formula: {err}", self.as_str()))
    }

    pub fn c_header(self) -> String {
        let args = (0..self.arity())
            .map(|idx| format!("a{idx}"))
            .collect::<Vec<_>>();
        let params = args
            .iter()
            .map(|arg| format!("double {arg}"))
            .collect::<Vec<_>>()
            .join(", ");
        let body = self
            .spec()
            .operator
            .to_c_expr(&args)
            .unwrap_or_else(|err| panic!("invalid {} C operator: {err}", self.as_str()));
        format!(
            "#pragma once\n#include <math.h>\n\nstatic inline double {}({}) {{\n  return {};\n}}\n",
            self.as_str(),
            params,
            body
        )
    }

    pub fn search_kernel_target_vars(self) -> &'static [usize] {
        self.spec().search_kernel_target_vars
    }

    pub fn pilot_kernel_target_vars(self) -> &'static [usize] {
        self.spec().pilot_kernel_target_vars
    }

    pub fn profile_k(self) -> u32 {
        self.spec().profile_k
    }

    pub fn render_kernel_rules(self) -> String {
        render_kernel_rules_for_vars(self.max_vars())
    }

    pub fn conversion_cache_fingerprint(self) -> String {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for bytes in [
            b"kernel-syntax-conversion-v2".as_slice(),
            self.as_str().as_bytes(),
            KERNEL_SYNTAX_SOURCE.as_bytes(),
            SEXP_SOURCE.as_bytes(),
        ] {
            hash = fnv1a64_update(hash, bytes);
        }
        format!("{}:{hash:016x}", self.as_str())
    }
}

fn render_kernel_rules_for_vars(max_vars: usize) -> String {
    let nullary = ["Undef", "NegInf", "PosInf"];
    let binary = ["Mul", "Sub", "Add"];
    let unary = ["Ln", "Exp", "Recip"];
    let mut out = String::new();

    out.push_str(";; Auto-generated by rewrite::renderers::egglog.\n");
    out.push_str(";; DO NOT EDIT — regenerate via tests/egglog_emit/driver.cu.\n\n");
    out.push_str("(datatype Expr\n");
    out.push_str("  (Rat BigRat)\n");
    for var in 0..max_vars {
        out.push_str(&format!("  (Var{var})\n"));
    }
    for name in nullary {
        out.push_str(&format!("  ({name})\n"));
    }
    for name in binary {
        out.push_str(&format!("  ({name} Expr Expr)\n"));
    }
    for name in unary {
        out.push_str(&format!("  ({name} Expr)\n"));
    }
    out.push_str(")\n\n");

    out.push_str(";; ---- Analysis relations ----\n");
    for relation in [
        "finite-kind",
        "has-undef",
        "has-one-infinite",
        "is-infinite",
        "rat-positive",
        "rat-negative",
        "rat-zero",
        "rat-nonzero",
    ] {
        out.push_str(&format!("(relation {relation} (Expr))\n"));
    }
    out.push_str("(relation is-Rat (Expr))\n");
    for var in 0..max_vars {
        out.push_str(&format!("(relation is-Var{var} (Expr))\n"));
    }
    for name in nullary.into_iter().chain(binary).chain(unary) {
        out.push_str(&format!("(relation is-{name} (Expr))\n"));
    }

    out.push_str(
        "\n;; ---- Rulesets ----\n\
         (ruleset kernel-faithful)\n\
         (ruleset kernel-approximate)\n\n\
         ;; ---- Analysis rules (populate relations from top constructor) ----\n\
         ;; ---- is-<K> relations (top-constructor discrimination) ----\n",
    );
    emit_dual_top_rule(&mut out, "Rat", "(Rat ?r)", "is-Rat");
    for var in 0..max_vars {
        emit_dual_top_rule(
            &mut out,
            &format!("Var{var}"),
            &format!("(Var{var})"),
            &format!("is-Var{var}"),
        );
    }
    for name in ["Undef", "NegInf", "PosInf"] {
        emit_dual_top_rule(&mut out, name, &format!("({name})"), &format!("is-{name}"));
    }
    for name in ["Mul", "Sub", "Add"] {
        emit_dual_top_rule(
            &mut out,
            name,
            &format!("({name} ?a ?b)"),
            &format!("is-{name}"),
        );
    }
    for name in ["Ln", "Exp", "Recip"] {
        emit_dual_top_rule(
            &mut out,
            name,
            &format!("({name} ?a)"),
            &format!("is-{name}"),
        );
    }

    out.push_str("\n;; ---- finite-kind (top constructor is finite) ----\n");
    emit_dual_relation_rule(&mut out, "(Rat ?r)", "finite-kind");
    for var in 0..max_vars {
        emit_dual_relation_rule(&mut out, &format!("(Var{var})"), "finite-kind");
    }
    for name in ["Mul", "Sub", "Add"] {
        emit_dual_relation_rule(&mut out, &format!("({name} ?a ?b)"), "finite-kind");
    }
    for name in ["Ln", "Exp", "Recip"] {
        emit_dual_relation_rule(&mut out, &format!("({name} ?a)"), "finite-kind");
    }

    out.push_str(KERNEL_RULE_STATIC_TAIL);
    out
}

fn emit_dual_top_rule(out: &mut String, _name: &str, pattern: &str, relation: &str) {
    emit_dual_relation_rule(out, pattern, relation);
}

fn emit_dual_relation_rule(out: &mut String, pattern: &str, relation: &str) {
    out.push_str(&format!(
        "(rule ((= e {pattern})) (({relation} e)) :ruleset kernel-faithful)\n"
    ));
    out.push_str(&format!(
        "(rule ((= e {pattern})) (({relation} e)) :ruleset kernel-approximate)\n"
    ));
}

const KERNEL_RULE_STATIC_TAIL: &str = r#"
;; ---- is-infinite (NegInf or PosInf) ----
(rule ((= e (NegInf))) ((is-infinite e)) :ruleset kernel-faithful)
(rule ((= e (NegInf))) ((is-infinite e)) :ruleset kernel-approximate)
(rule ((= e (PosInf))) ((is-infinite e)) :ruleset kernel-faithful)
(rule ((= e (PosInf))) ((is-infinite e)) :ruleset kernel-approximate)

;; ---- has-undef (top constructor is Undef) ----
(rule ((= e (Undef))) ((has-undef e)) :ruleset kernel-faithful)
(rule ((= e (Undef))) ((has-undef e)) :ruleset kernel-approximate)

;; ---- has-one-infinite (top constructor is NegInf or PosInf) ----
(rule ((= e (NegInf))) ((has-one-infinite e)) :ruleset kernel-faithful)
(rule ((= e (NegInf))) ((has-one-infinite e)) :ruleset kernel-approximate)
(rule ((= e (PosInf))) ((has-one-infinite e)) :ruleset kernel-faithful)
(rule ((= e (PosInf))) ((has-one-infinite e)) :ruleset kernel-approximate)

;; ---- rat-sign predicates (inspect Rat's BigRat payload) ----
(rule ((= e (Rat ?r)) (> ?r (bigrat (bigint 0) (bigint 1)))) ((rat-positive e)) :ruleset kernel-faithful)
(rule ((= e (Rat ?r)) (< ?r (bigrat (bigint 0) (bigint 1)))) ((rat-negative e)) :ruleset kernel-faithful)
(rule ((= e (Rat ?r)) (= ?r (bigrat (bigint 0) (bigint 1)))) ((rat-zero e)) :ruleset kernel-faithful)
(rule ((= e (Rat ?r)) (!= ?r (bigrat (bigint 0) (bigint 1)))) ((rat-nonzero e)) :ruleset kernel-faithful)
(rule ((= e (Rat ?r)) (> ?r (bigrat (bigint 0) (bigint 1)))) ((rat-positive e)) :ruleset kernel-approximate)
(rule ((= e (Rat ?r)) (< ?r (bigrat (bigint 0) (bigint 1)))) ((rat-negative e)) :ruleset kernel-approximate)
(rule ((= e (Rat ?r)) (= ?r (bigrat (bigint 0) (bigint 1)))) ((rat-zero e)) :ruleset kernel-approximate)
(rule ((= e (Rat ?r)) (!= ?r (bigrat (bigint 0) (bigint 1)))) ((rat-nonzero e)) :ruleset kernel-approximate)
;; op Mul
(rule ((= e (Mul ?v0 ?v1))) ((union e (Mul ?v1 ?v0))) :ruleset kernel-faithful :name "mul_commutative")
(rule ((= e (Mul ?v0 ?v1)) (has-undef ?v0)) ((union e (Undef))) :ruleset kernel-faithful :name "mul_undef_propagation_left")
(rule ((= e (Mul ?v0 ?v1)) (has-undef ?v1)) ((union e (Undef))) :ruleset kernel-faithful :name "mul_undef_propagation_right")
(rule ((= e (Mul (NegInf) (NegInf)))) ((union e (PosInf))) :ruleset kernel-faithful :name "mul_neginf_neginf")
(rule ((= e (Mul (NegInf) (PosInf)))) ((union e (NegInf))) :ruleset kernel-faithful :name "mul_neginf_posinf")
(rule ((= e (Mul (PosInf) (PosInf)))) ((union e (PosInf))) :ruleset kernel-faithful :name "mul_posinf_posinf")
(rule ((= e (Mul (NegInf) (Rat (bigrat (bigint 0) (bigint 1)))))) ((union e (Undef))) :ruleset kernel-faithful :name "mul_neginf_zero")
(rule ((= e (Mul (PosInf) (Rat (bigrat (bigint 0) (bigint 1)))))) ((union e (Undef))) :ruleset kernel-faithful :name "mul_posinf_zero")
(rule ((= e (Mul (NegInf) ?v0)) (rat-negative ?v0)) ((union e (PosInf))) :ruleset kernel-faithful :name "mul_neginf_ratneg")
(rule ((= e (Mul (NegInf) ?v0)) (rat-positive ?v0)) ((union e (NegInf))) :ruleset kernel-faithful :name "mul_neginf_ratpos")
(rule ((= e (Mul (PosInf) ?v0)) (rat-negative ?v0)) ((union e (NegInf))) :ruleset kernel-faithful :name "mul_posinf_ratneg")
(rule ((= e (Mul (PosInf) ?v0)) (rat-positive ?v0)) ((union e (PosInf))) :ruleset kernel-faithful :name "mul_posinf_ratpos")
(rule ((= e (Mul (NegInf) ?v0))) ((union e (NegInf))) :ruleset kernel-faithful :name "mul_neginf_x")
(rule ((= e (Mul (PosInf) ?v0))) ((union e (PosInf))) :ruleset kernel-faithful :name "mul_posinf_x")
(rule ((= e (Mul ?v0 ?v1)) (is-Rat ?v0) (is-Rat ?v1) (= ?v0 (Rat ?r0)) (= ?v1 (Rat ?r1))) ((union e (Rat (* ?r0 ?r1)))) :ruleset kernel-approximate :name "mul_rat_rat")
(rule ((= e (Mul (Rat (bigrat (bigint 1) (bigint 1))) ?v0))) ((union e ?v0)) :ruleset kernel-faithful :name "mul_identity")
(rule ((= e (Mul (Rat (bigrat (bigint 0) (bigint 1))) ?v0)) (finite-kind ?v0)) ((union e (Rat (bigrat (bigint 0) (bigint 1))))) :ruleset kernel-faithful :name "mul_absorber")
(rule ((= e (Mul (Rat (bigrat (bigint -1) (bigint 1))) ?v0)) (finite-kind ?v0)) ((union e (Sub (Rat (bigrat (bigint 0) (bigint 1))) ?v0))) :ruleset kernel-faithful :name "mul_neg_one_bridge")
(rule ((= e (Mul ?v0 (Recip ?v0))) (finite-kind ?v0)) ((union e (Rat (bigrat (bigint 1) (bigint 1))))) :ruleset kernel-approximate :name "mul_inverse_cancel")
;;   terminal Mul

;; op Sub
(rule ((= e (Sub ?v0 ?v1)) (has-undef ?v0)) ((union e (Undef))) :ruleset kernel-faithful :name "sub_undef_propagation_left")
(rule ((= e (Sub ?v0 ?v1)) (has-undef ?v1)) ((union e (Undef))) :ruleset kernel-faithful :name "sub_undef_propagation_right")
(rule ((= e (Sub ?v0 ?v1)) (is-Rat ?v0) (is-Rat ?v1) (= ?v0 (Rat ?r0)) (= ?v1 (Rat ?r1))) ((union e (Rat (- ?r0 ?r1)))) :ruleset kernel-approximate :name "sub_rat_rat")
(rule ((= e (Sub (NegInf) (NegInf)))) ((union e (Undef))) :ruleset kernel-faithful :name "sub_neginf_neginf")
(rule ((= e (Sub (PosInf) (PosInf)))) ((union e (Undef))) :ruleset kernel-faithful :name "sub_posinf_posinf")
(rule ((= e (Sub ?v0 ?v0))) ((union e (Rat (bigrat (bigint 0) (bigint 1))))) :ruleset kernel-approximate :name "sub_self")
(rule ((= e (Sub (Rat (bigrat (bigint 0) (bigint 1))) (Sub (Rat (bigrat (bigint 0) (bigint 1))) ?v0)))) ((union e ?v0)) :ruleset kernel-faithful :name "sub_zero_sub_zero_x")
(rule ((= e (Sub ?v0 (Rat (bigrat (bigint 0) (bigint 1)))))) ((union e ?v0)) :ruleset kernel-faithful :name "sub_x_zero")
(rule ((= e (Sub ?v0 (NegInf)))) ((union e (PosInf))) :ruleset kernel-faithful :name "sub_x_neginf")
(rule ((= e (Sub ?v0 (PosInf)))) ((union e (NegInf))) :ruleset kernel-faithful :name "sub_x_posinf")
(rule ((= e (Sub (PosInf) ?v0))) ((union e (PosInf))) :ruleset kernel-faithful :name "sub_posinf_x")
(rule ((= e (Sub (NegInf) ?v0))) ((union e (NegInf))) :ruleset kernel-faithful :name "sub_neginf_x")
(rule ((= e (Sub (Rat (bigrat (bigint 0) (bigint 1))) (Ln ?v0)))) ((union e (Ln (Recip ?v0)))) :ruleset kernel-faithful :name "sub_zero_ln")
(rule ((= e (Sub ?v0 (Sub (Rat (bigrat (bigint 0) (bigint 1))) ?v1)))) ((union e (Add ?v0 ?v1))) :ruleset kernel-faithful :name "sub_x_sub_zero_y")
(rule ((= e (Sub ?v0 (Sub ?v0 ?v1)))) ((union e ?v1)) :ruleset kernel-approximate :name "sub_x_sub_x_y")
(rule ((= e (Sub (Sub ?v0 ?v1) (Sub ?v0 ?v2)))) ((union e (Sub ?v2 ?v1))) :ruleset kernel-approximate :name "sub_sub_xy_sub_xz")
(rule ((= e (Sub (Sub ?v0 ?v1) ?v0))) ((union e (Sub (Rat (bigrat (bigint 0) (bigint 1))) ?v1))) :ruleset kernel-approximate :name "sub_sub_x_y_x")
(rule ((= e (Sub (Sub (Rat (bigrat (bigint 0) (bigint 1))) ?v0) ?v1))) ((union e (Sub (Rat (bigrat (bigint 0) (bigint 1))) (Add ?v0 ?v1)))) :ruleset kernel-faithful :name "sub_sub_zero_y_c")
(rule ((= e (Sub (Ln ?v0) (Ln ?v1)))) ((union e (Ln (Mul ?v0 (Recip ?v1))))) :ruleset kernel-faithful :name "sub_ln_ln")
;;   terminal Sub

;; op Add
(rule ((= e (Add ?v0 ?v1))) ((union e (Add ?v1 ?v0))) :ruleset kernel-faithful :name "add_commutative")
(rule ((= e (Add ?v0 ?v1)) (has-undef ?v0)) ((union e (Undef))) :ruleset kernel-faithful :name "add_undef_propagation_left")
(rule ((= e (Add ?v0 ?v1)) (has-undef ?v1)) ((union e (Undef))) :ruleset kernel-faithful :name "add_undef_propagation_right")
(rule ((= e (Add ?v0 ?v1)) (is-Rat ?v0) (is-Rat ?v1) (= ?v0 (Rat ?r0)) (= ?v1 (Rat ?r1))) ((union e (Rat (+ ?r0 ?r1)))) :ruleset kernel-approximate :name "add_rat_rat")
(rule ((= e (Add (NegInf) (PosInf)))) ((union e (Undef))) :ruleset kernel-faithful :name "add_neginf_posinf")
(rule ((= e (Add (PosInf) ?v0))) ((union e (PosInf))) :ruleset kernel-faithful :name "add_posinf_x")
(rule ((= e (Add (NegInf) ?v0))) ((union e (NegInf))) :ruleset kernel-faithful :name "add_neginf_x")
(rule ((= e (Add (Rat (bigrat (bigint 0) (bigint 1))) ?v0))) ((union e ?v0)) :ruleset kernel-faithful :name "add_identity")
(rule ((= e (Add ?v0 (Sub (Rat (bigrat (bigint 0) (bigint 1))) ?v0)))) ((union e (Rat (bigrat (bigint 0) (bigint 1))))) :ruleset kernel-approximate :name "add_inverse")
(rule ((= e (Add (Sub (Rat (bigrat (bigint 0) (bigint 1))) ?v0) ?v1))) ((union e (Sub ?v1 ?v0))) :ruleset kernel-faithful :name "add_neg_left")
(rule ((= e (Add ?v0 (Sub (Rat (bigrat (bigint 0) (bigint 1))) ?v1)))) ((union e (Sub ?v0 ?v1))) :ruleset kernel-faithful :name "add_neg_right")
(rule ((= e (Add (Ln ?v0) (Ln ?v1)))) ((union e (Ln (Mul ?v0 ?v1)))) :ruleset kernel-faithful :name "add_ln_ln")
;;   terminal Add

;; op Ln
(rule ((= e (Ln (Exp ?v0)))) ((union e ?v0)) :ruleset kernel-faithful :name "ln_exp")
(rule ((= e (Ln (Undef)))) ((union e (Undef))) :ruleset kernel-faithful :name "ln_undef")
(rule ((= e (Ln (NegInf)))) ((union e (Undef))) :ruleset kernel-faithful :name "ln_neginf")
(rule ((= e (Ln (PosInf)))) ((union e (PosInf))) :ruleset kernel-faithful :name "ln_posinf")
(rule ((= e (Ln (Rat (bigrat (bigint 1) (bigint 1)))))) ((union e (Rat (bigrat (bigint 0) (bigint 1))))) :ruleset kernel-faithful :name "ln_one")
(rule ((= e (Ln (Rat (bigrat (bigint 0) (bigint 1)))))) ((union e (NegInf))) :ruleset kernel-faithful :name "ln_zero")
(rule ((= e (Ln ?v0)) (rat-negative ?v0)) ((union e (Undef))) :ruleset kernel-faithful :name "ln_rat_negative")
;;   terminal Ln

;; op Exp
(rule ((= e (Exp (Ln ?v0)))) ((union e ?v0)) :ruleset kernel-faithful :name "exp_ln")
(rule ((= e (Exp (Undef)))) ((union e (Undef))) :ruleset kernel-faithful :name "exp_undef")
(rule ((= e (Exp (NegInf)))) ((union e (Rat (bigrat (bigint 0) (bigint 1))))) :ruleset kernel-faithful :name "exp_neginf")
(rule ((= e (Exp (PosInf)))) ((union e (PosInf))) :ruleset kernel-faithful :name "exp_posinf")
(rule ((= e (Exp (Rat (bigrat (bigint 0) (bigint 1)))))) ((union e (Rat (bigrat (bigint 1) (bigint 1))))) :ruleset kernel-faithful :name "exp_zero")
;;   terminal Exp

;; op Recip
(rule ((= e (Recip (Recip ?v0)))) ((union e ?v0)) :ruleset kernel-faithful :name "recip_recip")
(rule ((= e (Recip (Undef)))) ((union e (Undef))) :ruleset kernel-faithful :name "recip_undef")
(rule ((= e (Recip (NegInf)))) ((union e (Rat (bigrat (bigint 0) (bigint 1))))) :ruleset kernel-faithful :name "recip_neginf")
(rule ((= e (Recip (PosInf)))) ((union e (Rat (bigrat (bigint 0) (bigint 1))))) :ruleset kernel-faithful :name "recip_posinf")
(rule ((= e (Recip (Rat (bigrat (bigint 0) (bigint 1)))))) ((union e (Undef))) :ruleset kernel-faithful :name "recip_zero")
(rule ((= e (Recip (Rat (bigrat (bigint 1) (bigint 1)))))) ((union e (Rat (bigrat (bigint 1) (bigint 1))))) :ruleset kernel-faithful :name "recip_one")
(rule ((= e (Recip ?v0)) (= ?v0 (Rat (bigrat (bigint -1) (bigint 1))))) ((union e ?v0)) :ruleset kernel-faithful :name "recip_neg_one")
(rule ((= e (Recip (Mul ?v0 ?v1)))) ((union e (Mul (Recip ?v0) (Recip ?v1)))) :ruleset kernel-faithful :name "recip_mul")
;;   terminal Recip

"#;

const KERNEL_SYNTAX_SOURCE: &str = include_str!("kernel_syntax.rs");
const SEXP_SOURCE: &str = include_str!("sexp.rs");

fn fnv1a64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

pub fn search_sexp_to_kernel(sexp: &str, basis: KernelBasis) -> Result<String, String> {
    let expr = parse(sexp)?;
    Ok(search_expr_to_kernel(&expr, basis)?.to_string())
}

pub fn search_expr_to_kernel(expr: &Sexp, basis: KernelBasis) -> Result<Sexp, String> {
    let Some(items) = expr.list() else {
        return Ok(expr.clone());
    };
    let Some(head) = items.first().and_then(Sexp::atom) else {
        return Err(format!("malformed expression: {expr}"));
    };
    let args = &items[1..];

    if args.is_empty() {
        if let Some(idx) = kernel_var_index(head) {
            return kernel_var(idx, basis);
        }
    }

    match (head, args) {
        ("One", []) => Ok(kernel_rat(1, 1)),
        ("NegInf" | "PosInf" | "Undef", []) => Ok(expr.clone()),
        ("Var", [idx]) => {
            let idx = idx
                .atom()
                .and_then(|idx| idx.parse::<usize>().ok())
                .ok_or_else(|| format!("malformed Var expression: {expr}"))?;
            kernel_var(idx, basis)
        }
        ("Num", [value]) => {
            let value = value
                .atom()
                .ok_or_else(|| format!("malformed Num expression: {expr}"))?;
            let (num, den) =
                parse_num(value).ok_or_else(|| format!("malformed Num expression: {expr}"))?;
            Ok(kernel_rat(num, den))
        }
        ("Rat", [_]) => Ok(expr.clone()),
        _ => {
            let converted = items[1..]
                .iter()
                .map(|child| search_expr_to_kernel(child, basis))
                .collect::<Result<Vec<_>, _>>()?;
            if basis.matches_sexp_tag(head) {
                return expand_basis_op(basis, converted.as_slice());
            }
            if let Some(owner) = KernelBasis::from_sexp_tag(head) {
                return Err(format!(
                    "{head} nodes can only be converted for basis {}",
                    owner.as_str()
                ));
            }
            match (head, converted.as_slice()) {
                ("Exp", [x]) => Ok(list([atom("Exp"), x.clone()])),
                ("Ln" | "Log", [x]) => Ok(list([atom("Ln"), x.clone()])),
                ("Recip", [x]) => Ok(list([atom("Recip"), x.clone()])),
                ("Neg", [x]) => Ok(list([atom("Sub"), kernel_rat(0, 1), x.clone()])),
                ("Add", [left, right]) => Ok(list([atom("Add"), left.clone(), right.clone()])),
                ("Sub", [left, right]) => Ok(list([atom("Sub"), left.clone(), right.clone()])),
                ("Mul", [left, right]) => Ok(list([atom("Mul"), left.clone(), right.clone()])),
                ("Div", [left, right]) => Ok(list([
                    atom("Mul"),
                    left.clone(),
                    list([atom("Recip"), right.clone()]),
                ])),
                _ => Err(format!(
                    "unsupported expression in kernel conversion: {expr}"
                )),
            }
        }
    }
}

pub fn expand_basis_op(basis: KernelBasis, children: &[Sexp]) -> Result<Sexp, String> {
    basis.checked_operator_sexp(children)
}

pub fn is_kernel_expr(expr: &Sexp) -> bool {
    let max_vars = KernelBasis::ALL
        .iter()
        .map(|basis| basis.max_vars())
        .max()
        .unwrap_or(0);
    is_kernel_expr_with_vars(expr, max_vars)
}

pub fn is_kernel_expr_for_basis(expr: &Sexp, basis: KernelBasis) -> bool {
    is_kernel_expr_with_vars(expr, basis.max_vars())
}

fn is_kernel_expr_with_vars(expr: &Sexp, max_vars: usize) -> bool {
    match expr {
        Sexp::Atom(s) => s.parse::<i64>().is_ok() || quoted(s),
        Sexp::List(items) => {
            let Some(head) = items.first().and_then(Sexp::atom) else {
                return false;
            };
            let valid = if items.len() == 1 {
                kernel_var_index(head).is_some_and(|idx| idx < max_vars)
                    || matches!(head, "Undef" | "NegInf" | "PosInf")
            } else {
                match (head, items.len()) {
                    ("Exp" | "Ln" | "Recip" | "bigint" | "from-string", 2) => true,
                    ("Rat", 2) => true,
                    ("Mul" | "Sub" | "Add" | "bigrat", 3) => true,
                    _ => false,
                }
            };
            valid
                && items[1..]
                    .iter()
                    .all(|item| is_kernel_expr_with_vars(item, max_vars))
        }
    }
}

fn kernel_var_index(name: &str) -> Option<usize> {
    name.strip_prefix("Var")?.parse().ok()
}

pub fn kernel_rat(num: i64, den: u64) -> Sexp {
    list([
        atom("Rat"),
        list([
            atom("bigrat"),
            list([atom("bigint"), atom(num.to_string())]),
            list([atom("bigint"), atom(den.to_string())]),
        ]),
    ])
}

pub fn kernel_var(idx: usize, basis: KernelBasis) -> Result<Sexp, String> {
    let max_vars = basis.max_vars();
    if idx >= max_vars {
        return Err(format!(
            "generated {} kernel rules support variables 0..{}, got Var {idx}",
            basis.as_str(),
            max_vars - 1
        ));
    }
    Ok(list([atom(format!("Var{idx}"))]))
}

fn parse_num(value: &str) -> Option<(i64, u64)> {
    if let Some((num, den)) = value.split_once('/') {
        let num = num.trim().parse::<i64>().ok()?;
        let den = den.trim().parse::<u64>().ok()?;
        (den != 0).then_some((num, den))
    } else {
        Some((value.parse::<i64>().ok()?, 1))
    }
}

fn quoted(s: &str) -> bool {
    s.len() >= 2 && s.starts_with('"') && s.ends_with('"')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eml_search_tree_converts_to_kernel_vocabulary() {
        let converted =
            search_sexp_to_kernel("(EML (Var 0) (EML (One) (Var 1)))", KernelBasis::Eml).unwrap();
        assert_eq!(
            converted,
            "(Sub (Exp (Var0)) (Ln (Sub (Exp (Rat (bigrat (bigint 1) (bigint 1)))) (Ln (Var1)))))"
        );
        let parsed = parse(&converted).unwrap();
        assert!(is_kernel_expr_for_basis(&parsed, KernelBasis::Eml));
    }

    #[test]
    fn tt_search_tree_converts_to_kernel_vocabulary() {
        let converted =
            search_sexp_to_kernel("(T (Var 0) (Var 1) (Var 2))", KernelBasis::Tt).unwrap();
        assert_eq!(
            converted,
            "(Mul (Mul (Exp (Var0)) (Recip (Exp (Var1)))) \
             (Mul (Ln (Var2)) (Recip (Ln (Var0)))))"
        );
        let parsed = parse(&converted).unwrap();
        assert!(is_kernel_expr_for_basis(&parsed, KernelBasis::Tt));
    }

    #[test]
    fn kernel_var_atoms_are_basis_bounded() {
        assert!(search_sexp_to_kernel("(Var2)", KernelBasis::Eml).is_err());
        assert_eq!(
            search_sexp_to_kernel("(Var2)", KernelBasis::Tt).unwrap(),
            "(Var2)"
        );

        let var2 = parse("(Var2)").unwrap();
        assert!(!is_kernel_expr_for_basis(&var2, KernelBasis::Eml));
        assert!(is_kernel_expr_for_basis(&var2, KernelBasis::Tt));
    }

    #[test]
    fn checked_in_basis_metadata_is_specific() {
        assert_eq!(
            KernelBasis::ALL,
            &[
                KernelBasis::Eml,
                KernelBasis::Tt,
                KernelBasis::ExpLogSum,
                KernelBasis::ExpLogProduct,
                KernelBasis::ExpLogRatio,
                KernelBasis::PowBridge,
                KernelBasis::LogSumExp,
                KernelBasis::PowRatio,
                KernelBasis::Expm1Log1pSum,
                KernelBasis::Expm1Log1pProduct,
                KernelBasis::SinhAtanhProduct,
                KernelBasis::TanhLog1pProduct,
                KernelBasis::SoftplusLogRatio,
                KernelBasis::PowLog1pBridge,
            ]
        );
        assert_eq!(
            KernelBasis::EXPECTED,
            KernelBasis::ALL
                .iter()
                .copied()
                .map(KernelBasis::as_str)
                .collect::<Vec<_>>()
                .join(" | ")
        );
        assert_eq!(KernelBasis::Eml.arity(), 2);
        assert_eq!(KernelBasis::Tt.arity(), 3);
        assert_eq!(KernelBasis::Eml.sexp_tag(), "EML");
        assert_eq!(KernelBasis::Tt.sexp_tag(), "T");
        assert_eq!(KernelBasis::ExpLogSum.sexp_tag(), "ExpLogSum");
        assert_eq!(KernelBasis::PowRatio.sexp_tag(), "PowRatio");
        assert_eq!(KernelBasis::PowLog1pBridge.sexp_tag(), "PowLog1pBridge");
        assert_eq!(KernelBasis::Eml.rust_ident(), "Eml");
        assert_eq!(KernelBasis::Tt.rust_ident(), "Tt");
        assert_eq!(KernelBasis::ExpLogSum.rust_ident(), "ExpLogSum");
        assert_eq!(KernelBasis::PowRatio.rust_ident(), "PowRatio");
        assert_eq!(KernelBasis::PowLog1pBridge.rust_ident(), "PowLog1pBridge");
        assert_eq!(KernelBasis::Eml.c_template(), "eml({0}, {1})");
        assert_eq!(KernelBasis::Tt.c_template(), "tt({0}, {1}, {2})");
        assert_eq!(KernelBasis::Eml.operator_formula(), "(exp(x0) - log(x1))");
        assert_eq!(
            KernelBasis::ExpLogSum.operator_formula(),
            "(exp(x0) + log(x1))"
        );
        assert_eq!(
            KernelBasis::PowBridge.operator_formula(),
            "exp((x0 * log(x1)))"
        );
        assert_eq!(
            KernelBasis::Expm1Log1pSum.operator_formula(),
            "((exp(x0) - 1.0) + log((1.0 + x1)))"
        );
        assert_eq!(
            KernelBasis::PowLog1pBridge.operator_formula(),
            "exp((x0 * log((1.0 + x1))))"
        );
        assert_eq!(KernelBasis::ExpLogSum.c_template(), "exp_log_sum({0}, {1})");
        assert_eq!(
            KernelBasis::PowRatio.c_template(),
            "pow_ratio({0}, {1}, {2})"
        );
        assert!(
            KernelBasis::Eml
                .c_header()
                .contains("return (exp(a0) - log(a1));")
        );
        assert!(
            KernelBasis::Tt
                .c_header()
                .contains("static inline double tt(")
        );
        assert_eq!(KernelBasis::Eml.search_kernel_target_vars(), [1, 2]);
        assert_eq!(KernelBasis::Tt.search_kernel_target_vars(), [1, 2]);
        assert_eq!(KernelBasis::Eml.pilot_kernel_target_vars(), [1, 2]);
        assert_eq!(KernelBasis::Tt.pilot_kernel_target_vars(), [1, 2, 3]);
        assert_eq!(KernelBasis::ExpLogSum.search_kernel_target_vars(), [1, 2]);
        assert_eq!(KernelBasis::PowRatio.pilot_kernel_target_vars(), [1, 2, 3]);
        assert_eq!(
            KernelBasis::PowLog1pBridge.search_kernel_target_vars(),
            [1, 2]
        );
        assert_eq!(KernelBasis::Eml.profile_k(), 17);
        assert_eq!(KernelBasis::Tt.profile_k(), 13);
        assert_eq!(KernelBasis::ExpLogSum.profile_k(), 9);
        assert_eq!(KernelBasis::PowRatio.profile_k(), 13);
        assert_eq!(KernelBasis::PowLog1pBridge.profile_k(), 9);
    }

    #[test]
    fn kernel_rule_renderer_is_variable_count_driven() {
        let eml_rules = KernelBasis::Eml.render_kernel_rules();
        let tt_rules = KernelBasis::Tt.render_kernel_rules();
        assert!(eml_rules.contains("(Var1)"));
        assert!(!eml_rules.contains("(Var2)"));
        assert!(tt_rules.contains("(Var2)"));
        assert!(tt_rules.contains(":name \"recip_mul\""));
    }

    #[test]
    fn programmatic_registry_renderer_emits_rust_basis_entries() {
        let op = BasisExpr::Sub(
            &BasisExpr::Exp(&BasisExpr::Arg(0)),
            &BasisExpr::Ln(&BasisExpr::Arg(1)),
        );
        let registry = render_basis_registry(&[BasisSpecDraft {
            rust_ident: "Trial",
            name: "trial",
            sexp_tag: "Trial",
            arity: 2,
            max_vars: 2,
            search_kernel_target_vars: &[1, 2],
            pilot_kernel_target_vars: &[1, 2],
            operator: &op,
            undef_propagates_left: true,
            profile_k: 9,
        }])
        .unwrap();
        assert!(registry.contains("expected: \"trial\";"));
        assert!(registry.contains("Trial,"));
        assert!(registry.contains("operator: (Sub (Exp (Arg 0)) (Ln (Arg 1)))"));
        assert!(registry.contains("profile_k: 9"));
    }

    #[test]
    fn programmatic_registry_renderer_accepts_owned_candidate_operator() {
        let static_template = BasisExpr::Mul(
            &BasisExpr::Exp(&BasisExpr::Arg(0)),
            &BasisExpr::Recip(&BasisExpr::Ln(&BasisExpr::Arg(1))),
        );
        let op = OwnedBasisExpr::from(static_template);
        let registry = render_basis_registry(&[BasisSpecDraft {
            rust_ident: "OwnedTrial",
            name: "owned_trial",
            sexp_tag: "OwnedTrial",
            arity: 2,
            max_vars: 2,
            search_kernel_target_vars: &[1, 2],
            pilot_kernel_target_vars: &[1, 2],
            operator: &op,
            undef_propagates_left: false,
            profile_k: 9,
        }])
        .unwrap();
        assert!(registry.contains("OwnedTrial,"));
        assert!(registry.contains("operator: (Mul (Exp (Arg 0)) (Recip (Ln (Arg 1))))"));
    }

    #[test]
    fn programmatic_registry_renderer_rejects_out_of_arity_operator() {
        let op = BasisExpr::Arg(2);
        let err = render_basis_registry(&[BasisSpecDraft {
            rust_ident: "Bad",
            name: "bad",
            sexp_tag: "Bad",
            arity: 2,
            max_vars: 2,
            search_kernel_target_vars: &[1],
            pilot_kernel_target_vars: &[1],
            operator: &op,
            undef_propagates_left: false,
            profile_k: 3,
        }])
        .unwrap_err();
        assert!(err.contains("Arg2"));
    }

    #[test]
    fn programmatic_registry_renderer_rejects_drift_prone_metadata() {
        let op = BasisExpr::Arg(0);
        let draft = BasisSpecDraft {
            rust_ident: "Trial",
            name: "trial",
            sexp_tag: "Trial",
            arity: 2,
            max_vars: 2,
            search_kernel_target_vars: &[3],
            pilot_kernel_target_vars: &[1],
            operator: &op,
            undef_propagates_left: true,
            profile_k: 9,
        };
        let err = render_basis_registry(&[draft]).unwrap_err();
        assert!(err.contains("target_vars=3"));

        let too_many_witness_vars = BasisSpecDraft {
            max_vars: WITNESS_MAX_VAR_COUNT + 1,
            search_kernel_target_vars: &[1],
            ..draft
        };
        let err = render_basis_registry(&[too_many_witness_vars]).unwrap_err();
        assert!(err.contains("witness alphabet limit"));

        let invalid_name = BasisSpecDraft {
            name: "trial-bad",
            search_kernel_target_vars: &[1],
            ..draft
        };
        let err = render_basis_registry(&[invalid_name]).unwrap_err();
        assert!(err.contains("invalid C/kernel identifier"));

        let duplicate_target_vars = BasisSpecDraft {
            search_kernel_target_vars: &[1, 1],
            ..draft
        };
        let err = render_basis_registry(&[duplicate_target_vars]).unwrap_err();
        assert!(err.contains("repeats search target_vars=1"));

        let invalid_profile_k = BasisSpecDraft {
            search_kernel_target_vars: &[1],
            profile_k: 8,
            ..draft
        };
        let err = render_basis_registry(&[invalid_profile_k]).unwrap_err();
        assert!(err.contains("profile_k=8"));

        let duplicate = BasisSpecDraft {
            search_kernel_target_vars: &[1],
            ..draft
        };
        let err = render_basis_registry(&[duplicate, duplicate]).unwrap_err();
        assert!(err.contains("duplicate basis Rust identifier"));
    }
}
