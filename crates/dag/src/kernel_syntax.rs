//! Shared kernel-vocabulary S-expression helpers.

use std::path::PathBuf;

use crate::sexp::{Sexp, atom, list, parse};
use crate::{DagOps, NodeId, target_catalog};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelBasis {
    Eml,
    Tt,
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

impl BasisExpr {
    pub fn eval<D: DagOps + ?Sized>(self, dag: &mut D, args: &[NodeId]) -> Result<NodeId, String> {
        match self {
            Self::Arg(idx) => args
                .get(idx as usize)
                .copied()
                .ok_or_else(|| format!("basis operator referenced missing Arg{idx}")),
            Self::Rat(value) => Ok(dag.rat(value as i64, 1)),
            Self::NegInf => Ok(dag.neginf()),
            Self::PosInf => Ok(dag.posinf()),
            Self::Undef => Ok(dag.undef()),
            Self::Exp(child) => {
                let child = child.eval(dag, args)?;
                Ok(dag.exp(child))
            }
            Self::Ln(child) => {
                let child = child.eval(dag, args)?;
                Ok(dag.ln(child))
            }
            Self::Recip(child) => {
                let child = child.eval(dag, args)?;
                Ok(target_catalog::kernel_recip(dag, child))
            }
            Self::Add(left, right) => {
                let left = left.eval(dag, args)?;
                let right = right.eval(dag, args)?;
                Ok(target_catalog::kernel_add(dag, left, right))
            }
            Self::Sub(left, right) => {
                let left = left.eval(dag, args)?;
                let right = right.eval(dag, args)?;
                Ok(dag.sub(left, right))
            }
            Self::Mul(left, right) => {
                let left = left.eval(dag, args)?;
                let right = right.eval(dag, args)?;
                Ok(target_catalog::kernel_mul(dag, left, right))
            }
        }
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

    pub fn max_arg(self) -> Option<u8> {
        match self {
            Self::Arg(idx) => Some(idx),
            Self::Rat(_) | Self::NegInf | Self::PosInf | Self::Undef => None,
            Self::Exp(child) | Self::Ln(child) | Self::Recip(child) => child.max_arg(),
            Self::Add(left, right) | Self::Sub(left, right) | Self::Mul(left, right) => {
                left.max_arg().max(right.max_arg())
            }
        }
    }
}

/// Declarative basis metadata used by Rust-side search, reduction, and CUDA
/// build manifests. EML and TT are currently checked-in specs; this structure
/// is intentionally shaped so later basis files can generate the same data.
#[derive(Clone, Copy, Debug)]
pub struct BasisSpec {
    pub basis: KernelBasis,
    pub name: &'static str,
    pub sexp_tag: &'static str,
    pub sexp_aliases: &'static [&'static str],
    pub arity: u32,
    pub max_vars: usize,
    pub c_template: &'static str,
    pub c_header: &'static str,
    pub egglog_constructor_args: &'static str,
    pub default_basis_ops: &'static [&'static str],
    pub default_basis_leaves: &'static [&'static str],
    pub search_kernel_target_vars: &'static [usize],
    pub pilot_kernel_target_vars: &'static [usize],
    pub kernel_rule_rel: &'static str,
    pub operator: &'static BasisExpr,
    pub undef_propagates_left: bool,
}

impl BasisSpec {
    pub fn matches_sexp_tag(self, tag: &str) -> bool {
        self.sexp_tag == tag || self.sexp_aliases.contains(&tag)
    }
}

static ARG0: BasisExpr = BasisExpr::Arg(0);
static ARG1: BasisExpr = BasisExpr::Arg(1);
static ARG2: BasisExpr = BasisExpr::Arg(2);

static EML_EXP_ARG0: BasisExpr = BasisExpr::Exp(&ARG0);
static EML_LN_ARG1: BasisExpr = BasisExpr::Ln(&ARG1);
static EML_OPERATOR: BasisExpr = BasisExpr::Sub(&EML_EXP_ARG0, &EML_LN_ARG1);

static TT_EXP_ARG0: BasisExpr = BasisExpr::Exp(&ARG0);
static TT_EXP_ARG1: BasisExpr = BasisExpr::Exp(&ARG1);
static TT_LN_ARG0: BasisExpr = BasisExpr::Ln(&ARG0);
static TT_LN_ARG2: BasisExpr = BasisExpr::Ln(&ARG2);
static TT_RECIP_EXP_ARG1: BasisExpr = BasisExpr::Recip(&TT_EXP_ARG1);
static TT_RECIP_LN_ARG0: BasisExpr = BasisExpr::Recip(&TT_LN_ARG0);
static TT_EXP_RATIO: BasisExpr = BasisExpr::Mul(&TT_EXP_ARG0, &TT_RECIP_EXP_ARG1);
static TT_LOG_RATIO: BasisExpr = BasisExpr::Mul(&TT_LN_ARG2, &TT_RECIP_LN_ARG0);
static TT_OPERATOR: BasisExpr = BasisExpr::Mul(&TT_EXP_RATIO, &TT_LOG_RATIO);

static EML_SPEC: BasisSpec = BasisSpec {
    basis: KernelBasis::Eml,
    name: "eml",
    sexp_tag: "EML",
    sexp_aliases: &[],
    arity: 2,
    max_vars: 2,
    c_template: "eml({0}, {1})",
    c_header: "#pragma once\n\
               #include <math.h>\n\n\
               static inline double eml(double a, double b) {\n\
               \x20\x20return exp(a) - log(b);\n\
               }\n",
    egglog_constructor_args: " Expr Expr",
    default_basis_ops: &["EML"],
    default_basis_leaves: &["One", "NegInf"],
    search_kernel_target_vars: &[1, 2],
    pilot_kernel_target_vars: &[1, 2],
    kernel_rule_rel: "bases/eml/kernel_rules.egg",
    operator: &EML_OPERATOR,
    undef_propagates_left: true,
};

static TT_SPEC: BasisSpec = BasisSpec {
    basis: KernelBasis::Tt,
    name: "tt",
    sexp_tag: "T",
    sexp_aliases: &["TT"],
    arity: 3,
    max_vars: 3,
    c_template: "tt({0}, {1}, {2})",
    c_header: "#pragma once\n\
               #include <math.h>\n\n\
               static inline double tt(double a, double b, double c) {\n\
               \x20\x20return exp(a) * log(c) / (log(a) * exp(b));\n\
               }\n",
    egglog_constructor_args: " Expr Expr Expr",
    default_basis_ops: &["T"],
    default_basis_leaves: &["One", "NegInf"],
    search_kernel_target_vars: &[1, 2],
    pilot_kernel_target_vars: &[1, 2, 3],
    kernel_rule_rel: "bases/tt/rules.egg",
    operator: &TT_OPERATOR,
    undef_propagates_left: true,
};

impl KernelBasis {
    pub const ALL: [Self; 2] = [Self::Eml, Self::Tt];
    pub const EXPECTED: &'static str = "eml | tt";

    pub fn parse_name(name: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|basis| basis.as_str() == name)
            .ok_or_else(|| format!("unknown kernel basis '{name}'; expected {}", Self::EXPECTED))
    }

    pub fn from_sexp_tag(tag: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|basis| basis.matches_sexp_tag(tag))
    }

    pub fn spec(self) -> &'static BasisSpec {
        match self {
            Self::Eml => &EML_SPEC,
            Self::Tt => &TT_SPEC,
        }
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

    pub fn max_vars(self) -> usize {
        self.spec().max_vars
    }

    pub fn arity(self) -> u32 {
        self.spec().arity
    }

    pub fn sexp_tag(self) -> &'static str {
        self.spec().sexp_tag
    }

    pub fn c_template(self) -> &'static str {
        self.spec().c_template
    }

    pub fn c_header(self) -> &'static str {
        self.spec().c_header
    }

    pub fn egglog_constructor_args(self) -> &'static str {
        self.spec().egglog_constructor_args
    }

    pub fn default_basis_ops(self) -> &'static [&'static str] {
        self.spec().default_basis_ops
    }

    pub fn default_basis_leaves(self) -> &'static [&'static str] {
        self.spec().default_basis_leaves
    }

    pub fn search_kernel_target_vars(self) -> &'static [usize] {
        self.spec().search_kernel_target_vars
    }

    pub fn pilot_kernel_target_vars(self) -> &'static [usize] {
        self.spec().pilot_kernel_target_vars
    }

    pub fn kernel_rule_rel(self) -> &'static str {
        self.spec().kernel_rule_rel
    }

    pub fn kernel_rule_path(self) -> Result<PathBuf, String> {
        let path = workspace_root()?.join(self.kernel_rule_rel());
        if !path.exists() {
            return Err(format!("rule file not found: {}", path.display()));
        }
        Ok(path)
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

const KERNEL_SYNTAX_SOURCE: &str = include_str!("kernel_syntax.rs");
const SEXP_SOURCE: &str = include_str!("sexp.rs");

fn fnv1a64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn workspace_root() -> Result<PathBuf, String> {
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    here.parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .ok_or_else(|| "CARGO_MANIFEST_DIR has no grandparent".to_string())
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
    is_kernel_expr_with_vars(expr, KernelBasis::Tt.max_vars())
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
    fn tt_long_tag_alias_converts_to_kernel_vocabulary() {
        let short = search_sexp_to_kernel("(T (One) (Var 0) (NegInf))", KernelBasis::Tt).unwrap();
        let long = search_sexp_to_kernel("(TT (One) (Var 0) (NegInf))", KernelBasis::Tt).unwrap();
        assert_eq!(long, short);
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
    fn kernel_rule_paths_are_basis_specific() {
        assert_eq!(KernelBasis::ALL, [KernelBasis::Eml, KernelBasis::Tt]);
        assert_eq!(KernelBasis::Eml.arity(), 2);
        assert_eq!(KernelBasis::Tt.arity(), 3);
        assert_eq!(KernelBasis::Eml.sexp_tag(), "EML");
        assert_eq!(KernelBasis::Tt.sexp_tag(), "T");
        assert_eq!(KernelBasis::Eml.c_template(), "eml({0}, {1})");
        assert_eq!(KernelBasis::Tt.c_template(), "tt({0}, {1}, {2})");
        assert_eq!(KernelBasis::Eml.egglog_constructor_args(), " Expr Expr");
        assert_eq!(KernelBasis::Tt.egglog_constructor_args(), " Expr Expr Expr");
        assert_eq!(KernelBasis::Eml.default_basis_ops(), ["EML"]);
        assert_eq!(KernelBasis::Tt.default_basis_ops(), ["T"]);
        assert_eq!(KernelBasis::Eml.default_basis_leaves(), ["One", "NegInf"]);
        assert_eq!(KernelBasis::Tt.default_basis_leaves(), ["One", "NegInf"]);
        assert_eq!(KernelBasis::Eml.search_kernel_target_vars(), [1, 2]);
        assert_eq!(KernelBasis::Tt.search_kernel_target_vars(), [1, 2]);
        assert_eq!(KernelBasis::Eml.pilot_kernel_target_vars(), [1, 2]);
        assert_eq!(KernelBasis::Tt.pilot_kernel_target_vars(), [1, 2, 3]);
        assert_eq!(
            KernelBasis::Eml.kernel_rule_rel(),
            "bases/eml/kernel_rules.egg"
        );
        assert_eq!(KernelBasis::Tt.kernel_rule_rel(), "bases/tt/rules.egg");
    }
}
