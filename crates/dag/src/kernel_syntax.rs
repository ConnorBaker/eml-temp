//! Shared kernel-vocabulary S-expression helpers.

use std::path::PathBuf;

use crate::sexp::{Sexp, atom, list, parse};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelBasis {
    Eml,
    Tt,
}

impl KernelBasis {
    pub const ALL: [Self; 2] = [Self::Eml, Self::Tt];
    pub const EXPECTED: &'static str = "eml | tt";

    pub fn parse_name(name: &str) -> Result<Self, String> {
        match name {
            "eml" => Ok(Self::Eml),
            "tt" => Ok(Self::Tt),
            other => Err(format!(
                "unknown kernel basis '{other}'; expected {}",
                Self::EXPECTED
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eml => "eml",
            Self::Tt => "tt",
        }
    }

    pub fn max_vars(self) -> usize {
        match self {
            Self::Eml => 2,
            Self::Tt => 3,
        }
    }

    pub fn arity(self) -> u32 {
        match self {
            Self::Eml => 2,
            Self::Tt => 3,
        }
    }

    pub fn sexp_tag(self) -> &'static str {
        match self {
            Self::Eml => "EML",
            Self::Tt => "T",
        }
    }

    pub fn c_template(self) -> &'static str {
        match self {
            Self::Eml => "eml({0}, {1})",
            Self::Tt => "tt({0}, {1}, {2})",
        }
    }

    pub fn egglog_constructor_args(self) -> &'static str {
        match self {
            Self::Eml => " Expr Expr",
            Self::Tt => " Expr Expr Expr",
        }
    }

    pub fn default_basis_ops(self) -> &'static [&'static str] {
        match self {
            Self::Eml => &["EML"],
            Self::Tt => &["T"],
        }
    }

    pub fn default_basis_leaves(self) -> &'static [&'static str] {
        &["One", "NegInf"]
    }

    pub fn search_kernel_target_vars(self) -> &'static [usize] {
        match self {
            Self::Eml => &[1, 2],
            Self::Tt => &[1, 2],
        }
    }

    pub fn pilot_kernel_target_vars(self) -> &'static [usize] {
        match self {
            Self::Eml => &[1, 2],
            Self::Tt => &[1, 2, 3],
        }
    }

    pub fn kernel_rule_rel(self) -> &'static str {
        match self {
            Self::Eml => "bases/eml/kernel_rules.egg",
            Self::Tt => "bases/tt/rules.egg",
        }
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
            b"kernel-syntax-conversion-v1".as_slice(),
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

    match (head, &items[1..]) {
        ("One", []) => Ok(kernel_rat(1, 1)),
        ("NegInf" | "PosInf" | "Undef", []) => Ok(expr.clone()),
        ("Var0", []) => kernel_var(0, basis),
        ("Var1", []) => kernel_var(1, basis),
        ("Var2", []) => kernel_var(2, basis),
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
            match (head, converted.as_slice()) {
                ("EML", children) if basis == KernelBasis::Eml => expand_basis_op(basis, children),
                ("T" | "TT", children) if basis == KernelBasis::Tt => {
                    expand_basis_op(basis, children)
                }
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
                ("EML", _) => Err("EML nodes can only be converted for basis eml".to_string()),
                ("T" | "TT", _) => Err("T/TT nodes can only be converted for basis tt".to_string()),
                _ => Err(format!(
                    "unsupported expression in kernel conversion: {expr}"
                )),
            }
        }
    }
}

pub fn expand_basis_op(basis: KernelBasis, children: &[Sexp]) -> Result<Sexp, String> {
    match (basis, children) {
        (KernelBasis::Eml, [left, right]) => Ok(list([
            atom("Sub"),
            list([atom("Exp"), left.clone()]),
            list([atom("Ln"), right.clone()]),
        ])),
        (KernelBasis::Tt, [a, b, c]) => Ok(list([
            atom("Mul"),
            list([
                atom("Mul"),
                list([atom("Exp"), a.clone()]),
                list([atom("Recip"), list([atom("Exp"), b.clone()])]),
            ]),
            list([
                atom("Mul"),
                list([atom("Ln"), c.clone()]),
                list([atom("Recip"), list([atom("Ln"), a.clone()])]),
            ]),
        ])),
        (basis, children) => Err(format!(
            "basis {} expects {} kernel operands, got {}",
            basis.as_str(),
            match basis {
                KernelBasis::Eml => 2,
                KernelBasis::Tt => 3,
            },
            children.len()
        )),
    }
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
            let valid = match (head, items.len()) {
                ("Var0" | "Var1" | "Var2", 1) => {
                    kernel_var_index(head).is_some_and(|idx| idx < max_vars)
                }
                ("Undef" | "NegInf" | "PosInf", 1) => true,
                ("Exp" | "Ln" | "Recip" | "bigint" | "from-string", 2) => true,
                ("Rat", 2) => true,
                ("Mul" | "Sub" | "Add" | "bigrat", 3) => true,
                _ => false,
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
