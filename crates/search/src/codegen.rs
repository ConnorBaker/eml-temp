//! C code generation from S-expressions.

use expr_dag::Base;
use expr_dag::sexp::{Sexp, parse};

use crate::targets::c_var_name;

/// Convert a semantic S-expression to C code.
/// The base's sexp_tag and c_template are used for the base function node.
pub fn sexp_to_c(sexp: &str, base: &dyn Base) -> String {
    match parse(sexp) {
        Ok(expr) => {
            sexp_ast_to_c(&expr, base).unwrap_or_else(|| format!("/* unknown: {sexp} */ 0.0"))
        }
        Err(_) => format!("/* unknown: {sexp} */ 0.0"),
    }
}

fn sexp_ast_to_c(expr: &Sexp, base: &dyn Base) -> Option<String> {
    let items = expr.list()?;
    let head = items.first()?.atom()?;
    let args = &items[1..];

    match (head, args) {
        ("NegInf", []) => return Some("(-INFINITY)".to_string()),
        ("PosInf", []) => return Some("(INFINITY)".to_string()),
        ("Undef", []) => return Some("NAN".to_string()),
        ("E", []) => return Some("M_E".to_string()),
        ("PI", []) => return Some("M_PI".to_string()),
        ("One", []) => return Some("1.0".to_string()),
        ("Var", [idx]) => {
            let idx = idx.atom()?.parse::<usize>().ok()?;
            return Some(c_var_name(idx).into_owned());
        }
        ("Num", [value]) => return num_to_c(value.atom()?),
        ("Rat", [value]) => return kernel_rat_to_c(value),
        _ => {}
    }

    if let Some(idx) = head
        .strip_prefix("Var")
        .and_then(|idx| idx.parse::<usize>().ok())
    {
        if args.is_empty() {
            return Some(c_var_name(idx).into_owned());
        }
    }

    if head == base.sexp_tag() && args.len() == base.arity() {
        let children: Vec<String> = args
            .iter()
            .map(|arg| sexp_ast_to_c(arg, base))
            .collect::<Option<_>>()?;
        let mut tpl = base.c_template().to_string();
        for (idx, child) in children.iter().enumerate() {
            tpl = tpl.replace(&format!("{{{idx}}}"), child);
        }
        if children.len() == 2 {
            tpl = tpl
                .replace("{L}", &children[0])
                .replace("{R}", &children[1]);
        }
        return Some(tpl);
    }

    if let Some(template) = c_op_template(head, args.len()) {
        let children: Vec<String> = args
            .iter()
            .map(|arg| sexp_ast_to_c(arg, base))
            .collect::<Option<_>>()?;
        return Some(render_c_template(template, &children));
    }

    None
}

fn num_to_c(value: &str) -> Option<String> {
    if let Some((num, den)) = value.split_once('/') {
        Some(format!("({}.0 / {}.0)", num.trim(), den.trim()))
    } else {
        Some(format!("{value}.0"))
    }
}

fn kernel_rat_to_c(expr: &Sexp) -> Option<String> {
    let items = expr.list()?;
    match items {
        [head, num, den] if head.atom()? == "bigrat" => {
            let num = bigrat_atom_to_c(num)?;
            let den = bigrat_atom_to_c(den)?;
            if den == "1" {
                Some(format!("{num}.0"))
            } else {
                Some(format!("({num}.0 / {den}.0)"))
            }
        }
        _ => None,
    }
}

fn bigrat_atom_to_c(expr: &Sexp) -> Option<String> {
    let items = expr.list()?;
    match items {
        [head, value] if head.atom()? == "bigint" => Some(value.atom()?.to_string()),
        [head, value] if head.atom()? == "from-string" => {
            Some(value.atom()?.trim_matches('"').to_string())
        }
        _ => None,
    }
}

const C_OPS: &[(&str, usize, &str)] = &[
    ("Exp", 1, "exp({0})"),
    ("Ln", 1, "log({0})"),
    ("Log", 1, "log({0})"),
    ("Recip", 1, "(1.0 / {0})"),
    ("Exp2", 1, "exp2({0})"),
    ("Log2", 1, "log2({0})"),
    ("Expm1", 1, "expm1({0})"),
    ("Log1p", 1, "log1p({0})"),
    ("Neg", 1, "(-{0})"),
    ("Sin", 1, "sin({0})"),
    ("Cos", 1, "cos({0})"),
    ("Tan", 1, "tan({0})"),
    ("Arcsin", 1, "asin({0})"),
    ("Arccos", 1, "acos({0})"),
    ("Arctan", 1, "atan({0})"),
    ("Sinh", 1, "sinh({0})"),
    ("Cosh", 1, "cosh({0})"),
    ("Tanh", 1, "tanh({0})"),
    ("Arcsinh", 1, "asinh({0})"),
    ("Arccosh", 1, "acosh({0})"),
    ("Arctanh", 1, "atanh({0})"),
    ("Sqrt", 1, "sqrt({0})"),
    ("Cbrt", 1, "cbrt({0})"),
    ("Fabs", 1, "fabs({0})"),
    ("Erf", 1, "erf({0})"),
    ("Erfc", 1, "erfc({0})"),
    ("Add", 2, "({0} + {1})"),
    ("Sub", 2, "({0} - {1})"),
    ("Mul", 2, "({0} * {1})"),
    ("Div", 2, "({0} / {1})"),
    ("Pow", 2, "pow({0}, {1})"),
    ("Atan2", 2, "atan2({0}, {1})"),
    ("Fmin", 2, "fmin({0}, {1})"),
    ("Fmax", 2, "fmax({0}, {1})"),
    ("Copysign", 2, "copysign({0}, {1})"),
    ("Remainder", 2, "remainder({0}, {1})"),
];

fn c_op_template(head: &str, arity: usize) -> Option<&'static str> {
    C_OPS
        .iter()
        .find(|&&(name, op_arity, _)| name == head && op_arity == arity)
        .map(|&(_, _, template)| template)
}

fn render_c_template(template: &str, children: &[String]) -> String {
    let mut out = template.to_string();
    for (idx, child) in children.iter().enumerate() {
        out = out.replace(&format!("{{{idx}}}"), child);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use expr_dag::Eml;

    #[test]
    fn codegen_accepts_legacy_and_kernel_vocabulary() {
        let eml = Eml;
        assert_eq!(sexp_to_c("(One)", &eml), "1.0");
        assert_eq!(sexp_to_c("(Var 0)", &eml), "x");
        assert_eq!(sexp_to_c("(Var0)", &eml), "x");
        assert_eq!(sexp_to_c("(Var1)", &eml), "y");
        assert_eq!(
            sexp_to_c("(Rat (bigrat (bigint -3) (bigint 2)))", &eml),
            "(-3.0 / 2.0)"
        );
        assert_eq!(
            sexp_to_c(
                "(Rat (bigrat (from-string \"5\") (from-string \"1\")))",
                &eml
            ),
            "5.0"
        );
        assert_eq!(sexp_to_c("(Ln (Var0))", &eml), "log(x)");
        assert_eq!(sexp_to_c("(Recip (Var1))", &eml), "(1.0 / y)");
    }
}
