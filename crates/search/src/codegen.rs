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

    if args.len() == 1 {
        let inner = sexp_ast_to_c(&args[0], base)?;
        return unary_to_c(head, &inner);
    }

    if args.len() == 2 {
        let left = sexp_ast_to_c(&args[0], base)?;
        let right = sexp_ast_to_c(&args[1], base)?;
        return binary_to_c(head, &left, &right);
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

fn unary_to_c(head: &str, inner: &str) -> Option<String> {
    let fmt = match head {
        "Exp" => "exp({})",
        "Ln" | "Log" => "log({})",
        "Recip" => "(1.0 / {})",
        "Exp2" => "exp2({})",
        "Log2" => "log2({})",
        "Expm1" => "expm1({})",
        "Log1p" => "log1p({})",
        "Neg" => "(-{})",
        "Sin" => "sin({})",
        "Cos" => "cos({})",
        "Tan" => "tan({})",
        "Arcsin" => "asin({})",
        "Arccos" => "acos({})",
        "Arctan" => "atan({})",
        "Sinh" => "sinh({})",
        "Cosh" => "cosh({})",
        "Tanh" => "tanh({})",
        "Arcsinh" => "asinh({})",
        "Arccosh" => "acosh({})",
        "Arctanh" => "atanh({})",
        "Sqrt" => "sqrt({})",
        "Cbrt" => "cbrt({})",
        "Fabs" => "fabs({})",
        "Erf" => "erf({})",
        "Erfc" => "erfc({})",
        _ => return None,
    };
    Some(fmt.replace("{}", inner))
}

fn binary_to_c(head: &str, left: &str, right: &str) -> Option<String> {
    let fmt = match head {
        "Add" => "({L} + {R})",
        "Sub" => "({L} - {R})",
        "Mul" => "({L} * {R})",
        "Div" => "({L} / {R})",
        "Pow" => "pow({L}, {R})",
        "Atan2" => "atan2({L}, {R})",
        "Fmin" => "fmin({L}, {R})",
        "Fmax" => "fmax({L}, {R})",
        "Copysign" => "copysign({L}, {R})",
        "Remainder" => "remainder({L}, {R})",
        _ => return None,
    };
    Some(fmt.replace("{L}", left).replace("{R}", right))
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
