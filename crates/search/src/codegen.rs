//! C code generation from S-expressions.
//!
//! Converts egglog-style S-expressions to C code. The base function's
//! S-expression tag and C template are configurable.

use expr_dag::Base;

use crate::targets::c_var_name;

/// Find boundary between two S-expressions in a string.
pub fn find_sexp_split(s: &str) -> Result<usize, String> {
    let s = s.trim();
    let mut depth = 0;
    for (i, c) in s.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(i + 1);
                }
            }
            _ => {}
        }
    }
    Err(format!("Could not find split in: {s}"))
}

/// Convert a semantic S-expression to C code.
/// The base's sexp_tag and c_template are used for the base function node.
pub fn sexp_to_c(sexp: &str, base: &dyn Base) -> String {
    let s = sexp.trim();

    // Leaves
    for leaf in base.leaves_for(4) {
        if s == leaf.sexp.as_ref() {
            return leaf.c_expr.to_string();
        }
    }
    if let Some(var_idx) = s
        .strip_prefix("(Var ")
        .and_then(|rest| rest.strip_suffix(')'))
        .and_then(|idx| idx.trim().parse::<usize>().ok())
    {
        return c_var_name(var_idx).into_owned();
    }
    // Common leaves / constants
    if s == "(PosInf)" {
        return "(INFINITY)".to_string();
    }
    if s == "(E)" {
        return "M_E".to_string();
    }
    if s == "(PI)" {
        return "M_PI".to_string();
    }
    // Num literals: (Num 0), (Num 1), (Num 2), (Num -1), (Num 1/2), etc.
    if s.starts_with("(Num ") && s.ends_with(')') {
        let val = s[5..s.len() - 1].trim();
        if val.contains('/') {
            let parts: Vec<&str> = val.split('/').collect();
            return format!("({}.0 / {}.0)", parts[0], parts[1]);
        }
        return format!("{val}.0");
    }

    // Unary semantic nodes
    for (prefix, fmt) in [
        ("(Exp ", "exp({})"),
        ("(Log ", "log({})"),
        ("(Exp2 ", "exp2({})"),
        ("(Log2 ", "log2({})"),
        ("(Expm1 ", "expm1({})"),
        ("(Log1p ", "log1p({})"),
        ("(Neg ", "(-{})"),
        ("(Sin ", "sin({})"),
        ("(Cos ", "cos({})"),
        ("(Tan ", "tan({})"),
        ("(Arcsin ", "asin({})"),
        ("(Arccos ", "acos({})"),
        ("(Arctan ", "atan({})"),
        ("(Sinh ", "sinh({})"),
        ("(Cosh ", "cosh({})"),
        ("(Tanh ", "tanh({})"),
        ("(Arcsinh ", "asinh({})"),
        ("(Arccosh ", "acosh({})"),
        ("(Arctanh ", "atanh({})"),
        ("(Sqrt ", "sqrt({})"),
        ("(Cbrt ", "cbrt({})"),
        ("(Fabs ", "fabs({})"),
        ("(Erf ", "erf({})"),
        ("(Erfc ", "erfc({})"),
    ] {
        if s.starts_with(prefix) && s.ends_with(')') {
            let inner = s[prefix.len()..s.len() - 1].trim();
            return fmt.replace("{}", &sexp_to_c(inner, base));
        }
    }

    // Base function node — arity-polymorphic. Parse exactly `base.arity()`
    // children out of the s-expression and substitute into c_template's
    // placeholders. Supports both positional `{0}` … `{N-1}` forms and
    // the legacy `{L}` / `{R}` form (binary bases).
    let base_prefix = format!("({} ", base.sexp_tag());
    if s.starts_with(&base_prefix) && s.ends_with(')') {
        let mut rest = s[base_prefix.len()..s.len() - 1].trim();
        let mut children: Vec<String> = Vec::with_capacity(base.arity());
        for _ in 0..base.arity() {
            let split = find_sexp_split(rest).unwrap_or(rest.len());
            children.push(sexp_to_c(rest[..split].trim(), base));
            rest = rest[split..].trim_start();
        }
        let mut tpl = base.c_template().to_string();
        for (i, c) in children.iter().enumerate() {
            tpl = tpl.replace(&format!("{{{i}}}"), c);
        }
        // Legacy binary placeholders for bases that haven't migrated
        // to `{0}` / `{1}` yet.
        if children.len() == 2 {
            tpl = tpl
                .replace("{L}", &children[0])
                .replace("{R}", &children[1]);
        }
        return tpl;
    }

    // Binary semantic nodes
    for (prefix, fmt) in [
        ("(Add ", "({L} + {R})"),
        ("(Sub ", "({L} - {R})"),
        ("(Mul ", "({L} * {R})"),
        ("(Div ", "({L} / {R})"),
        ("(Pow ", "pow({L}, {R})"),
        ("(Atan2 ", "atan2({L}, {R})"),
        ("(Fmin ", "fmin({L}, {R})"),
        ("(Fmax ", "fmax({L}, {R})"),
        ("(Copysign ", "copysign({L}, {R})"),
        ("(Remainder ", "remainder({L}, {R})"),
    ] {
        if s.starts_with(prefix) && s.ends_with(')') {
            let inner = &s[prefix.len()..s.len() - 1];
            let split = find_sexp_split(inner).unwrap_or(inner.len());
            let left = sexp_to_c(inner[..split].trim(), base);
            let right = sexp_to_c(inner[split..].trim(), base);
            return fmt.replace("{L}", &left).replace("{R}", &right);
        }
    }

    format!("/* unknown: {s} */ 0.0")
}
