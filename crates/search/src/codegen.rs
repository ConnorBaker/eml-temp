//! C code generation from S-expressions.
//!
//! Converts egglog-style S-expressions to C code. The base function's
//! S-expression tag and C template are configurable.

use expr_dag::Base;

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
    for leaf in base.leaves() {
        if s == leaf.sexp {
            return leaf.c_expr.to_string();
        }
    }
    // Additional common leaves not in the base's leaf set
    if s == "(PosInf)" {
        return "(INFINITY)".to_string();
    }

    // Unary semantic nodes
    for (prefix, fmt) in [
        ("(Exp ", "exp({})"),
        ("(Log ", "log({})"),
        ("(Neg ", "(-{})"),
        ("(Inv ", "(1.0 / {})"),
        ("(Half ", "({} / 2.0)"),
    ] {
        if s.starts_with(prefix) && s.ends_with(')') {
            let inner = s[prefix.len()..s.len() - 1].trim();
            return fmt.replace("{}", &sexp_to_c(inner, base));
        }
    }

    // Base function node
    let base_prefix = format!("({} ", base.sexp_tag());
    if s.starts_with(&base_prefix) && s.ends_with(')') {
        let inner = &s[base_prefix.len()..s.len() - 1];
        let split = find_sexp_split(inner).unwrap_or(inner.len());
        let left = sexp_to_c(inner[..split].trim(), base);
        let right = sexp_to_c(inner[split..].trim(), base);
        return base
            .c_template()
            .replace("{L}", &left)
            .replace("{R}", &right);
    }

    // Other binary semantic nodes
    for (prefix, fmt) in [
        ("(Add ", "({L} + {R})"),
        ("(Sub ", "({L} - {R})"),
        ("(Mul ", "({L} * {R})"),
        ("(Div ", "({L} / {R})"),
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
