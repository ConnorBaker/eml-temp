//! Extract rewrite rules from Herbie's rules.rkt and emit egglog format.
//!
//! Parses the structured Racket S-expressions in rules.rkt without needing
//! a Racket runtime. Rules have the form:
//!   [rule-name pattern1 pattern2]
//! inside (define-rules category ...) blocks.
//!
//! Usage: cargo run -p extract-rules -- /path/to/herbie/src/core/rules.rkt

use std::collections::HashMap;
use std::env;
use std::fs;

fn op_map() -> HashMap<&'static str, &'static str> {
    [
        ("+", "Add"),
        ("-", "Sub"),
        ("*", "Mul"),
        ("/", "Div"),
        ("neg", "Neg"),
        ("exp", "Exp"),
        ("log", "Log"),
        ("sin", "Sin"),
        ("cos", "Cos"),
        ("tan", "Tan"),
        ("asin", "Arcsin"),
        ("acos", "Arccos"),
        ("atan", "Arctan"),
        ("atan2", "Atan2"),
        ("sinh", "Sinh"),
        ("cosh", "Cosh"),
        ("tanh", "Tanh"),
        ("asinh", "Arcsinh"),
        ("acosh", "Arccosh"),
        ("atanh", "Arctanh"),
        ("sqrt", "Sqrt"),
        ("cbrt", "Cbrt"),
        ("pow", "Pow"),
        ("fabs", "Fabs"),
        ("fmin", "Fmin"),
        ("fmax", "Fmax"),
        ("copysign", "Copysign"),
        ("erf", "Erf"),
        ("erfc", "Erfc"),
        ("expm1", "Expm1"),
        ("log1p", "Log1p"),
        ("exp2", "Exp2"),
        ("log2", "Log2"),
        ("fma", "Fma"),
        ("remainder", "Remainder"),
        ("floor", "Floor"),
        ("ceil", "Ceil"),
        ("round", "Round"),
        ("sound-/", "Sound-Div"),
        ("sound-log", "Sound-Log"),
        ("sound-pow", "Sound-Pow"),
    ]
    .into_iter()
    .collect()
}

/// Translate a Herbie expression to egglog syntax.
fn translate(expr: &str, ops: &HashMap<&str, &str>) -> String {
    let expr = expr.trim();

    // Numeric literals
    if let Ok(n) = expr.parse::<i64>() {
        return format!("(Num {n})");
    }
    // Racket fractions like 1/2, -1/2, 3/4
    if expr.contains('/') && !expr.contains(' ') && !expr.starts_with('(') {
        let parts: Vec<&str> = expr.split('/').collect();
        if parts.len() == 2 {
            if let (Ok(n), Ok(d)) = (parts[0].parse::<i64>(), parts[1].parse::<i64>()) {
                return format!("(Div (Num {n}) (Num {d}))");
            }
        }
        return format!("(Num 0)"); // fallback
    }

    // Variable (bare symbol, lowercase, not a keyword)
    if !expr.starts_with('(') && !expr.contains(' ') {
        return expr.to_string();
    }

    // S-expression: (op args...)
    if expr.starts_with('(') && expr.ends_with(')') {
        let inner = &expr[1..expr.len() - 1];
        let parts = split_sexp_parts(inner);
        if parts.is_empty() {
            return expr.to_string();
        }

        let op = parts[0];
        let mapped = ops
            .get(op)
            .map(|s| s.to_string())
            .unwrap_or_else(|| titlecase(op));
        let args: Vec<String> = parts[1..].iter().map(|a| translate(a, ops)).collect();
        return format!("({} {})", mapped, args.join(" "));
    }

    expr.to_string()
}

fn titlecase(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        None => String::new(),
        Some(f) => f.to_uppercase().to_string() + c.as_str(),
    }
}

/// Split an S-expression's inner content into top-level parts,
/// respecting nested parentheses.
fn split_sexp_parts(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0;
    let mut start = 0;
    let mut in_token = false;
    let bytes = s.as_bytes();

    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' => {
                if !in_token && depth == 0 {
                    start = i;
                }
                depth += 1;
                in_token = true;
            }
            b')' => {
                depth -= 1;
                if depth == 0 {
                    parts.push(s[start..=i].trim());
                    in_token = false;
                }
            }
            b' ' | b'\t' | b'\n' | b'\r' if depth == 0 => {
                if in_token {
                    parts.push(s[start..i].trim());
                    in_token = false;
                }
            }
            _ if depth == 0 && !in_token => {
                start = i;
                in_token = true;
            }
            _ => {}
        }
    }
    if in_token && depth == 0 {
        parts.push(s[start..].trim());
    }
    parts.into_iter().filter(|p| !p.is_empty()).collect()
}

/// Extract rules from a define-rules block.
/// Format: (define-rules category [name lhs rhs] [name lhs rhs] ...)
fn extract_rules(content: &str) -> Vec<(String, String, String, String)> {
    let mut rules = Vec::new();
    let mut i = 0;
    let bytes = content.as_bytes();

    while i < bytes.len() {
        // Find (define-rules
        if let Some(pos) = content[i..].find("(define-rules") {
            let block_start = i + pos;
            // Find the category name
            let after_keyword = block_start + "(define-rules".len();
            let rest = &content[after_keyword..];

            // Skip whitespace to get category
            let rest = rest.trim_start();
            let cat_end = rest
                .find(|c: char| c.is_whitespace() || c == '\n')
                .unwrap_or(rest.len());
            let category = rest[..cat_end].to_string();

            // Find matching close paren for this define-rules block
            let mut depth = 1;
            let mut j = after_keyword;
            // Skip to the opening paren we already consumed
            while j < bytes.len() && bytes[j] != b'(' {
                j += 1;
            }
            // We're at the '(' of (define-rules, go past it
            j = block_start + 1;
            depth = 1;
            j = block_start + "(define-rules".len();

            // Actually, let's find all [name lhs rhs] inside this block
            // Find the first [ after define-rules category
            let block_content_start = block_start + "(define-rules".len() + cat_end + 1;

            // Find the end of the block by counting parens from block_start
            let mut d = 0;
            let mut block_end = block_start;
            for (k, &b) in bytes[block_start..].iter().enumerate() {
                match b {
                    b'(' => d += 1,
                    b')' => {
                        d -= 1;
                        if d == 0 {
                            block_end = block_start + k;
                            break;
                        }
                    }
                    _ => {}
                }
            }

            let block = &content[block_content_start..block_end];

            // Extract [name lhs rhs] entries
            let mut bi = 0;
            let bb = block.as_bytes();
            while bi < bb.len() {
                if bb[bi] == b'[' {
                    // Find matching ]
                    let mut bd = 1;
                    let mut ei = bi + 1;
                    while ei < bb.len() && bd > 0 {
                        match bb[ei] {
                            b'[' => bd += 1,
                            b']' => bd -= 1,
                            _ => {}
                        }
                        ei += 1;
                    }
                    let entry = &block[bi + 1..ei - 1].trim();
                    let parts = split_sexp_parts(entry);
                    if parts.len() >= 3 {
                        let name = parts[0].to_string();
                        let lhs = parts[1].to_string();
                        let rhs = parts[2].to_string();
                        rules.push((category.clone(), name, lhs, rhs));
                    }
                    bi = ei;
                } else {
                    bi += 1;
                }
            }

            i = block_end + 1;
        } else {
            break;
        }
    }
    rules
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let path = args
        .get(1)
        .map(|s| s.as_str())
        .unwrap_or("/home/connorbaker/herbie/src/core/rules.rkt");

    let content = fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("Error reading {path}: {e}");
        std::process::exit(1);
    });

    let ops = op_map();
    let rules = extract_rules(&content);

    println!("; Herbie rewrite rules — auto-extracted");
    println!("; Source: {path}");
    println!("; Total: {} rules", rules.len());
    println!("; Generated by: cargo run -p extract-rules -- {path}");
    println!("; DO NOT EDIT — regenerate from Herbie source.");
    println!();

    let mut current_category = String::new();
    let mut count = 0;
    let mut skipped = 0;

    for (category, name, lhs, rhs) in &rules {
        if category != &current_category {
            println!();
            println!("; ── {category} ──");
            current_category = category.clone();
        }

        let lhs_egg = translate(lhs, &ops);
        let rhs_egg = translate(rhs, &ops);

        // Skip rules with sound-* wrappers (Herbie-specific safety)
        if lhs_egg.contains("Sound-") || rhs_egg.contains("Sound-") {
            skipped += 1;
            continue;
        }

        // Skip rules where LHS or RHS is a bare symbol (not an expression)
        if !lhs_egg.starts_with('(') || !rhs_egg.starts_with('(') {
            skipped += 1;
            continue;
        }

        // Classify: divergent rules (commutativity, associativity) go in
        // a separate ruleset so they can be bounded independently.
        let ruleset = if name.contains("commutative") || name.contains("associate") {
            "explore"
        } else {
            "simplify"
        };

        println!("; {name}");
        println!("(rewrite {lhs_egg} {rhs_egg} :ruleset {ruleset})");
        count += 1;
    }

    eprintln!("Extracted {count} rules, skipped {skipped}");
}
