//! `basis-design` subcommand — verify a candidate basis's coverage of
//! a target operation set using egglog saturation (Implementation 2).
//!
//! The tool consumes a target list (JSON), a base name, and an
//! optional "prefer basis" flag; runs the legacy/custom egglog
//! schedule against each target's defining equation with explicitly
//! supplied rules loaded via `egglog_runner::assemble_preamble`; and reports per-target
//! coverage as one of:
//!
//!   * `Covered`         — the extracted form contains only basis
//!                         operators, basis leaves, `Var`, and
//!                         `BigRat` literals. This is a sufficient
//!                         condition under egglog's rule set — not
//!                         a proof of K-minimality in the kernel's
//!                         search algebra.
//!   * `UncoveredProven` — the extraction stabilized with a non-basis
//!                         symbol. Under the passed cost model, the
//!                         e-class's cheapest representative is
//!                         outside the basis alphabet. Note: with a
//!                         non-prefer-basis cost model this may
//!                         misreport "covered" bases as uncovered —
//!                         the e-class could still contain a basis
//!                         form, just not the cheapest one. Use
//!                         `--prefer-basis` to eliminate this
//!                         ambiguity.
//!   * `Error`           — egglog parse or runtime error.
//!
//! The earlier `UncoveredTimeout` variant is removed: the current
//! `egglog_runner::reduce` doesn't surface timeouts separately from
//! other errors, so distinguishing them at this layer was aspirational.
//! If a future runner change adds a Timeout variant, restore the
//! bucket.
//!
//! Output is JSON. A future minimality-delta mode will rerun coverage
//! with each basis operator excluded; scaffolding for that is in the
//! enum but the CLI flag is not yet exposed.

use anyhow::Result;
use expr_dag::Base;
use expr_dag::cost::CostModel;
use expr_dag::egglog_runner;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

// ---------- I/O schemas ----------

#[derive(Deserialize, Debug)]
pub struct TargetsFile {
    pub targets: Vec<Target>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Target {
    pub name: String,
    /// Defining S-expression. For EML, e.g. `(Exp (Var 0))` for `exp`.
    pub defn: String,
}

#[derive(Serialize, Debug)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CoverageResult {
    Covered {
        witness: String,
        witness_size: usize,
    },
    UncoveredProven {
        stabilized_form: String,
    },
    Error {
        message: String,
    },
}

#[derive(Serialize, Debug)]
pub struct CoverageReport {
    pub basis: String,
    pub schema_version: String,
    pub targets: Vec<TargetReport>,
}

#[derive(Serialize, Debug)]
pub struct TargetReport {
    pub name: String,
    #[serde(flatten)]
    pub result: CoverageResult,
}

// ---------- Cost models ----------

/// Build a cost model that makes basis operators cheap (cost 1),
/// universal constructors (`Var`, `BigRat`, basis leaves) cheap
/// (cost 1), and every other constructor expensive (cost 1_000_000).
/// Egglog's extractor then prefers all-basis extractions whenever an
/// e-class contains any.
///
/// Use `--prefer-basis` on the CLI to activate this model instead of
/// the symmetric `uniform` default.
///
/// Limitation: this only nudges EXTRACTION. If egglog's saturation
/// hasn't reached a basis form (e.g., a rule that would lower the
/// target into basis-form hasn't fired within the iteration budget),
/// the extracted form is still the cheapest non-basis form and the
/// tool reports `UncoveredProven`. The user should inspect the
/// extracted witness to distinguish "egglog hasn't reached the basis"
/// from "the basis genuinely can't express the target."
pub fn prefer_basis_cost_model(basis_ops: &[String], basis_leaves: &[String]) -> CostModel {
    let mut model = CostModel::new(/*default=*/ 1_000_000);
    // Universal: any basis that uses `(Var i)` for variables — which
    // matches the EML / Herbie convention and the default reduce
    // pipeline — treats `Var` at cost 1.
    model.set("Var", 1);
    model.set("BigRat", 1);
    // Basis operators and leaves explicitly set to 1.
    for op in basis_ops {
        model.set(op, 1);
    }
    for leaf in basis_leaves {
        model.set(leaf, 1);
    }
    model
}

// ---------- Coverage algorithm ----------

/// Run `egglog_runner::reduce` on `defn`; interpret the extracted
/// form against the `basis_ops` / `basis_leaves` alphabet. Expensive
/// schedules (the phased schedule in the runner) are re-used so we
/// inherit the stability checks the reduce pipeline already ships
/// with.
pub fn coverage(
    base: &dyn Base,
    cost_model: &CostModel,
    rule_files: &[String],
    target: &Target,
    basis_ops: &[String],
    basis_leaves: &[String],
) -> CoverageResult {
    if rule_files.is_empty() {
        return CoverageResult::Error {
            message: "basis-design requires explicit legacy/custom --rules".to_string(),
        };
    }
    let preamble = egglog_runner::assemble_preamble(base, cost_model, rule_files);
    match egglog_runner::reduce(&preamble, &target.defn) {
        Ok(extracted) => {
            let size = ast_size(&extracted);
            if is_expressible_in_basis(&extracted, basis_ops, basis_leaves) {
                CoverageResult::Covered {
                    witness: extracted,
                    witness_size: size,
                }
            } else {
                CoverageResult::UncoveredProven {
                    stabilized_form: extracted,
                }
            }
        }
        Err(msg) => CoverageResult::Error { message: msg },
    }
}

// ---------- S-expression tokenization ----------

/// Simple tokenizer over S-expression text. Emits one token per
/// `Atom` (a head symbol, a numeric literal, or anything between
/// parens / whitespace). The tokenizer is deliberately small — the
/// egglog output is well-formed text we generate, not arbitrary
/// user input.
enum Token<'a> {
    /// A symbol that could be a constructor head or a string payload.
    Symbol(&'a str),
    /// A numeric literal — integer or integer-with-sign. The value
    /// itself isn't inspected by the caller, but retaining the
    /// variant (tagged to keep the match exhaustive) makes the
    /// tokenizer reusable if future logic cares.
    Number,
    /// An opening or closing paren; emitted so callers can track nesting.
    LParen,
    RParen,
}

fn tokenize(sexp: &str) -> Vec<Token<'_>> {
    let mut out = Vec::new();
    let bytes = sexp.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b'(' => {
                out.push(Token::LParen);
                i += 1;
            }
            b')' => {
                out.push(Token::RParen);
                i += 1;
            }
            b' ' | b'\t' | b'\n' | b'\r' => {
                i += 1;
            }
            b'-' | b'+' => {
                // Could be numeric literal sign or a symbol starting
                // with +/- (rare but allowed). Look at next byte to
                // decide.
                let next = bytes.get(i + 1).copied();
                if matches!(next, Some(c) if c.is_ascii_digit()) {
                    let start = i;
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                    let _ = start;
                    out.push(Token::Number);
                } else {
                    let start = i;
                    while i < bytes.len()
                        && !matches!(bytes[i], b'(' | b')' | b' ' | b'\t' | b'\n' | b'\r')
                    {
                        i += 1;
                    }
                    out.push(Token::Symbol(
                        std::str::from_utf8(&bytes[start..i]).unwrap_or(""),
                    ));
                }
            }
            b'0'..=b'9' => {
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                out.push(Token::Number);
            }
            _ => {
                let start = i;
                while i < bytes.len()
                    && !matches!(bytes[i], b'(' | b')' | b' ' | b'\t' | b'\n' | b'\r')
                {
                    i += 1;
                }
                out.push(Token::Symbol(
                    std::str::from_utf8(&bytes[start..i]).unwrap_or(""),
                ));
            }
        }
    }
    out
}

/// Does the extracted S-expression consist only of basis operators,
/// basis leaves, `Var`, and `BigRat`?
///
/// Uses [`tokenize`] and checks every `Symbol` token against the
/// allowed sets. `Number` and paren tokens are trivially allowed.
fn is_expressible_in_basis(sexp: &str, basis_ops: &[String], basis_leaves: &[String]) -> bool {
    const ALLOWED_UNIVERSAL: &[&str] = &["Var", "BigRat"];
    for tok in tokenize(sexp) {
        let name = match tok {
            Token::Symbol(s) => s,
            _ => continue,
        };
        if ALLOWED_UNIVERSAL.contains(&name) {
            continue;
        }
        if basis_ops.iter().any(|op| op == name) {
            continue;
        }
        if basis_leaves.iter().any(|leaf| leaf == name) {
            continue;
        }
        return false;
    }
    true
}

/// AST size = count of paren-opening tokens. A rough proxy for term
/// complexity; used to compare witnesses across runs, not for K
/// estimation (K lives in a different algebra — see module docs).
fn ast_size(sexp: &str) -> usize {
    sexp.bytes().filter(|&b| b == b'(').count()
}

// ---------- CLI entry point ----------

/// Parameters the CLI passes down. Split from the CLI parser so tests
/// can call `cmd_basis_design` directly with synthesized inputs.
pub struct BasisDesignParams<'a> {
    pub base: &'a dyn Base,
    pub cost_model: &'a CostModel,
    pub rule_files: &'a [String],
    pub targets_path: &'a Path,
    pub basis_ops: &'a [String],
    pub basis_leaves: &'a [String],
    pub out_path: Option<&'a Path>,
}

pub fn cmd_basis_design(params: &BasisDesignParams) -> Result<()> {
    let targets_text = fs::read_to_string(params.targets_path)?;
    let targets_file: TargetsFile = serde_json::from_str(&targets_text)
        .map_err(|e| anyhow::anyhow!("parse {}: {e}", params.targets_path.display()))?;

    let mut reports: Vec<TargetReport> = Vec::new();
    for target in &targets_file.targets {
        eprintln!("basis-design: coverage check for {}", target.name);
        let result = coverage(
            params.base,
            params.cost_model,
            params.rule_files,
            target,
            params.basis_ops,
            params.basis_leaves,
        );
        reports.push(TargetReport {
            name: target.name.clone(),
            result,
        });
    }

    let report = CoverageReport {
        basis: params.base.sexp_tag().to_string(),
        schema_version: "1".to_string(),
        targets: reports,
    };

    let json = serde_json::to_string_pretty(&report)?;
    match params.out_path {
        Some(p) => {
            fs::write(p, &json)?;
            eprintln!("basis-design: wrote {}", p.display());
        }
        None => {
            println!("{json}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_expressible_basic() {
        let ops = vec!["EML".to_string()];
        let leaves = vec!["One".to_string(), "NegInf".to_string()];
        assert!(is_expressible_in_basis(
            "(EML (One) (Var 0))",
            &ops,
            &leaves
        ));
        assert!(!is_expressible_in_basis("(Log (Var 0))", &ops, &leaves));
        assert!(!is_expressible_in_basis("(PosInf)", &ops, &leaves));
        assert!(is_expressible_in_basis(
            "(EML (BigRat 1 1) (Var 0))",
            &ops,
            &leaves,
        ));
    }

    #[test]
    fn is_expressible_negative_rat_literal() {
        // Tokenizer must treat `-1` as a Number, not a Symbol; a
        // `(BigRat -1 1)` substring shouldn't introduce the symbol
        // "-1" into the head scan.
        let ops = vec!["EML".to_string()];
        let leaves: Vec<String> = Vec::new();
        assert!(is_expressible_in_basis(
            "(EML (BigRat -1 1) (Var 0))",
            &ops,
            &leaves,
        ));
    }

    #[test]
    fn ast_size_counts_parens() {
        assert_eq!(ast_size("(EML (One) (Var 0))"), 3);
        assert_eq!(ast_size("(Log (Exp (Var 0)))"), 3);
        assert_eq!(ast_size("(Var 0)"), 1);
    }

    #[test]
    fn prefer_basis_cost_model_weights() {
        let ops = vec!["EML".to_string()];
        let leaves = vec!["One".to_string(), "NegInf".to_string()];
        let m = prefer_basis_cost_model(&ops, &leaves);
        assert_eq!(m.cost("EML"), 1);
        assert_eq!(m.cost("One"), 1);
        assert_eq!(m.cost("NegInf"), 1);
        assert_eq!(m.cost("Var"), 1);
        assert_eq!(m.cost("BigRat"), 1);
        // Non-basis constructor — expensive so extraction avoids it.
        assert_eq!(m.cost("Log"), 1_000_000);
        assert_eq!(m.cost("Mul"), 1_000_000);
    }
}
