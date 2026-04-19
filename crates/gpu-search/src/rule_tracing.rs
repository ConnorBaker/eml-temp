//! Rule-tracing parser / aggregator.
//!
//! When the `rule-tracing` Cargo feature is enabled (sets
//! `-DKERNEL_TRACE_RULES` on the CUDA compile), each fired declarative
//! rule emits a device `printf("rule fired: %s\n", Meta::name)`. CUDA
//! device printfs route to the host process's **stdout**. This module
//! parses that stream into a per-Meta-tag tally.
//!
//! Usage (with rule-tracing feature enabled):
//!
//! ```no_run
//! use std::process::Command;
//! use gpu_search::rule_tracing;
//!
//! let out = Command::new("target/release/tree-search")
//!     .args(["search", "3", "mul", "--base", "eml", "--gpu"])
//!     .output()
//!     .unwrap();
//! let stdout = String::from_utf8_lossy(&out.stdout);
//! let counts = rule_tracing::parse_rule_firings(&stdout);
//! for (name, n) in rule_tracing::sorted_by_count(&counts) {
//!     println!("{n:>6}  {name}");
//! }
//! ```
//!
//! When the feature is OFF, the PTX contains no vprintf (see
//! tests/ptx_invariants.rs), so `parse_rule_firings` returns an empty
//! map.

use std::collections::HashMap;

/// Marker prefix emitted by the CUDA kernel's `printf` when a
/// declarative rule fires. Must match the format string in
/// `rewrite/interpret_runtime.cuh`.
const PREFIX: &str = "rule fired: ";

/// Parse a captured output buffer for "rule fired: <name>" lines and
/// return a count per Meta::name tag. Unrelated lines are ignored.
/// Input is usually from `std::process::Output::stdout` (device printf
/// routes there under CUDA) converted via `String::from_utf8_lossy`.
pub fn parse_rule_firings(output: &str) -> HashMap<String, u64> {
    let mut counts = HashMap::new();
    for line in output.lines() {
        if let Some(rest) = line.strip_prefix(PREFIX) {
            *counts.entry(rest.trim().to_string()).or_insert(0) += 1;
        }
    }
    counts
}

/// Sort the parse result for display — highest count first, then by
/// rule name alphabetically for deterministic output across runs.
pub fn sorted_by_count(counts: &HashMap<String, u64>) -> Vec<(&str, u64)> {
    let mut v: Vec<(&str, u64)> = counts.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_single_firing() {
        let input = "rule fired: mul_identity\n";
        let counts = parse_rule_firings(input);
        assert_eq!(counts.get("mul_identity"), Some(&1));
    }

    #[test]
    fn aggregates_multiple_firings() {
        let input = "\
rule fired: mul_identity
rule fired: mul_identity
rule fired: mul_rat_rat
other line that should be ignored
rule fired: sub_self
rule fired: mul_identity
";
        let counts = parse_rule_firings(input);
        assert_eq!(counts.get("mul_identity"), Some(&3));
        assert_eq!(counts.get("mul_rat_rat"), Some(&1));
        assert_eq!(counts.get("sub_self"), Some(&1));
        assert_eq!(counts.len(), 3);
    }

    #[test]
    fn ignores_unrelated_stderr() {
        let input = "launch kernel\nwarning: ...\nrule fired: ln_exp\nHit: foo\n";
        let counts = parse_rule_firings(input);
        assert_eq!(counts.len(), 1);
        assert_eq!(counts.get("ln_exp"), Some(&1));
    }

    #[test]
    fn empty_input_yields_empty_map() {
        let counts = parse_rule_firings("");
        assert!(counts.is_empty());
    }

    #[test]
    fn trims_trailing_whitespace() {
        let input = "rule fired: mul_identity  \nrule fired: mul_identity\t\n";
        let counts = parse_rule_firings(input);
        assert_eq!(counts.get("mul_identity"), Some(&2));
    }

    #[test]
    fn sorted_by_count_descending() {
        let input = "\
rule fired: a
rule fired: b
rule fired: b
rule fired: c
rule fired: c
rule fired: c
";
        let counts = parse_rule_firings(input);
        let sorted = sorted_by_count(&counts);
        assert_eq!(sorted, vec![("c", 3), ("b", 2), ("a", 1)]);
    }
}
