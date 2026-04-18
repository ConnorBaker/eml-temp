//! End-to-end test for the rule-tracing pipeline.
//!
//! Runs `tree-search search <K> <target> --base eml --gpu` with stderr
//! captured, parses the output via `gpu_search::rule_tracing`, and
//! asserts that known rule names (mul_rat_rat, mul_identity, etc.)
//! appear.
//!
//! `#[ignore]` by default because:
//!   (a) needs a GPU and the CUDA dev shell;
//!   (b) needs the `rule-tracing` Cargo feature enabled at build
//!       time — otherwise device printf is compiled out and stderr
//!       has no "rule fired: ..." lines.
//!
//! Enable with:
//!   cargo build --release -p tree-search --features 'gpu rule-tracing'
//!   cargo test -p gpu-search --test rule_tracing_e2e -- --ignored

use std::process::Command;

use gpu_search::rule_tracing;

fn tree_search_binary() -> String {
    // Resolve relative to the crate root — tests run with CWD at the
    // workspace root or crate root depending on harness.
    for candidate in &[
        "target/release/tree-search",
        "../../target/release/tree-search",
    ] {
        if std::path::Path::new(candidate).exists() {
            return candidate.to_string();
        }
    }
    panic!(
        "tree-search binary not found — run `cargo build --release \
         -p tree-search --features 'gpu rule-tracing'` first"
    );
}

#[test]
#[ignore]
fn captures_rule_firings_for_mul_k3() {
    let bin = tree_search_binary();
    let out = Command::new(&bin)
        .args(["search", "3", "mul", "--base", "eml", "--gpu"])
        .output()
        .expect("tree-search failed to execute");

    // Device printfs go to stderr on CUDA.
    let stderr = String::from_utf8_lossy(&out.stderr);
    let counts = rule_tracing::parse_rule_firings(&stderr);

    assert!(
        !counts.is_empty(),
        "no rule firings captured; was the `rule-tracing` feature \
         enabled at build time? stderr preview:\n{}",
        &stderr[..stderr.len().min(500)]
    );

    // Known rules that fire for small-K mul searches — mul_rat_rat
    // is invoked whenever two Rat operands meet, which happens at
    // the bytecode-evaluation leaves.
    let expected_any = ["mul_rat_rat", "mul_identity", "mul_absorber"];
    let fired: Vec<_> = expected_any
        .iter()
        .filter(|name| counts.contains_key(**name))
        .collect();
    assert!(
        !fired.is_empty(),
        "expected at least one of {:?} to fire; got rules: {:?}",
        expected_any,
        rule_tracing::sorted_by_count(&counts)
    );
}
