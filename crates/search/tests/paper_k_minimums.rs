//! Paper K-minimum verification test.
//!
//! For each target function, run `tree-search search <K> <target>`
//! and assert the search finds at least one K-minimal tree at the
//! expected K value. External truth, not hit-count stability.
//!
//! The expected Ks below come from `/home/connorbaker/eml-temp/CLAUDE.md`
//! §"Key K results (extended-real, positive real inputs)" — the `K`
//! column (this project's current best). A regression that pushes any
//! K-min above the expected value fails this test; an improvement
//! (K-min drops) would pass but should prompt a CLAUDE.md update.
//!
//! This test is `#[ignore]` by default because it runs the full search
//! binary (seconds per target × 8 targets = ~1 min). Enable with:
//!   cargo test -p tree-search --test paper_k_minimums -- --ignored

use std::path::PathBuf;
use std::process::Command;

fn tree_search_binary() -> PathBuf {
    // Resolve the tree-search binary relative to the workspace root.
    for candidate in &[
        "target/release/tree-search",
        "../../target/release/tree-search",
        "../target/release/tree-search",
    ] {
        let p = PathBuf::from(candidate);
        if p.exists() {
            return p;
        }
    }
    panic!(
        "tree-search binary not found; run `cargo build --release \
         -p tree-search` before invoking this test"
    );
}

/// (target, paper_k) — the K-min this project claims for each target.
const EXPECTED: &[(&str, u32)] = &[
    ("exp", 3),
    ("ln", 7),
    ("neg", 5),
    ("recip", 5),
    ("sub", 11),
    ("add", 15),
    ("mul", 17),
    ("div", 17),
];

#[test]
#[ignore]
fn paper_k_minimums_hold() {
    let bin = tree_search_binary();
    let mut failures = Vec::new();

    for (target, k) in EXPECTED {
        let out = Command::new(&bin)
            .args(["search", &k.to_string(), target, "--base", "eml"])
            .output()
            .unwrap_or_else(|e| panic!("tree-search {target} K={k} failed: {e}"));

        if !out.status.success() {
            failures.push(format!("{target} K<={k}: exit {:?}", out.status.code()));
            continue;
        }

        // CSV output format: "<K>,<sexp>" per line.
        let stdout = String::from_utf8_lossy(&out.stdout);
        let hit_count = stdout.lines().filter(|l| !l.trim().is_empty()).count();

        if hit_count == 0 {
            failures.push(format!(
                "{target} K<={k}: 0 hits (regression — paper K unreachable)"
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "paper K-minimum regressions:\n  {}",
        failures.join("\n  ")
    );
}
