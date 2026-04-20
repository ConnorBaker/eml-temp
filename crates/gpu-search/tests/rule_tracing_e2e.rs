//! End-to-end test for the rule-tracing pipeline.
//!
//! Builds `tree-search` with `--features rule-tracing` at test time,
//! runs a `search 3 mul --gpu` invocation, captures stdout (CUDA
//! device printf routes there), and asserts the `parse_rule_firings`
//! helper returns a non-empty count map with recognizable EML rule
//! names.
//!
//! Skip conditions (test exits cleanly without failing):
//!   * `cargo` binary not resolvable on PATH
//!   * GPU probe (`nvidia-smi`) fails
//!   * `tree-search` build fails (e.g., CUDA not present — in that case
//!     the build would fail anyway; the test reports a helpful message)
//!
//! The test itself invokes `cargo build --features rule-tracing`
//! into an isolated `target/rule-tracing-e2e/` directory, which
//! costs a full release rebuild on first run (~minutes) and a cold
//! incremental build on every rerun — too expensive for every
//! `cargo test`. Marked `#[ignore]`; opt in with
//! `cargo test -p gpu-search -- --ignored rule_tracing_e2e`.

use std::path::PathBuf;
use std::process::Command;

use gpu_search::rule_tracing;

fn workspace_root() -> PathBuf {
    // CARGO_MANIFEST_DIR = <ws>/crates/gpu-search; workspace root is two
    // parents up.
    let here = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    here.parent()
        .and_then(|p| p.parent())
        .expect("CARGO_MANIFEST_DIR has no grandparent")
        .to_path_buf()
}

/// Separate target dir for the rule-tracing build. Keeps the
/// canonical `target/release/tree-search` unpolluted; any other
/// code path (benchmarks, `tree-search` invocations from shell,
/// subsequent test runs) sees the non-tracing build and runs at
/// normal speed. A shared target dir meant the tracing binary
/// persisted past this test and slowed every downstream GPU run
/// by 3-4 orders of magnitude — see CLAUDE.md's "Test-artifact
/// pollution" section.
fn tracing_target_dir(ws: &std::path::Path) -> PathBuf {
    ws.join("target/rule-tracing-e2e")
}

fn tree_search_binary(ws: &std::path::Path) -> PathBuf {
    tracing_target_dir(ws).join("release/tree-search")
}

fn cargo_available() -> bool {
    Command::new("cargo")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn gpu_available() -> bool {
    Command::new("nvidia-smi")
        .arg("--query-gpu=name")
        .arg("--format=csv,noheader")
        .output()
        .map(|o| o.status.success() && !o.stdout.is_empty())
        .unwrap_or(false)
}

fn build_tree_search_with_tracing(ws: &std::path::Path) -> Result<(), String> {
    let target_dir = tracing_target_dir(ws);
    let status = Command::new("cargo")
        .current_dir(ws)
        .args([
            "build",
            "--release",
            "-p",
            "tree-search",
            "--features",
            "rule-tracing",
            "--target-dir",
        ])
        .arg(&target_dir)
        .status()
        .map_err(|e| format!("failed to spawn cargo: {e}"))?;
    if !status.success() {
        return Err(format!(
            "cargo build failed (exit status: {:?})",
            status.code()
        ));
    }
    Ok(())
}

#[test]
#[ignore = "rebuilds tree-search with --features rule-tracing; run with --ignored"]
fn captures_rule_firings_for_mul_k3() {
    if !cargo_available() {
        eprintln!(
            "rule_tracing_e2e: cargo not on PATH — skipping. This test \
             needs to rebuild tree-search with --features rule-tracing."
        );
        return;
    }
    if !gpu_available() {
        eprintln!(
            "rule_tracing_e2e: nvidia-smi failed or no GPU detected — \
             skipping. This test needs a CUDA-capable GPU."
        );
        return;
    }

    let ws = workspace_root();

    if let Err(e) = build_tree_search_with_tracing(&ws) {
        panic!(
            "rule_tracing_e2e: failed to build tree-search with rule-tracing: \
             {e}. The test runs under `nix develop .#cuda` which supplies nvcc."
        );
    }

    let bin = tree_search_binary(&ws);
    assert!(
        bin.exists(),
        "tree-search binary missing at {} after successful build",
        bin.display()
    );

    let out = Command::new(&bin)
        .args(["search", "3", "mul", "--base", "eml", "--gpu"])
        .output()
        .expect("tree-search failed to execute");

    // CUDA device printfs route to the host process's stdout (per the
    // CUDA runtime). Parse stdout, not stderr.
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let counts = rule_tracing::parse_rule_firings(&stdout);

    assert!(
        out.status.success(),
        "tree-search exited non-zero (status: {:?}).\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        &stdout[..stdout.len().min(1000)],
        &stderr[..stderr.len().min(1000)]
    );

    assert!(
        !counts.is_empty(),
        "no rule firings captured; the rule-tracing feature should have \
         emitted `rule fired: <name>` lines on stdout. stdout preview:\n{}",
        &stdout[..stdout.len().min(500)]
    );

    // K=3 mul searches over the EML base enumerate trees using
    // `eml(x, y) = exp(x) - ln(y)`, so Mul itself is rarely touched
    // at K=3 — the hot rules are the sub/ln/exp special-values
    // evaluated at the bytecode leaves. Any recognizable EML rule
    // name is sufficient evidence the tracing pipeline is working.
    let known_prefixes = ["mul_", "sub_", "add_", "ln_", "exp_", "recip_"];
    let fired: Vec<_> = counts
        .keys()
        .filter(|name| known_prefixes.iter().any(|p| name.starts_with(p)))
        .collect();
    assert!(
        !fired.is_empty(),
        "expected at least one rule with an EML prefix ({:?}) to fire; \
         got rules: {:?}",
        known_prefixes,
        rule_tracing::sorted_by_count(&counts)
    );
}
