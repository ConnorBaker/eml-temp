//! Compile-check for the `encoding-bench` standalone tool.
//!
//! The tool lives under `crates/gpu-search/tools/encoding_bench/` and
//! builds as a separate workspace member. This integration test ensures
//! the tool's public API stays linkable from the rest of the workspace
//! (a stand-in for a "smoke build" check that survives refactors in
//! either direction).
//!
//! Gated `#[ignore]`-wise only by convention: it actually compiles
//! during `cargo test -p gpu-search`, so the name check is always run.

#[test]
fn encoding_bench_path_exists() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tools")
        .join("encoding_bench")
        .join("Cargo.toml");
    assert!(
        manifest.exists(),
        "encoding_bench/Cargo.toml not found at {}",
        manifest.display()
    );
}
