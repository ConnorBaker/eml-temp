//! Compile-only sanity check for the `trie-analysis` tool's library API.
//!
//! Importing the library modules here catches:
//! - API breakage (a public function disappearing or changing signature).
//! - Cargo-level issues (the tool falling out of the workspace members
//!   list, the lib target being misnamed, etc).
//!
//! The test is `#[ignore]`d so that `cargo test` runs it only when the
//! caller opts in via `--ignored`. There is no runtime behaviour — it
//! only exists to force the compiler to type-check the tool's
//! surface area as part of the gpu-search integration-test build.
//!
//! Run with:
//!   cargo test --release -p gpu-search --test trie_analysis_compile -- --ignored

#[test]
#[ignore = "compile-only; not executed during plain `cargo test`"]
fn trie_analysis_library_api_compiles() {
    // Reference every public entry point the binary uses. Each line is
    // a type- or function-level mention that forces the rustc front-end
    // to resolve the path; no actual work is performed.
    use trie_analysis::dump_reader::{
        LayerDump, default_dump_dir, find_layer, read_arena_fully, stream_arena,
    };
    use trie_analysis::exp2::{Exp2Row, analyze as exp2_analyze, print_report as exp2_print};
    use trie_analysis::exp6::{Exp6Row, analyze as exp6_analyze, print_report as exp6_print};
    use trie_analysis::trie::{
        BYTES_PER_NODE_ALIGNED, BYTES_PER_NODE_PACKED, MAX_LEAF_BYTE, OP_BASIS,
        compute_subtree_sizes, intern_subtrees, is_leaf_byte, is_op_byte, storage_bytes,
        subtree_at, subtree_is_in,
    };

    // Use the items minimally so dead-code lints cannot prune the
    // references on stable rustc.
    let _ = default_dump_dir();
    let _ = BYTES_PER_NODE_ALIGNED + BYTES_PER_NODE_PACKED;
    assert!(is_leaf_byte(MAX_LEAF_BYTE));
    assert!(is_op_byte(OP_BASIS));
    let _ = storage_bytes(0, 0, 0);

    // Ensure the function pointers are sound by forcing named-type
    // bindings. These don't get called — the test stays cheap.
    let _f_find: fn(&std::path::Path, u32) -> anyhow::Result<LayerDump> = find_layer;
    let _f_read: fn(&LayerDump) -> anyhow::Result<Vec<u8>> = read_arena_fully;
    let _f_stream: fn(
        &LayerDump,
        Box<dyn FnMut(&[u8]) -> anyhow::Result<()>>,
    ) -> anyhow::Result<()> = |d, mut cb| stream_arena(d, move |w| cb(w));
    let _f_exp2: fn(&std::path::Path, &[u32]) -> anyhow::Result<Vec<Exp2Row>> = exp2_analyze;
    let _f_exp2p: fn(&[Exp2Row]) = exp2_print;
    let _f_exp6: fn(&std::path::Path, &[u32]) -> anyhow::Result<Vec<Exp6Row>> = exp6_analyze;
    let _f_exp6p: fn(&[Exp6Row]) = exp6_print;

    // Smoke-exercise the pure trie helpers on a synthetic witness.
    // Witness K=5, e.g. `Var0 Var1 OP_BASIS Var0 OP_BASIS` -->
    // `eml(eml(Var0, Var1), Var0)` bytes: [1, 2, 255, 1, 255].
    let witness: &[u8] = &[1u8, 2, 255, 1, 255];
    let mut sizes = Vec::new();
    compute_subtree_sizes(witness, &mut sizes);
    assert_eq!(sizes, vec![1, 1, 3, 1, 5]);
    // The root subtree is the whole witness.
    assert_eq!(subtree_at(witness, &sizes, 4), witness);
    // The inner EML rooted at position 2 spans [0..=2].
    assert_eq!(subtree_at(witness, &sizes, 2), &witness[..=2]);

    let mut trie = rustc_hash::FxHashMap::<Vec<u8>, u64>::default();
    let mut next_id = 0u64;
    let (total, newly) = intern_subtrees(witness, &sizes, &mut trie, &mut next_id, true);
    assert_eq!(total, 5);
    assert_eq!(newly, 4, "unique subtrees: Var0, Var1, eml(V0,V1), whole");
    assert!(subtree_is_in(&trie, &witness[..=2]));
}
