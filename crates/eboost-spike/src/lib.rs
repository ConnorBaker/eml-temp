//! e-boost spike. See `docs/research/k_minimal_synthesis_strategies.md` §8.4.
//!
//! Two binaries plus shared helpers:
//!
//! - `dump_kernel_egraph` saturates a kernel-vocabulary s-expression
//!   through `expr_dag::egglog_runner::saturate_kernel` and dumps the
//!   resulting e-graph to JSON via the `egraph_serialize` format that
//!   e-boost consumes. The same on-disk format is used by the
//!   `EGRAPH_DUMP_PATH` environment-variable hook in the shipping
//!   `reduce_kernel` flow (host glue lives in this crate; the dag
//!   crate stays free of the `serde_json` runtime dep).
//!
//! - `compare_extraction` loads a JSON e-graph plus an extraction
//!   mapping (one e-class → e-node ID per line) and compares the
//!   chosen representatives against egglog's built-in extractor on
//!   a per-e-class basis. The extraction mapping format mirrors
//!   what e-boost's `extraction_tool` writes (`<class>\t<node>`),
//!   so this binary doubles as a sanity tool for any future
//!   alternative extractor.

use std::path::Path;

pub use expr_dag::egglog_runner::{extract_candidate, saturate_kernel};
pub use expr_dag::kernel_syntax::KernelBasis;

/// Convert a "search-basis" / paper s-expression (e.g. the form in
/// `bases/eml/reductions.csv`) into the kernel-vocabulary s-expression
/// the generated rules operate on. The conversion is the same one
/// `tree-search reduce` uses internally.
pub fn search_to_kernel(sexp: &str, basis: KernelBasis) -> Result<String, String> {
    expr_dag::kernel_syntax::search_sexp_to_kernel(sexp, basis)
}

/// Dump the saturated kernel e-graph for `kernel_sexp` to `out_path`
/// as `egraph-serialize` JSON. Returns the saturated `egglog::EGraph`
/// (caller may follow up with [`extract_candidate`] without redoing
/// the saturation work). The candidate is bound to `$candidate` and
/// is the natural root e-class for downstream extractors.
pub fn dump_kernel_egraph(
    basis: KernelBasis,
    kernel_sexp: &str,
    out_path: &Path,
    include_approximate: bool,
) -> Result<egglog::EGraph, String> {
    let preamble = basis.render_kernel_rules();
    let egraph = saturate_kernel(&preamble, kernel_sexp, include_approximate)?;

    // Locate the `$candidate` let binding so we can populate
    // `SerializeConfig::root_eclasses`. e-boost (and most external
    // extraction tools that consume `egraph_serialize` JSON) require
    // at least one root to drive the extraction; without that, the
    // resulting dump is an unrooted graph and the downstream tool
    // emits nothing.
    let mut config = egglog::SerializeConfig::default();
    if let Some(candidate_func) = egraph.get_function("$candidate") {
        let sort = candidate_func.schema().output.clone();
        if let Some(value) = egraph.lookup_function("$candidate", &[]) {
            config.root_eclasses = vec![(sort, value)];
        }
    }

    let serialized = egraph.serialize(config);
    serialized
        .egraph
        .to_json_file(out_path)
        .map_err(|e| format!("write {}: {e}", out_path.display()))?;

    Ok(egraph)
}

/// Convenience wrapper around [`dump_kernel_egraph`] that also runs
/// egglog's built-in extractor on the saturated e-graph and returns
/// the chosen s-expression. This is the "baseline" answer e-boost
/// is being measured against.
pub fn dump_and_extract(
    basis: KernelBasis,
    kernel_sexp: &str,
    out_path: &Path,
    include_approximate: bool,
) -> Result<(String, egglog::EGraph), String> {
    let mut egraph = dump_kernel_egraph(basis, kernel_sexp, out_path, include_approximate)?;
    let extracted = extract_candidate(&mut egraph)?;
    Ok((extracted, egraph))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Locks the JSON dump in for the K=7 ln canonical form. If
    /// `egraph_serialize` changes shape — or our `saturate_kernel`
    /// changes the e-class layout — this test will fail loudly. The
    /// concrete `root_eclasses` ID is not stable across egglog
    /// versions (it depends on internal sort allocation order), so
    /// we only assert that it's non-empty.
    #[test]
    fn dump_ln_var0_round_trips() {
        let dir = tempdir();
        let path = dir.join("ln_var0.json");
        let (extracted, _eg) = dump_and_extract(
            KernelBasis::from_sexp_tag("EML").unwrap(),
            "(Ln (Var0))",
            &path,
            true,
        )
        .expect("dump+extract");
        assert_eq!(extracted, "(Ln (Var0))");

        let raw = std::fs::read_to_string(&path).expect("read dump");
        let json: serde_json::Value = serde_json::from_str(&raw).expect("valid json");
        let nodes = json
            .get("nodes")
            .and_then(|v| v.as_object())
            .expect("nodes");
        assert!(
            nodes.len() >= 3,
            "dump should have at least the candidate + Ln + Var0 nodes"
        );
        let roots = json
            .get("root_eclasses")
            .and_then(|v| v.as_array())
            .expect("root_eclasses array");
        assert!(
            !roots.is_empty(),
            "root_eclasses must be populated for downstream extractors"
        );
    }

    fn tempdir() -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("eboost-spike-{nanos}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }
}
