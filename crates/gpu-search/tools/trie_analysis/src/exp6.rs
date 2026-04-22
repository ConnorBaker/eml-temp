//! Experiment 6 — subtree-sharing density.
//!
//! Defined in `docs/research/witness_arena_streaming.md` §7 Exp 6.
//! Extends Exp 2 by measuring how many interior subtrees of forms in
//! R_K match the root of *some* form in R_j for j < K. "Match the
//! root" means: the interior subtree's bytecode equals some lower-layer
//! form's full k-byte witness.
//!
//! For each target K:
//! 1. Build `lower_roots: FxHashSet<Vec<u8>>` containing every full
//!    witness bytes from layers j = 1, 3, …, K-2.
//! 2. Walk every form F in R_K. For each interior (non-root) byte
//!    position `i`, slice out the subtree rooted at `i` and check
//!    whether it belongs to `lower_roots`.
//! 3. Report `covered_by_lower_roots / num_interior_subtrees` plus the
//!    count of "new" interior subtrees (not matching any lower root).
//!
//! A low `new_interior_subtrees` count supports the §4 Candidate B claim
//! that "every subtree is itself a canonical form at some earlier
//! layer" — interior nodes cost nothing beyond the lower-layer roots.

use anyhow::Result;
use rustc_hash::FxHashSet;

use crate::dump_reader::{LayerDump, find_layer, read_arena_fully, stream_arena};
use crate::trie::{compute_subtree_sizes, subtree_at};

pub struct Exp6Row {
    pub k: u32,
    pub num_forms: u64,
    /// Sum over every form F in R_K of F's interior-subtree count.
    /// Each form at layer k contributes exactly `k - 1` interior
    /// positions (every byte except the final root byte).
    pub num_interior_subtrees: u64,
    pub covered_by_lower_roots: u64,
    pub new_interior_subtrees: u64,
}

impl Exp6Row {
    pub fn sharing_rate(&self) -> f64 {
        if self.num_interior_subtrees == 0 {
            0.0
        } else {
            self.covered_by_lower_roots as f64 / self.num_interior_subtrees as f64
        }
    }
}

/// Runs Exp 6 at every target K in `ks`. Independent of Exp 2 —
/// the lower-roots set is rebuilt from scratch each time (so this
/// can be run in isolation).
pub fn analyze(dump_dir: &std::path::Path, ks: &[u32]) -> Result<Vec<Exp6Row>> {
    let mut rows = Vec::with_capacity(ks.len());
    for &k in ks {
        assert!(k >= 3 && k % 2 == 1, "Exp 6 K must be odd ≥ 3");
        let row = analyze_one(dump_dir, k)?;
        rows.push(row);
    }
    Ok(rows)
}

fn analyze_one(dump_dir: &std::path::Path, k: u32) -> Result<Exp6Row> {
    // (1) Collect lower-layer roots j < k.
    let mut lower_roots: FxHashSet<Vec<u8>> = FxHashSet::default();
    for j in (1..k).step_by(2) {
        let dump = find_layer(dump_dir, j)?;
        collect_roots(&dump, &mut lower_roots)?;
    }

    // (2) Walk layer k's forms; count interior subtrees and their coverage.
    let target = find_layer(dump_dir, k)?;
    let num_forms = target.num_forms;
    let mut num_interior: u64 = 0;
    let mut covered: u64 = 0;
    let mut sizes_buf: Vec<u32> = Vec::with_capacity(k as usize);

    let stream = target.arena_bytes() > 256 * 1024 * 1024;
    if stream {
        stream_arena(&target, |witness| {
            let (ni, cv) = scan_interior(witness, &mut sizes_buf, &lower_roots);
            num_interior += ni;
            covered += cv;
            Ok(())
        })?;
    } else {
        let buf = read_arena_fully(&target)?;
        let stride = target.stride as usize;
        for witness in buf.chunks_exact(stride) {
            let (ni, cv) = scan_interior(witness, &mut sizes_buf, &lower_roots);
            num_interior += ni;
            covered += cv;
        }
    }

    Ok(Exp6Row {
        k,
        num_forms,
        num_interior_subtrees: num_interior,
        covered_by_lower_roots: covered,
        new_interior_subtrees: num_interior - covered,
    })
}

/// For a single witness, count interior subtrees and coverage.
/// "Interior" = every byte position except the final (root) byte.
fn scan_interior(
    witness: &[u8],
    sizes_buf: &mut Vec<u32>,
    lower_roots: &FxHashSet<Vec<u8>>,
) -> (u64, u64) {
    compute_subtree_sizes(witness, sizes_buf);
    let root_idx = witness.len() - 1;
    let mut interior = 0u64;
    let mut covered = 0u64;
    for i in 0..root_idx {
        interior += 1;
        let slice = subtree_at(witness, sizes_buf, i);
        if lower_roots.contains(slice) {
            covered += 1;
        }
    }
    (interior, covered)
}

/// Collects every full-witness root slice of layer `dump` into `sink`.
/// This is the inner loop of the lower-roots pre-pass.
fn collect_roots(dump: &LayerDump, sink: &mut FxHashSet<Vec<u8>>) -> Result<()> {
    let stream = dump.arena_bytes() > 256 * 1024 * 1024;
    if stream {
        stream_arena(dump, |witness| {
            sink.insert(witness.to_vec());
            Ok(())
        })?;
    } else {
        let buf = read_arena_fully(dump)?;
        for witness in buf.chunks_exact(dump.stride as usize) {
            sink.insert(witness.to_vec());
        }
    }
    Ok(())
}

pub fn print_report(rows: &[Exp6Row]) {
    println!("== Exp 6 — subtree-sharing density ==");
    for row in rows {
        println!(
            "K={k:2}: covered_by_lower_roots = {cov} / num_interior_subtrees = {tot}, \
             rate = {rate:.3}, new_interior_subtrees = {new}",
            k = row.k,
            cov = row.covered_by_lower_roots,
            tot = row.num_interior_subtrees,
            rate = row.sharing_rate(),
            new = row.new_interior_subtrees,
        );
    }
}
