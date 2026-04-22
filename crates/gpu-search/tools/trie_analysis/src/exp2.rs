//! Experiment 2 — trie node count vs flat arena.
//!
//! Defined in `docs/research/witness_arena_streaming.md` §7 Exp 2. For
//! each target K we build a shared-suffix trie cumulatively over layers
//! 1, 3, 5, …, K, reporting:
//!
//! - Total unique subtree count per K.
//! - Per-layer shared-subtree count: at each layer, how many of the
//!   subtrees observed were already interned from strictly lower layers.
//! - Trie storage under Candidate B's committed layout
//!   (12 B/node byte-packed, 16 B/node aligned).
//! - Arena-vs-trie ratio per K.

use anyhow::Result;
use rustc_hash::FxHashMap;

use crate::dump_reader::{LayerDump, find_layer, read_arena_fully, stream_arena};
use crate::trie::{
    BYTES_PER_NODE_ALIGNED, BYTES_PER_NODE_PACKED, compute_subtree_sizes, intern_subtrees,
    is_leaf_byte, storage_bytes,
};

/// Per-K summary emitted by `analyze`.
pub struct Exp2Row {
    pub k: u32,
    pub num_forms: u64,
    pub arena_bytes: u64,
    /// Cumulative unique subtrees (across all layers ≤ k).
    pub unique_subtrees: u64,
    /// Number of unique leaf subtrees (size == 1) observed so far.
    /// Bounded by `MAX_LEAF_BYTE + 1 = 4`.
    pub leaves_present: u64,
    /// Subtrees seen at layer `k` that were already interned from
    /// strictly lower layers.
    pub shared_at_this_layer: u64,
    pub total_subtrees_this_layer: u64,
    pub trie_bytes_packed: u64,
    pub trie_bytes_aligned: u64,
    /// arena_bytes / trie_bytes_packed — higher means the trie compresses more.
    pub arena_over_trie_packed: f64,
}

impl Exp2Row {
    pub fn sharing_rate(&self) -> f64 {
        if self.total_subtrees_this_layer == 0 {
            0.0
        } else {
            self.shared_at_this_layer as f64 / self.total_subtrees_this_layer as f64
        }
    }
}

/// Runs Exp 2 over a cumulative set of K values. The trie is built once
/// and carried across layers — at every K in `ks` (which must be a
/// sorted subset of the odd layers present in `dump_dir`), a row is
/// emitted with cumulative stats.
///
/// All odd layers from 1 to `max(ks)` are walked; `ks` controls which
/// of them produce report rows. Layers whose arena exceeds 256 MiB are
/// streamed from disk chunk-by-chunk; smaller layers are eagerly
/// read into memory for speed.
pub fn analyze(dump_dir: &std::path::Path, ks: &[u32]) -> Result<Vec<Exp2Row>> {
    let max_k = *ks.iter().max().expect("at least one K");
    assert!(max_k >= 1 && max_k % 2 == 1, "max_k must be odd ≥ 1");

    let mut trie: FxHashMap<Vec<u8>, u64> = FxHashMap::default();
    let mut next_id: u64 = 0;
    let mut sizes_buf: Vec<u32> = Vec::new();

    let report_set: std::collections::HashSet<u32> = ks.iter().copied().collect();
    let mut rows = Vec::with_capacity(ks.len());

    for k in (1..=max_k).step_by(2) {
        let dump = find_layer(dump_dir, k)?;
        let unique_before = trie.len() as u64;
        let (total_this, new_this) = process_layer(&dump, &mut trie, &mut next_id, &mut sizes_buf)?;
        let unique_after = trie.len() as u64;
        debug_assert_eq!(unique_after - unique_before, new_this);
        let shared_this = total_this - new_this;

        if !report_set.contains(&k) {
            continue;
        }

        let leaves_present = trie
            .keys()
            .filter(|k| k.len() == 1 && is_leaf_byte(k[0]))
            .count() as u64;
        let trie_bytes_packed = storage_bytes(unique_after, leaves_present, BYTES_PER_NODE_PACKED);
        let trie_bytes_aligned =
            storage_bytes(unique_after, leaves_present, BYTES_PER_NODE_ALIGNED);
        let arena_bytes = dump.arena_bytes();
        let arena_over_trie_packed = if trie_bytes_packed == 0 {
            0.0
        } else {
            arena_bytes as f64 / trie_bytes_packed as f64
        };

        rows.push(Exp2Row {
            k,
            num_forms: dump.num_forms,
            arena_bytes,
            unique_subtrees: unique_after,
            leaves_present,
            shared_at_this_layer: shared_this,
            total_subtrees_this_layer: total_this,
            trie_bytes_packed,
            trie_bytes_aligned,
            arena_over_trie_packed,
        });
    }

    Ok(rows)
}

/// Processes one layer into the running trie. Returns
/// `(total_subtrees_seen, newly_interned)` — `total` equals
/// `num_forms * stride` because every byte position is the root of a
/// subtree; `newly_interned` is whatever the trie didn't already have.
fn process_layer(
    dump: &LayerDump,
    trie: &mut FxHashMap<Vec<u8>, u64>,
    next_id: &mut u64,
    sizes_buf: &mut Vec<u32>,
) -> Result<(u64, u64)> {
    let mut total = 0u64;
    let mut new = 0u64;
    // Stream when the arena exceeds 256 MiB; otherwise eager-read.
    let stream = dump.arena_bytes() > 256 * 1024 * 1024;
    let stride = dump.stride as usize;
    if stream {
        stream_arena(dump, |witness| {
            // compute_subtree_sizes handles every stride ≥ 1 uniformly.
            compute_subtree_sizes(witness, sizes_buf);
            let (t, n) = intern_subtrees(witness, sizes_buf, trie, next_id, true);
            total += t as u64;
            new += n as u64;
            Ok(())
        })?;
    } else {
        let buf = read_arena_fully(dump)?;
        for witness in buf.chunks_exact(stride) {
            compute_subtree_sizes(witness, sizes_buf);
            let (t, n) = intern_subtrees(witness, sizes_buf, trie, next_id, true);
            total += t as u64;
            new += n as u64;
        }
    }

    Ok((total, new))
}

pub fn print_report(rows: &[Exp2Row]) {
    println!("== Exp 2 — trie node count ==");
    for row in rows {
        let arena_kb = row.arena_bytes as f64 / 1024.0;
        let trie_kb_packed = row.trie_bytes_packed as f64 / 1024.0;
        let trie_kb_aligned = row.trie_bytes_aligned as f64 / 1024.0;
        println!(
            "K={k:2}: |R_k| = {nf}, unique_subtrees = {us}, sharing_rate = {sr:.3}",
            k = row.k,
            nf = row.num_forms,
            us = row.unique_subtrees,
            sr = row.sharing_rate()
        );
        println!(
            "      arena = {arena_kb:.1} KB, trie (12 B/node) = {trie_kb_packed:.1} KB, \
             trie (16 B/node) = {trie_kb_aligned:.1} KB, arena/trie_packed = {ratio:.2}x",
            ratio = row.arena_over_trie_packed
        );
    }
}
