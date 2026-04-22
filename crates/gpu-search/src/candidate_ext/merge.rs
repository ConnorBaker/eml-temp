//! K-way merge for Candidate-Ext.
//!
//! Consumes N [`crate::candidate_ext::spill::SpillRun`] streams +
//! one in-memory "hot residue" (the last sort+dedup'd contents of
//! the [`crate::candidate_ext::btree::EarlyAggBtree`] at layer end)
//! and produces a single fp-sorted + dedup'd stream of entries.
//!
//! The merge is implemented as a min-heap (`BinaryHeap`) over a
//! `(fp, source_idx)` key. `streaming_frontier.md` §Candidate E notes
//! that at K=17 the merge is the bottleneck at ~2 GB/s
//! single-threaded; a loser-tree would shave ~20-30% at the cost of
//! ~200 lines of code. This implementation sticks with the heap and
//! lets E6 measure whether the bottleneck actually matters.
//!
//! # Dedup across runs
//!
//! Two different spill runs can carry the same fp (early aggregation
//! dedup's within a run but not across runs). The merge emits each
//! distinct fp exactly once; the winner is the
//! lexicographically-first `(d_idx, pair_idx)` among tied fps,
//! matching the in-memory driver's contract.
//!
//! # Interface
//!
//! [`kway_merge`] takes ownership of the [`SpillRun`]s + the hot
//! residue and calls a `FnMut(Entry)` output callback for every
//! unique fp. The caller is responsible for accumulating the output
//! (e.g., streaming into a temp file, or pushing into a `Vec<Entry>`
//! for the driver's arena-build phase).

#![cfg(feature = "candidate-ext")]

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::io;

use super::btree::Entry;
use super::spill::{SpillIter, SpillRun};

/// A single source in the k-way merge — either a streaming iterator
/// over a [`SpillRun`] or a Vec iterator over the hot residue. We
/// wrap both in a common enum so the heap holds one variant per
/// source.
enum Source<'a> {
    /// Reads entries from an open spill file.
    Disk(SpillIter<'a>),
    /// Reads entries from the in-memory hot residue Vec.
    Memory(std::vec::IntoIter<Entry>),
}

impl<'a> Source<'a> {
    fn next(&mut self) -> Option<io::Result<Entry>> {
        match self {
            Source::Disk(iter) => iter.next(),
            Source::Memory(iter) => iter.next().map(Ok),
        }
    }
}

/// Heap-node: minimum by fp, with `source_idx` as tiebreaker so the
/// pop order is deterministic across runs that happen to carry the
/// same fp. Because `BinaryHeap` is a max-heap, we invert the
/// comparison to get min-on-top semantics.
#[derive(Copy, Clone, Debug)]
struct HeapNode {
    entry: Entry,
    source_idx: u32,
}

impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: reverse the natural (fp, source_idx) comparison.
        match other.entry.fp.cmp(&self.entry.fp) {
            Ordering::Equal => other.source_idx.cmp(&self.source_idx),
            ord => ord,
        }
    }
}

impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for HeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapNode {}

/// Consume N on-disk spill runs + one in-memory hot residue and call
/// `out` for each distinct fp, in ascending fp order. Takes the
/// SpillRuns by mutable reference so the caller can still remove
/// the backing files after the merge returns.
///
/// Returns the number of distinct entries emitted.
pub fn kway_merge(
    runs: &mut [SpillRun],
    hot_residue: Vec<Entry>,
    mut out: impl FnMut(Entry),
) -> io::Result<u64> {
    // Build the source iterators. Each SpillRun's iter() borrows
    // mutably from the SpillRun's File handle.
    let mut sources: Vec<Source<'_>> = Vec::with_capacity(runs.len() + 1);
    for run in runs.iter_mut() {
        sources.push(Source::Disk(run.iter()?));
    }
    sources.push(Source::Memory(hot_residue.into_iter()));

    // Seed the heap with one entry per non-empty source.
    let mut heap: BinaryHeap<HeapNode> = BinaryHeap::with_capacity(sources.len());
    for (idx, src) in sources.iter_mut().enumerate() {
        if let Some(result) = src.next() {
            let entry = result?;
            heap.push(HeapNode {
                entry,
                source_idx: idx as u32,
            });
        }
    }

    let mut emitted = 0u64;
    let mut prev_fp: Option<u128> = None;
    while let Some(node) = heap.pop() {
        // Dedup across runs: emit each fp only once (first seen, which
        // — thanks to the stable (fp, source_idx) tiebreaker in
        // HeapNode's Ord — is the run with the lowest source_idx
        // carrying that fp). The "lexicographically first
        // (d_idx, pair_idx) per fp" contract is inherited from the
        // per-run sort+dedup step in btree.rs; we just preserve it.
        if prev_fp != Some(node.entry.fp) {
            out(node.entry);
            emitted += 1;
            prev_fp = Some(node.entry.fp);
        }

        // Advance the source we just popped from.
        let src = &mut sources[node.source_idx as usize];
        if let Some(result) = src.next() {
            let next_entry = result?;
            heap.push(HeapNode {
                entry: next_entry,
                source_idx: node.source_idx,
            });
        }
    }

    Ok(emitted)
}

/// Drain the result of a k-way merge into a Vec. Convenience wrapper
/// for small cases / tests; the production driver uses the
/// closure-based API.
pub fn kway_merge_to_vec(runs: &mut [SpillRun], hot_residue: Vec<Entry>) -> io::Result<Vec<Entry>> {
    let mut out = Vec::new();
    kway_merge(runs, hot_residue, |e| out.push(e))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candidate_ext::btree::EarlyAggBtree;
    use crate::candidate_ext::spill::spill_file_path;
    use std::fs::File;
    use std::io::BufWriter;
    use std::path::PathBuf;

    fn scratch_dir(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "cand_ext_merge_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn make_run(dir: &std::path::Path, k: u32, seq: u32, entries: Vec<Entry>) -> SpillRun {
        let mut tree = EarlyAggBtree::new(1 << 30);
        tree.insert_entries(entries);
        let path = spill_file_path(dir, k, seq);
        {
            let file = File::create(&path).unwrap();
            let mut w = BufWriter::with_capacity(1 << 20, file);
            tree.spill_sorted(&mut w).unwrap();
        }
        SpillRun::open(&path).unwrap()
    }

    #[test]
    fn merge_of_three_runs_is_fully_sorted() {
        let dir = scratch_dir("three");
        let r1 = make_run(
            &dir,
            17,
            0,
            vec![
                Entry::new(10, 0, 0, 0),
                Entry::new(40, 0, 1, 0),
                Entry::new(70, 0, 2, 0),
            ],
        );
        let r2 = make_run(
            &dir,
            17,
            1,
            vec![
                Entry::new(20, 1, 0, 0),
                Entry::new(50, 1, 1, 0),
                Entry::new(80, 1, 2, 0),
            ],
        );
        let r3 = make_run(
            &dir,
            17,
            2,
            vec![
                Entry::new(30, 2, 0, 0),
                Entry::new(60, 2, 1, 0),
                Entry::new(90, 2, 2, 0),
            ],
        );

        let merged = kway_merge_to_vec(&mut [r1, r2, r3], Vec::new()).unwrap();
        let fps: Vec<u128> = merged.iter().map(|e| e.fp).collect();
        assert_eq!(fps, (1..=9).map(|i| (i * 10) as u128).collect::<Vec<_>>());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn merge_dedups_across_runs() {
        let dir = scratch_dir("dedup");
        let r1 = make_run(
            &dir,
            17,
            0,
            vec![Entry::new(100, 0, 0, 0), Entry::new(200, 0, 1, 0)],
        );
        let r2 = make_run(
            &dir,
            17,
            1,
            vec![Entry::new(100, 1, 5, 0), Entry::new(300, 1, 6, 0)],
        );
        let merged = kway_merge_to_vec(&mut [r1, r2], Vec::new()).unwrap();
        let fps: Vec<u128> = merged.iter().map(|e| e.fp).collect();
        assert_eq!(fps, vec![100, 200, 300]);
        // The fp=100 winner is from run 0 (source_idx=0 beats
        // source_idx=1 on the tiebreaker).
        assert_eq!(merged[0].d_idx, 0);
        assert_eq!(merged[0].pair_idx, 0);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn merge_with_hot_residue_only() {
        // No disk runs — the merge should still produce a sorted
        // dedup'd output of just the in-memory residue.
        let hot = vec![
            Entry::new(30, 0, 0, 0),
            Entry::new(10, 0, 1, 0),
            Entry::new(30, 0, 2, 0), // dup (would have been eliminated by sort_and_dedup before draining)
            Entry::new(20, 0, 3, 0),
        ];
        // Drain would normally have dedup'd, but simulate a
        // already-sorted-but-not-dedup'd residue from a partially
        // filled tree. The merge must still dedup.
        let mut hot_sorted = hot;
        hot_sorted.sort_by_key(|e| e.fp);

        let merged = kway_merge_to_vec(&mut [], hot_sorted).unwrap();
        let fps: Vec<u128> = merged.iter().map(|e| e.fp).collect();
        assert_eq!(fps, vec![10, 20, 30]);
    }

    #[test]
    fn merge_empty_runs_and_empty_residue() {
        let merged = kway_merge_to_vec(&mut [], Vec::new()).unwrap();
        assert!(merged.is_empty());
    }

    #[test]
    fn merge_preserves_first_d_idx_per_fp() {
        // Across-run dedup: same fp appears in run 0 (source 0) and
        // run 1 (source 1). Source 0 wins by the tiebreaker.
        let dir = scratch_dir("first");
        let r1 = make_run(&dir, 17, 0, vec![Entry::new(50, 3, 7, 0)]);
        let r2 = make_run(&dir, 17, 1, vec![Entry::new(50, 99, 42, 0)]);
        let merged = kway_merge_to_vec(&mut [r1, r2], Vec::new()).unwrap();
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].d_idx, 3);
        assert_eq!(merged[0].pair_idx, 7);

        std::fs::remove_dir_all(&dir).ok();
    }
}
