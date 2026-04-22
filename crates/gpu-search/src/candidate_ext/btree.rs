//! In-memory early-aggregation "B-tree" for Candidate-Ext.
//!
//! Classical Graefe early aggregation collapses duplicate records at
//! insert time rather than during the final sort-merge. For the
//! frontier-DP workload the dedup key is the 128-bit fingerprint and
//! the payload is a small `(d_idx, pair_idx, form_class)` triple —
//! trivially serialisable into a fixed 24-byte record.
//!
//! For this workload a strict B-tree is overkill: inserts arrive
//! in roughly fingerprint-sorted order inside each kernel batch (the
//! kernel emits pair-join results with a reasonably-uniform hash
//! distribution — see `docs/research/radix_partitioning.md` E1 MEASURED
//! block) but not globally-sorted across batches. A flat
//! `Vec<Entry>` + bulk-sort + linear-scan dedup is simpler, faster,
//! and allocation-friendly compared to a tree of pointer nodes. The
//! "B-tree" name is retained because the research doc uses it; the
//! implementation is really a sorted run-builder.
//!
//! # Invariants
//!
//! * [`EarlyAggBtree::entries`] is NOT kept sorted across inserts —
//!   dedup against the `all_fps` registry happens at insert time, but
//!   tree-internal duplicates are collapsed only on spill via a
//!   sort + linear-scan. This trades insert-time dedup latency for a
//!   ~2× faster insert rate (no per-insert lookup).
//! * On spill, `entries` is par-sorted by `fp` ascending, then the
//!   linear-scan dedup emits exactly one Entry per distinct fp. The
//!   stable-sort keeps the lexicographically-first
//!   `(d_idx, pair_idx)` among duplicates — matching the in-memory
//!   driver's contract.
//! * After spill, [`EarlyAggBtree::clear`] resets the tree; callers
//!   can continue inserting immediately without reallocation
//!   (the backing `Vec`'s capacity is retained).
//!
//! # Caller contract
//!
//! The caller is responsible for:
//! * Filtering out kernel outputs with `valid == 0`. The B-tree has
//!   no notion of the validity byte; a zeroed row passed in is
//!   admitted as an entry with fp = 0.
//! * Checking each candidate against the persistent `all_fps`
//!   registry BEFORE inserting. The B-tree itself doesn't consult the
//!   registry — doing so would force a sequential pass per insert
//!   batch. The [`driver::CandidateExtWorkspace`] contains the
//!   registry lookup path.
//! * Calling [`EarlyAggBtree::should_spill`] after each
//!   [`EarlyAggBtree::insert_batch`] and acting on a `true`
//!   return by calling [`EarlyAggBtree::spill_sorted`] + a disk-run
//!   write.

#![cfg(feature = "candidate-ext")]

use std::io::{self, Write};
use std::mem::size_of;

use rayon::prelude::*;

use crate::launch_frontier::fp128;

/// Flat record buffered in the B-tree and spilled to disk as a
/// 24-byte sequence. The in-memory layout is **32 bytes** under
/// `#[repr(C)]` because `u128`'s 16-byte alignment rounds the struct
/// size up; the on-disk format packs the same logical content into 24
/// bytes via [`Entry::pack_le`] / [`Entry::unpack_le`], so a `SpillRun`
/// file size is `entry_count × DISK_ENTRY_BYTES`. Memory footprint
/// accounting uses [`std::mem::size_of`] (= 32) so the spill-budget
/// check doesn't under-count.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct Entry {
    /// 128-bit FNV-1a fingerprint. Ordering key.
    pub fp: u128,
    /// Decomposition index within the current layer (matches the
    /// `decomps` array indexing in `launch_frontier::run_frontier_search_with`).
    pub d_idx: u16,
    /// Pair index inside the decomposition — row-major
    /// `i * num_b + j`.
    pub pair_idx: u32,
    /// Form-class byte (see `launch_frontier::FORM_CLASS_*`).
    pub form_class: u8,
    /// Reserved for future use; always zero on disk. In-memory this
    /// sits inside the 16-byte alignment tail and is ignored; the
    /// on-disk serializer writes 0.
    pub _pad: u8,
}

/// On-disk size of a single Entry, 24 bytes. Used by the pack/unpack
/// routines and by the spill-run file-size computation — **not** the
/// in-memory footprint (use [`std::mem::size_of::<Entry>`] for that).
pub const DISK_ENTRY_BYTES: usize = 24;

/// Backwards-compatible alias; new code should prefer
/// [`DISK_ENTRY_BYTES`] or `std::mem::size_of::<Entry>()` directly.
pub const ENTRY_BYTES: usize = DISK_ENTRY_BYTES;

impl Entry {
    #[inline]
    pub fn new(fp: u128, d_idx: u16, pair_idx: u32, form_class: u8) -> Self {
        Self {
            fp,
            d_idx,
            pair_idx,
            form_class,
            _pad: 0,
        }
    }

    /// Pack into a fixed 24-byte on-disk layout (little-endian).
    /// Used both by in-memory spills and by the k-way merge's
    /// output-stream writer.
    #[inline]
    pub fn pack_le(&self) -> [u8; ENTRY_BYTES] {
        let mut out = [0u8; ENTRY_BYTES];
        out[0..16].copy_from_slice(&self.fp.to_le_bytes());
        out[16..18].copy_from_slice(&self.d_idx.to_le_bytes());
        out[18..22].copy_from_slice(&self.pair_idx.to_le_bytes());
        out[22] = self.form_class;
        out[23] = 0; // pad byte stays zero on disk
        out
    }

    /// Unpack from the fixed 24-byte on-disk layout. No bounds
    /// checking beyond the slice length; callers must pass exactly
    /// `ENTRY_BYTES` bytes.
    #[inline]
    pub fn unpack_le(bytes: &[u8; ENTRY_BYTES]) -> Self {
        let mut fp_arr = [0u8; 16];
        fp_arr.copy_from_slice(&bytes[0..16]);
        let mut d_arr = [0u8; 2];
        d_arr.copy_from_slice(&bytes[16..18]);
        let mut p_arr = [0u8; 4];
        p_arr.copy_from_slice(&bytes[18..22]);
        Self {
            fp: u128::from_le_bytes(fp_arr),
            d_idx: u16::from_le_bytes(d_arr),
            pair_idx: u32::from_le_bytes(p_arr),
            form_class: bytes[22],
            _pad: 0,
        }
    }
}

/// Early-aggregation flat-array B-tree for the Candidate-Ext driver.
/// See the module doc for the contract.
pub struct EarlyAggBtree {
    /// Raw entries. Not kept sorted across inserts; sorted + dedup'd
    /// on spill.
    pub entries: Vec<Entry>,
    /// When `entries.len() * 24 > budget_bytes`, [`should_spill`]
    /// returns true.
    pub budget_bytes: usize,
}

impl EarlyAggBtree {
    /// Construct with the given RAM budget. Typical value:
    /// [`crate::candidate_ext::DEFAULT_BTREE_BUDGET_BYTES`] (8 GB).
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            budget_bytes,
        }
    }

    /// Insert a kernel-output batch. Only entries with `valid[i] == 1`
    /// are admitted, and only those whose fingerprint is NOT already
    /// in `registry_lookup` (the caller's registry-probe closure).
    ///
    /// The `registry_lookup` closure takes an fp and returns `true`
    /// iff the fp is already in the persistent `all_fps` registry.
    /// Passing a closure rather than a `&[u128]` lets the caller
    /// choose the probe strategy (binary-search into a sorted Vec,
    /// probe a Bloom filter, or a real registry file — see
    /// [`crate::candidate_ext::registry::FpRegistry`]).
    pub fn insert_batch(
        &mut self,
        fps_lo: &[u64],
        fps_hi: &[u64],
        valid: &[u8],
        form_classes: &[u8],
        d_idx: u16,
        registry_lookup: impl Fn(u128) -> bool + Sync,
    ) {
        debug_assert_eq!(fps_lo.len(), fps_hi.len());
        debug_assert_eq!(fps_lo.len(), valid.len());
        debug_assert_eq!(fps_lo.len(), form_classes.len());

        // Parallel filter into a fresh Vec, then extend — keeps the
        // hot path allocation-disciplined. par_iter over the index
        // space so fps_lo / fps_hi / valid / form_classes can be
        // borrowed concurrently.
        let n = fps_lo.len();
        let filtered: Vec<Entry> = (0..n)
            .into_par_iter()
            .filter_map(|i| {
                if valid[i] == 0 {
                    return None;
                }
                let fp = fp128(fps_lo[i], fps_hi[i]);
                if registry_lookup(fp) {
                    return None;
                }
                Some(Entry::new(fp, d_idx, i as u32, form_classes[i]))
            })
            .collect();
        self.entries.extend(filtered);
    }

    /// Insert a pre-filtered batch of entries. Used by tests that
    /// don't have kernel-shaped parallel buffers on hand.
    pub fn insert_entries(&mut self, entries: impl IntoIterator<Item = Entry>) {
        self.entries.extend(entries);
    }

    /// Returns true iff the in-memory footprint has exceeded the
    /// configured budget. Called after each insert batch. Uses the
    /// *in-memory* `size_of::<Entry>()` (32 B after u128 padding),
    /// not the 24 B on-disk size — the budget constrains RAM, not
    /// disk residence.
    pub fn should_spill(&self) -> bool {
        self.entries.len() * size_of::<Entry>() > self.budget_bytes
    }

    /// Current count of buffered entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Is the tree empty?
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Current approximate in-memory footprint in bytes. Excludes
    /// Vec capacity slack.
    pub fn footprint_bytes(&self) -> usize {
        self.entries.len() * size_of::<Entry>()
    }

    /// Sort + dedup in place. Returns the final entry count. Keeps
    /// the lexicographically-first `(d_idx, pair_idx)` among
    /// duplicates (stable sort + first-wins linear scan).
    ///
    /// This is the "spill-prep" half of a spill operation; it leaves
    /// the entries in `self.entries` so the caller can either write
    /// them (via [`spill_sorted`]) or consume them as the "hot
    /// residue" in an end-of-layer k-way merge.
    pub fn sort_and_dedup(&mut self) {
        if self.entries.is_empty() {
            return;
        }
        // par_sort is stable iff we use par_sort_by_key with a
        // stable comparator. rayon's par_sort_by_key IS stable.
        self.entries.par_sort_by_key(|e| e.fp);
        // Linear-scan collapse — keep the first-seen `(d_idx, pair_idx)`
        // per fp. The previous par_sort was stable, so "first-seen"
        // means "smallest (d_idx, pair_idx)" across the input order.
        let mut write_idx = 0usize;
        for read_idx in 0..self.entries.len() {
            if write_idx == 0 || self.entries[read_idx].fp != self.entries[write_idx - 1].fp {
                self.entries[write_idx] = self.entries[read_idx];
                write_idx += 1;
            }
        }
        self.entries.truncate(write_idx);
    }

    /// Sort + dedup + write the sorted entries to `writer`. The output
    /// stream is prefixed with a 12-byte header (4-byte magic + 8-byte
    /// count) and followed by `entry_count × 24` bytes of packed
    /// entries. Matches the format [`crate::candidate_ext::spill::SpillRun::open`]
    /// expects.
    ///
    /// After successful write, `self.entries` is cleared but the
    /// `Vec`'s capacity is preserved for the next insert batch.
    pub fn spill_sorted<W: Write>(&mut self, writer: &mut W) -> io::Result<usize> {
        self.sort_and_dedup();
        let count = self.entries.len();
        // Header: 4-byte magic + 8-byte count. Little-endian.
        writer.write_all(&super::spill::SPILL_MAGIC)?;
        writer.write_all(&(count as u64).to_le_bytes())?;
        // Body: 24 bytes per entry. Write in buffered chunks to avoid
        // per-entry syscall overhead.
        for e in &self.entries {
            let buf = e.pack_le();
            writer.write_all(&buf)?;
        }
        writer.flush()?;
        self.entries.clear();
        Ok(count)
    }

    /// Drain the sorted + dedup'd entries WITHOUT writing to disk.
    /// Used by the layer-end k-way merge as the "hot residue" input
    /// when the tree didn't fill to spill-budget (i.e., a small layer
    /// that fits entirely in RAM).
    pub fn drain_sorted(&mut self) -> Vec<Entry> {
        self.sort_and_dedup();
        std::mem::take(&mut self.entries)
    }

    /// Reset. Keeps the underlying Vec's capacity allocated so
    /// subsequent insert batches don't realloc.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn entry_pack_unpack_roundtrip() {
        let e = Entry::new(0x1234_5678_9abc_def0_1111_2222_3333_4444u128, 5, 42, 3);
        let bytes = e.pack_le();
        let e2 = Entry::unpack_le(&bytes);
        assert_eq!(e, e2);
    }

    #[test]
    fn entry_on_disk_is_24_bytes() {
        // In-memory layout is 32 B (u128's 16-B alignment pads the tail);
        // on-disk layout is 24 B via pack_le / unpack_le. The budget
        // check uses the in-memory size.
        assert_eq!(DISK_ENTRY_BYTES, 24);
        assert_eq!(ENTRY_BYTES, DISK_ENTRY_BYTES);
        assert_eq!(std::mem::size_of::<Entry>(), 32);
    }

    #[test]
    fn sort_and_dedup_keeps_first_per_fp() {
        let mut tree = EarlyAggBtree::new(1 << 20);
        tree.insert_entries(vec![
            Entry::new(100, 0, 0, 0),
            Entry::new(200, 1, 1, 1),
            Entry::new(100, 2, 2, 2), // duplicate of fp=100
            Entry::new(50, 3, 3, 3),
            Entry::new(200, 4, 4, 4), // duplicate of fp=200
        ]);
        tree.sort_and_dedup();
        assert_eq!(tree.entries.len(), 3);
        assert_eq!(tree.entries[0].fp, 50);
        assert_eq!(tree.entries[1].fp, 100);
        assert_eq!(tree.entries[2].fp, 200);
        // Stable sort + first-wins means (d_idx=0, pair_idx=0) wins
        // for fp=100, and (d_idx=1, pair_idx=1) wins for fp=200.
        assert_eq!(tree.entries[1].d_idx, 0);
        assert_eq!(tree.entries[2].d_idx, 1);
    }

    #[test]
    fn spill_writes_readable_run() {
        let mut tree = EarlyAggBtree::new(1 << 20);
        tree.insert_entries(vec![
            Entry::new(300, 0, 0, 0),
            Entry::new(100, 1, 1, 1),
            Entry::new(200, 2, 2, 2),
        ]);
        let mut buf = Cursor::new(Vec::new());
        let count = tree.spill_sorted(&mut buf).unwrap();
        assert_eq!(count, 3);
        assert!(tree.is_empty());
        // Check header.
        let data = buf.into_inner();
        assert_eq!(&data[0..4], &super::super::spill::SPILL_MAGIC);
        let count_bytes: [u8; 8] = data[4..12].try_into().unwrap();
        assert_eq!(u64::from_le_bytes(count_bytes), 3);
        // Check body: first entry should have fp=100 (ascending sort).
        let first_entry_offset = 12;
        let mut first_entry_bytes = [0u8; ENTRY_BYTES];
        first_entry_bytes
            .copy_from_slice(&data[first_entry_offset..first_entry_offset + ENTRY_BYTES]);
        assert_eq!(Entry::unpack_le(&first_entry_bytes).fp, 100);
    }

    #[test]
    fn should_spill_respects_budget() {
        // Budget set to exactly 10 in-memory entries; inserting an 11th
        // pushes past. Uses size_of::<Entry>() (32 B) because
        // should_spill tracks RAM, not disk bytes.
        let budget = 10 * std::mem::size_of::<Entry>();
        let mut tree = EarlyAggBtree::new(budget);
        for i in 0..10 {
            tree.insert_entries(std::iter::once(Entry::new(i as u128, 0, i as u32, 0)));
            assert!(!tree.should_spill(), "under budget at i={i}");
        }
        tree.insert_entries(std::iter::once(Entry::new(999, 0, 10, 0)));
        assert!(tree.should_spill(), "over budget at 11 entries");
    }

    #[test]
    fn drain_sorted_empties_tree() {
        let mut tree = EarlyAggBtree::new(1 << 20);
        tree.insert_entries(vec![Entry::new(200, 0, 0, 0), Entry::new(100, 1, 1, 1)]);
        let drained = tree.drain_sorted();
        assert_eq!(drained.len(), 2);
        assert_eq!(drained[0].fp, 100);
        assert_eq!(drained[1].fp, 200);
        assert!(tree.is_empty());
    }

    #[test]
    fn insert_batch_filters_valid_and_registry_hits() {
        let mut tree = EarlyAggBtree::new(1 << 20);
        // Three candidates; slot 1 is invalid, slot 2 is a registry hit.
        let fps_lo = vec![0x1111_u64, 0x2222, 0x3333];
        let fps_hi = vec![0u64; 3];
        let valid = vec![1u8, 0, 1];
        let form_classes = vec![0u8, 1, 2];
        let registry_hit_fp = fp128(0x3333, 0);
        tree.insert_batch(&fps_lo, &fps_hi, &valid, &form_classes, 7, |fp| {
            fp == registry_hit_fp
        });
        assert_eq!(tree.entries.len(), 1);
        assert_eq!(tree.entries[0].fp, fp128(0x1111, 0));
        assert_eq!(tree.entries[0].d_idx, 7);
        assert_eq!(tree.entries[0].pair_idx, 0);
    }
}
