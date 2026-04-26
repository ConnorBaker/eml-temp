//! Disk-backed run-file format + readers for Candidate-Ext.
//!
//! A "spill run" is a single file holding one sorted+dedup'd dump of
//! an [`crate::candidate_ext::btree::EarlyAggBtree`]. Each run is
//! appended at the end of a layer's collection phase and consumed by
//! the k-way merge.
//!
//! # On-disk format
//!
//! ```text
//!   Offset  Size  Field
//!   0       4     magic = b"ESP0" (early-aggregation spill, v0)
//!   4       8     entry_count (u64, little-endian)
//!   12      ...   entry_count × 32 bytes of Entry records (little-endian)
//! ```
//!
//! Entries are sorted by `fp` ascending and are guaranteed unique
//! (within a run) because [`EarlyAggBtree::sort_and_dedup`] collapses
//! duplicates before writing. The k-way merge still has to dedup
//! across runs — two different runs can carry the same fp if the
//! same form was discovered in two different sub-layers before
//! either was spilled.
//!
//! # Reading
//!
//! [`SpillRun`] opens a file and holds a [`std::fs::File`] handle;
//! iteration is via a buffered reader, so the entire run does not
//! need to be resident in RAM. At K=17 a single spill run is at most
//! ~3.2 GB (100M entries × 32 B); at K=19 a single run is capped by
//! the B-tree budget (~8 GB default).
//!
//! # Cleanup
//!
//! [`SpillRun`] does NOT delete the underlying file on drop by
//! default. The driver
//! ([`crate::candidate_ext::driver::run_candidate_ext_search_with`])
//! wraps spill files in its own temp-dir context that is removed in
//! the `Drop` of [`crate::candidate_ext::driver::CandidateExtWorkspace`].

#![cfg(feature = "candidate-ext")]

use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::btree::{ENTRY_BYTES, Entry};

/// 4-byte magic header at the start of each spill run. "ESP0" =
/// "Early-aggregation SPill, version 0". Bumping the version byte is
/// the only backwards-compatibility lever; the driver re-creates
/// spill files from scratch on each run so old files on disk are
/// harmless.
pub const SPILL_MAGIC: [u8; 4] = *b"ESP0";

/// Header size in bytes: 4 (magic) + 8 (count) = 12.
pub const SPILL_HEADER_BYTES: usize = 4 + 8;

/// Default B-tree RAM budget before spilling: 8 GB. At K=17 a full
/// layer's candidates total ~100M × 32 B = ~3.2 GB, so the in-memory
/// tree easily holds the whole layer without spilling. At K=19 with
/// ~10⁹ candidates the budget triggers multiple spills per layer,
/// which is the design's intent. Callers can override via
/// [`crate::candidate_ext::driver::CandidateExtConfig::btree_budget_bytes`].
pub const DEFAULT_BTREE_BUDGET_BYTES: usize = 8usize << 30;

/// Handle to an on-disk spill run. Holds an open file + the cached
/// entry count from the header so callers can size their merge
/// scratch.
#[derive(Debug)]
pub struct SpillRun {
    pub path: PathBuf,
    pub entry_count: u64,
    file: File,
}

impl SpillRun {
    /// Open an existing spill file. Validates the magic header and
    /// caches the entry count.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = OpenOptions::new().read(true).open(&path)?;
        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)?;
        if magic != SPILL_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "spill run {:?}: bad magic {:x?}, expected {:x?}",
                    path, magic, SPILL_MAGIC
                ),
            ));
        }
        let mut count_bytes = [0u8; 8];
        file.read_exact(&mut count_bytes)?;
        let entry_count = u64::from_le_bytes(count_bytes);
        let expected_len = entry_count
            .checked_mul(ENTRY_BYTES as u64)
            .and_then(|body| body.checked_add(SPILL_HEADER_BYTES as u64))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "spill run {:?}: header entry count {entry_count} overflows u64",
                        path
                    ),
                )
            })?;
        let actual_len = file.metadata()?.len();
        if actual_len != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "spill run {:?}: file size {actual_len} does not match header count \
                     {entry_count} × {ENTRY_BYTES} bytes plus {SPILL_HEADER_BYTES}-byte header \
                     ({expected_len})",
                    path
                ),
            ));
        }
        Ok(Self {
            path,
            entry_count,
            file,
        })
    }

    /// Create a read-iterator positioned at the start of the entry
    /// body (after the header). Can be called multiple times — each
    /// call seeks the file back to position 12.
    pub fn iter(&mut self) -> io::Result<SpillIter<'_>> {
        self.file.seek(SeekFrom::Start(SPILL_HEADER_BYTES as u64))?;
        let remaining = self.entry_count;
        // 4 MB read buffer — big enough to amortise syscall overhead,
        // small enough that 512 open runs don't blow out L1/L2.
        let reader = BufReader::with_capacity(4 * 1024 * 1024, &mut self.file);
        Ok(SpillIter {
            reader,
            remaining,
            buf: [0u8; ENTRY_BYTES],
        })
    }

    /// Drop the underlying file from disk. The file must not be open
    /// in any other reader; typically called by the driver during
    /// workspace teardown.
    pub fn remove(self) -> io::Result<()> {
        let path = self.path.clone();
        drop(self.file);
        std::fs::remove_file(path)
    }

    /// Read all entries into a `Vec<Entry>`. Diagnostic / test only —
    /// the production merge path is streaming.
    pub fn read_all(&mut self) -> io::Result<Vec<Entry>> {
        let mut out = Vec::with_capacity(self.entry_count as usize);
        for r in self.iter()? {
            out.push(r?);
        }
        Ok(out)
    }
}

/// Streaming iterator over a [`SpillRun`]'s entries. Yields
/// `io::Result<Entry>` so a short-read / corrupt-run error can
/// propagate.
pub struct SpillIter<'a> {
    reader: BufReader<&'a mut File>,
    remaining: u64,
    buf: [u8; ENTRY_BYTES],
}

impl<'a> Iterator for SpillIter<'a> {
    type Item = io::Result<Entry>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        match self.reader.read_exact(&mut self.buf) {
            Ok(()) => {
                self.remaining -= 1;
                Some(Ok(Entry::unpack_le(&self.buf)))
            }
            Err(e) => {
                // Short read before exhausting the declared entry
                // count is an error. Emit once, then stop.
                self.remaining = 0;
                Some(Err(e))
            }
        }
    }
}

/// Helper: create a fresh spill file path inside `dir`, unique per
/// call. Format: `spill_<layer_k>_<seq>.esp`. The sequence number is
/// supplied by the caller (it's the per-layer run counter, not a
/// global one — the driver resets it per layer for discoverability).
pub fn spill_file_path(dir: &Path, layer_k: u32, seq: u32) -> PathBuf {
    dir.join(format!("spill_{layer_k}_{seq}.esp"))
}

#[cfg(test)]
mod tests {
    use super::super::btree::EarlyAggBtree;
    use super::*;
    use std::fs::File;
    use std::io::BufWriter;

    fn scratch_dir() -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "cand_ext_spill_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn write_then_open_roundtrip() {
        let dir = scratch_dir();
        let mut tree = EarlyAggBtree::new(1 << 20);
        tree.insert_entries(vec![
            Entry::new(300, 0, 0, 0),
            Entry::new(100, 1, 1, 1),
            Entry::new(200, 2, 2, 2),
        ]);

        let path = spill_file_path(&dir, 17, 0);
        {
            let file = File::create(&path).unwrap();
            let mut w = BufWriter::with_capacity(1 << 20, file);
            tree.spill_sorted(&mut w).unwrap();
        }

        let mut run = SpillRun::open(&path).unwrap();
        assert_eq!(run.entry_count, 3);
        let all = run.read_all().unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].fp, 100);
        assert_eq!(all[1].fp, 200);
        assert_eq!(all[2].fp, 300);

        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&dir).ok();
    }

    #[test]
    fn bad_magic_is_an_error() {
        let dir = scratch_dir();
        let path = spill_file_path(&dir, 17, 0);
        std::fs::write(&path, b"XXXX\x00\x00\x00\x00\x00\x00\x00\x00").unwrap();
        let err = SpillRun::open(&path).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&dir).ok();
    }

    #[test]
    fn header_count_must_match_file_size() {
        let dir = scratch_dir();
        let path = spill_file_path(&dir, 17, 0);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&SPILL_MAGIC);
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&[0u8; ENTRY_BYTES - 1]);
        std::fs::write(&path, bytes).unwrap();
        let err = SpillRun::open(&path).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&dir).ok();
    }

    #[test]
    fn iter_returns_all_entries_in_sorted_order() {
        let dir = scratch_dir();
        let mut tree = EarlyAggBtree::new(1 << 20);
        for i in (0..100).rev() {
            tree.insert_entries(std::iter::once(Entry::new(i as u128 * 7, 0, i as u64, 0)));
        }
        let path = spill_file_path(&dir, 17, 0);
        {
            let file = File::create(&path).unwrap();
            let mut w = BufWriter::with_capacity(1 << 20, file);
            tree.spill_sorted(&mut w).unwrap();
        }
        let mut run = SpillRun::open(&path).unwrap();
        let entries: Vec<Entry> = run.iter().unwrap().collect::<io::Result<Vec<_>>>().unwrap();
        assert_eq!(entries.len(), 100);
        for (i, e) in entries.iter().enumerate() {
            assert_eq!(e.fp, (i as u128) * 7);
        }
        std::fs::remove_file(&path).ok();
        std::fs::remove_dir(&dir).ok();
    }
}
