//! Persistent fingerprint registry for Candidate-Ext.
//!
//! The registry is a single file (default name `all_fps_sorted.run`)
//! that holds a sorted sequence of 16-byte `u128` fingerprints — no
//! per-entry metadata, no header, just packed little-endian u128s.
//! At K=17 it's ~1.6 GB (100M × 16 B); at K=19 projected ~16 GB; at
//! K=21 projected ~160 GB.
//!
//! # Per-layer update
//!
//! [`FpRegistry::merge_layer`] consumes the layer's fp-sorted
//! dedup'd stream (produced by the k-way merge over spill runs) +
//! the existing registry, and produces:
//! 1. A new registry file `all_fps_sorted.run.new` holding the
//!    union of the old registry + the layer's novel fps, sorted.
//! 2. A per-layer novel-fps file `novel_k<K>.run` holding just the
//!    layer-specific novel fps in sorted order — consumed by the
//!    driver's arena-build phase.
//!
//! The renamed registry is atomic via `rename(2)` on Linux. The
//! driver deletes the old registry file only after the rename
//! succeeds; if the driver crashes mid-rename the next run sees a
//! stale-but-valid registry (potentially missing the in-flight
//! layer's fps) which is safe — the next layer's scan re-discovers
//! the missing fps as "novel" and re-adds them.
//!
//! # Initial seed
//!
//! The registry is seeded with the leaf-layer fps via
//! [`FpRegistry::write_initial`]. For an EML run this is 4 fps
//! (Var(0), Var(1), One, NegInf). Subsequent calls to [`merge_layer`]
//! grow the registry.
//!
//! # Why files over a single in-memory `Vec<u128>`
//!
//! At K=17 the in-memory driver just holds `all_fps: Vec<u128>`
//! (~1.6 GB) and does the layer-merge in RAM. Candidate-Ext does it
//! on disk so the approach scales linearly to K=21+ where the
//! registry exceeds the 94 GB host RAM budget. At K=17 the disk
//! overhead is pure extra cost; the point of E6 is to measure
//! whether that cost is bearable.

#![cfg(feature = "candidate-ext")]

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use super::btree::Entry;

/// Size of one registry entry on disk — a packed u128, 16 bytes.
pub const REGISTRY_ENTRY_BYTES: usize = 16;

/// Persistent fingerprint registry. Owns the path + a cached count
/// so the driver can size its merge scratch.
pub struct FpRegistry {
    path: PathBuf,
    novel_dir: PathBuf,
    entry_count: u64,
}

impl FpRegistry {
    /// Open (or create) a registry file. If the file does not exist
    /// it is treated as empty. If it exists the entry count is
    /// inferred from the file size (`metadata.len() / 16`).
    ///
    /// `novel_dir` is the directory where per-layer `novel_k<K>.run`
    /// files will be written. Typically the same as the parent of
    /// `path`, but kept separate so the driver can spawn a scratch
    /// directory for all Candidate-Ext artifacts.
    pub fn open(path: impl Into<PathBuf>, novel_dir: impl Into<PathBuf>) -> io::Result<Self> {
        let path = path.into();
        let novel_dir = novel_dir.into();
        std::fs::create_dir_all(&novel_dir)?;
        let entry_count = if path.exists() {
            let meta = std::fs::metadata(&path)?;
            let file_size = meta.len();
            if file_size % REGISTRY_ENTRY_BYTES as u64 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("registry file {path:?} size {file_size} is not a multiple of 16"),
                ));
            }
            file_size / REGISTRY_ENTRY_BYTES as u64
        } else {
            0
        };
        Ok(Self {
            path,
            novel_dir,
            entry_count,
        })
    }

    /// Path to the registry file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Current entry count. Read from the file's metadata on open;
    /// updated by [`merge_layer`].
    pub fn entry_count(&self) -> u64 {
        self.entry_count
    }

    /// Byte size on disk.
    pub fn size_bytes(&self) -> u64 {
        self.entry_count * REGISTRY_ENTRY_BYTES as u64
    }

    /// Write an initial sorted `Vec<u128>` as the registry contents.
    /// Overwrites any existing content. Used by the driver to seed
    /// the registry with the leaf layer's fps.
    pub fn write_initial(&mut self, sorted_fps: &[u128]) -> io::Result<()> {
        let file = File::create(&self.path)?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, file);
        for fp in sorted_fps {
            w.write_all(&fp.to_le_bytes())?;
        }
        w.flush()?;
        w.get_ref().sync_all()?;
        self.entry_count = sorted_fps.len() as u64;
        Ok(())
    }

    /// Stream a new layer into the registry. Three things happen:
    /// 1. The layer's fp-sorted dedup'd stream (provided by
    ///    `layer_iter`) is 2-way-merged with the existing registry
    ///    file. Registry-only entries pass through; layer-only
    ///    entries are ALSO written to the novel file; ties (fp in
    ///    both) are written once to the new registry and skipped
    ///    from the novel file.
    /// 2. The new registry is written to `all_fps_sorted.run.new`
    ///    and atomically renamed over the old file.
    /// 3. The novel file `novel_k<K>.run` holds
    ///    `(fp, d_idx, pair_idx, form_class)` tuples for layer-local
    ///    use during arena-build. The Entry is cloned from
    ///    `layer_iter`'s source.
    ///
    /// Returns `(novel_count, novel_file_path)`.
    pub fn merge_layer<I>(&mut self, layer_k: u32, mut layer_iter: I) -> io::Result<(u64, PathBuf)>
    where
        I: Iterator<Item = Entry>,
    {
        let novel_path = self.novel_dir.join(format!("novel_k{layer_k}.run"));
        let new_registry_path = self.path.with_extension("run.new");

        // Open the existing registry for streaming read. The entry count
        // was validated when the registry opened; read exactly that many
        // entries so truncation cannot silently drop known fingerprints.
        let mut registry_reader: Option<BufReader<File>> = if self.entry_count > 0 {
            Some(BufReader::with_capacity(
                4 * 1024 * 1024,
                File::open(&self.path)?,
            ))
        } else {
            None
        };
        let mut registry_remaining = self.entry_count;

        let mut novel_writer =
            BufWriter::with_capacity(4 * 1024 * 1024, File::create(&novel_path)?);
        let mut new_registry_writer =
            BufWriter::with_capacity(8 * 1024 * 1024, File::create(&new_registry_path)?);

        // Streaming 2-way merge.
        let mut cur_registry = read_registry_fp(&mut registry_reader, &mut registry_remaining)?;
        let mut cur_layer = layer_iter.next();
        let mut novel_count: u64 = 0;
        let mut new_registry_count: u64 = 0;

        loop {
            match (cur_registry, cur_layer.as_ref()) {
                (Some(r), Some(l)) => {
                    if r < l.fp {
                        // Registry-only: pass through to new registry.
                        new_registry_writer.write_all(&r.to_le_bytes())?;
                        new_registry_count += 1;
                        cur_registry =
                            read_registry_fp(&mut registry_reader, &mut registry_remaining)?;
                    } else if r > l.fp {
                        // Layer-only (novel): emit to both new registry
                        // AND the novel file.
                        new_registry_writer.write_all(&l.fp.to_le_bytes())?;
                        new_registry_count += 1;
                        novel_writer.write_all(&l.pack_le())?;
                        novel_count += 1;
                        cur_layer = layer_iter.next();
                    } else {
                        // Tie: emit to new registry once, skip from novel.
                        new_registry_writer.write_all(&r.to_le_bytes())?;
                        new_registry_count += 1;
                        cur_registry =
                            read_registry_fp(&mut registry_reader, &mut registry_remaining)?;
                        cur_layer = layer_iter.next();
                    }
                }
                (Some(r), None) => {
                    // Drain the registry.
                    new_registry_writer.write_all(&r.to_le_bytes())?;
                    new_registry_count += 1;
                    cur_registry = read_registry_fp(&mut registry_reader, &mut registry_remaining)?;
                }
                (None, Some(l)) => {
                    new_registry_writer.write_all(&l.fp.to_le_bytes())?;
                    new_registry_count += 1;
                    novel_writer.write_all(&l.pack_le())?;
                    novel_count += 1;
                    cur_layer = layer_iter.next();
                }
                (None, None) => break,
            }
        }

        novel_writer.flush()?;
        novel_writer.get_ref().sync_all()?;
        new_registry_writer.flush()?;
        new_registry_writer.get_ref().sync_all()?;

        // Drop all readers/writers before the rename — on Windows the
        // rename would fail with a file-in-use error; on Linux it's
        // harmless but explicit.
        drop(novel_writer);
        drop(new_registry_writer);
        drop(registry_reader);

        // Atomic rename over the old registry.
        std::fs::rename(&new_registry_path, &self.path)?;
        self.entry_count = new_registry_count;

        Ok((novel_count, novel_path))
    }

    /// Load the entire registry into a `Vec<u128>`. Diagnostic /
    /// small-K only; at K=19+ this will OOM by design. Used by the
    /// set-identity test to diff against the in-memory driver.
    pub fn read_all(&self) -> io::Result<Vec<u128>> {
        let capacity = usize::try_from(self.entry_count).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "registry {:?} contains {} entries, exceeds usize::MAX",
                    self.path, self.entry_count
                ),
            )
        })?;
        let mut out = Vec::with_capacity(capacity);
        if !self.path.exists() {
            if self.entry_count > 0 {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!(
                        "registry {:?} is missing but entry_count is {}",
                        self.path, self.entry_count
                    ),
                ));
            }
            return Ok(out);
        }
        let mut r = BufReader::with_capacity(4 * 1024 * 1024, File::open(&self.path)?);
        let mut buf = [0u8; REGISTRY_ENTRY_BYTES];
        for _ in 0..self.entry_count {
            r.read_exact(&mut buf)?;
            out.push(u128::from_le_bytes(buf));
        }
        Ok(out)
    }

    /// Binary-search the registry for `fp`. Used for per-insert
    /// lookup in the B-tree insert path — NOT the hot path at
    /// K=19+ (the random-access cost would be disastrous). Instead
    /// the driver loads the registry once per layer into a
    /// `Vec<u128>` and passes a closure that binary-searches that
    /// in-memory copy.
    ///
    /// Exposed so tests (and the eventual mmap'd hot path) can
    /// re-use the same semantics.
    pub fn contains(&self, fp: u128) -> io::Result<bool> {
        if self.entry_count == 0 {
            return Ok(false);
        }
        let mut f = File::open(&self.path)?;
        let mut lo: u64 = 0;
        let mut hi: u64 = self.entry_count;
        let mut buf = [0u8; REGISTRY_ENTRY_BYTES];
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            f.seek(SeekFrom::Start(mid * REGISTRY_ENTRY_BYTES as u64))?;
            f.read_exact(&mut buf)?;
            let mid_fp = u128::from_le_bytes(buf);
            match mid_fp.cmp(&fp) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Ok(true),
            }
        }
        Ok(false)
    }
}

fn read_registry_fp(
    reader: &mut Option<BufReader<File>>,
    remaining: &mut u64,
) -> io::Result<Option<u128>> {
    if *remaining == 0 {
        return Ok(None);
    }
    let Some(r) = reader else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "registry has remaining entries but no file reader",
        ));
    };
    let mut buf = [0u8; REGISTRY_ENTRY_BYTES];
    r.read_exact(&mut buf)?;
    *remaining -= 1;
    Ok(Some(u128::from_le_bytes(buf)))
}

/// Read all entries from a `novel_k<K>.run` file into a Vec. Used
/// by the driver's arena-build phase; tests use it to verify merge
/// correctness.
pub fn read_novel_file(path: &Path) -> io::Result<Vec<Entry>> {
    use super::btree::DISK_ENTRY_BYTES;
    let count_u64 = novel_entry_count(path)?;
    let count = usize::try_from(count_u64).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("novel file {path:?} contains {count_u64} entries, exceeds usize::MAX"),
        )
    })?;
    let mut r = BufReader::with_capacity(4 * 1024 * 1024, File::open(path)?);
    let mut out = Vec::with_capacity(count);
    let mut buf = [0u8; DISK_ENTRY_BYTES];
    for _ in 0..count {
        r.read_exact(&mut buf)?;
        out.push(Entry::unpack_le(&buf));
    }
    // Guarantee: the merge writes entries in sorted order. Keep an
    // assertion in debug for cheap insurance; release skips it.
    debug_assert!(out.windows(2).all(|w| w[0].fp <= w[1].fp));
    Ok(out)
}

/// Append the contents of a `novel_k<K>.run` file to a
/// [`crate::candidate_ext::driver::CandidateExtWorkspace`]-managed
/// artifact for cleanup tracking. Stub — the driver manages temp-dir
/// lifetimes via its Drop impl, so this helper is a no-op here.
/// Kept as a function so the "single-responsibility" narrative in
/// the mod.rs doc stays honest.
#[allow(dead_code)]
pub fn track_novel_file(_path: PathBuf) {}

/// Open the novel file as an Entry stream — used by the driver's
/// arena-build phase when the file is too large to read all at once.
pub struct NovelFileReader {
    reader: BufReader<File>,
    remaining: u64,
}

impl NovelFileReader {
    pub fn open(path: &Path) -> io::Result<Self> {
        let count = novel_entry_count(path)?;
        Ok(Self {
            reader: BufReader::with_capacity(4 * 1024 * 1024, File::open(path)?),
            remaining: count,
        })
    }

    pub fn count(&self) -> u64 {
        self.remaining
    }
}

fn novel_entry_count(path: &Path) -> io::Result<u64> {
    use super::btree::DISK_ENTRY_BYTES;
    let len = std::fs::metadata(path)?.len();
    if len % DISK_ENTRY_BYTES as u64 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("novel file {path:?} size {len} is not a multiple of {DISK_ENTRY_BYTES}"),
        ));
    }
    Ok(len / DISK_ENTRY_BYTES as u64)
}

impl Iterator for NovelFileReader {
    type Item = io::Result<Entry>;

    fn next(&mut self) -> Option<Self::Item> {
        use super::btree::DISK_ENTRY_BYTES;
        if self.remaining == 0 {
            return None;
        }
        let mut buf = [0u8; DISK_ENTRY_BYTES];
        match self.reader.read_exact(&mut buf) {
            Ok(()) => {
                self.remaining -= 1;
                Some(Ok(Entry::unpack_le(&buf)))
            }
            Err(e) => {
                self.remaining = 0;
                Some(Err(e))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "cand_ext_registry_{}_{}_{}",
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

    #[test]
    fn write_initial_and_read_all_roundtrip() {
        let dir = scratch_dir("init");
        let path = dir.join("all_fps_sorted.run");
        let mut reg = FpRegistry::open(&path, &dir).unwrap();
        assert_eq!(reg.entry_count(), 0);

        let fps = vec![10u128, 20, 30, 40, 50];
        reg.write_initial(&fps).unwrap();
        assert_eq!(reg.entry_count(), 5);

        let read_back = reg.read_all().unwrap();
        assert_eq!(read_back, fps);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn read_all_errors_on_truncated_registry() {
        let dir = scratch_dir("truncated_registry");
        let path = dir.join("all_fps_sorted.run");
        let mut reg = FpRegistry::open(&path, &dir).unwrap();
        reg.write_initial(&[10u128, 20]).unwrap();
        let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(REGISTRY_ENTRY_BYTES as u64 + 1).unwrap();

        let err = reg.read_all().unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn merge_layer_emits_novel_and_merges_registry() {
        let dir = scratch_dir("merge");
        let path = dir.join("all_fps_sorted.run");
        let mut reg = FpRegistry::open(&path, &dir).unwrap();
        reg.write_initial(&[10u128, 30, 50]).unwrap();

        // Layer emits {20, 30, 60} — 20 and 60 are novel, 30 is in
        // the registry already.
        let layer_entries = vec![
            Entry::new(20, 0, 0, 0),
            Entry::new(30, 1, 1, 1),
            Entry::new(60, 2, 2, 2),
        ];
        let (novel_count, novel_path) = reg.merge_layer(3, layer_entries.into_iter()).unwrap();
        assert_eq!(novel_count, 2);
        assert_eq!(reg.entry_count(), 5); // 3 old + 2 novel

        let merged = reg.read_all().unwrap();
        assert_eq!(merged, vec![10u128, 20, 30, 50, 60]);

        // Novel file holds exactly the new entries, in sorted order.
        let novel_entries = read_novel_file(&novel_path).unwrap();
        assert_eq!(novel_entries.len(), 2);
        assert_eq!(novel_entries[0].fp, 20);
        assert_eq!(novel_entries[1].fp, 60);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn merge_layer_empty_registry_all_novel() {
        let dir = scratch_dir("fresh");
        let path = dir.join("all_fps_sorted.run");
        let mut reg = FpRegistry::open(&path, &dir).unwrap();
        // No write_initial — registry starts empty.
        let (novel_count, novel_path) = reg
            .merge_layer(
                3,
                vec![Entry::new(100, 0, 0, 0), Entry::new(200, 0, 1, 0)].into_iter(),
            )
            .unwrap();
        assert_eq!(novel_count, 2);
        assert_eq!(reg.entry_count(), 2);

        let novel_entries = read_novel_file(&novel_path).unwrap();
        assert_eq!(novel_entries.len(), 2);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn novel_file_size_must_be_entry_aligned() {
        let dir = scratch_dir("bad_novel");
        let path = dir.join("novel_bad.run");
        std::fs::write(
            &path,
            vec![0u8; crate::candidate_ext::btree::DISK_ENTRY_BYTES - 1],
        )
        .unwrap();

        let err = read_novel_file(&path).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        let err = NovelFileReader::open(&path).err().unwrap();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn contains_finds_registry_entries() {
        let dir = scratch_dir("contains");
        let path = dir.join("all_fps_sorted.run");
        let mut reg = FpRegistry::open(&path, &dir).unwrap();
        let fps: Vec<u128> = (0..1000).map(|i| (i as u128) * 13).collect();
        reg.write_initial(&fps).unwrap();

        for fp in &fps {
            assert!(reg.contains(*fp).unwrap(), "should contain {fp}");
        }
        assert!(!reg.contains(7).unwrap());
        assert!(!reg.contains(u128::MAX).unwrap());

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn merge_twice_accumulates_correctly() {
        let dir = scratch_dir("twice");
        let path = dir.join("all_fps_sorted.run");
        let mut reg = FpRegistry::open(&path, &dir).unwrap();
        reg.write_initial(&[10u128]).unwrap();

        reg.merge_layer(3, vec![Entry::new(20, 0, 0, 0)].into_iter())
            .unwrap();
        assert_eq!(reg.read_all().unwrap(), vec![10u128, 20]);

        reg.merge_layer(
            5,
            vec![Entry::new(15, 0, 0, 0), Entry::new(25, 0, 1, 0)].into_iter(),
        )
        .unwrap();
        assert_eq!(reg.read_all().unwrap(), vec![10u128, 15, 20, 25]);

        std::fs::remove_dir_all(&dir).ok();
    }
}
