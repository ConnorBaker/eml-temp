//! Locates and opens the per-layer artifacts emitted by
//! `crates/gpu-search/tests/dump_k17_frontier.rs`.
//!
//! Expected layout in the dump directory (default `/tmp/eml_k17_dump`):
//!
//! ```text
//! arena_kNN_strideMM.bin   flat |R_k| × stride bytes (stride == k)
//! fps_u128_kNN.bin         sorted u128 fingerprints, parallel to arena
//! form_class_kNN.u8        per-form classification byte (1 byte per form)
//! ```
//!
//! This module's only job is to find the arena file for a given layer
//! (stride is encoded in the filename so we glob for it), and to surface
//! the arena bytes + `num_forms` count. Larger layers (K=17 → 1.55 GB)
//! are handled by returning the opened `File` so callers can stream the
//! bytes themselves.
//!
//! No parsing of witness contents happens here — that lives in `trie.rs`.
//! The reader is deliberately lean so that adding new artifact types
//! (form_class, fingerprints) does not require ripping through multiple
//! files.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};

/// Description of a single on-disk frontier layer.
pub struct LayerDump {
    pub k: u32,
    pub stride: u32,
    pub num_forms: u64,
    pub arena_path: PathBuf,
}

impl LayerDump {
    /// Total arena size in bytes (stride × num_forms).
    pub fn arena_bytes(&self) -> u64 {
        self.num_forms * self.stride as u64
    }
}

/// Locate the arena file for layer `k` under `dump_dir`.
///
/// Filenames match `arena_kKK_strideSS.bin` with zero-padded two-digit
/// K/stride fields (see `dump_k17_frontier.rs`). For every layer in this
/// workload stride == K, but we don't hardcode that — we read whatever
/// stride the filename advertises.
pub fn find_layer(dump_dir: &Path, k: u32) -> Result<LayerDump> {
    let prefix = format!("arena_k{k:02}_stride");
    let mut found: Option<PathBuf> = None;
    let mut found_stride: Option<u32> = None;
    for entry in
        std::fs::read_dir(dump_dir).with_context(|| format!("read_dir {}", dump_dir.display()))?
    {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with(&prefix) || !name_str.ends_with(".bin") {
            continue;
        }
        // Extract the `SS` from `arena_kKK_strideSS.bin`.
        let suffix = &name_str[prefix.len()..name_str.len() - ".bin".len()];
        let stride: u32 = suffix
            .parse()
            .with_context(|| format!("parse stride from {name_str}"))?;
        if found.replace(entry.path()).is_some() {
            return Err(anyhow!(
                "multiple arena files for k={k} under {}",
                dump_dir.display()
            ));
        }
        found_stride = Some(stride);
    }
    let arena_path = found.ok_or_else(|| {
        anyhow!(
            "no arena file for k={k} under {} (expected {prefix}NN.bin)",
            dump_dir.display()
        )
    })?;
    let stride = found_stride.expect("stride was set when path was found");
    let file_len = std::fs::metadata(&arena_path)?.len();
    if file_len % stride as u64 != 0 {
        return Err(anyhow!(
            "arena {} size {file_len} not divisible by stride {stride}",
            arena_path.display()
        ));
    }
    let num_forms = file_len / stride as u64;
    Ok(LayerDump {
        k,
        stride,
        num_forms,
        arena_path,
    })
}

/// Eager read of the full arena into RAM. Only safe for layers where
/// arena_bytes() is comfortably small (< ~2 GB). Use for K ≤ 15
/// where the arena fits trivially; use `stream_arena_chunks` for K=17
/// if memory is tight.
pub fn read_arena_fully(dump: &LayerDump) -> Result<Vec<u8>> {
    let mut f = File::open(&dump.arena_path)
        .with_context(|| format!("open {}", dump.arena_path.display()))?;
    let mut buf = Vec::with_capacity(dump.arena_bytes() as usize);
    f.read_to_end(&mut buf)?;
    if buf.len() as u64 != dump.arena_bytes() {
        return Err(anyhow!(
            "short read on {}: got {} expected {}",
            dump.arena_path.display(),
            buf.len(),
            dump.arena_bytes()
        ));
    }
    Ok(buf)
}

/// Callback-driven streaming iteration over every witness in the arena.
///
/// `cb(witness_bytes)` is called once per form, with `witness_bytes.len()
/// == dump.stride`. The slice is borrowed from an internal chunk buffer
/// that is reused across callbacks — do NOT retain the slice.
///
/// The chunk buffer holds `forms_per_chunk` witnesses so the inner loop
/// makes exactly one `read_exact` per chunk. Default chunk sizing keeps
/// the buffer below 64 MiB even at K=17.
pub fn stream_arena<F>(dump: &LayerDump, mut cb: F) -> Result<()>
where
    F: FnMut(&[u8]) -> Result<()>,
{
    // Aim for ~64 MiB chunks; never less than 64 KiB.
    let stride = dump.stride as usize;
    let forms_per_chunk = ((64 * 1024 * 1024) / stride).max(64 * 1024 / stride.max(1));
    let chunk_bytes = forms_per_chunk * stride;
    let mut f = File::open(&dump.arena_path)
        .with_context(|| format!("open {}", dump.arena_path.display()))?;
    let mut buf = vec![0u8; chunk_bytes];
    let total = dump.arena_bytes();
    let mut read_so_far: u64 = 0;
    while read_so_far < total {
        let want = ((total - read_so_far).min(chunk_bytes as u64)) as usize;
        f.read_exact(&mut buf[..want])
            .with_context(|| format!("read {}@{read_so_far}", dump.arena_path.display()))?;
        for chunk in buf[..want].chunks_exact(stride) {
            cb(chunk)?;
        }
        read_so_far += want as u64;
    }
    Ok(())
}

/// Default on-disk location of the K=17 frontier dump.
pub fn default_dump_dir() -> PathBuf {
    PathBuf::from("/tmp/eml_k17_dump")
}
