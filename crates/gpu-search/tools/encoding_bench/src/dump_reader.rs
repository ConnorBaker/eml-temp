//! Reader for the K=17 frontier dump produced by
//! `cargo test --release -p gpu-search --test dump_k17_frontier -- --ignored`.
//!
//! Layout expected under `/tmp/eml_k17_dump/`:
//!
//! ```text
//! arena_k01_stride01.bin  arena_k03_stride03.bin  …  arena_k17_stride17.bin
//! fps_u128_k01.bin        fps_u128_k03.bin        …  fps_u128_k17.bin
//! (plus fp_hi / fp_lo / form_class files — unused here)
//! ```
//!
//! We load the odd layers 1..=17. All arenas are read into owned
//! `Vec<u8>`s at startup; for K=17 this is 1.55 GB. At 94 GB host
//! RAM this is well within budget for the bench. No mmap is used
//! intentionally: we want the arena pages resident in RAM so the
//! benchmark's per-probe latency is not contaminated by minor
//! page faults the first time a page is touched.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

pub const MAX_K: u32 = 17;

/// The set of odd layer numbers whose arenas are loaded.
pub const LAYERS: [u32; 9] = [1, 3, 5, 7, 9, 11, 13, 15, 17];

pub struct Layer {
    pub k: u32,
    pub stride: usize,
    pub num_forms: usize,
    pub arena: Vec<u8>,
}

impl Layer {
    pub fn witness(&self, i: usize) -> &[u8] {
        let off = i * self.stride;
        &self.arena[off..off + self.stride]
    }
}

pub struct DumpBundle {
    /// Indexed by k ∈ {1,3,5,…,17}. Entry at index k is None for even k.
    pub layers: Vec<Option<Layer>>,
}

impl DumpBundle {
    pub fn layer(&self, k: u32) -> Option<&Layer> {
        self.layers.get(k as usize).and_then(|o| o.as_ref())
    }

    pub fn k17(&self) -> &Layer {
        self.layer(17).expect("K=17 layer must be present")
    }
}

/// Load the dump bundle from `dir` (conventionally `/tmp/eml_k17_dump`).
pub fn load(dir: &Path) -> Result<DumpBundle> {
    let mut layers: Vec<Option<Layer>> = (0..=(MAX_K as usize + 1)).map(|_| None).collect();
    for &k in &LAYERS {
        let path = arena_path(dir, k);
        let arena = read_arena(&path).with_context(|| format!("reading {}", path.display()))?;
        let stride = k as usize;
        if arena.len() % stride != 0 {
            anyhow::bail!(
                "arena {} length {} is not a multiple of stride {}",
                path.display(),
                arena.len(),
                stride
            );
        }
        let num_forms = arena.len() / stride;
        layers[k as usize] = Some(Layer {
            k,
            stride,
            num_forms,
            arena,
        });
    }
    Ok(DumpBundle { layers })
}

fn arena_path(dir: &Path, k: u32) -> PathBuf {
    dir.join(format!("arena_k{k:02}_stride{k:02}.bin"))
}

fn read_arena(path: &Path) -> io::Result<Vec<u8>> {
    fs::read(path)
}
