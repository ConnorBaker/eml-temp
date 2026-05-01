//! Bit-packed representation: 2 bytes shape_rank + 4 bytes leaves
//! per K=17 form = **6 bytes/form**.
//!
//! This is `witness_arena_streaming.md` §4 Candidate C layout 2
//! (byte-aligned stride) instantiated for K=17. At K=17 the shape
//! rank is 11 bits (`C_8 = 1430`) and the leaves are 18 bits (9
//! leaves × 2), total 29 bits of entropy per form rounded up to
//! 48 bits in this split-vector layout.
//!
//! Candidate C at K=21 quotes `5 B/form` for a merged-field
//! layout (14-bit shape + 22-bit leaves = 36 bits packed into 40).
//! At K=17 the merged layout would give 3 or 4 bytes; we pick the
//! simpler split-vector layout here because it keeps the two
//! random-access reads aligned (u16 and u32 respectively) and
//! matches how a production implementation would parameterize
//! "u16 shape rank + u32 leaves" over K∈{17,19}. The 2 B + 4 B
//! overhead gives a 17→6 B compression — 2.83× vs the baseline
//! and within 2× of the `5 B/form` target at K=21.
//!
//! Per-form random access cost:
//! - 1 × u16 load for the shape rank.
//! - 1 × u32 load for the leaf bits.
//! - 1 × recursive Catalan unrank (returns `Shape` tree).
//! - Postfix walk emits 17 bytes into the output slice.
//!
//! The bit-extract in the emit path is an inline shift-and-mask;
//! no intermediate `Vec<u8>` of the leaves is materialized.

use crate::catalan;
use crate::shape::{K17, Packed17};

pub struct BitPackedArena {
    pub shape_ranks: Vec<u16>,
    pub leaves: Vec<u32>,
}

impl BitPackedArena {
    pub fn num_forms(&self) -> usize {
        self.shape_ranks.len()
    }

    /// Encode a flat K=17 arena into the bit-packed layout.
    pub fn from_flat(arena: &[u8]) -> Self {
        assert!(arena.len() % K17 == 0, "flat arena not a multiple of 17");
        let n = arena.len() / K17;
        let mut shape_ranks = Vec::with_capacity(n);
        let mut leaves = Vec::with_capacity(n);
        for i in 0..n {
            let off = i * K17;
            let packed = Packed17::encode(&arena[off..off + K17]);
            shape_ranks.push(packed.shape_rank);
            leaves.push(packed.leaves);
        }
        Self {
            shape_ranks,
            leaves,
        }
    }

    /// Decode the `i`-th form into `out`. Mirrors the `VecBaseline::read`
    /// signature so the benchmark harness can dispatch through a
    /// common interface.
    #[inline]
    pub fn read(&self, i: usize, out: &mut [u8; K17]) {
        let packed = Packed17 {
            shape_rank: self.shape_ranks[i],
            leaves: self.leaves[i],
        };
        packed.decode(out);
    }

    /// Per-decode instrumented read, returning
    /// `(unrank_ns, extract_ns, interleave_ns)`.
    #[inline]
    pub fn read_instrumented(&self, i: usize, out: &mut [u8; K17]) -> (u128, u128, u128) {
        let packed = Packed17 {
            shape_rank: self.shape_ranks[i],
            leaves: self.leaves[i],
        };
        packed.decode_instrumented(out)
    }

    /// Total bytes stored (shape_ranks + leaves).
    pub fn storage_bytes(&self) -> usize {
        self.shape_ranks.len() * std::mem::size_of::<u16>()
            + self.leaves.len() * std::mem::size_of::<u32>()
    }

    /// Bytes-per-form (storage_bytes / num_forms).
    pub fn bytes_per_form(&self) -> f64 {
        self.storage_bytes() as f64 / self.num_forms() as f64
    }
}

/// Precomputed unranking table: for each `r ∈ [0, C_8)` we cache the
/// `Shape` tree. Lets us skip the `O(n²)` recursive unrank on every
/// decode. Storage: 1430 shapes × ~80 B/shape ≈ 110 KB — fits in L2.
///
/// This is explicitly *not* used in the default `BitPackedArena::read`
/// path: the benchmark's `bitpacked` variant measures the unranker's
/// cost in the hot path. A separate variant `BitPackedArenaCached`
/// is exposed so the caller can compare cached vs uncached, but the
/// "official" Candidate C number reported by `--mode bitpacked` is
/// the uncached path.
pub struct ShapeCache {
    pub shapes: Vec<catalan::Shape>,
}

impl ShapeCache {
    pub fn build() -> Self {
        let c8 = catalan::CATALAN[8];
        let mut shapes = Vec::with_capacity(c8 as usize);
        for r in 0..c8 {
            shapes.push(catalan::unrank(r, 8).expect("unrank in range"));
        }
        Self { shapes }
    }
}

pub struct BitPackedArenaCached<'a> {
    pub base: &'a BitPackedArena,
    pub cache: &'a ShapeCache,
}

impl<'a> BitPackedArenaCached<'a> {
    #[inline]
    pub fn read(&self, i: usize, out: &mut [u8; K17]) {
        let rank = self.base.shape_ranks[i] as usize;
        let leaves = self.base.leaves[i];
        let shape = &self.cache.shapes[rank];
        let mut write_pos = 0usize;
        let mut leaf_idx = 0u32;
        emit_cached(shape, leaves, &mut leaf_idx, out, &mut write_pos);
        debug_assert_eq!(write_pos, K17);
    }
}

fn emit_cached(
    shape: &catalan::Shape,
    leaves_bits: u32,
    leaf_idx: &mut u32,
    out: &mut [u8; K17],
    write_pos: &mut usize,
) {
    match shape {
        catalan::Shape::Leaf => {
            let idx = *leaf_idx;
            let byte = ((leaves_bits >> (2 * idx)) & 0b11) as u8;
            out[*write_pos] = byte;
            *write_pos += 1;
            *leaf_idx += 1;
        }
        catalan::Shape::Internal(l, r) => {
            emit_cached(l, leaves_bits, leaf_idx, out, write_pos);
            emit_cached(r, leaves_bits, leaf_idx, out, write_pos);
            out[*write_pos] = crate::shape::OP_BASIS;
            *write_pos += 1;
        }
    }
}
