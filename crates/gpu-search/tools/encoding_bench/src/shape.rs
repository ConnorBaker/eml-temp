//! Data-model helpers for K=17 witness bytecodes.
//!
//! A K=17 witness is 17 bytes in postfix order: 9 leaf bytes
//! (each ∈ `{LEAF_ONE=0, LEAF_VAR0=1, LEAF_VAR1=2, LEAF_NEGINF=3}`)
//! interleaved with 8 `OP_BASIS=255` bytes. The OP byte positions are
//! determined entirely by the tree shape; therefore a 17-byte witness
//! can be fully recovered from
//!
//! - a Catalan shape rank `r ∈ [0, C_8=1430)` — fits in 11 bits, rounded to u16.
//! - a 9-leaf sequence, each 2 bits wide — 18 bits, packed into 3 bytes (24 bits).
//!
//! The bit-packed representation is `(shape_rank: u16, leaves: u32)`
//! — 6 bytes per form padded from the 29-bit information content
//! (Candidate C layout 2). At K=21 the same packing yields 5 bytes
//! per form; the u32 leaves width is plenty of headroom through K=33
//! (`⌈33/2⌉·2 = 34 bits`).
//!
//! See `witness_arena_streaming.md` §2 and §4 Candidate C for the
//! algebra and layout choices.

use crate::catalan;

pub const K17: usize = 17;

/// Leaf bytes for the EML witness encoding (launch_frontier constants).
pub const LEAF_ONE: u8 = 0;
pub const LEAF_VAR0: u8 = 1;
pub const LEAF_VAR1: u8 = 2;
pub const LEAF_NEGINF: u8 = 3;
pub const OP_BASIS: u8 = 255;

/// Compact representation of a K=17 bytecode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Packed17 {
    /// Catalan shape rank, 11 bits used; stored in u16 for 2-byte width.
    pub shape_rank: u16,
    /// Leaf bytes packed 2 bits each, 9 leaves = 18 bits. Stored in u32
    /// for 4-byte width (bit-aligned field, bits 0..=17 used; high
    /// bits are zero).
    pub leaves: u32,
}

impl Packed17 {
    /// Encode a 17-byte bytecode. Panics in debug builds if the input
    /// is malformed (wrong length, invalid leaf values, or an unparseable
    /// postfix tree).
    pub fn encode(bytes: &[u8]) -> Self {
        assert_eq!(bytes.len(), K17, "expected {K17}-byte witness");
        let (shape, leaves) =
            catalan::parse_postfix(bytes, OP_BASIS).expect("K=17 witness must be valid postfix");
        let n = shape.internal_count();
        assert_eq!(n, 8, "K=17 witness has 8 internal nodes (got {n})");
        let rank = catalan::rank(&shape);
        assert!(rank < catalan::CATALAN[8], "rank {rank} out of range");
        assert_eq!(leaves.len(), 9, "K=17 has 9 leaves");

        let mut packed_leaves: u32 = 0;
        for (i, &leaf) in leaves.iter().enumerate() {
            assert!(leaf <= 3, "invalid leaf byte {leaf} at position {i}");
            packed_leaves |= (leaf as u32) << (2 * i);
        }

        Packed17 {
            shape_rank: rank as u16,
            leaves: packed_leaves,
        }
    }

    /// Decode a 17-byte bytecode into `out`. Returns the decoded shape
    /// cost (used by the benchmark for a per-decode breakdown).
    ///
    /// `out` must be at least `K17` bytes long. The top `K17` bytes
    /// are overwritten with the bytecode.
    pub fn decode(&self, out: &mut [u8; K17]) {
        // Phase 1: unranking — recursively reconstruct the shape tree.
        let shape =
            catalan::unrank(self.shape_rank as u64, 8).expect("shape_rank in range for C_8");

        // Phase 2 + 3: traverse shape in postfix order, emitting leaf
        // bytes (extracted from the 2-bit-packed leaves field) and OPs.
        // The interleave happens as part of the traversal itself; we
        // write directly into the 17-byte output slice.
        let mut write_pos = 0usize;
        let mut leaf_idx = 0u32;
        emit_inplace(&shape, self.leaves, &mut leaf_idx, out, &mut write_pos);
        debug_assert_eq!(write_pos, K17);
    }

    /// Same as `decode`, but with separate timing hooks for the
    /// per-decode breakdown (unranking / bit-extract / interleave).
    /// Returns `(unrank_ns, extract_ns, interleave_ns)` measured on a
    /// single decode.
    ///
    /// Note: the extract/interleave split here is synthetic — both
    /// happen inside the same postfix-emit loop in the fast path;
    /// separating them requires materializing intermediate vectors,
    /// which itself adds noise. The numbers returned give a
    /// rough-cut attribution suitable for the "per-decode breakdown"
    /// line in the `Exp 4` output table but should not be used to
    /// pick between implementations.
    pub fn decode_instrumented(&self, out: &mut [u8; K17]) -> (u128, u128, u128) {
        // Phase A: pure unranking.
        let t0 = std::time::Instant::now();
        let shape =
            catalan::unrank(self.shape_rank as u64, 8).expect("shape_rank in range for C_8");
        let unrank_ns = t0.elapsed().as_nanos();

        // Phase B: materialize the 9 leaves into a fixed array.
        let t1 = std::time::Instant::now();
        let mut leaves = [0u8; 9];
        for i in 0..9 {
            leaves[i] = ((self.leaves >> (2 * i as u32)) & 0b11) as u8;
        }
        let extract_ns = t1.elapsed().as_nanos();

        // Phase C: interleave into postfix.
        let t2 = std::time::Instant::now();
        let mut write_pos = 0usize;
        let mut leaf_idx = 0usize;
        emit_inplace_fixed(&shape, &leaves, &mut leaf_idx, out, &mut write_pos);
        debug_assert_eq!(write_pos, K17);
        let interleave_ns = t2.elapsed().as_nanos();

        (unrank_ns, extract_ns, interleave_ns)
    }
}

fn emit_inplace(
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
            emit_inplace(l, leaves_bits, leaf_idx, out, write_pos);
            emit_inplace(r, leaves_bits, leaf_idx, out, write_pos);
            out[*write_pos] = OP_BASIS;
            *write_pos += 1;
        }
    }
}

fn emit_inplace_fixed(
    shape: &catalan::Shape,
    leaves: &[u8; 9],
    leaf_idx: &mut usize,
    out: &mut [u8; K17],
    write_pos: &mut usize,
) {
    match shape {
        catalan::Shape::Leaf => {
            out[*write_pos] = leaves[*leaf_idx];
            *write_pos += 1;
            *leaf_idx += 1;
        }
        catalan::Shape::Internal(l, r) => {
            emit_inplace_fixed(l, leaves, leaf_idx, out, write_pos);
            emit_inplace_fixed(r, leaves, leaf_idx, out, write_pos);
            out[*write_pos] = OP_BASIS;
            *write_pos += 1;
        }
    }
}

/// Walk a `[w_a ++ w_b]` postfix prefix (the K=17 witness with its
/// trailing top-level `OP_BASIS` byte stripped) and return `|w_a|`.
///
/// For the top-level K=17 tree `[w_a ++ w_b ++ OP]`, callers strip
/// the final OP byte and pass `bytes = w_a ++ w_b`. The returned
/// value is one of `{1, 3, 5, 7, 9, 11, 13, 15}`.
///
/// Algorithm: scan left-to-right, tracking stack depth (leaf=+1,
/// OP=-1). Both `w_a` (a single complete postfix tree) and the
/// concatenation `w_a ++ w_b` end at known depths — `w_a` ends at
/// depth 1, and the full `w_a ++ w_b` ends at depth 2.
///
/// Inside `w_a`, `depth == 1` may occur at multiple positions (for
/// example, the left-comb shape `[L, L, OP, L, OP, …]` hits depth 1
/// after every leaf-then-OP pair). After `w_a` finishes, we begin
/// parsing `w_b` with depth already at 1; `w_b` itself parses as a
/// standalone tree with depth ≥ 1 throughout, so the concatenated
/// depth stays ≥ 2 from the first byte of `w_b` onward.
///
/// Therefore the *last* position at which `depth == 1` is the end of
/// `w_a`. A naive "first depth==1" scan returns the leftmost leaf's
/// position (always 1), which only matches the construction's actual
/// `k_a` when `k_a == 1`.
pub fn split_length(bytes: &[u8]) -> usize {
    let mut stack_depth: i32 = 0;
    let mut last_one: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        if b == OP_BASIS {
            stack_depth -= 1;
        } else {
            stack_depth += 1;
        }
        if stack_depth == 1 {
            last_one = Some(i + 1);
        }
    }
    last_one.expect("split_length: input must reach stack_depth == 1 at least once")
}
