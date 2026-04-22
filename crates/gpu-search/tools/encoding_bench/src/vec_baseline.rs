//! `Vec<u8>` random-access baseline. The arena is the 1.55 GB flat
//! buffer `/tmp/eml_k17_dump/arena_k17_stride17.bin` loaded verbatim;
//! the read for form `i` is a single slice copy
//! `arena[i * 17 .. (i + 1) * 17]` into a fixed 17-byte output buffer.
//!
//! This mirrors the `FrontierLevel::arena: Vec<u8>` access in
//! `launch_frontier.rs` — the current production encoding.

use crate::shape::K17;

pub struct VecBaseline<'a> {
    pub arena: &'a [u8],
    pub num_forms: usize,
}

impl<'a> VecBaseline<'a> {
    pub fn new(arena: &'a [u8]) -> Self {
        assert!(arena.len() % K17 == 0, "arena length not a multiple of 17");
        let num_forms = arena.len() / K17;
        Self { arena, num_forms }
    }

    /// Copy the `i`-th witness into `out`. Returns `()`; the
    /// benchmark harness black-boxes `out` to prevent the compiler
    /// from eliding the copy.
    #[inline]
    pub fn read(&self, i: usize, out: &mut [u8; K17]) {
        let off = i * K17;
        // Explicit copy_from_slice so the write cannot be elided when
        // the benchmark uses a pre-allocated output buffer.
        out.copy_from_slice(&self.arena[off..off + K17]);
    }
}
