//! Shared helpers for walking postorder witness bytecode and interning
//! subtrees into a shared-suffix trie (as laid out in
//! `docs/research/witness_arena_streaming.md` §4 Candidate B).
//!
//! Witness encoding (from `crates/gpu-search/src/launch_frontier.rs`):
//! - Bytes 0-3 are leaves: `LEAF_ONE=0`, `LEAF_VAR0=1`, `LEAF_VAR1=2`,
//!   `LEAF_NEGINF=3`.
//! - Byte 255 is `OP_BASIS`.
//! - A witness at layer `k` is exactly `k` bytes in postorder.
//!
//! Subtree extraction. Since the witness is postorder, the subtree
//! rooted at position `i` is the byte range `[i - (size - 1), i]`,
//! where `size` is the total node count of that subtree. We compute
//! sizes via a single left-to-right pass with a stack: leaves push
//! size 1; OPs pop two and push `a + b + 1`. The resulting
//! `sub_sizes[i]` lets us slice out any subtree in O(1).

use rustc_hash::FxHashMap;

pub const OP_BASIS: u8 = 255;

/// A subtree's byte sequence and metadata (root layer).
pub type SubtreeKey = Vec<u8>;

/// Maximum leaf byte value recognized by `is_leaf_byte`.
pub const MAX_LEAF_BYTE: u8 = 3;

#[inline]
pub fn is_leaf_byte(b: u8) -> bool {
    b <= MAX_LEAF_BYTE
}

#[inline]
pub fn is_op_byte(b: u8) -> bool {
    b == OP_BASIS
}

/// Computes the subtree size rooted at each byte position of a
/// postorder witness. The output `sizes[i]` equals `k_i`, the number
/// of bytes spanned by the subtree whose root byte is `witness[i]`.
///
/// Panics on malformed witnesses (OP byte with fewer than two
/// already-seen subtrees on the stack, or unrecognized byte value).
pub fn compute_subtree_sizes(witness: &[u8], sizes: &mut Vec<u32>) {
    sizes.clear();
    sizes.reserve(witness.len());
    // Stack of sizes for not-yet-consumed subtrees.
    let mut stack: Vec<u32> = Vec::with_capacity(witness.len() / 2 + 1);
    for &b in witness {
        if is_leaf_byte(b) {
            sizes.push(1);
            stack.push(1);
        } else if is_op_byte(b) {
            let right = stack.pop().expect("OP_BASIS with empty stack");
            let left = stack.pop().expect("OP_BASIS with only one operand");
            let size = left + right + 1;
            sizes.push(size);
            stack.push(size);
        } else {
            panic!("unexpected byte value {b} in witness");
        }
    }
    debug_assert_eq!(stack.len(), 1, "witness did not reduce to a single root");
    debug_assert_eq!(
        stack[0] as usize,
        witness.len(),
        "root subtree size mismatch"
    );
}

/// Slice of the subtree rooted at byte position `root_idx`.
#[inline]
pub fn subtree_at<'a>(witness: &'a [u8], sizes: &[u32], root_idx: usize) -> &'a [u8] {
    let s = sizes[root_idx] as usize;
    let start = root_idx + 1 - s;
    &witness[start..=root_idx]
}

/// Interns every subtree rooted in `witness`. Each byte position is the
/// root of exactly one subtree; this visits all of them (including the
/// root of the whole witness if `include_root` is true).
///
/// Returns per-witness counts: `(num_subtrees, num_newly_interned)`.
/// The internal counter `next_id` is advanced for every newly-interned
/// subtree so callers can use the resulting IDs as row indices.
pub fn intern_subtrees(
    witness: &[u8],
    sizes: &[u32],
    trie: &mut FxHashMap<SubtreeKey, u64>,
    next_id: &mut u64,
    include_root: bool,
) -> (u32, u32) {
    let mut total = 0u32;
    let mut newly = 0u32;
    let root_idx = witness.len() - 1;
    for i in 0..witness.len() {
        if !include_root && i == root_idx {
            continue;
        }
        total += 1;
        // Lookup first to avoid unnecessary allocation of the Vec key.
        let slice = subtree_at(witness, sizes, i);
        if !trie.contains_key(slice) {
            let id = *next_id;
            *next_id += 1;
            newly += 1;
            trie.insert(slice.to_vec(), id);
        }
    }
    (total, newly)
}

/// Less-allocating variant: only reports whether the subtree rooted at
/// a byte position is already known to the trie. Does NOT insert.
/// Used by Exp 6's interior-sharing scan.
#[inline]
pub fn subtree_is_in(trie: &FxHashMap<SubtreeKey, u64>, subtree: &[u8]) -> bool {
    trie.contains_key(subtree)
}

/// The u40 + u8 child payload is 6 B per child; a node has two
/// children, so each interior trie node is 12 B byte-packed or 16 B
/// with natural alignment (per §4 Candidate B).
///
/// Leaf nodes (size 1) are singletons — 4 of them (LEAF_ONE,
/// LEAF_VAR0, LEAF_VAR1, LEAF_NEGINF) — and contribute zero internal
/// node storage. So storage == (unique_subtrees - num_leaf_nodes) *
/// bytes_per_node, where num_leaf_nodes ≤ 4.
pub fn storage_bytes(unique_subtrees: u64, leaves_present: u64, bytes_per_node: u64) -> u64 {
    unique_subtrees.saturating_sub(leaves_present) * bytes_per_node
}

pub const BYTES_PER_NODE_PACKED: u64 = 12;
pub const BYTES_PER_NODE_ALIGNED: u64 = 16;
