//! Catalan shape-rank unranker for arity-2 postfix trees.
//!
//! A witness at layer `k` contains `n = (k-1)/2` internal (OP) nodes
//! and `n + 1` leaf slots. The number of distinct shape skeletons is
//! `C_n`, the n-th Catalan number. At K=17, `n=8` → `C_8 = 1430`
//! shapes — fits in a `u16`. At K=19, `n=9` → `C_9 = 4862`. At K=21,
//! `n=10` → `C_10 = 16796`.
//!
//! This module implements the textbook "ballot-sequence" Catalan
//! ranking. For rank `r ∈ [0, C_n)` and `n ≥ 1`:
//!
//! ```text
//! unrank(r, n) = Internal( unrank(r / C_{n-1-k}, k),
//!                          unrank(r % C_{n-1-k}, n-1-k) )
//! ```
//!
//! where `k` is the smallest non-negative integer such that the
//! prefix-sum `∑_{i<k} C_i · C_{n-1-i}` exceeds `r`. `k` is the
//! size of the left subtree.
//!
//! Round-trip properties:
//! - `rank(unrank(r, n), n) = r` for all `r ∈ [0, C_n)`.
//! - `unrank(rank(shape), n) = shape` for all shapes of size `n`.
//!
//! Rank is defined recursively as the inverse: given a tree of
//! `n = left_n + right_n + 1` internal nodes,
//!
//! ```text
//! rank(Internal(L, R)) = ∑_{i<left_n} C_i · C_{n-1-i}
//!                       + rank(L) · C_{right_n} + rank(R)
//! ```
//!
//! Tests (in `tests/catalan_roundtrip.rs`) verify round-trip over
//! all shapes up to `n = 7` (`C_7 = 429`, exhaustive) and a
//! deterministic sample up to `n = 10` (K=21 case).

/// Catalan numbers `C_0 ..= C_16`. `C_17` is 129 644 790 (within u32);
/// entries above `n=16` are not needed for K ≤ 33 and omitted to keep
/// the table small. u64 keeps arithmetic for `C_i * C_{n-1-i}` well
/// away from overflow.
pub const CATALAN: [u64; 17] = [
    1,        // C_0
    1,        // C_1
    2,        // C_2
    5,        // C_3
    14,       // C_4
    42,       // C_5
    132,      // C_6
    429,      // C_7
    1430,     // C_8   (K=17 shape count)
    4862,     // C_9   (K=19)
    16796,    // C_10  (K=21)
    58786,    // C_11  (K=23)
    208012,   // C_12
    742900,   // C_13
    2674440,  // C_14
    9694845,  // C_15
    35357670, // C_16
];

/// Binary shape tree. `n` internal nodes means `leaf_count = n + 1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Shape {
    Leaf,
    Internal(Box<Shape>, Box<Shape>),
}

impl Shape {
    /// Count internal (non-leaf) nodes.
    pub fn internal_count(&self) -> u32 {
        match self {
            Shape::Leaf => 0,
            Shape::Internal(a, b) => 1 + a.internal_count() + b.internal_count(),
        }
    }

    /// Count leaf slots.
    pub fn leaf_count(&self) -> u32 {
        match self {
            Shape::Leaf => 1,
            Shape::Internal(a, b) => a.leaf_count() + b.leaf_count(),
        }
    }
}

/// Unrank a Catalan shape. `n` is the number of internal nodes; `r`
/// must be in `[0, C_n)`. Returns `None` on out-of-range inputs.
pub fn unrank(r: u64, n: u32) -> Option<Shape> {
    let n_usize = n as usize;
    if n_usize >= CATALAN.len() {
        return None;
    }
    if n == 0 {
        return if r == 0 { Some(Shape::Leaf) } else { None };
    }
    if r >= CATALAN[n_usize] {
        return None;
    }

    let mut remainder = r;
    for k in 0..n {
        let right_n = n - 1 - k;
        let count_k = CATALAN[k as usize].checked_mul(CATALAN[right_n as usize])?;
        if remainder < count_k {
            let right_catalan = CATALAN[right_n as usize];
            let left_rank = remainder / right_catalan;
            let right_rank = remainder % right_catalan;
            let left = unrank(left_rank, k)?;
            let right = unrank(right_rank, right_n)?;
            return Some(Shape::Internal(Box::new(left), Box::new(right)));
        }
        remainder = remainder.checked_sub(count_k)?;
    }
    // Unreachable if r < C_n (the loop sum = C_n); defensive.
    None
}

/// Rank a Catalan shape. `n` is the tree's internal-node count
/// (computed once by the caller to avoid repeated walks during
/// tree-structural recursion).
pub fn rank(shape: &Shape) -> u64 {
    match shape {
        Shape::Leaf => 0,
        Shape::Internal(left, right) => {
            let left_n = left.internal_count();
            let right_n = right.internal_count();
            let n = 1 + left_n + right_n;
            let n_usize = n as usize;
            debug_assert!(n_usize < CATALAN.len());

            // Prefix-sum of the "smaller-left-subtree" buckets.
            let mut base = 0u64;
            for k in 0..left_n {
                let r_n = n - 1 - k;
                base += CATALAN[k as usize] * CATALAN[r_n as usize];
            }

            let right_catalan = CATALAN[right_n as usize];
            base + rank(left) * right_catalan + rank(right)
        }
    }
}

/// Emit a witness shape in postfix: each internal node becomes an
/// `OP_BASIS` byte; each leaf becomes a leaf byte pulled from
/// `leaf_iter` in tree traversal order (left-to-right, leaves of a
/// subtree completed before their parent emits OP).
pub fn emit_postfix<F: FnMut() -> u8>(
    shape: &Shape,
    leaf_byte: &mut F,
    out: &mut Vec<u8>,
    op_byte: u8,
) {
    match shape {
        Shape::Leaf => out.push(leaf_byte()),
        Shape::Internal(l, r) => {
            emit_postfix(l, leaf_byte, out, op_byte);
            emit_postfix(r, leaf_byte, out, op_byte);
            out.push(op_byte);
        }
    }
}

/// Parse a K-byte postfix bytecode back into (Shape, leaves) where
/// `leaves` is in left-to-right order. Returns `None` if the bytecode
/// does not parse into a single balanced tree.
///
/// `op_byte` identifies OP bytes; any other value is treated as a leaf.
pub fn parse_postfix(bytes: &[u8], op_byte: u8) -> Option<(Shape, Vec<u8>)> {
    let mut stack: Vec<Shape> = Vec::with_capacity(bytes.len());
    let mut leaves: Vec<u8> = Vec::with_capacity(bytes.len() / 2 + 1);
    for &b in bytes {
        if b == op_byte {
            if stack.len() < 2 {
                return None;
            }
            let right = stack.pop()?;
            let left = stack.pop()?;
            stack.push(Shape::Internal(Box::new(left), Box::new(right)));
        } else {
            stack.push(Shape::Leaf);
            leaves.push(b);
        }
    }
    if stack.len() != 1 {
        return None;
    }
    Some((stack.pop()?, leaves))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalan_table_consistent() {
        // C_n satisfies C_{n+1} = Σ_{k=0..n} C_k · C_{n-k}.
        for n in 0..CATALAN.len() - 1 {
            let mut sum = 0u64;
            for k in 0..=n {
                sum += CATALAN[k] * CATALAN[n - k];
            }
            assert_eq!(sum, CATALAN[n + 1], "Catalan recurrence failed at n={n}");
        }
    }

    #[test]
    fn rank_unrank_small() {
        // Exhaustive over n = 0..=5 (C_5 = 42, so 42 shapes total at n=5).
        for n in 0..=5 {
            for r in 0..CATALAN[n as usize] {
                let shape = unrank(r, n).expect("unrank in range");
                assert_eq!(
                    shape.internal_count(),
                    n,
                    "internal_count mismatch at n={n}, r={r}"
                );
                let r2 = rank(&shape);
                assert_eq!(r2, r, "round-trip failed at n={n}, r={r}, shape={shape:?}");
            }
        }
    }
}
