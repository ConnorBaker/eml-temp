//! Tree enumeration for exhaustive base-function search.
//!
//! Enumerates binary trees via Catalan number unranking, evaluates through
//! the DAG using a configurable base operation, and formats as S-expressions.

use expr_dag::{Base, ExprDag, Leaf, NodeId};

/// Maximum number of leaves for stack-allocated enumeration. Binary
/// tree with `MAX_STACK_LEAVES` leaves has `K = 2 * MAX_STACK_LEAVES - 1`
/// nodes, so this bounds search to K ≤ 31. Raising this forces a heap
/// allocation path (`leaf_code_to_array`) or a larger array constant.
pub const MAX_STACK_LEAVES: usize = 16;

pub fn catalan_table(max_n: usize) -> Vec<u64> {
    let mut c = vec![0u64; max_n + 1];
    c[0] = 1;
    for n in 1..=max_n {
        let mut s = 0u64;
        for i in 0..n {
            s = s.saturating_add(c[i].saturating_mul(c[n - 1 - i]));
        }
        c[n] = s;
    }
    c
}

pub fn leaf_code_to_array(num_leaves: u32, mut code: u64, num_types: u64) -> Vec<u8> {
    let mut leaves = vec![0u8; num_leaves as usize];
    for i in (0..num_leaves as usize).rev() {
        leaves[i] = (code % num_types) as u8;
        code /= num_types;
    }
    leaves
}

/// Decode leaf code into a stack-allocated array (no heap allocation).
/// Supports up to `MAX_STACK_LEAVES` leaves (K≤31). Panics if
/// `num_leaves > MAX_STACK_LEAVES`.
pub fn leaf_code_to_stack(
    num_leaves: u32,
    mut code: u64,
    num_types: u64,
) -> ([u8; MAX_STACK_LEAVES], usize) {
    let n = num_leaves as usize;
    assert!(
        n <= MAX_STACK_LEAVES,
        "leaf_code_to_stack supports at most {MAX_STACK_LEAVES} leaves (K≤31), got {n}"
    );
    let mut leaves = [0u8; MAX_STACK_LEAVES];
    for i in (0..n).rev() {
        leaves[i] = (code % num_types) as u8;
        code /= num_types;
    }
    (leaves, n)
}

/// Evaluate a tree through the DAG using the given base operation.
pub fn evaluate_tree(
    base: &dyn Base,
    dag: &mut ExprDag,
    num_leaves: u32,
    shape_rank: u64,
    leaf_code: &[u8],
    leaf_offset: &mut usize,
    leaf_values: &[NodeId],
    catalan: &[u64],
) -> NodeId {
    if num_leaves == 1 {
        let t = leaf_code[*leaf_offset] as usize;
        *leaf_offset += 1;
        return leaf_values[t];
    }
    let n = num_leaves as usize;
    let mut remaining = shape_rank;
    let mut left_leaves = 1usize;
    loop {
        let block = catalan[left_leaves - 1].saturating_mul(catalan[n - 1 - left_leaves]);
        if remaining < block {
            let left_rank = remaining / catalan[n - 1 - left_leaves];
            let right_rank = remaining % catalan[n - 1 - left_leaves];
            let left = evaluate_tree(
                base,
                dag,
                left_leaves as u32,
                left_rank,
                leaf_code,
                leaf_offset,
                leaf_values,
                catalan,
            );
            // Undef early termination: if the base propagates Undef through
            // the left argument, skip evaluating the right subtree entirely.
            // For EML: eml(Undef, b) = sub(exp(Undef), ln(b)) = sub(Undef, ln(b)).
            // This is Undef for ALL b because ExprDag::sub checks for Undef
            // before any other rule (including the a == b identity check).
            // If that ordering changes, this optimization becomes unsound.
            if base.undef_propagates_left() && dag.is_undef(left) {
                *leaf_offset += n - left_leaves;
                return dag.undef();
            }
            let right = evaluate_tree(
                base,
                dag,
                (n - left_leaves) as u32,
                right_rank,
                leaf_code,
                leaf_offset,
                leaf_values,
                catalan,
            );
            return base.apply(dag, left, right);
        }
        remaining -= block;
        left_leaves += 1;
    }
}

/// Format a tree as an S-expression using the base's tag.
pub fn format_tree_sexp(
    base: &dyn Base,
    leaves: &[Leaf],
    num_leaves: u32,
    shape_rank: u64,
    leaf_code: &[u8],
    leaf_offset: &mut usize,
    catalan: &[u64],
) -> String {
    if num_leaves == 1 {
        let t = leaf_code[*leaf_offset] as usize;
        *leaf_offset += 1;
        return leaves[t].sexp.to_string();
    }
    let n = num_leaves as usize;
    let mut remaining = shape_rank;
    let mut left_leaves = 1usize;
    let tag = base.sexp_tag();
    loop {
        let block = catalan[left_leaves - 1].saturating_mul(catalan[n - 1 - left_leaves]);
        if remaining < block {
            let left_rank = remaining / catalan[n - 1 - left_leaves];
            let right_rank = remaining % catalan[n - 1 - left_leaves];
            let left = format_tree_sexp(
                base,
                leaves,
                left_leaves as u32,
                left_rank,
                leaf_code,
                leaf_offset,
                catalan,
            );
            let right = format_tree_sexp(
                base,
                leaves,
                (n - left_leaves) as u32,
                right_rank,
                leaf_code,
                leaf_offset,
                catalan,
            );
            return format!("({tag} {left} {right})");
        }
        remaining -= block;
        left_leaves += 1;
    }
}
