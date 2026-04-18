//! GPU-accelerated search for K-minimal EML trees using CUDA.
//!
//! Uses a structural term-rewriting kernel (exact, zero false positives).

pub mod bytecode;
mod launch_rewrite;
pub mod rule_tracing;

pub use expr_dag::{Base, ExprDag, Leaf, NodeId};

/// Run GPU search using structural term rewriting (zero false positives).
///
/// Supports targets: exp, ln, neg, recip, sub, add, mul, div, sqr.
pub fn gpu_search_rewrite_at_k(
    k: u32,
    base: &dyn Base,
    target_name: &str,
    is_binary: bool,
    catalan: &[u64],
) -> Result<Vec<(String, u32)>, String> {
    launch_rewrite::gpu_search_rewrite_at_k(k, base, target_name, is_binary, catalan)
}

/// Check if a CUDA device is available.
pub fn gpu_available() -> bool {
    cudarc::driver::CudaContext::new(0).is_ok()
}

/// Format a tree as an S-expression.
/// Used by launch_rewrite.rs for formatting GPU hits.
fn format_tree_sexp_for_verify(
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
            let left = format_tree_sexp_for_verify(
                base,
                leaves,
                left_leaves as u32,
                left_rank,
                leaf_code,
                leaf_offset,
                catalan,
            );
            let right = format_tree_sexp_for_verify(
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
