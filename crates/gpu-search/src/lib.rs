//! GPU-accelerated search for K-minimal EML trees using CUDA.
//!
//! Two kernel implementations:
//! - `launch`: f32 evaluation (fast but has false positives from ULP amplification)
//! - `launch_rewrite`: structural term rewriting (exact, zero false positives)

pub mod bytecode;
mod launch;
mod launch_rewrite;

pub use expr_dag::{Base, ExprDag, Leaf, NodeId};

/// Target match criterion (mirrors tree-search's TargetMatch).
pub enum TargetMatch {
    Rat(i64, u64),
    Dag(Box<dyn Fn(&mut ExprDag, NodeId, NodeId) -> NodeId + Send + Sync>),
}

/// Target definition for GPU search (mirrors tree-search's TargetDef).
pub struct TargetDef {
    pub desc: &'static str,
    pub eval_points: Vec<(i64, u64, i64, u64)>,
    pub targets: Vec<TargetMatch>,
    pub binary: bool,
}

/// Run GPU search for a single K value.
///
/// Returns verified hits as `Vec<(sexp_string, k)>`, or an error string.
pub fn gpu_search_at_k(
    k: u32,
    base: &dyn Base,
    target: &TargetDef,
    catalan: &[u64],
) -> Result<Vec<(String, u32)>, String> {
    launch::gpu_search_at_k(k, base, target, catalan)
}

/// Run GPU search using structural term rewriting (zero false positives).
///
/// Supports targets: exp, ln, neg, recip, sub, add, mul, div, sqr.
/// For targets not supported (half, sqrt), returns Err and caller should
/// fall back to the f32 kernel or CPU search.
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

/// Evaluate a tree through the ExprDag using the Catalan unranking.
/// Used by launch.rs for CPU verification of GPU hits.
fn evaluate_tree_for_verify(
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
            let left = evaluate_tree_for_verify(
                base,
                dag,
                left_leaves as u32,
                left_rank,
                leaf_code,
                leaf_offset,
                leaf_values,
                catalan,
            );
            // Undef early termination: eml(Undef, b) = sub(Undef, ln(b)) = Undef
            // for all b, because ExprDag::sub checks Undef before the a==b identity.
            if base.undef_propagates_left() && dag.is_undef(left) {
                *leaf_offset += n - left_leaves;
                return dag.undef();
            }
            let right = evaluate_tree_for_verify(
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

/// Format a tree as an S-expression.
/// Used by launch.rs for formatting verified GPU hits.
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
