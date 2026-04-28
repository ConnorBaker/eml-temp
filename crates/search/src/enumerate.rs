//! Tree enumeration for exhaustive base-function search.
//!
//! Enumerates full N-ary trees via Fuss-Catalan unranking, evaluates through
//! the DAG using a configurable base operation, and formats as S-expressions.

use expr_dag::{Base, Eml, Leaf, LeafPolicy, NodeId, SearchDag, Tt, shape};

pub use expr_dag::shape::fuss_catalan_table;

/// Maximum number of leaves for fixed-scratch assignment decoding.
///
/// CPU and GPU search intentionally share this bounded per-candidate shape:
/// searches that need more leaves should add a new explicit specialization
/// instead of silently falling back to heap allocation in the hot loop.
pub const MAX_STACK_LEAVES: usize = 16;

/// Decode leaf code into a stack-allocated array (no heap allocation).
/// Supports up to `MAX_STACK_LEAVES` leaves. Panics if
/// `num_leaves > MAX_STACK_LEAVES`.
#[inline(always)]
pub fn leaf_code_to_stack(
    num_leaves: u32,
    mut code: u64,
    num_types: u64,
) -> ([u8; MAX_STACK_LEAVES], usize) {
    let n = num_leaves as usize;
    assert!(
        n <= MAX_STACK_LEAVES,
        "leaf_code_to_stack supports at most {MAX_STACK_LEAVES} leaves, got {n}"
    );
    let mut leaves = [0u8; MAX_STACK_LEAVES];
    for i in (0..n).rev() {
        leaves[i] = (code % num_types) as u8;
        code /= num_types;
    }
    (leaves, n)
}

/// Decode a fixed-size leaf assignment.
#[inline(always)]
pub fn leaf_code_to_fixed<const NUM_LEAVES: usize>(
    mut code: u64,
    num_types: u64,
) -> [u8; NUM_LEAVES] {
    assert!(
        NUM_LEAVES <= MAX_STACK_LEAVES,
        "leaf_code_to_fixed supports at most {MAX_STACK_LEAVES} leaves, got {NUM_LEAVES}"
    );
    let mut leaves = [0u8; NUM_LEAVES];
    for i in (0..NUM_LEAVES).rev() {
        leaves[i] = (code % num_types) as u8;
        code /= num_types;
    }
    leaves
}

#[inline(always)]
pub fn increment_leaf_code<const NUM_LEAVES: usize>(
    leaves: &mut [u8; NUM_LEAVES],
    num_types: u8,
) -> bool {
    for idx in (0..NUM_LEAVES).rev() {
        let next = leaves[idx] + 1;
        if next < num_types {
            leaves[idx] = next;
            return false;
        }
        leaves[idx] = 0;
    }
    true
}

#[inline(always)]
pub fn pow_u64_const<const EXP: usize>(base: u64) -> u64 {
    let mut out = 1u64;
    let mut idx = 0usize;
    while idx < EXP {
        out = out.saturating_mul(base);
        idx += 1;
    }
    out
}

/// Base operation with compile-time-known search arity.
///
/// `Base` remains the object-safe interface for CLI/codegen/GPU plumbing. This
/// trait is the CPU hot path: it lets recursive tree evaluation monomorphize the
/// base application and left-undef contract instead of paying dynamic dispatch
/// at every internal tree node.
pub trait FixedSearchBase<const ARITY: usize>: Base {
    const UNDEF_PROPAGATES_LEFT: bool;

    fn apply_search_fixed(&self, dag: &mut SearchDag, children: &[NodeId; ARITY]) -> NodeId;
}

impl FixedSearchBase<2> for Eml {
    const UNDEF_PROPAGATES_LEFT: bool = true;

    #[inline]
    fn apply_search_fixed(&self, dag: &mut SearchDag, children: &[NodeId; 2]) -> NodeId {
        self.apply_to(dag, children[0], children[1])
    }
}

impl FixedSearchBase<3> for Tt {
    const UNDEF_PROPAGATES_LEFT: bool = true;

    #[inline]
    fn apply_search_fixed(&self, dag: &mut SearchDag, children: &[NodeId; 3]) -> NodeId {
        self.apply3_to(dag, children[0], children[1], children[2])
    }
}

pub trait FixedLeafPolicy<const TARGET_VARS: usize> {
    const POLICY: LeafPolicy;

    fn num_types() -> u64;

    fn fill_values(
        dag: &mut SearchDag,
        eval_point: &[(i64, u64)],
        var_values: &mut [NodeId; MAX_STACK_LEAVES],
        leaf_values: &mut [NodeId; MAX_STACK_LEAVES],
    ) -> usize;
}

pub struct MinimalLeaves;
pub struct FullExtendedRealLeaves;

impl<const TARGET_VARS: usize> FixedLeafPolicy<TARGET_VARS> for MinimalLeaves {
    const POLICY: LeafPolicy = LeafPolicy::Minimal;

    #[inline]
    fn num_types() -> u64 {
        (TARGET_VARS + 2) as u64
    }

    #[inline]
    fn fill_values(
        dag: &mut SearchDag,
        eval_point: &[(i64, u64)],
        var_values: &mut [NodeId; MAX_STACK_LEAVES],
        leaf_values: &mut [NodeId; MAX_STACK_LEAVES],
    ) -> usize {
        debug_assert_eq!(eval_point.len(), TARGET_VARS);
        assert!(
            TARGET_VARS + 2 <= MAX_STACK_LEAVES,
            "minimal fixed leaf map supports at most {} target variables",
            MAX_STACK_LEAVES - 2
        );
        leaf_values[0] = dag.rat(1, 1);
        for idx in 0..TARGET_VARS {
            let (num, den) = eval_point[idx];
            let var = dag.rat(num, den);
            var_values[idx] = var;
            leaf_values[idx + 1] = var;
        }
        leaf_values[TARGET_VARS + 1] = dag.neginf();
        TARGET_VARS + 2
    }
}

impl<const TARGET_VARS: usize> FixedLeafPolicy<TARGET_VARS> for FullExtendedRealLeaves {
    const POLICY: LeafPolicy = LeafPolicy::FullExtendedReal;

    #[inline]
    fn num_types() -> u64 {
        (TARGET_VARS + 4) as u64
    }

    #[inline]
    fn fill_values(
        dag: &mut SearchDag,
        eval_point: &[(i64, u64)],
        var_values: &mut [NodeId; MAX_STACK_LEAVES],
        leaf_values: &mut [NodeId; MAX_STACK_LEAVES],
    ) -> usize {
        debug_assert_eq!(eval_point.len(), TARGET_VARS);
        assert!(
            TARGET_VARS + 4 <= MAX_STACK_LEAVES,
            "full fixed leaf map supports at most {} target variables",
            MAX_STACK_LEAVES - 4
        );
        leaf_values[0] = dag.neginf();
        leaf_values[1] = dag.rat(0, 1);
        leaf_values[2] = dag.rat(1, 1);
        leaf_values[3] = dag.posinf();
        for idx in 0..TARGET_VARS {
            let (num, den) = eval_point[idx];
            let var = dag.rat(num, den);
            var_values[idx] = var;
            leaf_values[idx + 4] = var;
        }
        TARGET_VARS + 4
    }
}

/// Evaluate a tree for a concrete base and compile-time-known arity.
#[inline(always)]
pub fn evaluate_tree_specialized<B, const ARITY: usize>(
    base: &B,
    dag: &mut SearchDag,
    num_leaves: u32,
    shape_rank: u64,
    leaf_code: &[u8],
    leaf_offset: &mut usize,
    leaf_values: &[NodeId],
    shape_counts: &[u64],
) -> NodeId
where
    B: FixedSearchBase<ARITY> + ?Sized,
{
    debug_assert_eq!(base.arity(), ARITY);
    if num_leaves == 1 {
        let t = leaf_code[*leaf_offset] as usize;
        *leaf_offset += 1;
        return leaf_values[t];
    }

    let children = shape::child_plan_fixed::<ARITY>(num_leaves, shape_rank, shape_counts);
    let mut child_values = [NodeId::ZERO; ARITY];
    for idx in 0..ARITY {
        let (child_leaves, child_rank) = children[idx];
        let child = evaluate_tree_specialized::<B, ARITY>(
            base,
            dag,
            child_leaves,
            child_rank,
            leaf_code,
            leaf_offset,
            leaf_values,
            shape_counts,
        );
        if idx == 0 && B::UNDEF_PROPAGATES_LEFT && dag.is_undef(child) {
            let skipped = children[(idx + 1)..]
                .iter()
                .map(|(leaves, _)| *leaves as usize)
                .sum::<usize>();
            *leaf_offset += skipped;
            return dag.undef();
        }
        child_values[idx] = child;
    }
    base.apply_search_fixed(dag, &child_values)
}

/// Evaluate a TT tree using direct ternary child-plan unranking.
///
/// Keeping this as a separate TT path avoids perturbing the binary EML
/// monomorphization, which is sensitive in the microbenchmarks.
#[inline(always)]
pub fn evaluate_tree_tt_specialized(
    base: &Tt,
    dag: &mut SearchDag,
    num_leaves: u32,
    shape_rank: u64,
    leaf_code: &[u8],
    leaf_offset: &mut usize,
    leaf_values: &[NodeId],
    shape_counts: &[u64],
) -> NodeId {
    if num_leaves == 1 {
        let t = leaf_code[*leaf_offset] as usize;
        *leaf_offset += 1;
        return leaf_values[t];
    }

    let children = shape::child_plan_fixed_ternary(num_leaves, shape_rank, shape_counts);
    let mut child_values = [NodeId::ZERO; 3];
    for idx in 0..3 {
        let (child_leaves, child_rank) = children[idx];
        let child = evaluate_tree_tt_specialized(
            base,
            dag,
            child_leaves,
            child_rank,
            leaf_code,
            leaf_offset,
            leaf_values,
            shape_counts,
        );
        if idx == 0 && dag.is_undef(child) {
            let skipped = children[(idx + 1)..]
                .iter()
                .map(|(leaves, _)| *leaves as usize)
                .sum::<usize>();
            *leaf_offset += skipped;
            return dag.undef();
        }
        child_values[idx] = child;
    }
    base.apply3_to(dag, child_values[0], child_values[1], child_values[2])
}

/// Format an arity-polymorphic tree as an S-expression using the base's tag.
pub fn format_tree_sexp_nary(
    base: &dyn Base,
    leaves: &[Leaf],
    arity: usize,
    num_leaves: u32,
    shape_rank: u64,
    leaf_code: &[u8],
    leaf_offset: &mut usize,
    shape_counts: &[u64],
) -> String {
    if num_leaves == 1 {
        let t = leaf_code[*leaf_offset] as usize;
        *leaf_offset += 1;
        return leaves[t].sexp.to_string();
    }

    let children = shape::child_plan(arity, num_leaves, shape_rank, shape_counts);
    let tag = base.sexp_tag();
    let child_sexps: Vec<String> = children
        .iter()
        .map(|(child_leaves, child_rank)| {
            format_tree_sexp_nary(
                base,
                leaves,
                arity,
                child_leaves,
                child_rank,
                leaf_code,
                leaf_offset,
                shape_counts,
            )
        })
        .collect();
    format!("({tag} {})", child_sexps.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use expr_dag::Tt;

    #[test]
    fn fuss_catalan_binary_and_ternary_known_values() {
        assert_eq!(&fuss_catalan_table(2, 4), &[1, 1, 2, 5, 14]);
        assert_eq!(&fuss_catalan_table(3, 4), &[1, 1, 3, 12, 55]);
    }

    #[test]
    fn format_tree_sexp_nary_handles_tt_shape() {
        let tt = Tt;
        let leaves = tt.leaves_for(3);
        let shapes = fuss_catalan_table(3, 1);
        let leaf_code = [0, 1, 2];
        let mut offset = 0usize;

        let sexp = format_tree_sexp_nary(&tt, &leaves, 3, 3, 0, &leaf_code, &mut offset, &shapes);

        assert_eq!(sexp, "(T (One) (Var 0) (Var 1))");
        assert_eq!(offset, 3);
    }
}
