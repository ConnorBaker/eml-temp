//! Tree enumeration for exhaustive base-function search.
//!
//! Enumerates full N-ary trees via Fuss-Catalan unranking, evaluates through
//! the DAG using a configurable base operation, and formats as S-expressions.

use crate::basis::search_basis_items;
use expr_dag::{Base, Leaf, LeafPolicy, NodeId, SearchDag, shape};

pub use expr_dag::shape::fuss_catalan_table;

/// Maximum number of leaves for fixed-scratch assignment decoding.
///
/// CPU and GPU search intentionally share this bounded per-candidate shape:
/// searches that need more leaves should add a new explicit specialization
/// instead of silently falling back to heap allocation in the hot loop.
pub const MAX_FIXED_LEAVES: usize = 32;

/// Maximum number of distinct leaf values materialized per evaluation point.
///
/// This bounds the leaf alphabet `{constants..., Vars...}`, not the number of
/// leaves in a candidate tree. Keeping it separate from [`MAX_FIXED_LEAVES`]
/// avoids bloating the hot-loop `NodeId` scratch when we add deeper tree
/// specializations.
pub const MAX_LEAF_VALUES: usize = 16;

/// Decode leaf code into a stack-allocated array (no heap allocation).
/// Supports up to `MAX_FIXED_LEAVES` leaves. Panics if
/// `num_leaves > MAX_FIXED_LEAVES`.
#[inline(always)]
pub fn leaf_code_to_stack(
    num_leaves: u32,
    mut code: u64,
    num_types: u64,
) -> ([u8; MAX_FIXED_LEAVES], usize) {
    let n = num_leaves as usize;
    assert!(
        n <= MAX_FIXED_LEAVES,
        "leaf_code_to_stack supports at most {MAX_FIXED_LEAVES} leaves, got {n}"
    );
    let mut leaves = [0u8; MAX_FIXED_LEAVES];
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
        NUM_LEAVES <= MAX_FIXED_LEAVES,
        "leaf_code_to_fixed supports at most {MAX_FIXED_LEAVES} leaves, got {NUM_LEAVES}"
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
pub fn increment_leaf_code_stack(
    leaves: &mut [u8; MAX_FIXED_LEAVES],
    len: usize,
    num_types: u8,
) -> bool {
    debug_assert!(len <= MAX_FIXED_LEAVES);
    for idx in (0..len).rev() {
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

#[inline(always)]
pub fn pow_u64_runtime(base: u64, exp: usize) -> u64 {
    let mut out = 1u64;
    for _ in 0..exp {
        out = out.saturating_mul(base);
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

macro_rules! impl_fixed_search_base_for_arity {
    ($base_ty:ty, 2, $undef_left:literal) => {
        impl FixedSearchBase<2> for $base_ty {
            const UNDEF_PROPAGATES_LEFT: bool = $undef_left;

            #[inline]
            fn apply_search_fixed(&self, dag: &mut SearchDag, children: &[NodeId; 2]) -> NodeId {
                self.apply_to(dag, children[0], children[1])
            }
        }
    };
    ($base_ty:ty, 3, $undef_left:literal) => {
        impl FixedSearchBase<3> for $base_ty {
            const UNDEF_PROPAGATES_LEFT: bool = $undef_left;

            #[inline]
            fn apply_search_fixed(&self, dag: &mut SearchDag, children: &[NodeId; 3]) -> NodeId {
                self.apply3_to(dag, children[0], children[1], children[2])
            }
        }
    };
}

macro_rules! impl_fixed_search_bases {
    ($(($variant:ident, $base_ty:ty, $base_expr:expr, $arity:tt, $undef_left:literal)),+ $(,)?) => {
        $(impl_fixed_search_base_for_arity!($base_ty, $arity, $undef_left);)+
    };
}

search_basis_items!(impl_fixed_search_bases);

pub trait LeafValuePolicy {
    const POLICY: LeafPolicy;

    fn num_types_for(target_vars: usize) -> u64;

    fn fill_values_for_vars(
        target_vars: usize,
        dag: &mut SearchDag,
        eval_point: &[(i64, u64)],
        var_values: &mut [NodeId; MAX_LEAF_VALUES],
        leaf_values: &mut [NodeId; MAX_LEAF_VALUES],
    ) -> usize;
}

pub trait FixedLeafPolicy<const TARGET_VARS: usize>: LeafValuePolicy {
    #[inline]
    fn num_types() -> u64 {
        Self::num_types_for(TARGET_VARS)
    }

    #[inline]
    fn fill_values(
        dag: &mut SearchDag,
        eval_point: &[(i64, u64)],
        var_values: &mut [NodeId; MAX_LEAF_VALUES],
        leaf_values: &mut [NodeId; MAX_LEAF_VALUES],
    ) -> usize {
        Self::fill_values_for_vars(TARGET_VARS, dag, eval_point, var_values, leaf_values)
    }
}

pub struct MinimalLeaves;
pub struct FullExtendedRealLeaves;

impl LeafValuePolicy for MinimalLeaves {
    const POLICY: LeafPolicy = LeafPolicy::Minimal;

    #[inline]
    fn num_types_for(target_vars: usize) -> u64 {
        Self::POLICY.num_types(target_vars) as u64
    }

    #[inline]
    fn fill_values_for_vars(
        target_vars: usize,
        dag: &mut SearchDag,
        eval_point: &[(i64, u64)],
        var_values: &mut [NodeId; MAX_LEAF_VALUES],
        leaf_values: &mut [NodeId; MAX_LEAF_VALUES],
    ) -> usize {
        debug_assert_eq!(eval_point.len(), target_vars);
        assert!(
            target_vars + 2 <= MAX_LEAF_VALUES,
            "minimal leaf map supports at most {} target variables",
            MAX_LEAF_VALUES - 2
        );
        leaf_values[0] = dag.rat(1, 1);
        for idx in 0..target_vars {
            let (num, den) = eval_point[idx];
            let var = dag.rat(num, den);
            var_values[idx] = var;
            leaf_values[idx + 1] = var;
        }
        leaf_values[target_vars + 1] = dag.neginf();
        target_vars + 2
    }
}

impl<const TARGET_VARS: usize> FixedLeafPolicy<TARGET_VARS> for MinimalLeaves {}

impl LeafValuePolicy for FullExtendedRealLeaves {
    const POLICY: LeafPolicy = LeafPolicy::FullExtendedReal;

    #[inline]
    fn num_types_for(target_vars: usize) -> u64 {
        Self::POLICY.num_types(target_vars) as u64
    }

    #[inline]
    fn fill_values_for_vars(
        target_vars: usize,
        dag: &mut SearchDag,
        eval_point: &[(i64, u64)],
        var_values: &mut [NodeId; MAX_LEAF_VALUES],
        leaf_values: &mut [NodeId; MAX_LEAF_VALUES],
    ) -> usize {
        debug_assert_eq!(eval_point.len(), target_vars);
        assert!(
            target_vars + 4 <= MAX_LEAF_VALUES,
            "full leaf map supports at most {} target variables",
            MAX_LEAF_VALUES - 4
        );
        leaf_values[0] = dag.neginf();
        leaf_values[1] = dag.rat(0, 1);
        leaf_values[2] = dag.rat(1, 1);
        leaf_values[3] = dag.posinf();
        for idx in 0..target_vars {
            let (num, den) = eval_point[idx];
            let var = dag.rat(num, den);
            var_values[idx] = var;
            leaf_values[idx + 4] = var;
        }
        target_vars + 4
    }
}

impl<const TARGET_VARS: usize> FixedLeafPolicy<TARGET_VARS> for FullExtendedRealLeaves {}

#[inline]
pub fn num_leaf_types(policy: LeafPolicy, target_vars: usize) -> u64 {
    match policy {
        LeafPolicy::Minimal => MinimalLeaves::num_types_for(target_vars),
        LeafPolicy::FullExtendedReal => FullExtendedRealLeaves::num_types_for(target_vars),
    }
}

#[inline]
pub fn fill_leaf_values_for_policy(
    policy: LeafPolicy,
    target_vars: usize,
    dag: &mut SearchDag,
    eval_point: &[(i64, u64)],
    var_values: &mut [NodeId; MAX_LEAF_VALUES],
    leaf_values: &mut [NodeId; MAX_LEAF_VALUES],
) -> usize {
    match policy {
        LeafPolicy::Minimal => MinimalLeaves::fill_values_for_vars(
            target_vars,
            dag,
            eval_point,
            var_values,
            leaf_values,
        ),
        LeafPolicy::FullExtendedReal => FullExtendedRealLeaves::fill_values_for_vars(
            target_vars,
            dag,
            eval_point,
            var_values,
            leaf_values,
        ),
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
    use crate::basis::search_basis_items;
    use expr_dag::{Base, Eml, Expr, LeafKind, Tt};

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

    #[test]
    fn leaf_value_policies_match_base_leaf_order() {
        let eval_point = [(2, 1), (3, 1), (5, 2)];

        for policy in [LeafPolicy::Minimal, LeafPolicy::FullExtendedReal] {
            let leaves = Eml.leaves_for_policy(eval_point.len(), policy);
            let mut dag = SearchDag::new();
            let mut vars = [NodeId::ZERO; MAX_LEAF_VALUES];
            let mut values = [NodeId::ZERO; MAX_LEAF_VALUES];

            let len = fill_leaf_values_for_policy(
                policy,
                eval_point.len(),
                &mut dag,
                &eval_point,
                &mut vars,
                &mut values,
            );

            assert_eq!(len, leaves.len());
            for (leaf, value) in leaves.iter().zip(values[..len].iter()) {
                assert_eq!(
                    *dag.get(*value),
                    expected_leaf_expr(leaf.kind, &eval_point),
                    "leaf {:?} should match Base::leaves_for_policy order",
                    leaf.kind
                );
            }
        }
    }

    #[test]
    fn fixed_and_dynamic_leaf_policies_fill_identically() {
        let eval_point = [(2, 1), (3, 1), (5, 2)];

        assert_fixed_dynamic_fill_equal::<MinimalLeaves, 3>(LeafPolicy::Minimal, &eval_point);
        assert_fixed_dynamic_fill_equal::<FullExtendedRealLeaves, 3>(
            LeafPolicy::FullExtendedReal,
            &eval_point,
        );
    }

    #[test]
    fn fixed_search_base_manifest_matches_base_metadata() {
        macro_rules! assert_basis {
            ($(($variant:ident, $base_ty:ty, $base_expr:expr, $arity:literal, $undef_left:literal)),+ $(,)?) => {
                $(
                    assert_fixed_base_metadata::<$base_ty, $arity>($base_expr, $undef_left);
                )+
            };
        }

        search_basis_items!(assert_basis);
    }

    fn expected_leaf_expr(kind: LeafKind, eval_point: &[(i64, u64)]) -> Expr {
        match kind {
            LeafKind::NegInf => Expr::NegInf,
            LeafKind::Zero => Expr::Rat(0, 1),
            LeafKind::One => Expr::Rat(1, 1),
            LeafKind::PosInf => Expr::PosInf,
            LeafKind::Var(idx) => {
                let (num, den) = eval_point[idx];
                Expr::Rat(num, den)
            }
        }
    }

    fn assert_fixed_dynamic_fill_equal<P, const TARGET_VARS: usize>(
        policy: LeafPolicy,
        eval_point: &[(i64, u64); TARGET_VARS],
    ) where
        P: FixedLeafPolicy<TARGET_VARS>,
    {
        let mut fixed_dag = SearchDag::new();
        let mut fixed_vars = [NodeId::ZERO; MAX_LEAF_VALUES];
        let mut fixed_values = [NodeId::ZERO; MAX_LEAF_VALUES];
        let fixed_len = P::fill_values(
            &mut fixed_dag,
            eval_point,
            &mut fixed_vars,
            &mut fixed_values,
        );

        let mut dynamic_dag = SearchDag::new();
        let mut dynamic_vars = [NodeId::ZERO; MAX_LEAF_VALUES];
        let mut dynamic_values = [NodeId::ZERO; MAX_LEAF_VALUES];
        let dynamic_len = fill_leaf_values_for_policy(
            policy,
            TARGET_VARS,
            &mut dynamic_dag,
            eval_point,
            &mut dynamic_vars,
            &mut dynamic_values,
        );

        assert_eq!(fixed_len, dynamic_len);
        for idx in 0..fixed_len {
            assert_eq!(
                *fixed_dag.get(fixed_values[idx]),
                *dynamic_dag.get(dynamic_values[idx])
            );
        }
    }

    fn assert_fixed_base_metadata<B, const ARITY: usize>(base: B, undef_left: bool)
    where
        B: FixedSearchBase<ARITY>,
    {
        assert_eq!(base.arity(), ARITY);
        assert_eq!(base.undef_propagates_left(), undef_left);
        assert_eq!(B::UNDEF_PROPAGATES_LEFT, undef_left);
    }
}
