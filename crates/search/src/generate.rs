//! Search + reduce + emit: the full pipeline.

use crate::basis::SearchBasis;
use crate::codegen::sexp_to_c;
use crate::enumerate::{
    FixedLeafPolicy, FixedSearchBase, FullExtendedRealLeaves, MAX_FIXED_LEAVES, MAX_LEAF_VALUES,
    MinimalLeaves, evaluate_tree_specialized, evaluate_tree_tt_specialized,
    fill_leaf_values_for_policy, format_tree_sexp_nary, fuss_catalan_table, increment_leaf_code,
    leaf_code_to_fixed, num_leaf_types, pow_u64_const,
};
use crate::kernel_rules::{ReductionCacheMeta, ReductionMode, build_reduction_preamble};
use crate::targets::{self, TargetMatch};
use expr_dag::cost::CostModel;
use expr_dag::{Base, Eml, LeafPolicy, NodeId, SearchDag, Tt, target_catalog};
use rayon::prelude::*;
use std::fs;
use std::marker::PhantomData;
use std::time::Instant;

trait LeafMap: Copy + Send + Sync {
    fn target_vars(self) -> usize;
    fn policy(self) -> LeafPolicy;
    fn num_types(self) -> u64;
    fn fill_values(
        self,
        dag: &mut SearchDag,
        eval_point: &[(i64, u64)],
        var_values: &mut [NodeId; MAX_LEAF_VALUES],
        leaf_values: &mut [NodeId; MAX_LEAF_VALUES],
    ) -> usize;
}

struct StaticLeafMap<P, const TARGET_VARS: usize>(PhantomData<P>);

impl<P, const TARGET_VARS: usize> StaticLeafMap<P, TARGET_VARS> {
    fn new() -> Self {
        Self(PhantomData)
    }
}

impl<P, const TARGET_VARS: usize> Clone for StaticLeafMap<P, TARGET_VARS> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P, const TARGET_VARS: usize> Copy for StaticLeafMap<P, TARGET_VARS> {}

impl<P, const TARGET_VARS: usize> LeafMap for StaticLeafMap<P, TARGET_VARS>
where
    P: FixedLeafPolicy<TARGET_VARS> + Send + Sync,
{
    #[inline]
    fn target_vars(self) -> usize {
        TARGET_VARS
    }

    #[inline]
    fn policy(self) -> LeafPolicy {
        P::POLICY
    }

    #[inline]
    fn num_types(self) -> u64 {
        P::num_types()
    }

    #[inline]
    fn fill_values(
        self,
        dag: &mut SearchDag,
        eval_point: &[(i64, u64)],
        var_values: &mut [NodeId; MAX_LEAF_VALUES],
        leaf_values: &mut [NodeId; MAX_LEAF_VALUES],
    ) -> usize {
        P::fill_values(dag, eval_point, var_values, leaf_values)
    }
}

#[derive(Clone, Copy)]
struct DynamicLeafMap {
    target_vars: usize,
    policy: LeafPolicy,
}

impl LeafMap for DynamicLeafMap {
    #[inline]
    fn target_vars(self) -> usize {
        self.target_vars
    }

    #[inline]
    fn policy(self) -> LeafPolicy {
        self.policy
    }

    #[inline]
    fn num_types(self) -> u64 {
        num_leaf_types(self.policy, self.target_vars)
    }

    #[inline]
    fn fill_values(
        self,
        dag: &mut SearchDag,
        eval_point: &[(i64, u64)],
        var_values: &mut [NodeId; MAX_LEAF_VALUES],
        leaf_values: &mut [NodeId; MAX_LEAF_VALUES],
    ) -> usize {
        fill_leaf_values_for_policy(
            self.policy,
            self.target_vars,
            dag,
            eval_point,
            var_values,
            leaf_values,
        )
    }
}

trait TargetPlan: Copy + Send + Sync {
    fn target_vars(&self) -> usize;
    fn num_points(&self) -> usize;
    fn eval_point(&self, idx: usize) -> &[(i64, u64)];
    fn matches(&self, idx: usize, dag: &mut SearchDag, result: NodeId, vars: &[NodeId]) -> bool;
}

#[derive(Clone, Copy)]
struct StaticRatTarget<const TARGET_VARS: usize, const NPOINTS: usize> {
    eval_points: [[(i64, u64); TARGET_VARS]; NPOINTS],
    expected: [(i64, u64); NPOINTS],
}

impl<const TARGET_VARS: usize, const NPOINTS: usize> StaticRatTarget<TARGET_VARS, NPOINTS> {
    fn from_target(target: &targets::TargetDef) -> Option<Self> {
        if target.target_vars != TARGET_VARS || target.eval_points.len() != NPOINTS {
            return None;
        }
        let mut eval_points = [[(0, 1); TARGET_VARS]; NPOINTS];
        let mut expected = [(0, 1); NPOINTS];
        for idx in 0..NPOINTS {
            let point = &target.eval_points[idx];
            if point.len() != TARGET_VARS {
                return None;
            }
            eval_points[idx].copy_from_slice(point);
            let TargetMatch::Rat(p, q) = target.targets[idx] else {
                return None;
            };
            expected[idx] = (p, q);
        }
        Some(Self {
            eval_points,
            expected,
        })
    }
}

impl<const TARGET_VARS: usize, const NPOINTS: usize> TargetPlan
    for StaticRatTarget<TARGET_VARS, NPOINTS>
{
    #[inline]
    fn target_vars(&self) -> usize {
        TARGET_VARS
    }

    #[inline]
    fn num_points(&self) -> usize {
        NPOINTS
    }

    #[inline]
    fn eval_point(&self, idx: usize) -> &[(i64, u64)] {
        &self.eval_points[idx]
    }

    #[inline]
    fn matches(&self, idx: usize, dag: &mut SearchDag, result: NodeId, _vars: &[NodeId]) -> bool {
        let (p, q) = self.expected[idx];
        dag.is_rat(result, p, q)
    }
}

trait StaticKernelTarget<const TARGET_VARS: usize>: Copy + Send + Sync {
    fn eval(dag: &mut SearchDag, vars: &[NodeId]) -> NodeId;
}

macro_rules! static_kernel_target {
    ($name:ident, $target_vars:literal, |$dag:ident, $vars:ident| $body:expr) => {
        #[derive(Clone, Copy)]
        struct $name;

        impl StaticKernelTarget<$target_vars> for $name {
            #[inline(always)]
            fn eval($dag: &mut SearchDag, $vars: &[NodeId]) -> NodeId {
                $body
            }
        }
    };
}

#[derive(Clone, Copy)]
struct StaticKernelTargetPlan<E, const TARGET_VARS: usize, const NPOINTS: usize> {
    eval_points: [[(i64, u64); TARGET_VARS]; NPOINTS],
    _marker: PhantomData<E>,
}

impl<E, const TARGET_VARS: usize, const NPOINTS: usize>
    StaticKernelTargetPlan<E, TARGET_VARS, NPOINTS>
where
    E: StaticKernelTarget<TARGET_VARS>,
{
    fn from_target(target: &targets::TargetDef) -> Option<Self> {
        if target.target_vars != TARGET_VARS || target.eval_points.len() != NPOINTS {
            return None;
        }
        let mut eval_points = [[(0, 1); TARGET_VARS]; NPOINTS];
        for (idx, point) in target.eval_points.iter().enumerate() {
            if point.len() != TARGET_VARS {
                return None;
            }
            eval_points[idx].copy_from_slice(point);
        }
        Some(Self {
            eval_points,
            _marker: PhantomData,
        })
    }
}

impl<E, const TARGET_VARS: usize, const NPOINTS: usize> TargetPlan
    for StaticKernelTargetPlan<E, TARGET_VARS, NPOINTS>
where
    E: StaticKernelTarget<TARGET_VARS>,
{
    #[inline]
    fn target_vars(&self) -> usize {
        TARGET_VARS
    }

    #[inline]
    fn num_points(&self) -> usize {
        NPOINTS
    }

    #[inline]
    fn eval_point(&self, idx: usize) -> &[(i64, u64)] {
        &self.eval_points[idx]
    }

    #[inline]
    fn matches(&self, _idx: usize, dag: &mut SearchDag, result: NodeId, vars: &[NodeId]) -> bool {
        result == E::eval(dag, vars)
    }
}

static_kernel_target!(TargetExp, 1, |dag, vars| dag.exp(vars[0]));
static_kernel_target!(TargetLn, 1, |dag, vars| dag.ln(vars[0]));
static_kernel_target!(TargetNeg, 1, |dag, vars| {
    target_catalog::kernel_neg(dag, vars[0])
});
static_kernel_target!(TargetRecip, 1, |dag, vars| {
    target_catalog::kernel_recip(dag, vars[0])
});
static_kernel_target!(TargetSub, 2, |dag, vars| dag.sub(vars[0], vars[1]));
static_kernel_target!(TargetAdd, 2, |dag, vars| {
    target_catalog::kernel_add(dag, vars[0], vars[1])
});
static_kernel_target!(TargetMul, 2, |dag, vars| {
    target_catalog::kernel_mul(dag, vars[0], vars[1])
});
static_kernel_target!(TargetDiv, 2, |dag, vars| {
    let recip = target_catalog::kernel_recip(dag, vars[1]);
    target_catalog::kernel_mul(dag, vars[0], recip)
});
static_kernel_target!(TargetSqr, 1, |dag, vars| {
    target_catalog::kernel_mul(dag, vars[0], vars[0])
});

#[derive(Clone, Copy)]
struct DynamicTarget<'a> {
    target: &'a targets::TargetDef,
}

impl TargetPlan for DynamicTarget<'_> {
    #[inline]
    fn target_vars(&self) -> usize {
        self.target.target_vars
    }

    #[inline]
    fn num_points(&self) -> usize {
        self.target.eval_points.len()
    }

    #[inline]
    fn eval_point(&self, idx: usize) -> &[(i64, u64)] {
        &self.target.eval_points[idx]
    }

    #[inline]
    fn matches(&self, idx: usize, dag: &mut SearchDag, result: NodeId, vars: &[NodeId]) -> bool {
        match &self.target.targets[idx] {
            TargetMatch::Rat(p, q) => dag.is_rat(result, *p, *q),
            TargetMatch::KernelExpr(expr) => result == expr.eval(dag, vars),
        }
    }
}

trait TreeEval<B, const ARITY: usize>: Copy + Send + Sync
where
    B: FixedSearchBase<ARITY>,
{
    fn evaluate(
        self,
        base: &B,
        dag: &mut SearchDag,
        num_leaves: u32,
        shape_rank: u64,
        leaf_code: &[u8],
        leaf_offset: &mut usize,
        leaf_values: &[NodeId],
        shape_counts: &[u64],
    ) -> NodeId;
}

#[derive(Clone, Copy)]
struct GenericTreeEval;

impl<B, const ARITY: usize> TreeEval<B, ARITY> for GenericTreeEval
where
    B: FixedSearchBase<ARITY>,
{
    #[inline(always)]
    fn evaluate(
        self,
        base: &B,
        dag: &mut SearchDag,
        num_leaves: u32,
        shape_rank: u64,
        leaf_code: &[u8],
        leaf_offset: &mut usize,
        leaf_values: &[NodeId],
        shape_counts: &[u64],
    ) -> NodeId {
        evaluate_tree_specialized::<B, ARITY>(
            base,
            dag,
            num_leaves,
            shape_rank,
            leaf_code,
            leaf_offset,
            leaf_values,
            shape_counts,
        )
    }
}

#[derive(Clone, Copy)]
struct TtTreeEval;

impl TreeEval<Tt, 3> for TtTreeEval {
    #[inline(always)]
    fn evaluate(
        self,
        base: &Tt,
        dag: &mut SearchDag,
        num_leaves: u32,
        shape_rank: u64,
        leaf_code: &[u8],
        leaf_offset: &mut usize,
        leaf_values: &[NodeId],
        shape_counts: &[u64],
    ) -> NodeId {
        evaluate_tree_tt_specialized(
            base,
            dag,
            num_leaves,
            shape_rank,
            leaf_code,
            leaf_offset,
            leaf_values,
            shape_counts,
        )
    }
}

macro_rules! dispatch_fixed_leaf_count {
    ($num_leaves:expr, $with_leaves:ident, $fallback:expr) => {
        match $num_leaves {
            1 => $with_leaves!(1),
            2 => $with_leaves!(2),
            3 => $with_leaves!(3),
            4 => $with_leaves!(4),
            5 => $with_leaves!(5),
            6 => $with_leaves!(6),
            7 => $with_leaves!(7),
            8 => $with_leaves!(8),
            9 => $with_leaves!(9),
            10 => $with_leaves!(10),
            11 => $with_leaves!(11),
            12 => $with_leaves!(12),
            13 => $with_leaves!(13),
            14 => $with_leaves!(14),
            15 => $with_leaves!(15),
            16 => $with_leaves!(16),
            17 => $with_leaves!(17),
            18 => $with_leaves!(18),
            19 => $with_leaves!(19),
            20 => $with_leaves!(20),
            21 => $with_leaves!(21),
            22 => $with_leaves!(22),
            23 => $with_leaves!(23),
            24 => $with_leaves!(24),
            25 => $with_leaves!(25),
            26 => $with_leaves!(26),
            27 => $with_leaves!(27),
            28 => $with_leaves!(28),
            29 => $with_leaves!(29),
            30 => $with_leaves!(30),
            31 => $with_leaves!(31),
            32 => $with_leaves!(32),
            _ => $fallback,
        }
    };
}

macro_rules! dispatch_static_target_vars {
    ($target_vars:expr, $with_vars:ident, $fallback:expr) => {
        match $target_vars {
            1 => $with_vars!(1),
            2 => $with_vars!(2),
            3 => $with_vars!(3),
            _ => $fallback,
        }
    };
}

/// Run the search for a single target.
fn search_at_k_core_fixed_leaves<B, M, T, E, const ARITY: usize, const NUM_LEAVES: usize>(
    k: u32,
    base: &B,
    shape_counts: &[u64],
    leaf_map: M,
    target: T,
    evaluator: E,
) -> Vec<(String, u32)>
where
    B: FixedSearchBase<ARITY>,
    M: LeafMap,
    T: TargetPlan,
    E: TreeEval<B, ARITY>,
{
    debug_assert_eq!(base.arity(), ARITY);
    debug_assert_eq!((NUM_LEAVES - 1) % (ARITY - 1), 0);
    let num_internal = (NUM_LEAVES - 1) / (ARITY - 1);
    let num_shapes = shape_counts[num_internal];
    let target_vars = leaf_map.target_vars();
    let leaf_policy = leaf_map.policy();
    let leaves = base.leaves_for_policy(target_vars, leaf_policy);
    let num_types = leaf_map.num_types();
    assert_eq!(
        target_vars,
        target.target_vars(),
        "leaf-map target-vars specialization must match the target definition"
    );
    assert_eq!(
        num_types,
        leaves.len() as u64,
        "leaf-map specialization must match the base leaf alphabet"
    );
    assert!(
        num_types <= u8::MAX as u64,
        "CPU leaf assignment encoding supports at most 255 leaf types"
    );
    let num_assignments = pow_u64_const::<NUM_LEAVES>(num_types);
    let total = num_shapes.saturating_mul(num_assignments);

    eprintln!("  K={k}: {num_shapes} shapes x {num_assignments} assignments = {total} trees");

    assert!(
        NUM_LEAVES <= MAX_FIXED_LEAVES,
        "CPU search uses fixed per-candidate scratch and supports at most \
         {MAX_FIXED_LEAVES} leaves; K={k} for base '{}' has {NUM_LEAVES} leaves",
        base.name()
    );
    assert!(
        (0..target.num_points()).all(|idx| target.eval_point(idx).len() == target_vars),
        "target eval-point arity must match the specialized target-vars count"
    );

    let block_size = 16_384u64;
    let num_blocks = total.div_ceil(block_size);
    let num_types_u8 = num_types as u8;

    // Use Rayon's fold to get a thread-local fixed pool that persists across
    // blocks. Inside each block, decode the first leaf assignment once and
    // advance the fixed digits with carry; this avoids division/modulo based
    // decoding for every candidate in the production search loop.
    (0..num_blocks)
        .into_par_iter()
        .fold(
            || (Box::new(SearchDag::new()), Vec::<(String, u32)>::new()),
            |(mut dag, mut hits), block_idx| {
                let start = block_idx * block_size;
                let end = (start + block_size).min(total);
                let mut shape = start / num_assignments;
                let mut code = start % num_assignments;
                let mut idx = start;
                let mut leaf_stack = leaf_code_to_fixed::<NUM_LEAVES>(code, num_types);

                while idx < end {
                    {
                        let leaf_code = &leaf_stack;
                        let mut matched = true;
                        for pi in 0..target.num_points() {
                            let eval_point = target.eval_point(pi);
                            dag.clear();
                            let mut var_stack = [NodeId::ZERO; MAX_LEAF_VALUES];
                            let mut leaf_stack_values = [NodeId::ZERO; MAX_LEAF_VALUES];
                            let leaf_value_len = leaf_map.fill_values(
                                dag.as_mut(),
                                eval_point,
                                &mut var_stack,
                                &mut leaf_stack_values,
                            );
                            let var_values = &var_stack[..target_vars];
                            let leaf_values = &leaf_stack_values[..leaf_value_len];

                            let mut off = 0;
                            let result = evaluator.evaluate(
                                base,
                                dag.as_mut(),
                                NUM_LEAVES as u32,
                                shape,
                                leaf_code,
                                &mut off,
                                &leaf_values,
                                shape_counts,
                            );
                            if !target.matches(pi, dag.as_mut(), result, var_values) {
                                matched = false;
                                break;
                            }
                        }

                        if matched {
                            let mut off = 0;
                            let sexp = format_tree_sexp_nary(
                                base,
                                &leaves,
                                ARITY,
                                NUM_LEAVES as u32,
                                shape,
                                leaf_code,
                                &mut off,
                                shape_counts,
                            );
                            eprintln!("  *** HIT: K={k} {sexp}");
                            hits.push((sexp, k));
                        }
                    }

                    idx += 1;
                    code += 1;
                    if code == num_assignments {
                        code = 0;
                        shape += 1;
                        leaf_stack = [0; NUM_LEAVES];
                    } else {
                        let wrapped = increment_leaf_code(&mut leaf_stack, num_types_u8);
                        debug_assert!(!wrapped);
                    }
                }

                (dag, hits)
            },
        )
        .reduce(
            || (Box::new(SearchDag::new()), Vec::new()),
            |mut a, b| {
                a.1.extend(b.1);
                a
            },
        )
        .1
}

fn search_at_k_core<B, M, T, E, const ARITY: usize>(
    k: u32,
    base: &B,
    shape_counts: &[u64],
    leaf_map: M,
    target: T,
    evaluator: E,
) -> Vec<(String, u32)>
where
    B: FixedSearchBase<ARITY>,
    M: LeafMap,
    T: TargetPlan,
    E: TreeEval<B, ARITY>,
{
    let num_internal = ((k - 1) as usize) / ARITY;
    let num_leaves = (ARITY - 1) * num_internal + 1;
    macro_rules! fixed {
        ($num_leaves:literal) => {
            search_at_k_core_fixed_leaves::<B, M, T, E, ARITY, $num_leaves>(
                k,
                base,
                shape_counts,
                leaf_map,
                target,
                evaluator,
            )
        };
    }

    dispatch_fixed_leaf_count!(num_leaves, fixed, {
        panic!(
            "CPU search has no fixed leaf-count specialization for {num_leaves} leaves; \
             add a search_at_k_core_fixed_leaves dispatch arm"
        )
    })
}

fn search_at_k_with_leaf_map<B, M, E, const ARITY: usize>(
    k: u32,
    base: &B,
    target: &targets::TargetDef,
    shape_counts: &[u64],
    leaf_map: M,
    evaluator: E,
) -> Vec<(String, u32)>
where
    B: FixedSearchBase<ARITY>,
    M: LeafMap,
    E: TreeEval<B, ARITY>,
{
    macro_rules! try_static_rat_target {
        ($target_vars:literal, $npoints:literal) => {
            if let Some(static_target) =
                StaticRatTarget::<$target_vars, $npoints>::from_target(target)
            {
                return search_at_k_core(k, base, shape_counts, leaf_map, static_target, evaluator);
            }
        };
    }
    macro_rules! try_static_rat_targets_for_vars {
        ($target_vars:literal) => {
            match target.eval_points.len() {
                1 => try_static_rat_target!($target_vars, 1),
                2 => try_static_rat_target!($target_vars, 2),
                3 => try_static_rat_target!($target_vars, 3),
                4 => try_static_rat_target!($target_vars, 4),
                5 => try_static_rat_target!($target_vars, 5),
                6 => try_static_rat_target!($target_vars, 6),
                7 => try_static_rat_target!($target_vars, 7),
                8 => try_static_rat_target!($target_vars, 8),
                _ => {}
            }
        };
    }
    macro_rules! try_static_kernel_target {
        ($marker:ty, $target_vars:literal, $npoints:literal) => {
            if let Some(static_target) =
                StaticKernelTargetPlan::<$marker, $target_vars, $npoints>::from_target(target)
            {
                return search_at_k_core(k, base, shape_counts, leaf_map, static_target, evaluator);
            }
        };
    }
    macro_rules! try_static_kernel_targets_for_vars {
        ($marker:ty, $target_vars:literal) => {
            match target.eval_points.len() {
                1 => try_static_kernel_target!($marker, $target_vars, 1),
                2 => try_static_kernel_target!($marker, $target_vars, 2),
                3 => try_static_kernel_target!($marker, $target_vars, 3),
                4 => try_static_kernel_target!($marker, $target_vars, 4),
                5 => try_static_kernel_target!($marker, $target_vars, 5),
                6 => try_static_kernel_target!($marker, $target_vars, 6),
                7 => try_static_kernel_target!($marker, $target_vars, 7),
                8 => try_static_kernel_target!($marker, $target_vars, 8),
                _ => {}
            }
        };
    }

    match target.kind {
        target_catalog::TargetKind::Exp => try_static_kernel_targets_for_vars!(TargetExp, 1),
        target_catalog::TargetKind::Ln => try_static_kernel_targets_for_vars!(TargetLn, 1),
        target_catalog::TargetKind::Neg => try_static_kernel_targets_for_vars!(TargetNeg, 1),
        target_catalog::TargetKind::Recip => try_static_kernel_targets_for_vars!(TargetRecip, 1),
        target_catalog::TargetKind::Sub => try_static_kernel_targets_for_vars!(TargetSub, 2),
        target_catalog::TargetKind::Add => try_static_kernel_targets_for_vars!(TargetAdd, 2),
        target_catalog::TargetKind::Mul => try_static_kernel_targets_for_vars!(TargetMul, 2),
        target_catalog::TargetKind::Div => try_static_kernel_targets_for_vars!(TargetDiv, 2),
        target_catalog::TargetKind::Sqr => try_static_kernel_targets_for_vars!(TargetSqr, 1),
        target_catalog::TargetKind::Half | target_catalog::TargetKind::Sqrt => {}
    }
    try_static_rat_targets_for_vars!(1);
    try_static_rat_targets_for_vars!(2);
    try_static_rat_targets_for_vars!(3);
    try_static_rat_targets_for_vars!(4);
    search_at_k_core(
        k,
        base,
        shape_counts,
        leaf_map,
        DynamicTarget { target },
        evaluator,
    )
}

fn search_at_k_dynamic_leaf_map<B, E, const ARITY: usize>(
    k: u32,
    base: &B,
    target: &targets::TargetDef,
    shape_counts: &[u64],
    leaf_policy: LeafPolicy,
    evaluator: E,
) -> Vec<(String, u32)>
where
    B: FixedSearchBase<ARITY>,
    E: TreeEval<B, ARITY>,
{
    search_at_k_with_leaf_map::<B, DynamicLeafMap, E, ARITY>(
        k,
        base,
        target,
        shape_counts,
        DynamicLeafMap {
            target_vars: target.target_vars,
            policy: leaf_policy,
        },
        evaluator,
    )
}

fn search_at_k_specialized<B, E, const ARITY: usize>(
    k: u32,
    base: &B,
    target: &targets::TargetDef,
    shape_counts: &[u64],
    leaf_policy: LeafPolicy,
    evaluator: E,
) -> Vec<(String, u32)>
where
    B: FixedSearchBase<ARITY>,
    E: TreeEval<B, ARITY>,
{
    macro_rules! with_leaf_policy {
        ($policy:ty) => {{
            macro_rules! with_vars {
                ($target_vars:literal) => {
                    search_at_k_with_leaf_map::<B, StaticLeafMap<$policy, $target_vars>, E, ARITY>(
                        k,
                        base,
                        target,
                        shape_counts,
                        StaticLeafMap::new(),
                        evaluator,
                    )
                };
            }

            dispatch_static_target_vars!(
                target.target_vars,
                with_vars,
                search_at_k_dynamic_leaf_map::<B, E, ARITY>(
                    k,
                    base,
                    target,
                    shape_counts,
                    leaf_policy,
                    evaluator,
                )
            )
        }};
    }

    match leaf_policy {
        LeafPolicy::Minimal => with_leaf_policy!(MinimalLeaves),
        LeafPolicy::FullExtendedReal => with_leaf_policy!(FullExtendedRealLeaves),
    }
}

fn search_at_k(
    k: u32,
    base: &dyn Base,
    target: &targets::TargetDef,
    shape_counts: &[u64],
    leaf_policy: LeafPolicy,
) -> Vec<(String, u32)> {
    match SearchBasis::parse(base.name()).unwrap_or_else(|e| {
        panic!("{e}; CPU search also needs a FixedSearchBase impl and search_at_k specialization")
    }) {
        SearchBasis::Eml => search_at_k_specialized::<Eml, GenericTreeEval, 2>(
            k,
            &Eml,
            target,
            shape_counts,
            leaf_policy,
            GenericTreeEval,
        ),
        SearchBasis::Tt => search_at_k_specialized::<Tt, TtTreeEval, 3>(
            k,
            &Tt,
            target,
            shape_counts,
            leaf_policy,
            TtTreeEval,
        ),
    }
}

/// The `search` subcommand.
pub fn cmd_search(
    base: &dyn Base,
    target: &targets::TargetDef,
    max_k: u32,
    output: &str,
    target_name: &str,
    use_gpu: bool,
    leaf_policy: LeafPolicy,
) {
    if use_gpu && leaf_policy != LeafPolicy::Minimal {
        eprintln!(
            "GPU search currently ships only the minimal leaf alphabet. \
             Re-run without --gpu or use --leaf-policy minimal."
        );
        std::process::exit(1);
    }
    let max_internal = max_k.saturating_sub(1) as usize / base.arity();
    let shape_counts = fuss_catalan_table(base.arity(), max_internal);
    #[cfg(feature = "gpu")]
    let gpu_shape_counts = if use_gpu {
        let max_internal = max_k.saturating_sub(1) as usize / base.arity();
        Some(gpu_search::bytecode::fuss_catalan_table(
            base.arity(),
            max_internal,
        ))
    } else {
        None
    };
    eprintln!(
        "Search: base={}, target={}, max_k={}",
        base.name(),
        target.desc,
        max_k
    );

    let start = Instant::now();
    let mut hits = Vec::new();
    let mut k = 1u32;
    while k <= max_k {
        if use_gpu {
            #[cfg(feature = "gpu")]
            {
                let gpu_hits = gpu_search::gpu_search_rewrite_at_k(
                    k,
                    base,
                    target_name,
                    target.target_vars,
                    gpu_shape_counts
                        .as_ref()
                        .expect("gpu shape counts initialized"),
                )
                .unwrap_or_else(|e| {
                    eprintln!("GPU search failed: {e}");
                    std::process::exit(1);
                });
                hits.extend(gpu_hits);
                k = k.saturating_add(base.arity() as u32);
                continue;
            }
            #[cfg(not(feature = "gpu"))]
            {
                eprintln!("GPU search requires --features gpu");
                std::process::exit(1);
            }
        }
        hits.extend(search_at_k(k, base, target, &shape_counts, leaf_policy));
        k = k.saturating_add(base.arity() as u32);
    }
    eprintln!("Time: {:.2?}, Hits: {}", start.elapsed(), hits.len());

    match output {
        "csv" => {
            println!("k,sexp");
            for (sexp, k) in &hits {
                println!("{k},{sexp}");
            }
        }
        "c" => {
            let args = target.c_args();
            println!("// {} via {} --- AUTO-GENERATED", target.desc, base.name());
            println!("// K-minimal: K={}", hits.first().map(|h| h.1).unwrap_or(0));
            println!("#include \"{}.h\"\n", base.name());
            println!(
                "double std_{}({args}) {{ return {}; }}\n",
                target_name, target.c_expr
            );
            if let Some((sexp, k)) = hits.first() {
                let naive = sexp_to_c(sexp, base);
                println!("// Naive {}: K={k}", base.name());
                println!("// Tree: {sexp}");
                println!(
                    "double {}_{}({args}) {{ return {naive}; }}",
                    base.name(),
                    target_name
                );
            }
        }
        _ => eprintln!("Unknown output mode: {output}"),
    }
}

/// A cached reduction entry.
struct CachedEntry {
    k: u32,
    sexp: String,
    reduction: String,
    meta: Option<ReductionCacheMeta>,
}

/// Load existing reductions.csv if it exists.
fn load_cache(path: &str) -> std::collections::HashMap<String, CachedEntry> {
    let mut cache = std::collections::HashMap::new();
    let content = match fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return cache,
    };
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(content.as_bytes());
    let header_has_meta = reader
        .headers()
        .is_ok_and(|headers| headers.iter().any(|header| header == "mode"));

    for record in reader.records() {
        match record {
            Ok(record) => {
                if let Some((name, entry)) = cache_entry_from_record(&record, header_has_meta) {
                    cache.insert(name, entry);
                }
            }
            Err(e) => eprintln!("Skipping malformed cache row in {path}: {e}"),
        }
    }
    cache
}

fn cache_entry_from_record(
    record: &csv::StringRecord,
    header_has_meta: bool,
) -> Option<(String, CachedEntry)> {
    let len = record.len();
    if len < 4 {
        return None;
    }

    let name = record.get(0)?.to_string();
    let k = record.get(1)?.parse().unwrap_or(0);
    let sexp = record.get(2)?.to_string();
    let has_meta = header_has_meta && len >= 7;
    let reduction_end = if has_meta { len - 3 } else { len };
    let reduction = record
        .iter()
        .skip(3)
        .take(reduction_end.saturating_sub(3))
        .collect::<Vec<_>>()
        .join(",");
    let meta = has_meta.then(|| ReductionCacheMeta {
        mode: record.get(len - 3).unwrap_or("").to_string(),
        basis: record.get(len - 2).unwrap_or("").to_string(),
        rule_hash: record.get(len - 1).unwrap_or("").to_string(),
    });

    Some((
        name,
        CachedEntry {
            k,
            sexp,
            reduction,
            meta,
        },
    ))
}

fn write_cache_entry(
    out: &mut csv::Writer<fs::File>,
    name: &str,
    entry: &CachedEntry,
    default_basis: &str,
) -> csv::Result<()> {
    let (mode, basis, rule_hash) = entry
        .meta
        .as_ref()
        .map(|m| (m.mode.as_str(), m.basis.as_str(), m.rule_hash.as_str()))
        .unwrap_or(("legacy-unversioned", default_basis, ""));
    let k = entry.k.to_string();
    out.write_record([
        name,
        k.as_str(),
        &entry.sexp,
        &entry.reduction,
        mode,
        basis,
        rule_hash,
    ])
}

/// The `generate` subcommand: search + reduce + emit files.
/// Reads existing reductions.csv and skips targets that are already cached.
pub fn cmd_generate(
    base: &dyn Base,
    cost_model: &CostModel,
    rule_files: &[String],
    bench_dir: &str,
    reductions_path: &str,
    target_list: &str,
    max_k: u32,
    use_gpu: bool,
    leaf_policy: LeafPolicy,
) {
    if use_gpu && leaf_policy != LeafPolicy::Minimal {
        eprintln!(
            "GPU generation search currently ships only the minimal leaf alphabet. \
             Re-run without --gpu or use --leaf-policy minimal."
        );
        std::process::exit(1);
    }
    let (preamble, reduction_mode) = build_reduction_preamble(base, cost_model, rule_files)
        .unwrap_or_else(|e| {
            eprintln!("reduction preamble: {e}");
            std::process::exit(1);
        });
    if matches!(reduction_mode, ReductionMode::Kernel(_)) {
        eprintln!(
            "Using generated {} kernel-rule oracle for reductions",
            base.name()
        );
    } else {
        eprintln!("Using explicit custom/legacy egglog rule files for reductions");
    }
    let cache_meta = reduction_mode.cache_meta(base.name(), &preamble);

    let target_names: Vec<&str> = if target_list == "all" {
        target_catalog::names().collect()
    } else {
        target_list
            .split(',')
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .collect()
    };
    if target_names.is_empty() {
        eprintln!(
            "No targets requested; pass a comma-separated list or 'all'. Available: {}",
            target_catalog::names_csv()
        );
        std::process::exit(1);
    }

    let mut cache = load_cache(reductions_path);
    let max_internal = max_k.saturating_sub(1) as usize / base.arity();
    let shape_counts = fuss_catalan_table(base.arity(), max_internal);
    #[cfg(feature = "gpu")]
    let gpu_shape_counts = if use_gpu {
        let max_internal = max_k.saturating_sub(1) as usize / base.arity();
        Some(gpu_search::bytecode::fuss_catalan_table(
            base.arity(),
            max_internal,
        ))
    } else {
        None
    };
    fs::create_dir_all(bench_dir).ok();

    // Write the base's header file
    let header_path = format!("{bench_dir}/{}.h", base.name());
    fs::write(&header_path, base.c_header())
        .unwrap_or_else(|e| eprintln!("Error writing {header_path}: {e}"));

    for name in &target_names {
        if let Some(entry) = cache.get(*name) {
            let compatible = reduction_mode.cache_entry_compatible(
                entry.meta.as_ref(),
                &cache_meta,
                &entry.reduction,
            );
            let cached_k = entry.k;
            if compatible {
                eprintln!("=== {name}: cached (K={cached_k}) ===");
                continue;
            }
            eprintln!("=== {name}: cached reduction metadata is incompatible; recomputing ===");
        }

        let target = match targets::get_target(name) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("  {name}: {e}, skipping");
                continue;
            }
        };

        #[cfg(feature = "gpu")]
        if use_gpu && !gpu_search::gpu_search_rewrite_supports_target_for_base(base.name(), name) {
            eprintln!(
                "  {name}: GPU rewrite kernel does not support target_vars={} for base '{}'; \
                 supported target names are {}; skipping",
                target.target_vars,
                base.name(),
                gpu_search::gpu_search_rewrite_supported_targets().join(", ")
            );
            continue;
        }

        eprintln!("=== {name}: searching K<={max_k} ===");
        let mut hits = Vec::new();
        let mut k = 1u32;
        while k <= max_k {
            if use_gpu {
                #[cfg(feature = "gpu")]
                {
                    let gpu_hits = gpu_search::gpu_search_rewrite_at_k(
                        k,
                        base,
                        name,
                        target.target_vars,
                        gpu_shape_counts
                            .as_ref()
                            .expect("gpu shape counts initialized"),
                    )
                    .unwrap_or_else(|e| {
                        eprintln!("GPU search failed: {e}");
                        std::process::exit(1);
                    });
                    hits.extend(gpu_hits);
                    if !hits.is_empty() {
                        break;
                    }
                    k = k.saturating_add(base.arity() as u32);
                    continue;
                }
                #[cfg(not(feature = "gpu"))]
                {
                    eprintln!("GPU search requires --features gpu");
                    std::process::exit(1);
                }
            }
            hits.extend(search_at_k(k, base, &target, &shape_counts, leaf_policy));
            if !hits.is_empty() {
                break;
            }
            k = k.saturating_add(base.arity() as u32);
        }

        if hits.is_empty() {
            eprintln!("  {name}: no hits at K<={max_k}");
            continue;
        }

        let (sexp, k) = &hits[0];
        eprintln!("  {name}: K={k}");

        // Reduce via egglog. The default path expands search-basis trees into
        // the generated kernel vocabulary first; explicit --rules preserves the
        // older caller-selected vocabulary.
        let reduction = match reduction_mode.input_sexp(sexp) {
            Ok(reduction_input) => match reduction_mode.reduce(&preamble, &reduction_input) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("  {name}: reduction failed: {e}");
                    format!("/* reduction failed: {e} */")
                }
            },
            Err(e) => {
                eprintln!("  {name}: reduction input conversion failed: {e}");
                format!("/* conversion failed: {e} */")
            }
        };
        eprintln!("  {name}: reduced to {reduction}");

        cache.insert(
            name.to_string(),
            CachedEntry {
                k: *k,
                sexp: sexp.clone(),
                reduction,
                meta: Some(cache_meta.clone()),
            },
        );
    }

    // Write reductions.csv (all cached entries, preserving those not in current target list)
    let reductions_file = fs::File::create(reductions_path).unwrap_or_else(|e| {
        eprintln!("Error creating {reductions_path}: {e}");
        std::process::exit(1);
    });
    let mut reductions_file = csv::WriterBuilder::new().from_writer(reductions_file);
    reductions_file
        .write_record([
            "target",
            "k",
            "sexp",
            "reduction",
            "mode",
            "basis",
            "rule_hash",
        ])
        .unwrap();
    // Write current targets first (in order), then any extras from cache
    let mut written: std::collections::HashSet<String> = std::collections::HashSet::new();
    for name in &target_names {
        if let Some(entry) = cache.get(*name) {
            write_cache_entry(&mut reductions_file, name, entry, base.name()).unwrap();
            written.insert(name.to_string());
        }
    }
    for (name, entry) in &cache {
        if !written.contains(name) {
            write_cache_entry(&mut reductions_file, name, entry, base.name()).unwrap();
        }
    }
    reductions_file.flush().unwrap();

    // Write bench_c files for all cached entries
    let bn = base.name();
    for name in &target_names {
        let entry = match cache.get(*name) {
            Some(e) => e,
            None => continue,
        };

        let target = match targets::get_target(name) {
            Ok(t) => t,
            Err(_) => continue,
        };

        let sig = target.c_args();

        let naive_c = sexp_to_c(&entry.sexp, base);
        let naive_path = format!("{bench_dir}/{bn}_{name}.c");
        fs::write(
            &naive_path,
            format!(
                "// {bn}_{name} — naive tree, K={}\n\
                 // Tree: {}\n\
                 #include \"{bn}.h\"\n\n\
                 double {bn}_{name}({sig}) {{\n    return {naive_c};\n}}\n",
                entry.k, entry.sexp
            ),
        )
        .unwrap_or_else(|e| eprintln!("  Error writing {naive_path}: {e}"));

        let reduced_c = sexp_to_c(&entry.reduction, base);
        let reduced_path = format!("{bench_dir}/{bn}_reduced_{name}.c");
        fs::write(
            &reduced_path,
            format!(
                "// {bn}_reduced_{name} — egglog-reduced form\n\
                 // Reduction: {}\n\
                 #include \"{bn}.h\"\n\n\
                 double {bn}_reduced_{name}({sig}) {{\n    return {reduced_c};\n}}\n",
                entry.reduction
            ),
        )
        .unwrap_or_else(|e| eprintln!("  Error writing {reduced_path}: {e}"));
    }

    eprintln!("Wrote {reductions_path} and bench_c files");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> String {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "tree-search-{name}-{}-{}.csv",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn load_cache_reads_legacy_and_versioned_rows() {
        let path = temp_path("reductions-cache");
        fs::write(
            &path,
            "target,k,sexp,reduction,mode,basis,rule_hash\n\
             exp,3,(EML (Var 0) (One)),(Exp (Var0)),kernel-approx,eml,abc123\n\
             recip,5,(EML (One) (Var 0)),/* reduction failed: bad, comma */,kernel-approx,eml,def456\n\
             ln,7,(EML (One) (Var 0)),(Ln (Var0))\n",
        )
        .unwrap();

        let cache = load_cache(&path);
        fs::remove_file(&path).ok();

        let exp = cache.get("exp").unwrap();
        assert_eq!(exp.k, 3);
        assert_eq!(
            exp.meta,
            Some(ReductionCacheMeta {
                mode: "kernel-approx".to_string(),
                basis: "eml".to_string(),
                rule_hash: "abc123".to_string(),
            })
        );
        assert!(cache.get("ln").unwrap().meta.is_none());
        assert_eq!(
            cache.get("recip").unwrap().reduction,
            "/* reduction failed: bad, comma */"
        );
        assert_eq!(
            cache.get("recip").unwrap().meta,
            Some(ReductionCacheMeta {
                mode: "kernel-approx".to_string(),
                basis: "eml".to_string(),
                rule_hash: "def456".to_string(),
            })
        );
    }

    #[test]
    fn write_cache_entry_quotes_comma_containing_reductions() {
        let path = temp_path("reductions-cache-write");
        {
            let file = fs::File::create(&path).unwrap();
            let mut writer = csv::WriterBuilder::new().from_writer(file);
            writer
                .write_record([
                    "target",
                    "k",
                    "sexp",
                    "reduction",
                    "mode",
                    "basis",
                    "rule_hash",
                ])
                .unwrap();
            write_cache_entry(
                &mut writer,
                "exp",
                &CachedEntry {
                    k: 3,
                    sexp: "(EML (Var 0) (One))".to_string(),
                    reduction: "/* reduction failed: bad, comma */".to_string(),
                    meta: Some(ReductionCacheMeta {
                        mode: "kernel-approx".to_string(),
                        basis: "eml".to_string(),
                        rule_hash: "abc123".to_string(),
                    }),
                },
                "eml",
            )
            .unwrap();
            writer.flush().unwrap();
        }

        let cache = load_cache(&path);
        fs::remove_file(&path).ok();

        let exp = cache.get("exp").unwrap();
        assert_eq!(exp.reduction, "/* reduction failed: bad, comma */");
        assert_eq!(exp.meta.as_ref().unwrap().rule_hash, "abc123");
    }
}
