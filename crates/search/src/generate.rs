//! Search + reduce + emit: the full pipeline.

use crate::codegen::sexp_to_c;
use crate::enumerate::{
    FixedLeafPolicy, FixedSearchBase, FullExtendedRealLeaves, MAX_STACK_LEAVES, MinimalLeaves,
    evaluate_tree_specialized, evaluate_tree_tt_specialized, format_tree_sexp_nary,
    fuss_catalan_table, increment_leaf_code, leaf_code_to_fixed, pow_u64_const,
};
use crate::targets::{self, TargetMatch};
use expr_dag::cost::CostModel;
use expr_dag::egglog_runner;
use expr_dag::{Base, Eml, LeafPolicy, NodeId, SearchDag, Tt};
use rayon::prelude::*;
use std::fs;
use std::io::Write;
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
        var_values: &mut [NodeId; MAX_STACK_LEAVES],
        leaf_values: &mut [NodeId; MAX_STACK_LEAVES],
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
        var_values: &mut [NodeId; MAX_STACK_LEAVES],
        leaf_values: &mut [NodeId; MAX_STACK_LEAVES],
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
        match self.policy {
            LeafPolicy::Minimal => (self.target_vars + 2) as u64,
            LeafPolicy::FullExtendedReal => (self.target_vars + 4) as u64,
        }
    }

    #[inline]
    fn fill_values(
        self,
        dag: &mut SearchDag,
        eval_point: &[(i64, u64)],
        var_values: &mut [NodeId; MAX_STACK_LEAVES],
        leaf_values: &mut [NodeId; MAX_STACK_LEAVES],
    ) -> usize {
        debug_assert_eq!(eval_point.len(), self.target_vars);
        for idx in 0..self.target_vars {
            let (num, den) = eval_point[idx];
            var_values[idx] = dag.rat(num, den);
        }
        match self.policy {
            LeafPolicy::Minimal => {
                assert!(
                    self.target_vars + 2 <= MAX_STACK_LEAVES,
                    "minimal leaf map supports at most {} target variables",
                    MAX_STACK_LEAVES - 2
                );
                leaf_values[0] = dag.rat(1, 1);
                for idx in 0..self.target_vars {
                    leaf_values[idx + 1] = var_values[idx];
                }
                leaf_values[self.target_vars + 1] = dag.neginf();
                self.target_vars + 2
            }
            LeafPolicy::FullExtendedReal => {
                assert!(
                    self.target_vars + 4 <= MAX_STACK_LEAVES,
                    "full leaf map supports at most {} target variables",
                    MAX_STACK_LEAVES - 4
                );
                leaf_values[0] = dag.neginf();
                leaf_values[1] = dag.rat(0, 1);
                leaf_values[2] = dag.rat(1, 1);
                leaf_values[3] = dag.posinf();
                for idx in 0..self.target_vars {
                    leaf_values[idx + 4] = var_values[idx];
                }
                self.target_vars + 4
            }
        }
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
            TargetMatch::Dag(f) => result == f(dag, vars),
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
        NUM_LEAVES <= MAX_STACK_LEAVES,
        "CPU search uses fixed per-candidate scratch and supports at most \
         {MAX_STACK_LEAVES} leaves; K={k} for base '{}' has {NUM_LEAVES} leaves",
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
                            let mut var_stack = [NodeId::ZERO; MAX_STACK_LEAVES];
                            let mut leaf_stack_values = [NodeId::ZERO; MAX_STACK_LEAVES];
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
    match num_leaves {
        1 => fixed!(1),
        2 => fixed!(2),
        3 => fixed!(3),
        4 => fixed!(4),
        5 => fixed!(5),
        6 => fixed!(6),
        7 => fixed!(7),
        8 => fixed!(8),
        9 => fixed!(9),
        10 => fixed!(10),
        11 => fixed!(11),
        12 => fixed!(12),
        13 => fixed!(13),
        14 => fixed!(14),
        15 => fixed!(15),
        16 => fixed!(16),
        _ => panic!(
            "CPU search has no fixed leaf-count specialization for {num_leaves} leaves; \
             add a search_at_k_core_fixed_leaves dispatch arm"
        ),
    }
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
    if let Some(target) = StaticRatTarget::<1, 3>::from_target(target) {
        search_at_k_core(k, base, shape_counts, leaf_map, target, evaluator)
    } else if let Some(target) = StaticRatTarget::<2, 3>::from_target(target) {
        search_at_k_core(k, base, shape_counts, leaf_map, target, evaluator)
    } else if let Some(target) = StaticRatTarget::<3, 3>::from_target(target) {
        search_at_k_core(k, base, shape_counts, leaf_map, target, evaluator)
    } else {
        search_at_k_core(
            k,
            base,
            shape_counts,
            leaf_map,
            DynamicTarget { target },
            evaluator,
        )
    }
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
    match leaf_policy {
        LeafPolicy::Minimal => match target.target_vars {
            1 => search_at_k_with_leaf_map::<B, StaticLeafMap<MinimalLeaves, 1>, E, ARITY>(
                k,
                base,
                target,
                shape_counts,
                StaticLeafMap::new(),
                evaluator,
            ),
            2 => search_at_k_with_leaf_map::<B, StaticLeafMap<MinimalLeaves, 2>, E, ARITY>(
                k,
                base,
                target,
                shape_counts,
                StaticLeafMap::new(),
                evaluator,
            ),
            3 => search_at_k_with_leaf_map::<B, StaticLeafMap<MinimalLeaves, 3>, E, ARITY>(
                k,
                base,
                target,
                shape_counts,
                StaticLeafMap::new(),
                evaluator,
            ),
            _ => search_at_k_with_leaf_map::<B, DynamicLeafMap, E, ARITY>(
                k,
                base,
                target,
                shape_counts,
                DynamicLeafMap {
                    target_vars: target.target_vars,
                    policy: leaf_policy,
                },
                evaluator,
            ),
        },
        LeafPolicy::FullExtendedReal => match target.target_vars {
            1 => {
                search_at_k_with_leaf_map::<B, StaticLeafMap<FullExtendedRealLeaves, 1>, E, ARITY>(
                    k,
                    base,
                    target,
                    shape_counts,
                    StaticLeafMap::new(),
                    evaluator,
                )
            }
            2 => {
                search_at_k_with_leaf_map::<B, StaticLeafMap<FullExtendedRealLeaves, 2>, E, ARITY>(
                    k,
                    base,
                    target,
                    shape_counts,
                    StaticLeafMap::new(),
                    evaluator,
                )
            }
            3 => {
                search_at_k_with_leaf_map::<B, StaticLeafMap<FullExtendedRealLeaves, 3>, E, ARITY>(
                    k,
                    base,
                    target,
                    shape_counts,
                    StaticLeafMap::new(),
                    evaluator,
                )
            }
            _ => search_at_k_with_leaf_map::<B, DynamicLeafMap, E, ARITY>(
                k,
                base,
                target,
                shape_counts,
                DynamicLeafMap {
                    target_vars: target.target_vars,
                    policy: leaf_policy,
                },
                evaluator,
            ),
        },
    }
}

fn search_at_k(
    k: u32,
    base: &dyn Base,
    target: &targets::TargetDef,
    shape_counts: &[u64],
    leaf_policy: LeafPolicy,
) -> Vec<(String, u32)> {
    match base.name() {
        "eml" => search_at_k_specialized::<Eml, GenericTreeEval, 2>(
            k,
            &Eml,
            target,
            shape_counts,
            leaf_policy,
            GenericTreeEval,
        ),
        "tt" => search_at_k_specialized::<Tt, TtTreeEval, 3>(
            k,
            &Tt,
            target,
            shape_counts,
            leaf_policy,
            TtTreeEval,
        ),
        name => panic!(
            "CPU search has no compile-time specialization for base '{name}'; \
             add a FixedSearchBase impl and search_at_k dispatch arm"
        ),
    }
}

// reduce and assemble_preamble are in expr_dag::egglog_runner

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
}

/// Load existing reductions.csv if it exists.
fn load_cache(path: &str) -> std::collections::HashMap<String, CachedEntry> {
    let mut cache = std::collections::HashMap::new();
    let content = match fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return cache,
    };
    for line in content.lines().skip(1) {
        let cols: Vec<&str> = line.splitn(4, ',').collect();
        if cols.len() == 4 {
            cache.insert(
                cols[0].to_string(),
                CachedEntry {
                    k: cols[1].parse().unwrap_or(0),
                    sexp: cols[2].to_string(),
                    reduction: cols[3].to_string(),
                },
            );
        }
    }
    cache
}

// assemble_preamble is in expr_dag::egglog_runner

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
    let preamble = egglog_runner::assemble_preamble(base, cost_model, rule_files);

    let all_targets = [
        "exp", "ln", "neg", "recip", "sub", "add", "mul", "div", "sqr", "half", "sqrt",
    ];
    let target_names: Vec<&str> = if target_list == "all" {
        all_targets.to_vec()
    } else {
        target_list.split(',').collect()
    };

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
        if cache.contains_key(*name) {
            eprintln!("=== {name}: cached (K={}) ===", cache[*name].k);
            continue;
        }

        let target = match targets::get_target(name) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("  {name}: {e}, skipping");
                continue;
            }
        };

        #[cfg(feature = "gpu")]
        if use_gpu && !gpu_search::gpu_search_rewrite_supports_target(name) {
            eprintln!(
                "  {name}: GPU rewrite kernel does not support this target yet; \
                 supported targets are {}; skipping",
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

        // Reduce via egglog
        let reduction = match egglog_runner::reduce(&preamble, sexp) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("  {name}: reduction failed: {e}");
                format!("/* reduction failed: {e} */")
            }
        };
        eprintln!("  {name}: reduced to {reduction}");

        cache.insert(
            name.to_string(),
            CachedEntry {
                k: *k,
                sexp: sexp.clone(),
                reduction,
            },
        );
    }

    // Write reductions.csv (all cached entries, preserving those not in current target list)
    let mut reductions_file = fs::File::create(reductions_path).unwrap_or_else(|e| {
        eprintln!("Error creating {reductions_path}: {e}");
        std::process::exit(1);
    });
    writeln!(reductions_file, "target,k,sexp,reduction").unwrap();
    // Write current targets first (in order), then any extras from cache
    let mut written: std::collections::HashSet<String> = std::collections::HashSet::new();
    for name in &target_names {
        if let Some(entry) = cache.get(*name) {
            writeln!(
                reductions_file,
                "{name},{},{},{}",
                entry.k, entry.sexp, entry.reduction
            )
            .unwrap();
            written.insert(name.to_string());
        }
    }
    for (name, entry) in &cache {
        if !written.contains(name) {
            writeln!(
                reductions_file,
                "{name},{},{},{}",
                entry.k, entry.sexp, entry.reduction
            )
            .unwrap();
        }
    }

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
