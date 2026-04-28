//! Instruction-level profiling of the tree search hot path.
//!
//! Run: PATH="$HOME/.cargo/bin:$PATH" cargo bench -p tree-search
//! Analyze: callgrind_annotate target/gungraun/.../callgrind.*.out

use gungraun::prelude::*;
use std::hint::black_box;
use std::marker::PhantomData;

use expr_dag::{Base, DagOps, Eml, ExprDag, LeafKind, NodeId, SearchDag, Tt};
use tree_search::enumerate::{
    FixedLeafPolicy, FixedSearchBase, MAX_STACK_LEAVES, MinimalLeaves, evaluate_tree_specialized,
    fuss_catalan_table, leaf_code_to_stack,
};

// ── Realistic hot path: evaluate a K=17 tree at one eval point ───────────

/// The actual hot path: decode leaves, build DAG, evaluate tree, check target.
/// This is what runs 375M times during `search 17 mul`.
fn hot_path_k17_single_eval(dag: &mut ExprDag) -> bool {
    let eml = Eml;
    dag.clear();

    // Leaves for eval point x=2, y=3
    let one = dag.rat(1, 1);
    let x = dag.rat(2, 1);
    let y = dag.rat(3, 1);
    let neginf = dag.neginf();

    // Evaluate the K=17 mul witness tree:
    // eml(eml(-∞, eml(eml(eml(1, eml(eml(1, eml(-∞, x)), 1)), y), 1)), 1)
    // which equals x*y = 6
    let t1 = eml.apply(dag, neginf, x); // eml(-∞, x)
    let t2 = eml.apply(dag, one, t1); // eml(1, eml(-∞, x))
    let t3 = eml.apply(dag, t2, one); // eml(eml(1, eml(-∞, x)), 1)
    let t4 = eml.apply(dag, one, t3); // eml(1, ...)
    let t5 = eml.apply(dag, t4, y); // eml(..., y)
    let t6 = eml.apply(dag, t5, one); // eml(..., 1)
    let t7 = eml.apply(dag, neginf, t6); // eml(-∞, ...)
    let result = eml.apply(dag, t7, one); // eml(..., 1)

    dag.is_rat(result, 6, 1) // should be true: 2*3 = 6
}

/// Same tree but with a non-matching leaf assignment (the common case).
/// Most trees at K=17 don't match — this measures the reject path.
fn hot_path_k17_nonmatch(dag: &mut ExprDag) -> bool {
    let eml = Eml;
    dag.clear();

    let one = dag.rat(1, 1);
    let x = dag.rat(2, 1);
    let y = dag.rat(3, 1);

    // A typical non-matching K=9 tree (no NegInf): eml(eml(eml(eml(x, y), x), y), one)
    let t1 = eml.apply(dag, x, y);
    let t2 = eml.apply(dag, t1, x);
    let t3 = eml.apply(dag, t2, y);
    let result = eml.apply(dag, t3, one);

    dag.is_rat(result, 6, 1) // false: this tree doesn't compute x*y
}

// ── Component benchmarks ─────────────────────────────────────────────────

/// Isolate: just the EML apply (exp + ln + sub with normalization)
fn eml_apply_chain(dag: &mut ExprDag) -> NodeId {
    let eml = Eml;
    let one = dag.rat(1, 1);
    let x = dag.rat(2, 1);
    // 4 chained EML applications (K=9)
    let t1 = eml.apply(dag, one, x);
    let t2 = eml.apply(dag, t1, one);
    let t3 = eml.apply(dag, one, t2);
    eml.apply(dag, t3, one)
}

/// Isolate: just intern (hash + probe + insert)
fn intern_chain(dag: &mut ExprDag) {
    // 8 intern calls of different Expr values
    dag.rat(1, 1);
    dag.rat(2, 1);
    dag.rat(3, 1);
    dag.rat(5, 1);
    dag.rat(7, 1);
    dag.rat(11, 1);
    dag.rat(13, 1);
    dag.rat(17, 1);
}

/// Isolate: just exp normalization paths
fn exp_normalization(dag: &mut ExprDag) {
    let zero = dag.rat(0, 1);
    let one = dag.rat(1, 1);
    let x = dag.rat(2, 1);
    let neginf = dag.neginf();

    dag.exp(zero); // exp(0) → 1 (fast path)
    dag.exp(neginf); // exp(-∞) → 0 (fast path)
    let ln_x = dag.ln(x);
    dag.exp(ln_x); // exp(ln(x)) → x (cancellation)
    dag.exp(one); // exp(1) → Exp(1) (no simplification, intern)
}

/// Isolate: just sub normalization paths
fn sub_normalization(dag: &mut ExprDag) {
    let one = dag.rat(1, 1);
    let two = dag.rat(2, 1);
    let three = dag.rat(3, 1);
    let zero = dag.rat(0, 1);

    dag.sub(two, one); // 2 - 1 = 1 (rational arithmetic)
    dag.sub(one, one); // 1 - 1 = 0 (identity)
    dag.sub(two, zero); // 2 - 0 = 2 (zero removal)
    let ln2 = dag.ln(two);
    let ln3 = dag.ln(three);
    dag.sub(ln2, ln3); // ln(2) - ln(3) = ln(2/3) (log collapse)
    dag.sub(zero, ln2); // 0 - ln(2) = ln(1/2) (neg-log)
}

enum EnumerationCase {
    Eml(FixedEnumerationCase<Eml, 2>),
    Tt(FixedEnumerationCase<Tt, 3>),
}

struct FixedEnumerationCase<B, const ARITY: usize> {
    base: B,
    num_leaves: u32,
    shape_rank: u64,
    leaf_code: [u8; MAX_STACK_LEAVES],
    leaf_len: usize,
    dag: Box<SearchDag>,
    leaf_values: [NodeId; MAX_STACK_LEAVES],
    leaf_value_len: usize,
    shape_counts: Vec<u64>,
}

struct EnumerationDecodeCase<B, P, const ARITY: usize, const TARGET_VARS: usize> {
    base: B,
    num_leaves: u32,
    shape_rank: u64,
    leaf_code: u64,
    eval_point: Vec<(i64, u64)>,
    dag: Box<SearchDag>,
    _leaf_policy: PhantomData<P>,
    shape_counts: Vec<u64>,
}

fn leaf_value<D: DagOps + ?Sized>(dag: &mut D, kind: LeafKind, vars: &[NodeId]) -> NodeId {
    match kind {
        LeafKind::One => dag.rat(1, 1),
        LeafKind::Zero => dag.rat(0, 1),
        LeafKind::NegInf => dag.neginf(),
        LeafKind::PosInf => dag.posinf(),
        LeafKind::Var(idx) => vars[idx],
    }
}

fn setup_fixed_enumeration_case<B, const ARITY: usize>(
    base: B,
    target_vars: usize,
    k: u32,
    shape_rank: u64,
    leaf_code: u64,
) -> FixedEnumerationCase<B, ARITY>
where
    B: FixedSearchBase<ARITY>,
{
    let num_internal = ((k - 1) as usize) / ARITY;
    let num_leaves = ((ARITY - 1) * num_internal + 1) as u32;
    let shape_counts = fuss_catalan_table(ARITY, num_internal);
    let leaves = base.leaves_for(target_vars);
    assert!(leaves.len() <= MAX_STACK_LEAVES);
    let (leaf_code, leaf_len) = leaf_code_to_stack(num_leaves, leaf_code, leaves.len() as u64);
    let mut dag = Box::new(SearchDag::new());
    let var0 = dag.rat(2, 1);
    let var1 = dag.rat(3, 1);
    let var2 = dag.rat(5, 1);
    let vars = [var0, var1, var2];
    let mut leaf_values = [NodeId::ZERO; MAX_STACK_LEAVES];
    for (slot, leaf) in leaf_values.iter_mut().zip(leaves.iter()) {
        *slot = leaf_value(dag.as_mut(), leaf.kind, &vars);
    }
    FixedEnumerationCase {
        base,
        num_leaves,
        shape_rank,
        leaf_code,
        leaf_len,
        dag,
        leaf_values,
        leaf_value_len: leaves.len(),
        shape_counts,
    }
}

fn setup_enumeration_case(kind: u8) -> EnumerationCase {
    match kind {
        0 => EnumerationCase::Eml(setup_fixed_enumeration_case::<Eml, 2>(Eml, 2, 9, 9, 313)),
        1 => EnumerationCase::Tt(setup_fixed_enumeration_case::<Tt, 3>(Tt, 3, 10, 7, 9_123)),
        _ => unreachable!("unknown enumeration benchmark case"),
    }
}

fn setup_enumeration_decode_case(kind: u8) -> EnumerationDecodeCase<Eml, MinimalLeaves, 2, 2> {
    let (k, shape_rank, leaf_code): (u32, u64, u64) = match kind {
        // Existing hot path: stack leaf-code decode.
        0 => (17, 1_337, 51_313),
        // Regression guard for the largest fixed-scratch leaf decode.
        // Binary K=31 has exactly MAX_STACK_LEAVES leaves.
        1 => (31, 12_345, 0x1234_5678),
        _ => unreachable!("unknown enumeration decode benchmark case"),
    };
    let base = Eml;
    let num_internal = ((k - 1) as usize) / 2;
    let num_leaves = num_internal as u32 + 1;
    let shape_counts = fuss_catalan_table(2, num_internal);

    EnumerationDecodeCase {
        base,
        num_leaves,
        shape_rank,
        leaf_code,
        eval_point: vec![(2, 1), (3, 1)],
        dag: Box::new(SearchDag::new()),
        _leaf_policy: PhantomData,
        shape_counts,
    }
}

fn evaluate_fixed_enumeration_case<B, const ARITY: usize>(
    mut case: FixedEnumerationCase<B, ARITY>,
) -> NodeId
where
    B: FixedSearchBase<ARITY>,
{
    let mut leaf_offset = 0usize;
    evaluate_tree_specialized::<B, ARITY>(
        &case.base,
        case.dag.as_mut(),
        case.num_leaves,
        case.shape_rank,
        &case.leaf_code[..case.leaf_len],
        &mut leaf_offset,
        &case.leaf_values[..case.leaf_value_len],
        &case.shape_counts,
    )
}

fn evaluate_enumeration_case(case: EnumerationCase) -> NodeId {
    match case {
        EnumerationCase::Eml(case) => evaluate_fixed_enumeration_case::<Eml, 2>(case),
        EnumerationCase::Tt(case) => evaluate_fixed_enumeration_case::<Tt, 3>(case),
    }
}

fn evaluate_enumeration_decode_case<B, P, const ARITY: usize, const TARGET_VARS: usize>(
    mut case: EnumerationDecodeCase<B, P, ARITY, TARGET_VARS>,
) -> NodeId
where
    B: FixedSearchBase<ARITY>,
    P: FixedLeafPolicy<TARGET_VARS>,
{
    let num_types = P::num_types();
    assert!(case.num_leaves as usize <= MAX_STACK_LEAVES);
    assert!(TARGET_VARS <= MAX_STACK_LEAVES);
    assert!(num_types as usize <= MAX_STACK_LEAVES);
    let (leaf_stack, leaf_len) = leaf_code_to_stack(case.num_leaves, case.leaf_code, num_types);
    let leaf_code = &leaf_stack[..leaf_len];

    case.dag.clear();
    let mut var_stack = [NodeId::ZERO; MAX_STACK_LEAVES];
    let mut leaf_stack_values = [NodeId::ZERO; MAX_STACK_LEAVES];
    let leaf_value_len = P::fill_values(
        case.dag.as_mut(),
        &case.eval_point,
        &mut var_stack,
        &mut leaf_stack_values,
    );
    let leaf_values = &leaf_stack_values[..leaf_value_len];

    let mut leaf_offset = 0usize;
    evaluate_tree_specialized::<B, ARITY>(
        &case.base,
        case.dag.as_mut(),
        case.num_leaves,
        case.shape_rank,
        leaf_code,
        &mut leaf_offset,
        leaf_values,
        &case.shape_counts,
    )
}

// ── Benchmark definitions ────────────────────────────────────────────────

#[library_benchmark]
fn bench_hot_path_match() -> bool {
    let mut dag = ExprDag::with_capacity(40);
    black_box(hot_path_k17_single_eval(black_box(&mut dag)))
}

#[library_benchmark]
fn bench_hot_path_nonmatch() -> bool {
    let mut dag = ExprDag::with_capacity(40);
    black_box(hot_path_k17_nonmatch(black_box(&mut dag)))
}

#[library_benchmark]
fn bench_eml_apply_chain() -> NodeId {
    let mut dag = ExprDag::with_capacity(33);
    black_box(eml_apply_chain(black_box(&mut dag)))
}

#[library_benchmark]
fn bench_intern_8() {
    let mut dag = ExprDag::with_capacity(16);
    black_box(intern_chain(black_box(&mut dag)));
}

#[library_benchmark]
fn bench_exp_normalization() {
    let mut dag = ExprDag::with_capacity(16);
    black_box(exp_normalization(black_box(&mut dag)));
}

#[library_benchmark]
fn bench_sub_normalization() {
    let mut dag = ExprDag::with_capacity(16);
    black_box(sub_normalization(black_box(&mut dag)));
}

#[library_benchmark]
#[bench::eml_k9(args = [0], setup = setup_enumeration_case)]
#[bench::tt_k10(args = [1], setup = setup_enumeration_case)]
fn bench_nary_enumeration_eval(case: EnumerationCase) -> NodeId {
    black_box(evaluate_enumeration_case(black_box(case)))
}

#[library_benchmark]
#[bench::eml_k17_stack_decode(args = [0], setup = setup_enumeration_decode_case)]
#[bench::eml_k31_max_stack_decode(args = [1], setup = setup_enumeration_decode_case)]
fn bench_nary_enumeration_decode_eval(
    case: EnumerationDecodeCase<Eml, MinimalLeaves, 2, 2>,
) -> NodeId {
    black_box(evaluate_enumeration_decode_case(black_box(case)))
}

library_benchmark_group!(
    name = hot_path;
    benchmarks =
        bench_hot_path_match,
        bench_hot_path_nonmatch,
        bench_eml_apply_chain,
        bench_intern_8,
        bench_exp_normalization,
        bench_sub_normalization,
        bench_nary_enumeration_eval,
        bench_nary_enumeration_decode_eval
);

main!(library_benchmark_groups = hot_path);
