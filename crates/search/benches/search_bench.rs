//! Instruction-level profiling of the tree search hot path.
//!
//! Run: PATH="$HOME/.cargo/bin:$PATH" cargo bench -p tree-search
//! Analyze: callgrind_annotate target/gungraun/.../callgrind.*.out

use gungraun::prelude::*;
use std::hint::black_box;

use expr_dag::{Base, Eml, ExprDag, NodeId};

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

library_benchmark_group!(
    name = hot_path;
    benchmarks =
        bench_hot_path_match,
        bench_hot_path_nonmatch,
        bench_eml_apply_chain,
        bench_intern_8,
        bench_exp_normalization,
        bench_sub_normalization
);

main!(library_benchmark_groups = hot_path);
