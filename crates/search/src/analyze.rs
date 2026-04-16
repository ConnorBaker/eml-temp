//! GPU filter analysis: characterize false positive sources.
//!
//! Evaluates every tree at a given K in both f32 (CPU-style) and exact
//! rational (ExprDag), then classifies results. Key finding: CPU f32 and
//! GPU f32 (CUDA expf/logf) produce DIFFERENT results due to ULP-level
//! differences in math library implementations. The analysis quantifies
//! the CPU f32 behavior; the GPU false positive rate is higher due to
//! CUDA math function rounding differences.

use crate::enumerate::{catalan_table, evaluate_tree, leaf_code_to_stack};
use crate::targets::{self, TargetMatch};
use expr_dag::{Base, ExprDag, Leaf, NodeId};
use std::collections::HashMap;

/// Evaluate a tree in f32 on CPU, with clamped exp matching the GPU kernel.
///
/// NOTE: CPU f32 math (libm expf/logf) differs from CUDA expf/logf by up to
/// 2 ULP per operation. Over a tree with D eml operations, this compounds to
/// up to 2*D ULP total error vs GPU. This function models CPU behavior, not
/// GPU behavior exactly.
///
/// `type_values`: f32 value for each leaf TYPE (indexed by type, not position).
///   Matches the GPU's `test_vals[pt * num_types + type_idx]`.
/// `leaf_code`: maps position → type index (from leaf_code_to_stack).
fn eval_tree_f32(
    num_leaves: u32,
    shape_rank: u64,
    type_values: &[f32],
    leaf_code: &[u8],
    catalan: &[u64],
) -> f32 {
    eval_tree_f32_inner(
        num_leaves,
        shape_rank,
        type_values,
        leaf_code,
        &mut 0,
        catalan,
    )
}

fn eval_tree_f32_inner(
    num_leaves: u32,
    shape_rank: u64,
    type_values: &[f32],
    leaf_code: &[u8],
    leaf_offset: &mut usize,
    catalan: &[u64],
) -> f32 {
    if num_leaves == 1 {
        let type_idx = leaf_code[*leaf_offset] as usize;
        *leaf_offset += 1;
        return type_values[type_idx];
    }
    let n = num_leaves as usize;
    let mut remaining = shape_rank;
    let mut left_leaves = 1usize;
    loop {
        let block = catalan[left_leaves - 1].saturating_mul(catalan[n - 1 - left_leaves]);
        if remaining < block {
            let left_rank = remaining / catalan[n - 1 - left_leaves];
            let right_rank = remaining % catalan[n - 1 - left_leaves];
            let left = eval_tree_f32_inner(
                left_leaves as u32,
                left_rank,
                type_values,
                leaf_code,
                leaf_offset,
                catalan,
            );
            let right = eval_tree_f32_inner(
                (n - left_leaves) as u32,
                right_rank,
                type_values,
                leaf_code,
                leaf_offset,
                catalan,
            );
            // Match GPU kernel: fminf(expf(left), 1e30f) - logf(right)
            return left.exp().min(1e30f32) - right.ln();
        }
        remaining -= block;
        left_leaves += 1;
    }
}

/// Evaluate a tree in f64, unclamped.
fn eval_tree_f64(
    num_leaves: u32,
    shape_rank: u64,
    type_values: &[f64],
    leaf_code: &[u8],
    catalan: &[u64],
) -> f64 {
    eval_tree_f64_inner(
        num_leaves,
        shape_rank,
        type_values,
        leaf_code,
        &mut 0,
        catalan,
    )
}

fn eval_tree_f64_inner(
    num_leaves: u32,
    shape_rank: u64,
    type_values: &[f64],
    leaf_code: &[u8],
    leaf_offset: &mut usize,
    catalan: &[u64],
) -> f64 {
    if num_leaves == 1 {
        let type_idx = leaf_code[*leaf_offset] as usize;
        *leaf_offset += 1;
        return type_values[type_idx];
    }
    let n = num_leaves as usize;
    let mut remaining = shape_rank;
    let mut left_leaves = 1usize;
    loop {
        let block = catalan[left_leaves - 1].saturating_mul(catalan[n - 1 - left_leaves]);
        if remaining < block {
            let left_rank = remaining / catalan[n - 1 - left_leaves];
            let right_rank = remaining % catalan[n - 1 - left_leaves];
            let left = eval_tree_f64_inner(
                left_leaves as u32,
                left_rank,
                type_values,
                leaf_code,
                leaf_offset,
                catalan,
            );
            let right = eval_tree_f64_inner(
                (n - left_leaves) as u32,
                right_rank,
                type_values,
                leaf_code,
                leaf_offset,
                catalan,
            );
            return left.exp() - right.ln();
        }
        remaining -= block;
        left_leaves += 1;
    }
}

fn leaf_value_f64(kind: u8, x: f64, y: f64) -> f64 {
    match kind {
        0 => 1.0,
        1 => x,
        2 => y,
        3 => f64::NEG_INFINITY,
        _ => 0.0,
    }
}

/// GPU test points, matching launch.rs exactly.
struct TestSetup {
    points: Vec<(f64, f64)>,
    target_f64: Vec<f64>,
    target_f32: Vec<f32>,
    leaves: Vec<Leaf>,
    leaf_kinds: Vec<u8>,
}

fn setup_test_points(target: &targets::TargetDef, base: &dyn Base) -> TestSetup {
    let leaves = if target.binary {
        base.leaves()
    } else {
        base.unary_leaves()
    };

    let leaf_kinds: Vec<u8> = leaves
        .iter()
        .map(|l| match l.sexp {
            "(One)" => 0,
            "(Var 0)" => 1,
            "(Var 1)" => 2,
            "(NegInf)" => 3,
            _ => 0,
        })
        .collect();

    // Must match launch.rs exactly
    let points: Vec<(f64, f64)> = if target.binary {
        vec![(0.3, 0.7), (0.8, 0.2), (0.15, 0.55), (0.6, 0.4)]
    } else {
        vec![(0.25, 0.0), (0.49, 0.0), (0.73, 0.0), (0.11, 0.0)]
    };

    let compute = |desc: &str, x: f64, y: f64| -> f64 {
        match desc {
            "x + y" => x + y,
            "x - y" => x - y,
            "x * y" => x * y,
            "x / y" => x / y,
            "-x" => -x,
            "1/x" => 1.0 / x,
            "x^2" => x * x,
            "x/2" => x / 2.0,
            "sqrt(x)" => x.sqrt(),
            "exp(x)" => x.exp(),
            "ln(x)" => x.ln(),
            _ => f64::NAN,
        }
    };

    let target_f64: Vec<f64> = points
        .iter()
        .map(|&(x, y)| compute(target.desc, x, y))
        .collect();
    let target_f32: Vec<f32> = target_f64.iter().map(|&v| v as f32).collect();

    TestSetup {
        points,
        target_f64,
        target_f32,
        leaves,
        leaf_kinds,
    }
}

struct AnalysisStats {
    total: u64,
    non_finite: u64,
    rejected: u64,
    true_hits: u64,
    false_positives: u64,
    // FP breakdown
    fp_dag_normalizes: u64,
    fp_near_miss: u64,
    fp_precision: u64,
    // NegInf leaf counts for FPs
    fp_neginf_counts: HashMap<u32, u64>,
    // Max |f32 - target_f32| per FP tree
    fp_max_errors: Vec<f32>,
}

impl AnalysisStats {
    fn new() -> Self {
        Self {
            total: 0,
            non_finite: 0,
            rejected: 0,
            true_hits: 0,
            false_positives: 0,
            fp_dag_normalizes: 0,
            fp_near_miss: 0,
            fp_precision: 0,
            fp_neginf_counts: HashMap::new(),
            fp_max_errors: Vec::new(),
        }
    }

    fn print_report(&self, k: u32, target_name: &str, target: &targets::TargetDef, epsilon: f32) {
        let filter_passes = self.true_hits + self.false_positives;
        let filter_pass_pct = if self.total > 0 {
            100.0 * filter_passes as f64 / self.total as f64
        } else {
            0.0
        };
        let fp_pct = if self.total > 0 {
            100.0 * self.false_positives as f64 / self.total as f64
        } else {
            0.0
        };

        eprintln!("=== K={k}, target={target_name} ({}) ===", target.desc);
        eprintln!("Epsilon: {epsilon}");
        eprintln!();
        eprintln!("Total trees:      {:>12}", self.total);
        eprintln!(
            "  Non-finite:     {:>12} (NaN/Inf → rejected)",
            self.non_finite
        );
        eprintln!(
            "  Rejected:       {:>12} (finite but outside epsilon)",
            self.rejected
        );
        eprintln!(
            "  Filter passes:  {:>12} ({filter_pass_pct:.4}%)",
            filter_passes
        );
        eprintln!("    True hits:    {:>12}", self.true_hits);
        eprintln!(
            "    False pos:    {:>12} ({fp_pct:.4}%)",
            self.false_positives
        );
        eprintln!();

        if self.false_positives > 0 {
            eprintln!("--- False positive causes (CPU f32) ---");
            eprintln!(
                "  DAG normalizes (exp/ln cancel, a-a=0):  {:>8} ({:.1}%)",
                self.fp_dag_normalizes,
                100.0 * self.fp_dag_normalizes as f64 / self.false_positives as f64
            );
            eprintln!(
                "  Near miss (f64 within 1e-6 of target):  {:>8} ({:.1}%)",
                self.fp_near_miss,
                100.0 * self.fp_near_miss as f64 / self.false_positives as f64
            );
            eprintln!(
                "  f32 precision coincidence:              {:>8} ({:.1}%)",
                self.fp_precision,
                100.0 * self.fp_precision as f64 / self.false_positives as f64
            );
            eprintln!();

            eprintln!("--- NegInf leaf count in false positives ---");
            let mut counts: Vec<_> = self.fp_neginf_counts.iter().collect();
            counts.sort_by_key(|(k, _)| **k);
            for (ni_count, freq) in &counts {
                eprintln!(
                    "  {ni_count} NegInf leaves: {freq:>8} ({:.1}%)",
                    100.0 * **freq as f64 / self.false_positives as f64
                );
            }
            eprintln!();

            if !self.fp_max_errors.is_empty() {
                let mut sorted = self.fp_max_errors.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let n = sorted.len();
                eprintln!("--- Max |f32 - target| per FP tree ---");
                eprintln!("  min:    {:.2e}", sorted[0]);
                eprintln!("  p25:    {:.2e}", sorted[n / 4]);
                eprintln!("  median: {:.2e}", sorted[n / 2]);
                eprintln!("  p75:    {:.2e}", sorted[3 * n / 4]);
                eprintln!("  max:    {:.2e}", sorted[n - 1]);
            }
        }
    }
}

fn analyze_single_k(
    base: &dyn Base,
    target: &targets::TargetDef,
    k: u32,
    epsilon: f32,
) -> AnalysisStats {
    let setup = setup_test_points(target, base);
    let catalan = catalan_table(20);

    let num_leaves = (k + 1) / 2;
    let n = num_leaves as usize;
    let num_shapes = catalan[n - 1];
    let num_types = setup.leaves.len() as u64;
    let num_assignments = num_types.pow(num_leaves);

    let mut stats = AnalysisStats::new();
    stats.total = num_shapes * num_assignments;

    let dag_capacity = 4 + n * 3;
    let mut dag = ExprDag::with_capacity(dag_capacity);

    for shape in 0..num_shapes {
        for assign in 0..num_assignments {
            let (leaf_arr, _) = leaf_code_to_stack(num_leaves, assign, num_types);

            // --- f32 evaluation (CPU libm, not CUDA) ---
            let mut f32_pass = true;
            let mut any_non_finite = false;
            let mut max_error: f32 = 0.0;

            for (pt_idx, &(x, y)) in setup.points.iter().enumerate() {
                let type_vals_f32: Vec<f32> = setup
                    .leaf_kinds
                    .iter()
                    .map(|&kind| leaf_value_f64(kind, x, y) as f32)
                    .collect();

                let r_f32 = eval_tree_f32(num_leaves, shape, &type_vals_f32, &leaf_arr, &catalan);

                if !r_f32.is_finite() {
                    any_non_finite = true;
                    f32_pass = false;
                    break;
                }

                let err = (r_f32 - setup.target_f32[pt_idx]).abs();
                max_error = max_error.max(err);
                if err >= epsilon {
                    f32_pass = false;
                    break;
                }
            }

            if any_non_finite {
                stats.non_finite += 1;
                continue;
            }
            if !f32_pass {
                stats.rejected += 1;
                continue;
            }

            // --- ExprDag evaluation (exact rational) ---
            let mut exact_match = true;
            for (pi, &(xn, xd, yn, yd)) in target.eval_points.iter().enumerate() {
                dag.clear();
                let mut leaf_values = [NodeId::ZERO; 4];
                for (i, &kind) in setup.leaf_kinds.iter().enumerate() {
                    leaf_values[i] = match kind {
                        0 => dag.rat(1, 1),
                        1 => dag.rat(xn, xd),
                        2 => dag.rat(yn, yd),
                        3 => dag.neginf(),
                        _ => dag.rat(0, 1),
                    };
                }
                let mut off = 0;
                let result = evaluate_tree(
                    base,
                    &mut dag,
                    num_leaves,
                    shape,
                    &leaf_arr,
                    &mut off,
                    &leaf_values[..setup.leaf_kinds.len()],
                    &catalan,
                );
                let ok = match &target.targets[pi] {
                    TargetMatch::Rat(p, q) => dag.is_rat(result, *p, *q),
                    TargetMatch::Dag(f) => result == f(&mut dag, leaf_values[1], leaf_values[2]),
                };
                if !ok {
                    exact_match = false;
                    break;
                }
            }

            if exact_match {
                stats.true_hits += 1;
            } else {
                stats.false_positives += 1;
                stats.fp_max_errors.push(max_error);

                let ni_count = (0..n)
                    .filter(|&i| setup.leaf_kinds[leaf_arr[i] as usize] == 3)
                    .count() as u32;
                *stats.fp_neginf_counts.entry(ni_count).or_insert(0) += 1;

                // Classify: does f64 also land near the target?
                let mut f64_near_target = true;
                for (pt_idx, &(x, y)) in setup.points.iter().enumerate() {
                    let type_vals_f64: Vec<f64> = setup
                        .leaf_kinds
                        .iter()
                        .map(|&kind| leaf_value_f64(kind, x, y))
                        .collect();

                    let r_f64 =
                        eval_tree_f64(num_leaves, shape, &type_vals_f64, &leaf_arr, &catalan);

                    if !r_f64.is_finite() || (r_f64 - setup.target_f64[pt_idx]).abs() > 1e-6 {
                        f64_near_target = false;
                    }
                }

                if f64_near_target {
                    stats.fp_near_miss += 1;
                } else {
                    // f64 disagrees. Check if ExprDag gives Undef/Inf
                    let mut dag_gives_special = false;
                    for &(xn, xd, yn, yd) in &target.eval_points {
                        dag.clear();
                        let mut lv = [NodeId::ZERO; 4];
                        for (i, &kind) in setup.leaf_kinds.iter().enumerate() {
                            lv[i] = match kind {
                                0 => dag.rat(1, 1),
                                1 => dag.rat(xn, xd),
                                2 => dag.rat(yn, yd),
                                3 => dag.neginf(),
                                _ => dag.rat(0, 1),
                            };
                        }
                        let mut off = 0;
                        let result = evaluate_tree(
                            base,
                            &mut dag,
                            num_leaves,
                            shape,
                            &leaf_arr,
                            &mut off,
                            &lv[..setup.leaf_kinds.len()],
                            &catalan,
                        );
                        if dag.is_undef(result)
                            || matches!(
                                dag.get(result),
                                expr_dag::Expr::NegInf | expr_dag::Expr::PosInf
                            )
                        {
                            dag_gives_special = true;
                            break;
                        }
                    }

                    if dag_gives_special {
                        stats.fp_dag_normalizes += 1;
                    } else {
                        stats.fp_precision += 1;
                    }
                }
            }
        }
    }

    stats
}

/// The `analyze` subcommand.
pub fn cmd_analyze(base: &dyn Base, target_name: &str, k: u32, epsilon: f32, sweep: bool) {
    let target = match targets::get_target(target_name) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Error: {e}");
            return;
        }
    };

    if sweep {
        eprintln!(
            "Sweep: base={}, target={}, K=1..{}, epsilon={}",
            base.name(),
            target.desc,
            k,
            epsilon
        );
        println!(
            "{:>3} {:>12} {:>10} {:>10} {:>6} {:>10} {:>8}",
            "K", "total", "non_fin", "rejected", "hits", "FP_cpu", "FP%"
        );
        println!("{}", "-".repeat(65));
        for ki in (1..=k).step_by(2) {
            let stats = analyze_single_k(base, &target, ki, epsilon);
            let fp_pct = if stats.total > 0 {
                100.0 * stats.false_positives as f64 / stats.total as f64
            } else {
                0.0
            };
            println!(
                "{:>3} {:>12} {:>10} {:>10} {:>6} {:>10} {:>7.3}%",
                ki,
                stats.total,
                stats.non_finite,
                stats.rejected,
                stats.true_hits,
                stats.false_positives,
                fp_pct,
            );
        }
    } else {
        let stats = analyze_single_k(base, &target, k, epsilon);
        stats.print_report(k, target_name, &target, epsilon);
    }
}
