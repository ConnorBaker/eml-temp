//! Target function definitions for tree search.
//!
//! Targets are base-independent — they describe what the function
//! should compute, not how it's decomposed.

use std::borrow::Cow;

use expr_dag::target_catalog::{self, TargetKind};
use expr_dag::{DagOps, NodeId};

#[cfg(test)]
use expr_dag::ExprDag;

#[derive(Clone, Copy)]
pub enum TargetMatch {
    Rat(i64, u64),
    Dag(fn(&mut dyn DagOps, &[NodeId]) -> NodeId),
}

pub struct TargetDef {
    pub desc: &'static str,
    pub c_expr: &'static str,
    pub target_vars: usize,
    pub eval_points: Vec<Vec<(i64, u64)>>,
    pub targets: Vec<TargetMatch>,
}

impl TargetDef {
    pub fn c_args(&self) -> String {
        c_args_for_vars(self.target_vars)
    }
}

pub fn c_var_name(idx: usize) -> Cow<'static, str> {
    match idx {
        0 => Cow::Borrowed("x"),
        1 => Cow::Borrowed("y"),
        2 => Cow::Borrowed("z"),
        3 => Cow::Borrowed("w"),
        _ => Cow::Owned(format!("v{idx}")),
    }
}

pub fn c_args_for_vars(target_vars: usize) -> String {
    assert!(target_vars > 0, "targets must expose at least one variable");
    (0..target_vars)
        .map(|idx| format!("double {}", c_var_name(idx).as_ref()))
        .collect::<Vec<_>>()
        .join(", ")
}

fn points1(points: &[(i64, u64)]) -> Vec<Vec<(i64, u64)>> {
    points.iter().map(|&x| vec![x]).collect()
}

fn points2(points: &[((i64, u64), (i64, u64))]) -> Vec<Vec<(i64, u64)>> {
    points.iter().map(|&(x, y)| vec![x, y]).collect()
}

fn rats(values: &[(i64, u64)]) -> Vec<TargetMatch> {
    values
        .iter()
        .map(|&(p, q)| TargetMatch::Rat(p, q))
        .collect()
}

fn dag_targets(count: usize, f: fn(&mut dyn DagOps, &[NodeId]) -> NodeId) -> Vec<TargetMatch> {
    (0..count).map(|_| TargetMatch::Dag(f)).collect()
}

fn target(
    kind: TargetKind,
    desc: &'static str,
    c_expr: &'static str,
    eval_points: Vec<Vec<(i64, u64)>>,
    targets: Vec<TargetMatch>,
) -> TargetDef {
    let target_vars = kind.target_vars();
    assert!(
        target_vars > 0,
        "target '{desc}' must have at least one variable"
    );
    assert_eq!(
        eval_points.len(),
        targets.len(),
        "target '{desc}' must provide one expected value per eval point"
    );
    assert!(
        eval_points.iter().all(|point| point.len() == target_vars),
        "target '{desc}' eval-point arity must match target_vars={target_vars}"
    );
    TargetDef {
        desc,
        c_expr,
        target_vars,
        eval_points,
        targets,
    }
}

fn target_exp(dag: &mut dyn DagOps, vars: &[NodeId]) -> NodeId {
    dag.exp(vars[0])
}

fn target_ln(dag: &mut dyn DagOps, vars: &[NodeId]) -> NodeId {
    dag.ln(vars[0])
}

pub fn get_target(name: &str) -> Result<TargetDef, String> {
    let kind = target_catalog::get(name).ok_or_else(|| {
        format!(
            "Unknown target: {name}. Available: {}",
            target_catalog::names_csv()
        )
    })?;
    match kind {
        TargetKind::Add => Ok(target(
            kind,
            "x + y",
            "x + y",
            points2(&[((2, 1), (3, 1)), ((3, 1), (5, 1)), ((5, 1), (7, 1))]),
            rats(&[(5, 1), (8, 1), (12, 1)]),
        )),
        TargetKind::Sub => Ok(target(
            kind,
            "x - y",
            "x - y",
            points2(&[((5, 1), (3, 1)), ((7, 1), (2, 1)), ((11, 1), (4, 1))]),
            rats(&[(2, 1), (5, 1), (7, 1)]),
        )),
        TargetKind::Mul => Ok(target(
            kind,
            "x * y",
            "x * y",
            points2(&[((2, 1), (3, 1)), ((3, 1), (5, 1)), ((5, 1), (7, 1))]),
            rats(&[(6, 1), (15, 1), (35, 1)]),
        )),
        TargetKind::Div => Ok(target(
            kind,
            "x / y",
            "x / y",
            points2(&[((6, 1), (3, 1)), ((15, 1), (5, 1)), ((35, 1), (7, 1))]),
            rats(&[(2, 1), (3, 1), (5, 1)]),
        )),
        TargetKind::Neg => Ok(target(
            kind,
            "-x",
            "(-x)",
            points1(&[(2, 1), (3, 1), (5, 1)]),
            rats(&[(-2, 1), (-3, 1), (-5, 1)]),
        )),
        TargetKind::Recip => Ok(target(
            kind,
            "1/x",
            "(1.0 / x)",
            points1(&[(2, 1), (3, 1), (5, 1)]),
            rats(&[(1, 2), (1, 3), (1, 5)]),
        )),
        TargetKind::Sqr => Ok(target(
            kind,
            "x^2",
            "(x * x)",
            points1(&[(2, 1), (3, 1), (5, 1)]),
            rats(&[(4, 1), (9, 1), (25, 1)]),
        )),
        TargetKind::Half => Ok(target(
            kind,
            "x/2",
            "(x / 2.0)",
            points1(&[(4, 1), (6, 1), (10, 1)]),
            rats(&[(2, 1), (3, 1), (5, 1)]),
        )),
        TargetKind::Sqrt => Ok(target(
            kind,
            "sqrt(x)",
            "sqrt(x)",
            points1(&[(4, 1), (9, 1), (25, 1)]),
            rats(&[(2, 1), (3, 1), (5, 1)]),
        )),
        TargetKind::Exp => {
            let eval_points = points1(&[(2, 1), (3, 1), (5, 1)]);
            Ok(target(
                kind,
                "exp(x)",
                "exp(x)",
                eval_points.clone(),
                dag_targets(eval_points.len(), target_exp),
            ))
        }
        TargetKind::Ln => {
            let eval_points = points1(&[(2, 1), (3, 1), (5, 1)]);
            Ok(target(
                kind,
                "ln(x)",
                "log(x)",
                eval_points.clone(),
                dag_targets(eval_points.len(), target_ln),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use expr_dag::target_catalog::KernelTargetExpr;

    #[test]
    fn target_metadata_matches_eval_points() {
        for &spec in target_catalog::TARGET_CATALOG {
            let name = spec.name();
            let target = get_target(name).unwrap();
            assert_eq!(target.target_vars, spec.target_vars(), "{name}");
            assert_eq!(target.eval_points.len(), target.targets.len(), "{name}");
            for point in &target.eval_points {
                assert_eq!(point.len(), spec.target_vars(), "{name}");
                assert!(
                    point.iter().all(|&(_, den)| den != 97),
                    "{name} still uses a sentinel eval-point denominator"
                );
                assert!(
                    point.iter().all(|&(num, _)| num != 97),
                    "{name} still uses a sentinel eval-point numerator"
                );
            }
        }
    }

    #[test]
    fn gpu_kernel_target_exprs_match_tree_search_targets() {
        for kind in target_catalog::gpu_rewrite_targets() {
            let name = kind.name();
            let kernel_expr = kind
                .kernel_expr()
                .unwrap_or_else(|| panic!("GPU target {name} missing kernel expression"));
            let target = get_target(name).unwrap();
            assert_eq!(
                kernel_expr.target_vars(),
                target.target_vars,
                "{name} kernel expr arity drifted from target metadata"
            );

            for (idx, point) in target.eval_points.iter().enumerate() {
                let mut dag = ExprDag::new();
                let vars = point
                    .iter()
                    .map(|&(p, q)| dag.rat(p, q))
                    .collect::<Vec<_>>();
                let actual = eval_kernel_target_expr(&mut dag, kernel_expr, &vars);
                match target.targets[idx] {
                    TargetMatch::Rat(p, q) => {
                        assert!(
                            dag.is_rat(actual, p, q),
                            "{name} kernel expr disagrees with rational target at point {point:?}"
                        );
                    }
                    TargetMatch::Dag(f) => {
                        let expected = f(&mut dag, &vars);
                        assert_eq!(
                            actual, expected,
                            "{name} kernel expr disagrees with DAG target at point {point:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn dag_targets_use_variable_slices() {
        let target = get_target("exp").unwrap();
        let mut dag = ExprDag::new();
        let x = dag.rat(2, 1);
        match target.targets[0] {
            TargetMatch::Dag(f) => {
                let expected = dag.exp(x);
                assert_eq!(f(&mut dag, &[x]), expected);
            }
            TargetMatch::Rat(_, _) => panic!("exp must be represented as a DAG target"),
        }
    }

    fn eval_kernel_target_expr(
        dag: &mut dyn DagOps,
        expr: &KernelTargetExpr,
        vars: &[NodeId],
    ) -> NodeId {
        match expr {
            KernelTargetExpr::Var(idx) => vars[*idx as usize],
            KernelTargetExpr::Rat(value) => dag.rat(*value as i64, 1),
            KernelTargetExpr::Exp(child) => {
                let child = eval_kernel_target_expr(dag, child, vars);
                dag.exp(child)
            }
            KernelTargetExpr::Ln(child) => {
                let child = eval_kernel_target_expr(dag, child, vars);
                dag.ln(child)
            }
            KernelTargetExpr::Recip(child) => {
                let child = eval_kernel_target_expr(dag, child, vars);
                kernel_recip(dag, child)
            }
            KernelTargetExpr::Sub(left, right) => {
                let left = eval_kernel_target_expr(dag, left, vars);
                let right = eval_kernel_target_expr(dag, right, vars);
                dag.sub(left, right)
            }
            KernelTargetExpr::Add(left, right) => {
                let left = eval_kernel_target_expr(dag, left, vars);
                let right = eval_kernel_target_expr(dag, right, vars);
                kernel_add(dag, left, right)
            }
            KernelTargetExpr::Mul(left, right) => {
                let left = eval_kernel_target_expr(dag, left, vars);
                let right = eval_kernel_target_expr(dag, right, vars);
                kernel_mul(dag, left, right)
            }
        }
    }

    fn kernel_neg(dag: &mut dyn DagOps, x: NodeId) -> NodeId {
        let zero = dag.rat(0, 1);
        dag.sub(zero, x)
    }

    fn kernel_add(dag: &mut dyn DagOps, x: NodeId, y: NodeId) -> NodeId {
        let neg_y = kernel_neg(dag, y);
        dag.sub(x, neg_y)
    }

    fn kernel_mul(dag: &mut dyn DagOps, x: NodeId, y: NodeId) -> NodeId {
        let ln_x = dag.ln(x);
        let ln_y = dag.ln(y);
        let sum = kernel_add(dag, ln_x, ln_y);
        dag.exp(sum)
    }

    fn kernel_recip(dag: &mut dyn DagOps, x: NodeId) -> NodeId {
        let ln_x = dag.ln(x);
        let neg_ln_x = kernel_neg(dag, ln_x);
        dag.exp(neg_ln_x)
    }

    #[test]
    fn c_arg_lists_are_variable_count_driven() {
        assert_eq!(c_args_for_vars(1), "double x");
        assert_eq!(c_args_for_vars(2), "double x, double y");
        assert_eq!(c_args_for_vars(3), "double x, double y, double z");
        assert_eq!(
            c_args_for_vars(5),
            "double x, double y, double z, double w, double v4"
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_rewrite_target_manifest_matches_local_targets() {
        let expected_gpu_targets: Vec<_> = target_catalog::gpu_rewrite_targets()
            .map(|entry| entry.name())
            .collect();
        assert_eq!(
            gpu_search::gpu_search_rewrite_supported_targets(),
            expected_gpu_targets.as_slice()
        );
        for &name in gpu_search::gpu_search_rewrite_supported_targets() {
            let target = get_target(name).unwrap_or_else(|e| {
                panic!("gpu-search exposes target '{name}' missing from tree-search: {e}")
            });
            let spec = target_catalog::get(name).unwrap();
            assert_eq!(
                gpu_search::gpu_search_rewrite_target_vars(name),
                Some(spec.target_vars()),
                "{name}"
            );
            assert_eq!(target.target_vars, spec.target_vars(), "{name}");
        }
    }
}
