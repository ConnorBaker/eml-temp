//! Target function definitions for tree search.
//!
//! Targets are base-independent — they describe what the function
//! should compute, not how it's decomposed.

use std::borrow::Cow;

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
    desc: &'static str,
    c_expr: &'static str,
    target_vars: usize,
    eval_points: Vec<Vec<(i64, u64)>>,
    targets: Vec<TargetMatch>,
) -> TargetDef {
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
    match name {
        "add" => Ok(target(
            "x + y",
            "x + y",
            2,
            points2(&[((2, 1), (3, 1)), ((3, 1), (5, 1)), ((5, 1), (7, 1))]),
            rats(&[(5, 1), (8, 1), (12, 1)]),
        )),
        "sub" => Ok(target(
            "x - y",
            "x - y",
            2,
            points2(&[((5, 1), (3, 1)), ((7, 1), (2, 1)), ((11, 1), (4, 1))]),
            rats(&[(2, 1), (5, 1), (7, 1)]),
        )),
        "mul" => Ok(target(
            "x * y",
            "x * y",
            2,
            points2(&[((2, 1), (3, 1)), ((3, 1), (5, 1)), ((5, 1), (7, 1))]),
            rats(&[(6, 1), (15, 1), (35, 1)]),
        )),
        "div" => Ok(target(
            "x / y",
            "x / y",
            2,
            points2(&[((6, 1), (3, 1)), ((15, 1), (5, 1)), ((35, 1), (7, 1))]),
            rats(&[(2, 1), (3, 1), (5, 1)]),
        )),
        "neg" => Ok(target(
            "-x",
            "(-x)",
            1,
            points1(&[(2, 1), (3, 1), (5, 1)]),
            rats(&[(-2, 1), (-3, 1), (-5, 1)]),
        )),
        "recip" => Ok(target(
            "1/x",
            "(1.0 / x)",
            1,
            points1(&[(2, 1), (3, 1), (5, 1)]),
            rats(&[(1, 2), (1, 3), (1, 5)]),
        )),
        "sqr" => Ok(target(
            "x^2",
            "(x * x)",
            1,
            points1(&[(2, 1), (3, 1), (5, 1)]),
            rats(&[(4, 1), (9, 1), (25, 1)]),
        )),
        "half" => Ok(target(
            "x/2",
            "(x / 2.0)",
            1,
            points1(&[(4, 1), (6, 1), (10, 1)]),
            rats(&[(2, 1), (3, 1), (5, 1)]),
        )),
        "sqrt" => Ok(target(
            "sqrt(x)",
            "sqrt(x)",
            1,
            points1(&[(4, 1), (9, 1), (25, 1)]),
            rats(&[(2, 1), (3, 1), (5, 1)]),
        )),
        "exp" => {
            let eval_points = points1(&[(2, 1), (3, 1), (5, 1)]);
            Ok(target(
                "exp(x)",
                "exp(x)",
                1,
                eval_points.clone(),
                dag_targets(eval_points.len(), target_exp),
            ))
        }
        "ln" => {
            let eval_points = points1(&[(2, 1), (3, 1), (5, 1)]);
            Ok(target(
                "ln(x)",
                "log(x)",
                1,
                eval_points.clone(),
                dag_targets(eval_points.len(), target_ln),
            ))
        }
        _ => Err(format!("Unknown target: {name}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TARGETS: &[(&str, usize)] = &[
        ("exp", 1),
        ("ln", 1),
        ("neg", 1),
        ("recip", 1),
        ("sub", 2),
        ("add", 2),
        ("mul", 2),
        ("div", 2),
        ("sqr", 1),
        ("half", 1),
        ("sqrt", 1),
    ];

    #[test]
    fn target_metadata_matches_eval_points() {
        for &(name, target_vars) in TARGETS {
            let target = get_target(name).unwrap();
            assert_eq!(target.target_vars, target_vars, "{name}");
            assert_eq!(target.eval_points.len(), target.targets.len(), "{name}");
            for point in &target.eval_points {
                assert_eq!(point.len(), target_vars, "{name}");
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
        for &name in gpu_search::gpu_search_rewrite_supported_targets() {
            let target = get_target(name).unwrap_or_else(|e| {
                panic!("gpu-search exposes target '{name}' missing from tree-search: {e}")
            });
            assert_eq!(
                gpu_search::gpu_search_rewrite_target_vars(name),
                Some(target.target_vars),
                "{name}"
            );
        }
    }
}
