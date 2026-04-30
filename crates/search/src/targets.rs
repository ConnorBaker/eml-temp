//! Target function definitions for tree search.
//!
//! Targets are base-independent — they describe what the function
//! should compute, not how it's decomposed.

use std::borrow::Cow;

use expr_dag::target_catalog::{self, KernelTargetExpr, TargetKind};
use expr_dag::{Expr, ExprDag};

type RatPoint = (i64, u64);
type EvalPoint = Vec<RatPoint>;

const UNARY_KERNEL_POINTS: &[RatPoint] = &[(2, 1), (3, 1), (5, 1)];
const HALF_POINTS: &[RatPoint] = &[(4, 1), (6, 1), (10, 1)];
const SQRT_POINTS: &[RatPoint] = &[(4, 1), (9, 1), (25, 1)];
const ADD_MUL_POINTS: &[(RatPoint, RatPoint)] =
    &[((2, 1), (3, 1)), ((3, 1), (5, 1)), ((5, 1), (7, 1))];
const SUB_POINTS: &[(RatPoint, RatPoint)] =
    &[((5, 1), (3, 1)), ((7, 1), (2, 1)), ((11, 1), (4, 1))];
const DIV_POINTS: &[(RatPoint, RatPoint)] =
    &[((6, 1), (3, 1)), ((15, 1), (5, 1)), ((35, 1), (7, 1))];
const HALF_TARGETS: &[RatPoint] = &[(2, 1), (3, 1), (5, 1)];
const SQRT_TARGETS: &[RatPoint] = &[(2, 1), (3, 1), (5, 1)];

#[derive(Clone, Copy)]
pub enum TargetMatch {
    Rat(i64, u64),
    KernelExpr(&'static KernelTargetExpr),
}

pub struct TargetDef {
    pub kind: TargetKind,
    pub desc: &'static str,
    pub c_expr: &'static str,
    pub target_vars: usize,
    pub eval_points: Vec<EvalPoint>,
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

fn points1(points: &[RatPoint]) -> Vec<EvalPoint> {
    points.iter().map(|&x| vec![x]).collect()
}

fn points2(points: &[(RatPoint, RatPoint)]) -> Vec<EvalPoint> {
    points.iter().map(|&(x, y)| vec![x, y]).collect()
}

fn rats(values: &[RatPoint]) -> Vec<TargetMatch> {
    values
        .iter()
        .map(|&(p, q)| TargetMatch::Rat(p, q))
        .collect()
}

fn eval_points(kind: TargetKind) -> Vec<EvalPoint> {
    match kind {
        TargetKind::Add | TargetKind::Mul => points2(ADD_MUL_POINTS),
        TargetKind::Sub => points2(SUB_POINTS),
        TargetKind::Div => points2(DIV_POINTS),
        TargetKind::Neg
        | TargetKind::Recip
        | TargetKind::Sqr
        | TargetKind::Exp
        | TargetKind::Ln => points1(UNARY_KERNEL_POINTS),
        TargetKind::Half => points1(HALF_POINTS),
        TargetKind::Sqrt => points1(SQRT_POINTS),
    }
}

fn cpu_target_matches(kind: TargetKind) -> Option<Vec<TargetMatch>> {
    match kind {
        TargetKind::Half => Some(rats(HALF_TARGETS)),
        TargetKind::Sqrt => Some(rats(SQRT_TARGETS)),
        _ => None,
    }
}

fn target(kind: TargetKind, eval_points: Vec<EvalPoint>, targets: Vec<TargetMatch>) -> TargetDef {
    let target_vars = kind.target_vars();
    assert!(
        target_vars > 0,
        "target '{}' must have at least one variable",
        kind.desc()
    );
    assert_eq!(
        eval_points.len(),
        targets.len(),
        "target '{}' must provide one expected value per eval point",
        kind.desc()
    );
    assert!(
        eval_points.iter().all(|point| point.len() == target_vars),
        "target '{}' eval-point arity must match target_vars={target_vars}",
        kind.desc()
    );
    TargetDef {
        kind,
        desc: kind.desc(),
        c_expr: kind.c_expr(),
        target_vars,
        eval_points,
        targets,
    }
}

fn kernel_target_matches(kind: TargetKind, eval_points: &[EvalPoint]) -> Vec<TargetMatch> {
    let expr = kind
        .kernel_expr()
        .unwrap_or_else(|| panic!("GPU target {} missing kernel expression", kind.name()));
    eval_points
        .iter()
        .map(|point| {
            let mut dag = ExprDag::new();
            let vars = point
                .iter()
                .map(|&(p, q)| dag.rat(p, q))
                .collect::<Vec<_>>();
            let result = expr.eval(&mut dag, &vars);
            match *dag.get(result) {
                Expr::Rat(p, q) => TargetMatch::Rat(p, q),
                _ => TargetMatch::KernelExpr(expr),
            }
        })
        .collect()
}

pub fn get_target(name: &str) -> Result<TargetDef, String> {
    let kind = target_catalog::get(name).ok_or_else(|| {
        format!(
            "Unknown target: {name}. Available: {}",
            target_catalog::names_csv()
        )
    })?;
    let eval_points = eval_points(kind);
    let targets = match cpu_target_matches(kind) {
        Some(targets) => targets,
        None => kernel_target_matches(kind, &eval_points),
    };
    Ok(target(kind, eval_points, targets))
}

#[cfg(test)]
mod tests {
    use super::*;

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
                let actual = kernel_expr.eval(&mut dag, &vars);
                match target.targets[idx] {
                    TargetMatch::Rat(p, q) => {
                        assert!(
                            dag.is_rat(actual, p, q),
                            "{name} kernel expr disagrees with rational target at point {point:?}"
                        );
                    }
                    TargetMatch::KernelExpr(expr) => {
                        let expected = expr.eval(&mut dag, &vars);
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
    fn kernel_expr_targets_use_variable_slices() {
        let target = get_target("exp").unwrap();
        let mut dag = ExprDag::new();
        let x = dag.rat(2, 1);
        match target.targets[0] {
            TargetMatch::KernelExpr(expr) => {
                let expected = dag.exp(x);
                assert_eq!(expr.eval(&mut dag, &[x]), expected);
            }
            TargetMatch::Rat(_, _) => panic!("exp must be represented as a kernel expression"),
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
