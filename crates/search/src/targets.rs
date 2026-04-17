//! Target function definitions for tree search.
//!
//! Targets are base-independent — they describe what the function
//! should compute, not how it's decomposed.

use expr_dag::{ExprDag, NodeId};

pub enum TargetMatch {
    Rat(i64, u64),
    Dag(Box<dyn Fn(&mut ExprDag, NodeId, NodeId) -> NodeId + Send + Sync>),
}

pub struct TargetDef {
    pub desc: &'static str,
    pub c_expr: &'static str,
    pub eval_points: Vec<(i64, u64, i64, u64)>,
    pub targets: Vec<TargetMatch>,
    /// True for binary targets (x+y, x*y, etc.) that use both Var0 and Var1.
    /// False for unary targets (exp, neg, sqrt, etc.) — search uses 3 leaf types.
    pub binary: bool,
}

pub fn get_target(name: &str) -> Result<TargetDef, String> {
    match name {
        "add" => Ok(TargetDef {
            desc: "x + y",
            c_expr: "x + y",
            eval_points: vec![(2, 1, 3, 1), (3, 1, 5, 1), (5, 1, 7, 1)],
            targets: vec![
                TargetMatch::Rat(5, 1),
                TargetMatch::Rat(8, 1),
                TargetMatch::Rat(12, 1),
            ],
            binary: true,
        }),
        "sub" => Ok(TargetDef {
            desc: "x - y",
            c_expr: "x - y",
            eval_points: vec![(5, 1, 3, 1), (7, 1, 2, 1), (11, 1, 4, 1)],
            targets: vec![
                TargetMatch::Rat(2, 1),
                TargetMatch::Rat(5, 1),
                TargetMatch::Rat(7, 1),
            ],
            binary: true,
        }),
        "mul" => Ok(TargetDef {
            desc: "x * y",
            c_expr: "x * y",
            eval_points: vec![(2, 1, 3, 1), (3, 1, 5, 1), (5, 1, 7, 1)],
            targets: vec![
                TargetMatch::Rat(6, 1),
                TargetMatch::Rat(15, 1),
                TargetMatch::Rat(35, 1),
            ],
            binary: true,
        }),
        "div" => Ok(TargetDef {
            desc: "x / y",
            c_expr: "x / y",
            eval_points: vec![(6, 1, 3, 1), (15, 1, 5, 1), (35, 1, 7, 1)],
            targets: vec![
                TargetMatch::Rat(2, 1),
                TargetMatch::Rat(3, 1),
                TargetMatch::Rat(5, 1),
            ],
            binary: true,
        }),
        "neg" => Ok(TargetDef {
            desc: "-x",
            c_expr: "(-x)",
            eval_points: vec![(2, 1, 97, 1), (3, 1, 97, 1), (5, 1, 97, 1)],
            targets: vec![
                TargetMatch::Rat(-2, 1),
                TargetMatch::Rat(-3, 1),
                TargetMatch::Rat(-5, 1),
            ],
            binary: false,
        }),
        "recip" => Ok(TargetDef {
            desc: "1/x",
            c_expr: "(1.0 / x)",
            eval_points: vec![(2, 1, 97, 1), (3, 1, 97, 1), (5, 1, 97, 1)],
            targets: vec![
                TargetMatch::Rat(1, 2),
                TargetMatch::Rat(1, 3),
                TargetMatch::Rat(1, 5),
            ],
            binary: false,
        }),
        "sqr" => Ok(TargetDef {
            desc: "x^2",
            c_expr: "(x * x)",
            eval_points: vec![(2, 1, 97, 1), (3, 1, 97, 1), (5, 1, 97, 1)],
            targets: vec![
                TargetMatch::Rat(4, 1),
                TargetMatch::Rat(9, 1),
                TargetMatch::Rat(25, 1),
            ],
            binary: false,
        }),
        "half" => Ok(TargetDef {
            desc: "x/2",
            c_expr: "(x / 2.0)",
            eval_points: vec![(4, 1, 97, 1), (6, 1, 97, 1), (10, 1, 97, 1)],
            targets: vec![
                TargetMatch::Rat(2, 1),
                TargetMatch::Rat(3, 1),
                TargetMatch::Rat(5, 1),
            ],
            binary: false,
        }),
        "sqrt" => Ok(TargetDef {
            desc: "sqrt(x)",
            c_expr: "sqrt(x)",
            eval_points: vec![(4, 1, 97, 1), (9, 1, 97, 1), (25, 1, 97, 1)],
            targets: vec![
                TargetMatch::Rat(2, 1),
                TargetMatch::Rat(3, 1),
                TargetMatch::Rat(5, 1),
            ],
            binary: false,
        }),
        "exp" => Ok(TargetDef {
            desc: "exp(x)",
            c_expr: "exp(x)",
            eval_points: vec![(2, 1, 97, 1), (3, 1, 97, 1), (5, 1, 97, 1)],
            targets: vec![
                TargetMatch::Dag(Box::new(|d, x, _| d.exp(x))),
                TargetMatch::Dag(Box::new(|d, x, _| d.exp(x))),
                TargetMatch::Dag(Box::new(|d, x, _| d.exp(x))),
            ],
            binary: false,
        }),
        "ln" => Ok(TargetDef {
            desc: "ln(x)",
            c_expr: "log(x)",
            eval_points: vec![(2, 1, 97, 1), (3, 1, 97, 1), (5, 1, 97, 1)],
            targets: vec![
                TargetMatch::Dag(Box::new(|d, x, _| d.ln(x))),
                TargetMatch::Dag(Box::new(|d, x, _| d.ln(x))),
                TargetMatch::Dag(Box::new(|d, x, _| d.ln(x))),
            ],
            binary: false,
        }),
        _ => Err(format!("Unknown target: {name}")),
    }
}
