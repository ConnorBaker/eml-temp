//! Hash-consed expression DAG with normalization rules.
//!
//! Represents symbolic expressions (rational, exp, ln, sub, etc.) as
//! interned nodes in a DAG. Normalization rules fire eagerly on construction:
//! - exp(ln(x)) → x, ln(exp(x)) → x
//! - exp(0) → 1, ln(1) → 0
//! - a - a → 0, a - (a - b) → b
//! - Sub(Ln(a), Ln(b)) → Ln(a/b) for positive rationals
//! - 0 - ln(a) → ln(1/a)
//! - Extended-real: exp(-∞) → 0, ln(0) → -∞

pub mod cost;
pub mod egglog_runner;

use std::collections::HashMap;

/// A Sheffer-complete base operation: a binary function f(a, b) composed
/// of elementary functions. Different bases produce different K-minimal trees.
pub trait Base: Send + Sync {
    /// Apply the base operation in the DAG.
    fn apply(&self, dag: &mut ExprDag, left: NodeId, right: NodeId) -> NodeId;

    /// Short name for this base (used in output filenames, CLI, etc.)
    fn name(&self) -> &str;

    /// S-expression tag for this base's node (e.g., "EML")
    fn sexp_tag(&self) -> &str;

    /// C expression template for calls. {L} and {R} are replaced with children.
    fn c_template(&self) -> &str;

    /// C header file content defining the base function as a static inline.
    fn c_header(&self) -> String;

    /// Extra egglog constructors this base adds to the Expr datatype.
    /// Format: (name, args) e.g., ("EML", " Expr Expr")
    fn egglog_constructors(&self) -> Vec<(&str, &str)> {
        vec![]
    }

    /// Leaf node types available for this base. Each is (sexp_tag, c_expr).
    /// Default: One, Var(0), Var(1), NegInf.
    fn leaves(&self) -> Vec<Leaf> {
        vec![
            Leaf {
                sexp: "(One)",
                c_expr: "1.0",
            },
            Leaf {
                sexp: "(Var 0)",
                c_expr: "x",
            },
            Leaf {
                sexp: "(Var 1)",
                c_expr: "y",
            },
            Leaf {
                sexp: "(NegInf)",
                c_expr: "(-INFINITY)",
            },
        ]
    }
}

/// A leaf type for tree enumeration.
pub struct Leaf {
    pub sexp: &'static str,
    pub c_expr: &'static str,
}

/// EML base: eml(a, b) = exp(a) - ln(b)
pub struct Eml;

impl Base for Eml {
    fn apply(&self, dag: &mut ExprDag, left: NodeId, right: NodeId) -> NodeId {
        let exp_l = dag.exp(left);
        let ln_r = dag.ln(right);
        dag.sub(exp_l, ln_r)
    }
    fn name(&self) -> &str {
        "eml"
    }
    fn sexp_tag(&self) -> &str {
        "EML"
    }
    fn c_template(&self) -> &str {
        "eml({L}, {R})"
    }
    fn c_header(&self) -> String {
        "#pragma once\n\
         #include <math.h>\n\n\
         static inline double eml(double a, double b) {\n\
         \x20\x20return exp(a) - log(b);\n\
         }\n"
        .to_string()
    }
    fn egglog_constructors(&self) -> Vec<(&str, &str)> {
        vec![("EML", " Expr Expr")]
    }
}

/// A node ID in the expression DAG.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct NodeId(u32);

/// The expression a node represents.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Expr {
    Rat(i64, u64),
    Exp(NodeId),
    Ln(NodeId),
    Sub(NodeId, NodeId),
    NegInf,
    PosInf,
    Undef,
}

/// Hash-consed expression DAG with eager normalization.
pub struct ExprDag {
    nodes: Vec<Expr>,
    intern: HashMap<Expr, NodeId>,
}

impl ExprDag {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            intern: HashMap::new(),
        }
    }

    fn intern(&mut self, expr: Expr) -> NodeId {
        if let Some(&id) = self.intern.get(&expr) {
            return id;
        }
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(expr.clone());
        self.intern.insert(expr, id);
        id
    }

    pub fn get(&self, id: NodeId) -> &Expr {
        &self.nodes[id.0 as usize]
    }

    pub fn rat(&mut self, p: i64, q: u64) -> NodeId {
        assert!(q > 0);
        if p == 0 {
            return self.intern(Expr::Rat(0, 1));
        }
        let g = gcd(p.unsigned_abs(), q);
        self.intern(Expr::Rat(p / g as i64, q / g))
    }

    pub fn neginf(&mut self) -> NodeId {
        self.intern(Expr::NegInf)
    }
    pub fn posinf(&mut self) -> NodeId {
        self.intern(Expr::PosInf)
    }
    pub fn undef(&mut self) -> NodeId {
        self.intern(Expr::Undef)
    }

    pub fn exp(&mut self, child: NodeId) -> NodeId {
        match self.get(child).clone() {
            Expr::Rat(0, _) => self.rat(1, 1),
            Expr::Ln(inner) => inner,
            Expr::NegInf => self.rat(0, 1),
            Expr::PosInf => self.posinf(),
            Expr::Undef => self.undef(),
            _ => self.intern(Expr::Exp(child)),
        }
    }

    pub fn ln(&mut self, child: NodeId) -> NodeId {
        match self.get(child).clone() {
            Expr::Rat(1, 1) => self.rat(0, 1),
            Expr::Rat(0, _) => self.neginf(),
            Expr::Rat(p, _) if p < 0 => self.undef(),
            Expr::Exp(inner) => inner,
            Expr::PosInf => self.posinf(),
            Expr::NegInf | Expr::Undef => self.undef(),
            _ => self.intern(Expr::Ln(child)),
        }
    }

    pub fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        if a == b {
            return self.rat(0, 1);
        }
        let a_expr = self.get(a).clone();
        let b_expr = self.get(b).clone();
        match (&a_expr, &b_expr) {
            (Expr::Rat(p1, q1), Expr::Rat(p2, q2)) => {
                let p = *p1 * (*q2 as i64) - *p2 * (*q1 as i64);
                let q = *q1 * *q2;
                self.rat(p, q)
            }
            (_, Expr::Rat(0, _)) => a,
            // 0 - ln(a) = ln(1/a)
            (Expr::Rat(0, _), Expr::Ln(inner)) => {
                let inner_expr = self.get(*inner).clone();
                if let Expr::Rat(p, q) = inner_expr {
                    if p > 0 {
                        let recip = self.rat(q as i64, p as u64);
                        return self.ln(recip);
                    }
                }
                self.intern(Expr::Sub(a, b))
            }
            // a - (a - b) = b
            (_, Expr::Sub(inner_a, inner_b)) if a == *inner_a => *inner_b,
            // (a - b) - a = 0 - b
            (Expr::Sub(inner_a, inner_b), _) if *inner_a == b => {
                let zero = self.rat(0, 1);
                self.sub(zero, *inner_b)
            }
            // (a - b) - (a - c) = c - b
            (Expr::Sub(a1, b1), Expr::Sub(a2, c1)) if a1 == a2 => self.sub(*c1, *b1),
            // ln(a) - ln(b) = ln(a/b) for positive rationals
            (Expr::Ln(la), Expr::Ln(lb)) => {
                let la_expr = self.get(*la).clone();
                let lb_expr = self.get(*lb).clone();
                if let (Expr::Rat(p1, q1), Expr::Rat(p2, q2)) = (&la_expr, &lb_expr) {
                    if *p1 > 0 && *p2 > 0 {
                        let num = (*p1 as u64) * *q2;
                        let den = *q1 * (*p2 as u64);
                        if den > 0 {
                            let r = self.rat(num as i64, den);
                            return self.ln(r);
                        }
                    }
                }
                self.intern(Expr::Sub(a, b))
            }
            // Extended-real
            (_, Expr::NegInf) => self.posinf(),
            (_, Expr::PosInf) => self.neginf(),
            (Expr::PosInf, _) => self.posinf(),
            (Expr::NegInf, _) => self.neginf(),
            (Expr::Undef, _) | (_, Expr::Undef) => self.undef(),
            _ => self.intern(Expr::Sub(a, b)),
        }
    }

    pub fn is_rat(&self, id: NodeId, p: i64, q: u64) -> bool {
        matches!(self.get(id), Expr::Rat(rp, rq) if *rp == p && *rq == q)
    }

    pub fn format(&self, id: NodeId) -> String {
        match self.get(id) {
            Expr::Rat(p, 1) => format!("{p}"),
            Expr::Rat(p, q) => format!("{p}/{q}"),
            Expr::Exp(c) => format!("exp({})", self.format(*c)),
            Expr::Ln(c) => format!("ln({})", self.format(*c)),
            Expr::Sub(a, b) => format!("({} - {})", self.format(*a), self.format(*b)),
            Expr::NegInf => "-∞".to_string(),
            Expr::PosInf => "+∞".to_string(),
            Expr::Undef => "⊥".to_string(),
        }
    }
}

impl Default for ExprDag {
    fn default() -> Self {
        Self::new()
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_ln_cancel() {
        let mut d = ExprDag::new();
        let r = d.rat(5, 1);
        let ln_r = d.ln(r);
        let exp_ln = d.exp(ln_r);
        assert!(d.is_rat(exp_ln, 5, 1));
        let exp_r = d.exp(r);
        let ln_exp = d.ln(exp_r);
        assert!(d.is_rat(ln_exp, 5, 1));
    }

    #[test]
    fn log_witness_reduces() {
        let eml = Eml;
        let mut d = ExprDag::new();
        let one = d.rat(1, 1);
        let x = d.rat(2, 1);
        let i1 = eml.apply(&mut d, one, x);
        let i2 = eml.apply(&mut d, i1, one);
        let log_x = eml.apply(&mut d, one, i2);
        assert!(matches!(d.get(log_x), Expr::Ln(id) if matches!(d.get(*id), Expr::Rat(2, 1))));
    }

    #[test]
    fn add_via_neginf() {
        let eml = Eml;
        let mut d = ExprDag::new();
        let one = d.rat(1, 1);
        let x = d.rat(2, 1);
        let y = d.rat(3, 1);
        let ni = d.neginf();
        let exp_y = eml.apply(&mut d, y, one);
        let neg_y = eml.apply(&mut d, ni, exp_y);
        assert!(d.is_rat(neg_y, -3, 1));
        let exp_neg_y = eml.apply(&mut d, neg_y, one);
        let i1 = eml.apply(&mut d, one, x);
        let i2 = eml.apply(&mut d, i1, one);
        let log_x = eml.apply(&mut d, one, i2);
        let result = eml.apply(&mut d, log_x, exp_neg_y);
        assert!(
            d.is_rat(result, 5, 1),
            "2+3 should be 5, got: {}",
            d.format(result)
        );
    }

    #[test]
    fn inv_reduces() {
        let eml = Eml;
        let mut d = ExprDag::new();
        let one = d.rat(1, 1);
        let x = d.rat(2, 1);
        let ni = d.neginf();
        let log_x = {
            let i1 = eml.apply(&mut d, one, x);
            let i2 = eml.apply(&mut d, i1, one);
            eml.apply(&mut d, one, i2)
        };
        let neg_log = {
            let el = eml.apply(&mut d, log_x, one);
            eml.apply(&mut d, ni, el)
        };
        let inv_x = eml.apply(&mut d, neg_log, one);
        assert!(
            d.is_rat(inv_x, 1, 2),
            "1/2 expected, got: {}",
            d.format(inv_x)
        );
    }

    #[test]
    fn mul_reduces() {
        let eml = Eml;
        let mut d = ExprDag::new();
        let one = d.rat(1, 1);
        let x = d.rat(2, 1);
        let y = d.rat(3, 1);
        let ni = d.neginf();
        let log_x = {
            let i1 = eml.apply(&mut d, one, x);
            let i2 = eml.apply(&mut d, i1, one);
            eml.apply(&mut d, one, i2)
        };
        let log_y = {
            let i1 = eml.apply(&mut d, one, y);
            let i2 = eml.apply(&mut d, i1, one);
            eml.apply(&mut d, one, i2)
        };
        // add(log_x, log_y): need neg(log_y) then sub
        let exp_ly = eml.apply(&mut d, log_y, one);
        let neg_ly = eml.apply(&mut d, ni, exp_ly);
        let exp_neg_ly = eml.apply(&mut d, neg_ly, one);
        let log_lx = {
            let i1 = eml.apply(&mut d, one, log_x);
            let i2 = eml.apply(&mut d, i1, one);
            eml.apply(&mut d, one, i2)
        };
        let sum = eml.apply(&mut d, log_lx, exp_neg_ly);
        let result = eml.apply(&mut d, sum, one);
        assert!(
            d.is_rat(result, 6, 1),
            "2*3 should be 6, got: {}",
            d.format(result)
        );
    }
}
