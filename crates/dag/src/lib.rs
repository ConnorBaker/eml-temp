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

use std::borrow::Cow;

pub mod cost;
#[cfg(feature = "egglog")]
pub mod egglog_runner;
pub mod kernel_syntax;
pub mod sexp;
pub mod shape;
pub mod target_catalog;

use kernel_syntax::KernelBasis;

/// A Sheffer-complete base operation: an N-ary function f(a_0, …, a_{N-1})
/// composed of elementary functions. Different bases produce different
/// K-minimal trees. Binary bases (EML) have arity 2; ternary bases (TT)
/// have arity 3; higher arities are supported structurally.
///
/// The `arity`/`apply_n` pair is the arity-polymorphic construction boundary.
pub trait Base: Send + Sync {
    /// Number of children the base operation takes.
    fn arity(&self) -> usize;

    /// Apply the base operation with `self.arity()` children in the DAG.
    /// Implementations may panic if `children.len() != self.arity()`.
    fn apply_n(&self, dag: &mut ExprDag, children: &[NodeId]) -> NodeId;

    /// Short name for this base (used in output filenames, CLI, etc.)
    fn name(&self) -> &str;

    /// S-expression tag for this base's node (e.g., "EML")
    fn sexp_tag(&self) -> &str;

    /// C expression template for calls. `{0}`, `{1}`, ... `{N-1}` are
    /// replaced with the corresponding child expression strings.
    fn c_template(&self) -> String;

    /// C header file content defining the base function as a static inline.
    fn c_header(&self) -> String;

    /// Whether f(Undef, ...) = Undef when the leftmost argument is
    /// Undef. If true, the search can short-circuit the remaining
    /// subtrees when the left subtree evaluates to Undef. Bases opt in
    /// only after proving that contract; the conservative default is false.
    fn undef_propagates_left(&self) -> bool {
        false
    }

    /// Leaf alphabet for a target with `num_vars` free variables under
    /// the current minimal search policy.
    ///
    /// Equivalent to `self.leaves_for_policy(num_vars, LeafPolicy::Minimal)`.
    fn leaves_for(&self, num_vars: usize) -> Vec<Leaf> {
        self.leaves_for_policy(num_vars, LeafPolicy::Minimal)
    }

    /// Leaf alphabet for a target with `num_vars` free variables and
    /// an explicit constant policy.
    ///
    /// `Minimal` preserves the historical fast search space:
    /// `[One, Var(0), …, Var(num_vars-1), NegInf]`.
    ///
    /// `FullExtendedReal` exposes the general basis shape the theory
    /// can reason about: `[NegInf, Zero, One, PosInf, Vars...]`. It is
    /// deliberately opt-in because it changes K-minimality and expands
    /// `|leaves|^n`.
    fn leaves_for_policy(&self, num_vars: usize, policy: LeafPolicy) -> Vec<Leaf> {
        policy.leaves(num_vars)
    }
}

/// Semantic leaf category for tree enumeration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafKind {
    NegInf,
    Zero,
    One,
    PosInf,
    Var(usize),
}

/// Which constant leaves are available during tree enumeration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafPolicy {
    /// Historical search alphabet: One, target variables, NegInf.
    Minimal,
    /// General extended-real alphabet: NegInf, Zero, One, PosInf, variables.
    FullExtendedReal,
}

const MINIMAL_PREFIX_KINDS: &[LeafKind] = &[LeafKind::One];
const MINIMAL_SUFFIX_KINDS: &[LeafKind] = &[LeafKind::NegInf];
const FULL_EXTENDED_REAL_PREFIX_KINDS: &[LeafKind] = &[
    LeafKind::NegInf,
    LeafKind::Zero,
    LeafKind::One,
    LeafKind::PosInf,
];
const FULL_EXTENDED_REAL_SUFFIX_KINDS: &[LeafKind] = &[];

impl LeafPolicy {
    pub const fn prefix_kinds(self) -> &'static [LeafKind] {
        match self {
            Self::Minimal => MINIMAL_PREFIX_KINDS,
            Self::FullExtendedReal => FULL_EXTENDED_REAL_PREFIX_KINDS,
        }
    }

    pub const fn suffix_kinds(self) -> &'static [LeafKind] {
        match self {
            Self::Minimal => MINIMAL_SUFFIX_KINDS,
            Self::FullExtendedReal => FULL_EXTENDED_REAL_SUFFIX_KINDS,
        }
    }

    pub const fn num_types(self, num_vars: usize) -> usize {
        self.prefix_kinds().len() + num_vars + self.suffix_kinds().len()
    }

    pub fn leaves(self, num_vars: usize) -> Vec<Leaf> {
        let mut out = Vec::with_capacity(self.num_types(num_vars));
        out.extend(self.prefix_kinds().iter().copied().map(Leaf::from_kind));
        for idx in 0..num_vars {
            out.push(Leaf::var(idx));
        }
        out.extend(self.suffix_kinds().iter().copied().map(Leaf::from_kind));
        out
    }
}

/// A leaf type for tree enumeration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Leaf {
    pub kind: LeafKind,
    pub sexp: Cow<'static, str>,
    pub c_expr: Cow<'static, str>,
}

impl Leaf {
    pub fn from_kind(kind: LeafKind) -> Self {
        match kind {
            LeafKind::NegInf => Self::neginf(),
            LeafKind::Zero => Self::zero(),
            LeafKind::One => Self::one(),
            LeafKind::PosInf => Self::posinf(),
            LeafKind::Var(idx) => Self::var(idx),
        }
    }

    pub fn neginf() -> Self {
        Self {
            kind: LeafKind::NegInf,
            sexp: Cow::Borrowed("(NegInf)"),
            c_expr: Cow::Borrowed("(-INFINITY)"),
        }
    }

    pub fn zero() -> Self {
        Self {
            kind: LeafKind::Zero,
            sexp: Cow::Borrowed("(Num 0)"),
            c_expr: Cow::Borrowed("0.0"),
        }
    }

    pub fn one() -> Self {
        Self {
            kind: LeafKind::One,
            sexp: Cow::Borrowed("(One)"),
            c_expr: Cow::Borrowed("1.0"),
        }
    }

    pub fn posinf() -> Self {
        Self {
            kind: LeafKind::PosInf,
            sexp: Cow::Borrowed("(PosInf)"),
            c_expr: Cow::Borrowed("(INFINITY)"),
        }
    }

    pub fn var(i: usize) -> Self {
        let (sexp, c_expr) = match i {
            0 => (Cow::Borrowed("(Var 0)"), Cow::Borrowed("x")),
            1 => (Cow::Borrowed("(Var 1)"), Cow::Borrowed("y")),
            2 => (Cow::Borrowed("(Var 2)"), Cow::Borrowed("z")),
            3 => (Cow::Borrowed("(Var 3)"), Cow::Borrowed("w")),
            _ => (
                Cow::Owned(format!("(Var {i})")),
                Cow::Owned(format!("v{i}")),
            ),
        };
        Self {
            kind: LeafKind::Var(i),
            sexp,
            c_expr,
        }
    }
}

/// Runtime-selected generated basis. This is object-safe plumbing for CLI,
/// codegen, and other non-hot paths; CPU enumeration uses [`StaticKernelBase`]
/// so arity and left-Undef propagation remain compile-time constants.
#[derive(Clone, Copy, Debug)]
pub struct KernelBase {
    basis: KernelBasis,
}

impl KernelBase {
    pub const fn new(basis: KernelBasis) -> Self {
        Self { basis }
    }

    pub const fn basis(self) -> KernelBasis {
        self.basis
    }
}

impl Base for KernelBase {
    #[inline]
    fn arity(&self) -> usize {
        self.basis.arity() as usize
    }

    #[inline]
    fn apply_n(&self, dag: &mut ExprDag, children: &[NodeId]) -> NodeId {
        debug_assert_eq!(
            children.len(),
            self.arity(),
            "{} base has arity {}",
            self.name(),
            self.arity()
        );
        self.basis.eval_operator(dag, children)
    }

    #[inline]
    fn name(&self) -> &str {
        self.basis.as_str()
    }

    #[inline]
    fn sexp_tag(&self) -> &str {
        self.basis.sexp_tag()
    }

    #[inline]
    fn c_template(&self) -> String {
        self.basis.c_template()
    }

    fn c_header(&self) -> String {
        self.basis.c_header()
    }

    fn undef_propagates_left(&self) -> bool {
        self.basis.spec().undef_propagates_left
    }
}

/// Compile-time-specialized generated basis. The basis index, arity, and
/// left-Undef contract are emitted from the basis registry so new generated
/// bases get monomorphized CPU enumeration without dedicated evaluator types.
#[derive(Clone, Copy, Debug, Default)]
pub struct StaticKernelBase<const BASIS_INDEX: u8, const BASE_ARITY: usize, const UNDEF_LEFT: bool>;

/// Generated, monomorphized operator application for a concrete basis.
///
/// Runtime-selected [`KernelBase`] keeps a metadata AST path for non-hot
/// plumbing. Concrete generated bases use this trait so their operator expands
/// into normal Rust calls at compile time.
pub trait StaticBasisOps<const ARITY: usize> {
    fn apply_static<D: DagOps + ?Sized>(&self, dag: &mut D, children: &[NodeId; ARITY]) -> NodeId;
}

impl<const BASIS_INDEX: u8, const BASE_ARITY: usize, const UNDEF_LEFT: bool>
    StaticKernelBase<BASIS_INDEX, BASE_ARITY, UNDEF_LEFT>
{
    pub const BASIS: KernelBasis = KernelBasis::from_index(BASIS_INDEX);
    pub const ARITY: usize = BASE_ARITY;
    pub const UNDEF_PROPAGATES_LEFT: bool = UNDEF_LEFT;

    pub const fn new() -> Self {
        Self
    }

    #[inline(always)]
    pub fn apply_n_to<D: DagOps + ?Sized>(&self, dag: &mut D, children: &[NodeId]) -> NodeId
    where
        Self: StaticBasisOps<BASE_ARITY>,
    {
        debug_assert_eq!(
            children.len(),
            BASE_ARITY,
            "{} base has arity {}",
            Self::BASIS.as_str(),
            BASE_ARITY
        );
        let children: &[NodeId; BASE_ARITY] = children.try_into().unwrap_or_else(|_| {
            panic!(
                "{} base expects {BASE_ARITY} operands, got {}",
                Self::BASIS.as_str(),
                children.len()
            )
        });
        <Self as StaticBasisOps<BASE_ARITY>>::apply_static(self, dag, children)
    }
}

impl<const BASIS_INDEX: u8, const BASE_ARITY: usize, const UNDEF_LEFT: bool> Base
    for StaticKernelBase<BASIS_INDEX, BASE_ARITY, UNDEF_LEFT>
where
    Self: StaticBasisOps<BASE_ARITY>,
{
    #[inline]
    fn arity(&self) -> usize {
        debug_assert_eq!(Self::BASIS.arity() as usize, BASE_ARITY);
        BASE_ARITY
    }

    #[inline]
    fn apply_n(&self, dag: &mut ExprDag, children: &[NodeId]) -> NodeId {
        self.apply_n_to(dag, children)
    }

    #[inline]
    fn name(&self) -> &str {
        Self::BASIS.as_str()
    }

    #[inline]
    fn sexp_tag(&self) -> &str {
        Self::BASIS.sexp_tag()
    }

    #[inline]
    fn c_template(&self) -> String {
        Self::BASIS.c_template()
    }

    fn c_header(&self) -> String {
        Self::BASIS.c_header()
    }

    fn undef_propagates_left(&self) -> bool {
        UNDEF_LEFT
    }
}

macro_rules! basis_expr_eval {
    ($dag:ident, $children:ident, (Arg $idx:literal)) => {
        $children[$idx]
    };
    ($dag:ident, $children:ident, (Rat $value:literal)) => {
        $dag.rat($value as i64, 1)
    };
    ($dag:ident, $children:ident, (NegInf)) => {
        $dag.neginf()
    };
    ($dag:ident, $children:ident, (PosInf)) => {
        $dag.posinf()
    };
    ($dag:ident, $children:ident, (Undef)) => {
        $dag.undef()
    };
    ($dag:ident, $children:ident, (Exp $child:tt)) => {{
        let child = basis_expr_eval!($dag, $children, $child);
        $dag.exp(child)
    }};
    ($dag:ident, $children:ident, (Ln $child:tt)) => {{
        let child = basis_expr_eval!($dag, $children, $child);
        $dag.ln(child)
    }};
    ($dag:ident, $children:ident, (Recip $child:tt)) => {{
        let child = basis_expr_eval!($dag, $children, $child);
        crate::target_catalog::kernel_recip($dag, child)
    }};
    ($dag:ident, $children:ident, (Add $left:tt $right:tt)) => {{
        let left = basis_expr_eval!($dag, $children, $left);
        let right = basis_expr_eval!($dag, $children, $right);
        crate::target_catalog::kernel_add($dag, left, right)
    }};
    ($dag:ident, $children:ident, (Sub $left:tt $right:tt)) => {{
        let left = basis_expr_eval!($dag, $children, $left);
        let right = basis_expr_eval!($dag, $children, $right);
        $dag.sub(left, right)
    }};
    ($dag:ident, $children:ident, (Mul $left:tt $right:tt)) => {{
        let left = basis_expr_eval!($dag, $children, $left);
        let right = basis_expr_eval!($dag, $children, $right);
        crate::target_catalog::kernel_mul($dag, left, right)
    }};
}

macro_rules! basis_registry {
    (
        expected: $expected:literal;
        entries: [
            $(
                (
                    $ident:ident,
                    $idx:literal,
                    name: $name:literal,
                    sexp_tag: $sexp_tag:literal,
                    arity: $arity:literal,
                    max_vars: $max_vars:literal,
                    search_kernel_target_vars: [$($search_kernel_target_var:literal),* $(,)?],
                    pilot_kernel_target_vars: [$($pilot_kernel_target_var:literal),* $(,)?],
                    operator: $operator:tt,
                    undef_propagates_left: $undef_propagates_left:literal,
                    profile_k: $profile_k:literal $(,)?
                )
            ),+ $(,)?
        ];
    ) => {
        $(
            pub type $ident = StaticKernelBase<$idx, $arity, $undef_propagates_left>;
            #[allow(non_upper_case_globals)]
            pub const $ident: $ident =
                StaticKernelBase::<$idx, $arity, $undef_propagates_left>::new();

            impl StaticBasisOps<$arity> for StaticKernelBase<$idx, $arity, $undef_propagates_left> {
                #[inline(always)]
                fn apply_static<D: DagOps + ?Sized>(
                    &self,
                    dag: &mut D,
                    children: &[NodeId; $arity],
                ) -> NodeId {
                    basis_expr_eval!(dag, children, $operator)
                }
            }
        )+
    };
}

include!(concat!(env!("OUT_DIR"), "/basis_registry_generated.rs"));

/// A node ID in the expression DAG.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct NodeId(u32);

impl NodeId {
    /// Placeholder value for uninitialized arrays. Not a valid node.
    pub const ZERO: NodeId = NodeId(0);
}

/// The expression a node represents.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Expr {
    Rat(i64, u64),
    Exp(NodeId),
    Ln(NodeId),
    Sub(NodeId, NodeId),
    NegInf,
    PosInf,
    Undef,
}

/// Operations shared by the heap-backed DAG and the fixed CPU search pool.
pub trait DagOps {
    fn get(&self, id: NodeId) -> &Expr;
    fn rat(&mut self, p: i64, q: u64) -> NodeId;
    fn neginf(&mut self) -> NodeId;
    fn posinf(&mut self) -> NodeId;
    fn undef(&mut self) -> NodeId;
    fn exp(&mut self, child: NodeId) -> NodeId;
    fn ln(&mut self, child: NodeId) -> NodeId;
    fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId;
    fn is_rat(&self, id: NodeId, p: i64, q: u64) -> bool;
    fn is_undef(&self, id: NodeId) -> bool;
}

/// Expression DAG with eager normalization.
///
/// Uses type-specialized linear-scan arrays for interning instead of a HashMap.
/// At K=17 (9 leaves, ~20 unique nodes), linear scan over ~8 entries per type
/// is faster than HashMap hashing + probing (measured: 58% of instructions
/// were in HashMap operations; gungraun/callgrind analysis showed hashbrown
/// bucket probing dominated).
#[derive(Clone)]
pub struct ExprDag {
    nodes: Vec<Expr>,
    // Type-specific intern tables: (key fields) → NodeId.
    // Linear scan — faster than HashMap for <30 entries per type.
    rats: Vec<(i64, u64, NodeId)>,
    exps: Vec<(NodeId, NodeId)>,         // (child, result)
    lns: Vec<(NodeId, NodeId)>,          // (child, result)
    subs: Vec<(NodeId, NodeId, NodeId)>, // (a, b, result)
    // Singletons (at most one each)
    neginf_id: Option<NodeId>,
    posinf_id: Option<NodeId>,
    undef_id: Option<NodeId>,
}

impl ExprDag {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            rats: Vec::new(),
            exps: Vec::new(),
            lns: Vec::new(),
            subs: Vec::new(),
            neginf_id: None,
            posinf_id: None,
            undef_id: None,
        }
    }

    /// Create with pre-allocated capacity (avoids reallocations).
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(cap),
            rats: Vec::with_capacity(cap / 3),
            exps: Vec::with_capacity(cap / 4),
            lns: Vec::with_capacity(cap / 4),
            subs: Vec::with_capacity(cap / 4),
            neginf_id: None,
            posinf_id: None,
            undef_id: None,
        }
    }

    /// Clear all nodes without deallocating. Reuse for next evaluation.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.rats.clear();
        self.exps.clear();
        self.lns.clear();
        self.subs.clear();
        self.neginf_id = None;
        self.posinf_id = None;
        self.undef_id = None;
    }

    #[inline(always)]
    fn push_node(&mut self, expr: Expr) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        self.nodes.push(expr);
        id
    }

    #[inline(always)]
    fn intern_rat(&mut self, p: i64, q: u64) -> NodeId {
        for &(rp, rq, id) in &self.rats {
            if rp == p && rq == q {
                return id;
            }
        }
        let id = self.push_node(Expr::Rat(p, q));
        self.rats.push((p, q, id));
        id
    }

    #[inline(always)]
    fn intern_exp(&mut self, child: NodeId) -> NodeId {
        for &(c, id) in &self.exps {
            if c == child {
                return id;
            }
        }
        let id = self.push_node(Expr::Exp(child));
        self.exps.push((child, id));
        id
    }

    #[inline(always)]
    fn intern_ln(&mut self, child: NodeId) -> NodeId {
        for &(c, id) in &self.lns {
            if c == child {
                return id;
            }
        }
        let id = self.push_node(Expr::Ln(child));
        self.lns.push((child, id));
        id
    }

    #[inline(always)]
    fn intern_sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        for &(sa, sb, id) in &self.subs {
            if sa == a && sb == b {
                return id;
            }
        }
        let id = self.push_node(Expr::Sub(a, b));
        self.subs.push((a, b, id));
        id
    }

    #[inline(always)]
    pub fn get(&self, id: NodeId) -> &Expr {
        &self.nodes[id.0 as usize]
    }

    #[inline(always)]
    pub fn rat(&mut self, p: i64, q: u64) -> NodeId {
        assert!(q > 0);
        if p == 0 {
            return self.intern_rat(0, 1);
        }
        if q == 1 {
            return self.intern_rat(p, 1);
        }
        let g = gcd(p.unsigned_abs(), q);
        self.intern_rat(p / g as i64, q / g)
    }

    #[inline(always)]
    pub fn neginf(&mut self) -> NodeId {
        if let Some(id) = self.neginf_id {
            return id;
        }
        let id = self.push_node(Expr::NegInf);
        self.neginf_id = Some(id);
        id
    }
    #[inline(always)]
    pub fn posinf(&mut self) -> NodeId {
        if let Some(id) = self.posinf_id {
            return id;
        }
        let id = self.push_node(Expr::PosInf);
        self.posinf_id = Some(id);
        id
    }
    #[inline(always)]
    pub fn undef(&mut self) -> NodeId {
        if let Some(id) = self.undef_id {
            return id;
        }
        let id = self.push_node(Expr::Undef);
        self.undef_id = Some(id);
        id
    }

    #[inline(always)]
    pub fn exp(&mut self, child: NodeId) -> NodeId {
        match self.get(child).clone() {
            Expr::Rat(0, _) => self.rat(1, 1),
            Expr::Ln(inner) => inner,
            Expr::NegInf => self.rat(0, 1),
            Expr::PosInf => self.posinf(),
            Expr::Undef => self.undef(),
            _ => self.intern_exp(child),
        }
    }

    #[inline(always)]
    pub fn ln(&mut self, child: NodeId) -> NodeId {
        match self.get(child).clone() {
            Expr::Rat(1, 1) => self.rat(0, 1),
            Expr::Rat(0, _) => self.neginf(),
            Expr::Rat(p, _) if p < 0 => self.undef(),
            Expr::Exp(inner) => inner,
            Expr::PosInf => self.posinf(),
            Expr::NegInf | Expr::Undef => self.undef(),
            _ => self.intern_ln(child),
        }
    }

    #[inline(always)]
    pub fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        // Indeterminate forms must be caught before the a == b identity check.
        // These are singletons, so a == b would be true, but ∞ - ∞ and ⊥ - ⊥
        // are not zero — they're undefined.
        if self.is_undef(a) || self.is_undef(b) {
            return self.undef();
        }
        match (self.get(a), self.get(b)) {
            // -∞ - (-∞) = indeterminate, +∞ - (+∞) = indeterminate
            (Expr::NegInf, Expr::NegInf) | (Expr::PosInf, Expr::PosInf) => {
                return self.undef();
            }
            _ => {}
        }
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
                self.intern_sub(a, b)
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
                self.intern_sub(a, b)
            }
            // Extended-real
            (_, Expr::NegInf) => self.posinf(),
            (_, Expr::PosInf) => self.neginf(),
            (Expr::PosInf, _) => self.posinf(),
            (Expr::NegInf, _) => self.neginf(),
            // Undef is handled at the top of sub(), before the a == b check.
            _ => self.intern_sub(a, b),
        }
    }

    #[inline(always)]
    pub fn is_rat(&self, id: NodeId, p: i64, q: u64) -> bool {
        matches!(self.get(id), Expr::Rat(rp, rq) if *rp == p && *rq == q)
    }

    #[inline(always)]
    pub fn is_undef(&self, id: NodeId) -> bool {
        matches!(self.get(id), Expr::Undef)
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

impl DagOps for ExprDag {
    #[inline(always)]
    fn get(&self, id: NodeId) -> &Expr {
        ExprDag::get(self, id)
    }
    #[inline(always)]
    fn rat(&mut self, p: i64, q: u64) -> NodeId {
        ExprDag::rat(self, p, q)
    }
    #[inline(always)]
    fn neginf(&mut self) -> NodeId {
        ExprDag::neginf(self)
    }
    #[inline(always)]
    fn posinf(&mut self) -> NodeId {
        ExprDag::posinf(self)
    }
    #[inline(always)]
    fn undef(&mut self) -> NodeId {
        ExprDag::undef(self)
    }
    #[inline(always)]
    fn exp(&mut self, child: NodeId) -> NodeId {
        ExprDag::exp(self, child)
    }
    #[inline(always)]
    fn ln(&mut self, child: NodeId) -> NodeId {
        ExprDag::ln(self, child)
    }
    #[inline(always)]
    fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        ExprDag::sub(self, a, b)
    }
    #[inline(always)]
    fn is_rat(&self, id: NodeId, p: i64, q: u64) -> bool {
        ExprDag::is_rat(self, id, p, q)
    }
    #[inline(always)]
    fn is_undef(&self, id: NodeId) -> bool {
        ExprDag::is_undef(self, id)
    }
}

/// Fixed-capacity CPU search pool.
///
/// This mirrors the CUDA kernels' bounded per-thread pool discipline: all
/// intern tables are fixed arrays, `clear()` resets lengths only, and any
/// capacity miss is an explicit error instead of a hidden allocation.
pub const CPU_SEARCH_POOL_SIZE: usize = 256;
pub type SearchDag = FixedExprDag<CPU_SEARCH_POOL_SIZE>;

#[derive(Clone)]
pub struct FixedExprDag<const CAP: usize> {
    nodes: [Expr; CAP],
    nodes_len: usize,
    rats: [(i64, u64, NodeId); CAP],
    rats_len: usize,
    exps: [(NodeId, NodeId); CAP],
    exps_len: usize,
    lns: [(NodeId, NodeId); CAP],
    lns_len: usize,
    subs: [(NodeId, NodeId, NodeId); CAP],
    subs_len: usize,
    neginf_id: Option<NodeId>,
    posinf_id: Option<NodeId>,
    undef_id: Option<NodeId>,
}

impl<const CAP: usize> FixedExprDag<CAP> {
    pub fn new() -> Self {
        assert!(
            CAP <= u32::MAX as usize,
            "FixedExprDag capacity must fit in NodeId"
        );
        Self {
            nodes: [Expr::Undef; CAP],
            nodes_len: 0,
            rats: [(0, 1, NodeId::ZERO); CAP],
            rats_len: 0,
            exps: [(NodeId::ZERO, NodeId::ZERO); CAP],
            exps_len: 0,
            lns: [(NodeId::ZERO, NodeId::ZERO); CAP],
            lns_len: 0,
            subs: [(NodeId::ZERO, NodeId::ZERO, NodeId::ZERO); CAP],
            subs_len: 0,
            neginf_id: None,
            posinf_id: None,
            undef_id: None,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.nodes_len = 0;
        self.rats_len = 0;
        self.exps_len = 0;
        self.lns_len = 0;
        self.subs_len = 0;
        self.neginf_id = None;
        self.posinf_id = None;
        self.undef_id = None;
    }

    #[inline(always)]
    fn push_node(&mut self, expr: Expr) -> NodeId {
        if self.nodes_len >= CAP {
            panic!("FixedExprDag capacity {CAP} exceeded; increase CPU_SEARCH_POOL_SIZE");
        }
        let idx = self.nodes_len;
        let id = NodeId(idx as u32);
        // Capacity was checked above; avoiding the second bounds check matters
        // in the CPU search hot loop.
        unsafe {
            *self.nodes.get_unchecked_mut(idx) = expr;
        }
        self.nodes_len = idx + 1;
        id
    }

    #[inline(always)]
    fn intern_rat(&mut self, p: i64, q: u64) -> NodeId {
        let mut idx = 0usize;
        while idx < self.rats_len {
            let (rp, rq, id) = unsafe { *self.rats.get_unchecked(idx) };
            if rp == p && rq == q {
                return id;
            }
            idx += 1;
        }
        if self.rats_len >= CAP {
            panic!("FixedExprDag rat table capacity {CAP} exceeded");
        }
        let id = self.push_node(Expr::Rat(p, q));
        unsafe {
            *self.rats.get_unchecked_mut(self.rats_len) = (p, q, id);
        }
        self.rats_len += 1;
        id
    }

    #[inline(always)]
    fn intern_exp(&mut self, child: NodeId) -> NodeId {
        let mut idx = 0usize;
        while idx < self.exps_len {
            let (c, id) = unsafe { *self.exps.get_unchecked(idx) };
            if c == child {
                return id;
            }
            idx += 1;
        }
        if self.exps_len >= CAP {
            panic!("FixedExprDag exp table capacity {CAP} exceeded");
        }
        let id = self.push_node(Expr::Exp(child));
        unsafe {
            *self.exps.get_unchecked_mut(self.exps_len) = (child, id);
        }
        self.exps_len += 1;
        id
    }

    #[inline(always)]
    fn intern_ln(&mut self, child: NodeId) -> NodeId {
        let mut idx = 0usize;
        while idx < self.lns_len {
            let (c, id) = unsafe { *self.lns.get_unchecked(idx) };
            if c == child {
                return id;
            }
            idx += 1;
        }
        if self.lns_len >= CAP {
            panic!("FixedExprDag ln table capacity {CAP} exceeded");
        }
        let id = self.push_node(Expr::Ln(child));
        unsafe {
            *self.lns.get_unchecked_mut(self.lns_len) = (child, id);
        }
        self.lns_len += 1;
        id
    }

    #[inline(always)]
    fn intern_sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let mut idx = 0usize;
        while idx < self.subs_len {
            let (sa, sb, id) = unsafe { *self.subs.get_unchecked(idx) };
            if sa == a && sb == b {
                return id;
            }
            idx += 1;
        }
        if self.subs_len >= CAP {
            panic!("FixedExprDag sub table capacity {CAP} exceeded");
        }
        let id = self.push_node(Expr::Sub(a, b));
        unsafe {
            *self.subs.get_unchecked_mut(self.subs_len) = (a, b, id);
        }
        self.subs_len += 1;
        id
    }

    #[inline(always)]
    pub fn get(&self, id: NodeId) -> &Expr {
        let idx = id.0 as usize;
        if idx >= self.nodes_len {
            panic!("invalid FixedExprDag node id {idx}");
        }
        unsafe { self.nodes.get_unchecked(idx) }
    }

    #[inline(always)]
    pub fn rat(&mut self, p: i64, q: u64) -> NodeId {
        assert!(q > 0);
        if p == 0 {
            return self.intern_rat(0, 1);
        }
        if q == 1 {
            return self.intern_rat(p, 1);
        }
        let g = gcd(p.unsigned_abs(), q);
        self.intern_rat(p / g as i64, q / g)
    }

    #[inline(always)]
    pub fn neginf(&mut self) -> NodeId {
        if let Some(id) = self.neginf_id {
            return id;
        }
        let id = self.push_node(Expr::NegInf);
        self.neginf_id = Some(id);
        id
    }

    #[inline(always)]
    pub fn posinf(&mut self) -> NodeId {
        if let Some(id) = self.posinf_id {
            return id;
        }
        let id = self.push_node(Expr::PosInf);
        self.posinf_id = Some(id);
        id
    }

    #[inline(always)]
    pub fn undef(&mut self) -> NodeId {
        if let Some(id) = self.undef_id {
            return id;
        }
        let id = self.push_node(Expr::Undef);
        self.undef_id = Some(id);
        id
    }

    #[inline(always)]
    pub fn exp(&mut self, child: NodeId) -> NodeId {
        match *self.get(child) {
            Expr::Rat(0, _) => self.rat(1, 1),
            Expr::Ln(inner) => inner,
            Expr::NegInf => self.rat(0, 1),
            Expr::PosInf => self.posinf(),
            Expr::Undef => self.undef(),
            _ => self.intern_exp(child),
        }
    }

    #[inline(always)]
    pub fn ln(&mut self, child: NodeId) -> NodeId {
        match *self.get(child) {
            Expr::Rat(1, 1) => self.rat(0, 1),
            Expr::Rat(0, _) => self.neginf(),
            Expr::Rat(p, _) if p < 0 => self.undef(),
            Expr::Exp(inner) => inner,
            Expr::PosInf => self.posinf(),
            Expr::NegInf | Expr::Undef => self.undef(),
            _ => self.intern_ln(child),
        }
    }

    #[inline(always)]
    pub fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        if self.is_undef(a) || self.is_undef(b) {
            return self.undef();
        }
        match (self.get(a), self.get(b)) {
            (Expr::NegInf, Expr::NegInf) | (Expr::PosInf, Expr::PosInf) => {
                return self.undef();
            }
            _ => {}
        }
        if a == b {
            return self.rat(0, 1);
        }
        let a_expr = *self.get(a);
        let b_expr = *self.get(b);
        match (&a_expr, &b_expr) {
            (Expr::Rat(p1, q1), Expr::Rat(p2, q2)) => {
                let p = *p1 * (*q2 as i64) - *p2 * (*q1 as i64);
                let q = *q1 * *q2;
                self.rat(p, q)
            }
            (_, Expr::Rat(0, _)) => a,
            (Expr::Rat(0, _), Expr::Ln(inner)) => {
                if let Expr::Rat(p, q) = *self.get(*inner) {
                    if p > 0 {
                        let recip = self.rat(q as i64, p as u64);
                        return self.ln(recip);
                    }
                }
                self.intern_sub(a, b)
            }
            (_, Expr::Sub(inner_a, inner_b)) if a == *inner_a => *inner_b,
            (Expr::Sub(inner_a, inner_b), _) if *inner_a == b => {
                let zero = self.rat(0, 1);
                self.sub(zero, *inner_b)
            }
            (Expr::Sub(a1, b1), Expr::Sub(a2, c1)) if a1 == a2 => self.sub(*c1, *b1),
            (Expr::Ln(la), Expr::Ln(lb)) => {
                if let (Expr::Rat(p1, q1), Expr::Rat(p2, q2)) = (*self.get(*la), *self.get(*lb)) {
                    if p1 > 0 && p2 > 0 {
                        let num = (p1 as u64) * q2;
                        let den = q1 * (p2 as u64);
                        if den > 0 {
                            let r = self.rat(num as i64, den);
                            return self.ln(r);
                        }
                    }
                }
                self.intern_sub(a, b)
            }
            (_, Expr::NegInf) => self.posinf(),
            (_, Expr::PosInf) => self.neginf(),
            (Expr::PosInf, _) => self.posinf(),
            (Expr::NegInf, _) => self.neginf(),
            _ => self.intern_sub(a, b),
        }
    }

    #[inline(always)]
    pub fn is_rat(&self, id: NodeId, p: i64, q: u64) -> bool {
        matches!(self.get(id), Expr::Rat(rp, rq) if *rp == p && *rq == q)
    }

    #[inline(always)]
    pub fn is_undef(&self, id: NodeId) -> bool {
        matches!(self.get(id), Expr::Undef)
    }
}

impl<const CAP: usize> DagOps for FixedExprDag<CAP> {
    #[inline(always)]
    fn get(&self, id: NodeId) -> &Expr {
        FixedExprDag::get(self, id)
    }
    #[inline(always)]
    fn rat(&mut self, p: i64, q: u64) -> NodeId {
        FixedExprDag::rat(self, p, q)
    }
    #[inline(always)]
    fn neginf(&mut self) -> NodeId {
        FixedExprDag::neginf(self)
    }
    #[inline(always)]
    fn posinf(&mut self) -> NodeId {
        FixedExprDag::posinf(self)
    }
    #[inline(always)]
    fn undef(&mut self) -> NodeId {
        FixedExprDag::undef(self)
    }
    #[inline(always)]
    fn exp(&mut self, child: NodeId) -> NodeId {
        FixedExprDag::exp(self, child)
    }
    #[inline(always)]
    fn ln(&mut self, child: NodeId) -> NodeId {
        FixedExprDag::ln(self, child)
    }
    #[inline(always)]
    fn sub(&mut self, a: NodeId, b: NodeId) -> NodeId {
        FixedExprDag::sub(self, a, b)
    }
    #[inline(always)]
    fn is_rat(&self, id: NodeId, p: i64, q: u64) -> bool {
        FixedExprDag::is_rat(self, id, p, q)
    }
    #[inline(always)]
    fn is_undef(&self, id: NodeId) -> bool {
        FixedExprDag::is_undef(self, id)
    }
}

impl<const CAP: usize> Default for FixedExprDag<CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for ExprDag {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tt_leaf_alphabets_match_search_contract() {
        let tt = Tt;
        let unary: Vec<_> = tt
            .leaves_for(1)
            .into_iter()
            .map(|leaf| leaf.sexp.to_string())
            .collect();
        let binary: Vec<_> = tt
            .leaves_for(2)
            .into_iter()
            .map(|leaf| leaf.sexp.to_string())
            .collect();
        let ternary: Vec<_> = tt
            .leaves_for(3)
            .into_iter()
            .map(|leaf| leaf.sexp.to_string())
            .collect();
        let full: Vec<_> = tt
            .leaves_for_policy(3, LeafPolicy::FullExtendedReal)
            .into_iter()
            .map(|leaf| leaf.sexp.to_string())
            .collect();

        assert_eq!(unary, ["(One)", "(Var 0)", "(NegInf)"]);
        assert_eq!(binary, ["(One)", "(Var 0)", "(Var 1)", "(NegInf)"]);
        assert_eq!(
            ternary,
            ["(One)", "(Var 0)", "(Var 1)", "(Var 2)", "(NegInf)"]
        );
        assert_eq!(
            full,
            [
                "(NegInf)", "(Num 0)", "(One)", "(PosInf)", "(Var 0)", "(Var 1)", "(Var 2)"
            ]
        );
    }

    #[test]
    fn leaf_policy_metadata_matches_leaf_order() {
        assert_eq!(LeafPolicy::Minimal.prefix_kinds(), &[LeafKind::One]);
        assert_eq!(LeafPolicy::Minimal.suffix_kinds(), &[LeafKind::NegInf]);
        assert_eq!(
            LeafPolicy::FullExtendedReal.prefix_kinds(),
            &[
                LeafKind::NegInf,
                LeafKind::Zero,
                LeafKind::One,
                LeafKind::PosInf
            ]
        );
        assert_eq!(LeafPolicy::FullExtendedReal.suffix_kinds(), &[]);
        assert_eq!(LeafPolicy::Minimal.num_types(3), 5);
        assert_eq!(LeafPolicy::FullExtendedReal.num_types(3), 7);

        let from_policy: Vec<_> = LeafPolicy::Minimal
            .leaves(2)
            .into_iter()
            .map(|leaf| leaf.kind)
            .collect();
        assert_eq!(
            from_policy,
            [
                LeafKind::One,
                LeafKind::Var(0),
                LeafKind::Var(1),
                LeafKind::NegInf
            ]
        );
    }

    #[test]
    fn tt_apply_n_reduces_on_simplifiable_inputs() {
        let tt = Tt;
        let mut d = ExprDag::new();
        let one = d.rat(1, 1);
        let zero = d.rat(0, 1);
        let exp_one = d.exp(one);

        let result = tt.apply_n(&mut d, &[exp_one, zero, exp_one]);
        let expected = d.exp(exp_one);

        assert_eq!(result, expected, "TT should reduce to exp(exp(1))");
        assert_eq!(d.format(result), "exp(exp(1))");
    }

    #[test]
    fn generated_static_basis_ops_match_registry_operator() {
        let mut dynamic = ExprDag::new();
        let dynamic_args = [dynamic.rat(2, 1), dynamic.rat(3, 1), dynamic.rat(5, 1)];
        let dynamic_eml = KernelBasis::Eml.eval_operator(&mut dynamic, &dynamic_args[..2]);
        let dynamic_tt = KernelBasis::Tt.eval_operator(&mut dynamic, &dynamic_args);

        let mut generated = ExprDag::new();
        let generated_args = [
            generated.rat(2, 1),
            generated.rat(3, 1),
            generated.rat(5, 1),
        ];
        let generated_eml_args = [generated_args[0], generated_args[1]];
        let generated_eml =
            <Eml as StaticBasisOps<2>>::apply_static(&Eml, &mut generated, &generated_eml_args);
        let generated_tt =
            <Tt as StaticBasisOps<3>>::apply_static(&Tt, &mut generated, &generated_args);

        assert_eq!(generated.format(generated_eml), dynamic.format(dynamic_eml));
        assert_eq!(generated.format(generated_tt), dynamic.format(dynamic_tt));
    }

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
        let i1 = eml.apply_n(&mut d, &[one, x]);
        let i2 = eml.apply_n(&mut d, &[i1, one]);
        let log_x = eml.apply_n(&mut d, &[one, i2]);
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
        let exp_y = eml.apply_n(&mut d, &[y, one]);
        let neg_y = eml.apply_n(&mut d, &[ni, exp_y]);
        assert!(d.is_rat(neg_y, -3, 1));
        let exp_neg_y = eml.apply_n(&mut d, &[neg_y, one]);
        let i1 = eml.apply_n(&mut d, &[one, x]);
        let i2 = eml.apply_n(&mut d, &[i1, one]);
        let log_x = eml.apply_n(&mut d, &[one, i2]);
        let result = eml.apply_n(&mut d, &[log_x, exp_neg_y]);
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
            let i1 = eml.apply_n(&mut d, &[one, x]);
            let i2 = eml.apply_n(&mut d, &[i1, one]);
            eml.apply_n(&mut d, &[one, i2])
        };
        let neg_log = {
            let el = eml.apply_n(&mut d, &[log_x, one]);
            eml.apply_n(&mut d, &[ni, el])
        };
        let inv_x = eml.apply_n(&mut d, &[neg_log, one]);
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
            let i1 = eml.apply_n(&mut d, &[one, x]);
            let i2 = eml.apply_n(&mut d, &[i1, one]);
            eml.apply_n(&mut d, &[one, i2])
        };
        let log_y = {
            let i1 = eml.apply_n(&mut d, &[one, y]);
            let i2 = eml.apply_n(&mut d, &[i1, one]);
            eml.apply_n(&mut d, &[one, i2])
        };
        // add(log_x, log_y): need neg(log_y) then sub
        let exp_ly = eml.apply_n(&mut d, &[log_y, one]);
        let neg_ly = eml.apply_n(&mut d, &[ni, exp_ly]);
        let exp_neg_ly = eml.apply_n(&mut d, &[neg_ly, one]);
        let log_lx = {
            let i1 = eml.apply_n(&mut d, &[one, log_x]);
            let i2 = eml.apply_n(&mut d, &[i1, one]);
            eml.apply_n(&mut d, &[one, i2])
        };
        let sum = eml.apply_n(&mut d, &[log_lx, exp_neg_ly]);
        let result = eml.apply_n(&mut d, &[sum, one]);
        assert!(
            d.is_rat(result, 6, 1),
            "2*3 should be 6, got: {}",
            d.format(result)
        );
    }

    /// Regression test: Undef - Undef must NOT be 0.
    /// Previously, the singleton Undef node caused a == b to fire in sub(),
    /// returning Rat(0,1). This is unsound: "undefined - undefined" is
    /// not zero. The fix moves Undef/∞ checks before the identity check.
    #[test]
    fn undef_minus_undef_is_undef() {
        let mut d = ExprDag::new();
        let u1 = d.undef();
        let u2 = d.undef();
        assert_eq!(u1, u2, "Undef should be a singleton");
        let result = d.sub(u1, u2);
        assert!(
            d.is_undef(result),
            "Undef - Undef should be Undef, got: {}",
            d.format(result)
        );
    }

    /// Regression test: -∞ - (-∞) must be Undef (indeterminate), not 0.
    #[test]
    fn neginf_minus_neginf_is_undef() {
        let mut d = ExprDag::new();
        let ni1 = d.neginf();
        let ni2 = d.neginf();
        let result = d.sub(ni1, ni2);
        assert!(
            d.is_undef(result),
            "-∞ - (-∞) should be Undef, got: {}",
            d.format(result)
        );
    }

    /// Regression test: +∞ - (+∞) must be Undef (indeterminate), not 0.
    #[test]
    fn posinf_minus_posinf_is_undef() {
        let mut d = ExprDag::new();
        let pi1 = d.posinf();
        let pi2 = d.posinf();
        let result = d.sub(pi1, pi2);
        assert!(
            d.is_undef(result),
            "+∞ - (+∞) should be Undef, got: {}",
            d.format(result)
        );
    }

    /// Test that eml(Undef, anything) = Undef.
    /// This validates the undef_propagates_left optimization in evaluate_tree.
    /// The optimization is sound because sub(Undef, x) = Undef for all x
    /// (Undef check at the top of ExprDag::sub fires before any other rule).
    #[test]
    fn eml_undef_propagates() {
        let eml = Eml;
        let mut d = ExprDag::new();
        let u = d.undef();
        let one = d.rat(1, 1);
        let ni = d.neginf();
        let x = d.rat(5, 1);

        // eml(Undef, One)
        let r = eml.apply_n(&mut d, &[u, one]);
        assert!(d.is_undef(r), "eml(Undef, One) should be Undef");
        // eml(Undef, NegInf)
        let r = eml.apply_n(&mut d, &[u, ni]);
        assert!(d.is_undef(r), "eml(Undef, NegInf) should be Undef");
        // eml(Undef, x)
        let r = eml.apply_n(&mut d, &[u, x]);
        assert!(d.is_undef(r), "eml(Undef, x) should be Undef");
        // eml(Undef, Undef)
        let r = eml.apply_n(&mut d, &[u, u]);
        assert!(d.is_undef(r), "eml(Undef, Undef) should be Undef");
    }
}
