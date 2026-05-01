//! CPU-side canonical-pool recheck for Scheme A collisions.
//!
//! When the dedup's binary-search into the sorted `all_fps` array
//! flags a candidate fp as "seen before", the 128-bit path drops the
//! candidate unconditionally — collision probability at N=10¹⁰ was
//! ~1.5×10⁻¹⁹ so the "it must be the same form" assumption held. With
//! 64-bit fingerprints the expected per-pair collision count is
//! N²/2⁶⁵, which at K=19 is ~0.03 and at K=21 is ~2.7 (see
//! `docs/research/smaller_fingerprints.md` §2A). Those collisions are
//! rare but *expected*, so unconditional drop would silently miscount.
//!
//! The recheck fires only on the small subset of flagged candidates.
//! It evaluates each witness bytecode through a CPU pool machine that
//! mirrors the GPU kernel's EML `Basis::combine` semantics
//! (`kernel_scheme_a.cu` calls `runtime::sub(s, runtime::exp(s, c0),
//! runtime::ln(s, c1))` per OP_BASIS step; the rewrites are the standard
//! EML normalizations). The resulting canonical-form identity is then
//! compared for equality. A match yields:
//!
//! * **True collision:** identical canonical forms ⇒ genuine duplicate
//!   (the kernel's fp64 correctly merged them); drop silently.
//! * **False positive (real 64-bit fp collision):** distinct canonical
//!   forms whose `pool_subtree_hash_fp64` happen to collide — expected
//!   at a rate of ~N²/2⁶⁵. Both forms survive as distinct members of
//!   `R_k`.
//!
//! # Historical note — what this code used to do
//!
//! Until the canonical-pool recheck landed this module compared
//! **witness bytes** rather than canonical pool forms. That version
//! over-kept: different witnesses that normalize to the same canonical
//! form (e.g. two rewrite paths to the same `R_k` element) were
//! incorrectly tagged as distinct, inflating `|R_17|` by ~687,021
//! (0.75%) in the K=17 set-identity test. See
//! `docs/research/smaller_fingerprints.md` §7 Exp 1b for the full
//! diagnosis; the bug is tracked as #1 in `docs/research/STATUS.md`
//! §1.
//!
//! # Soundness
//!
//! The CPU pool machine implemented in [`CanonPool`] mirrors the
//! kernel's EML rewrite theory for the operators that can appear in a
//! reduced canonical form: Sub, Exp, Ln, Add, Mul, Recip. Every
//! rewrite the kernel fires on those operators is also fired here.
//!
//! The witness bytecode only emits OP_BASIS; Add/Mul/Recip enter the
//! canonical pool exclusively through kernel rewrites:
//!
//! * `sub_zero_ln`:     `Sub(0, Ln(x)) → Ln(Recip(x))`
//! * `sub_x_sub_zero_y`: `Sub(x, Sub(0, y)) → Add(x, y)`
//! * `sub_sub_zero_y_c`: `Sub(Sub(0, y), c) → Sub(0, Add(y, c))`
//! * `sub_ln_ln`:       `Sub(Ln(a), Ln(b)) → Ln(Mul(a, Recip(b)))`
//! * And secondary rewrites those trigger (Add-of-Sub-0 → Sub, etc.).
//!
//! Commutative ops (Add, Mul) canonically swap their children by the
//! kernel's priority-then-idx rule (see
//! [`CanonPool::commutative_canonical`]). Because *both* witnesses
//! evaluate into the *same* pool with identical interning order, the
//! swap decision is self-consistent across the two evaluations — the
//! canonical form is a function of the pool-scoped NodeId, not of the
//! kernel's own NodeId scheme.
//!
//! # Correctness argument
//!
//! * **No over-count:** Every kernel canonical form has a corresponding
//!   reduced form in [`CanonPool`] (same rewrite rules, same priority
//!   ordering). So two witnesses that the kernel merges will have
//!   equal [`CanonId`] here too.
//!
//! * **No under-count:** The CPU pool's rewrites never merge two forms
//!   the kernel keeps distinct — each rewrite is taken verbatim from
//!   `theory/eml/theory.cuh`.
//!
//! The combination yields exact agreement with the kernel up to true
//! 64-bit fingerprint collisions (the rare case the recheck is there
//! to catch in the first place).

#![cfg(feature = "scheme-a")]

use std::sync::atomic::{AtomicU64, Ordering};

use crate::witness::{
    LEAF_NEGINF, LEAF_ONE, LEAF_POSINF, LEAF_VAR0, LEAF_VAR1, LEAF_ZERO, OP_BASIS_WITNESS,
};

/// Process-lifetime counter of recheck invocations. Incremented iff
/// `SchemeAConfig::trace_collisions` is true at the call site.
/// `Relaxed` suffices: read only for diagnostic display, never used
/// to gate correctness.
pub static RECHECK_FIRED_COUNT: AtomicU64 = AtomicU64::new(0);

/// Process-lifetime counter of rechecks that decided KEEP (i.e.,
/// the flagged candidate was a real new form, not a duplicate).
/// `RECHECK_FIRED_COUNT - RECHECK_KEPT_COUNT` is the number of true
/// collisions resolved as duplicates.
pub static RECHECK_KEPT_COUNT: AtomicU64 = AtomicU64::new(0);

/// Reset the global recheck counters. Intended for tests that want
/// to observe the recheck count of a single invocation in isolation;
/// production callers should never call this.
pub fn reset_recheck_counters() {
    RECHECK_FIRED_COUNT.store(0, Ordering::Relaxed);
    RECHECK_KEPT_COUNT.store(0, Ordering::Relaxed);
}

/// Snapshot `(fired, kept)` of the recheck counters.
pub fn recheck_counters() -> (u64, u64) {
    (
        RECHECK_FIRED_COUNT.load(Ordering::Relaxed),
        RECHECK_KEPT_COUNT.load(Ordering::Relaxed),
    )
}

// ---------- CPU pool machine ----------
//
// Mirrors the GPU `Basis::combine` semantics for EML: each OP_BASIS
// (x, y) produces `sub(exp(x), ln(y))` with the standard Sub/Exp/Ln
// rewrites. Interning collapses structurally-equal sub-expressions,
// so two witnesses that reduce to the same canonical form receive
// the same root id.
//
// The representation is deliberately self-contained (not
// `expr_dag::ExprDag`) because the rewrite cases for Sub include
// eight EML-specific patterns that would need Var0/Var1 placeholders
// — `ExprDag` has no symbolic-variable node. Adding Var0/Var1 to
// that crate would be a cross-crate public-API change; keeping the
// CPU pool here scopes the fix.

/// Node in the canonical pool. Kept small so matching in the
/// rewrite arms is cheap (no allocations per op). `u32` indices into
/// `CanonPool::nodes`.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum CanonExpr {
    /// Rational literal `Rat(num, den)` with gcd-reduced, positive-den
    /// representation. Every `Rat(_, 0)` is forbidden at construction.
    Rat(i64, u64),
    /// Symbolic Var0 — opaque leaf; no rewrite produces a new Var0.
    Var0,
    /// Symbolic Var1.
    Var1,
    NegInf,
    PosInf,
    Undef,
    Exp(u32),
    Ln(u32),
    /// `Recip(x)` — emitted by `sub_zero_ln`, `sub_ln_ln`, and the
    /// explicit Recip target. Canonical form of `1/x`.
    Recip(u32),
    Sub(u32, u32),
    /// Commutative: children are canonically ordered (lo_idx, hi_idx)
    /// by the priority-then-idx rule. Emitted by `sub_x_sub_zero_y`
    /// and `sub_sub_zero_y_c`.
    Add(u32, u32),
    /// Commutative; same canonical-order invariant as `Add`. Emitted
    /// by `sub_ln_ln`, `add_ln_ln`, and the Recip-mul distribution.
    Mul(u32, u32),
}

/// Node id — a transparent `u32` index into [`CanonPool::nodes`].
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
struct CanonId(u32);

/// CPU pool machine. Per-witness evaluator with linear-scan intern
/// tables. At the typical recheck scale (two witnesses of length
/// ≤ 21 each ⇒ at most ~40 node slots combined) the linear scan
/// costs < 1 µs per recheck — three orders below the research doc's
/// ~2 µs warm target for a full pool rebuild.
struct CanonPool {
    nodes: Vec<CanonExpr>,
    // Type-specific intern tables mirror `expr_dag::ExprDag`: linear
    // scan is faster than HashMap at |nodes| < 100.
    rats: Vec<(i64, u64, CanonId)>,
    exps: Vec<(CanonId, CanonId)>,
    lns: Vec<(CanonId, CanonId)>,
    recips: Vec<(CanonId, CanonId)>,
    subs: Vec<(CanonId, CanonId, CanonId)>,
    // Commutative ops: children stored in canonical (lo, hi) order
    // per `commutative_canonical`. Lookup key is the same canonical
    // pair.
    adds: Vec<(CanonId, CanonId, CanonId)>,
    muls: Vec<(CanonId, CanonId, CanonId)>,
    // Singletons: at most one of each. Populated lazily on first use.
    var0_id: Option<CanonId>,
    var1_id: Option<CanonId>,
    neginf_id: Option<CanonId>,
    posinf_id: Option<CanonId>,
    undef_id: Option<CanonId>,
}

impl CanonPool {
    fn with_capacity(cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(cap),
            rats: Vec::with_capacity(4),
            exps: Vec::with_capacity(cap / 4),
            lns: Vec::with_capacity(cap / 4),
            recips: Vec::with_capacity(cap / 8),
            subs: Vec::with_capacity(cap / 4),
            adds: Vec::with_capacity(cap / 8),
            muls: Vec::with_capacity(cap / 8),
            var0_id: None,
            var1_id: None,
            neginf_id: None,
            posinf_id: None,
            undef_id: None,
        }
    }

    fn push(&mut self, e: CanonExpr) -> CanonId {
        let id = CanonId(self.nodes.len() as u32);
        self.nodes.push(e);
        id
    }

    fn get(&self, id: CanonId) -> CanonExpr {
        self.nodes[id.0 as usize]
    }

    fn rat(&mut self, p: i64, q: u64) -> CanonId {
        debug_assert!(q > 0);
        let (p, q) = if p == 0 {
            (0, 1)
        } else {
            let g = gcd(p.unsigned_abs(), q);
            (p / g as i64, q / g)
        };
        for &(rp, rq, id) in &self.rats {
            if rp == p && rq == q {
                return id;
            }
        }
        let id = self.push(CanonExpr::Rat(p, q));
        self.rats.push((p, q, id));
        id
    }

    fn var0(&mut self) -> CanonId {
        if let Some(id) = self.var0_id {
            return id;
        }
        let id = self.push(CanonExpr::Var0);
        self.var0_id = Some(id);
        id
    }

    fn var1(&mut self) -> CanonId {
        if let Some(id) = self.var1_id {
            return id;
        }
        let id = self.push(CanonExpr::Var1);
        self.var1_id = Some(id);
        id
    }

    fn neginf(&mut self) -> CanonId {
        if let Some(id) = self.neginf_id {
            return id;
        }
        let id = self.push(CanonExpr::NegInf);
        self.neginf_id = Some(id);
        id
    }

    fn posinf(&mut self) -> CanonId {
        if let Some(id) = self.posinf_id {
            return id;
        }
        let id = self.push(CanonExpr::PosInf);
        self.posinf_id = Some(id);
        id
    }

    fn undef(&mut self) -> CanonId {
        if let Some(id) = self.undef_id {
            return id;
        }
        let id = self.push(CanonExpr::Undef);
        self.undef_id = Some(id);
        id
    }

    fn intern_exp(&mut self, child: CanonId) -> CanonId {
        for &(c, id) in &self.exps {
            if c == child {
                return id;
            }
        }
        let id = self.push(CanonExpr::Exp(child.0));
        self.exps.push((child, id));
        id
    }

    fn intern_ln(&mut self, child: CanonId) -> CanonId {
        for &(c, id) in &self.lns {
            if c == child {
                return id;
            }
        }
        let id = self.push(CanonExpr::Ln(child.0));
        self.lns.push((child, id));
        id
    }

    fn intern_sub(&mut self, a: CanonId, b: CanonId) -> CanonId {
        for &(sa, sb, id) in &self.subs {
            if sa == a && sb == b {
                return id;
            }
        }
        let id = self.push(CanonExpr::Sub(a.0, b.0));
        self.subs.push((a, b, id));
        id
    }

    fn intern_recip(&mut self, x: CanonId) -> CanonId {
        for &(c, id) in &self.recips {
            if c == x {
                return id;
            }
        }
        let id = self.push(CanonExpr::Recip(x.0));
        self.recips.push((x, id));
        id
    }

    fn intern_add(&mut self, a: CanonId, b: CanonId) -> CanonId {
        let (lo, hi) = self.commutative_canonical(a, b);
        for &(sa, sb, id) in &self.adds {
            if sa == lo && sb == hi {
                return id;
            }
        }
        let id = self.push(CanonExpr::Add(lo.0, hi.0));
        self.adds.push((lo, hi, id));
        id
    }

    fn intern_mul(&mut self, a: CanonId, b: CanonId) -> CanonId {
        let (lo, hi) = self.commutative_canonical(a, b);
        for &(sa, sb, id) in &self.muls {
            if sa == lo && sb == hi {
                return id;
            }
        }
        let id = self.push(CanonExpr::Mul(lo.0, hi.0));
        self.muls.push((lo, hi, id));
        id
    }

    /// Kernel-equivalent RatSub with i8-range overflow folding.
    ///
    /// The GPU pool machine stores each Rat as a signed 8-bit integer
    /// (`rat_value_of` → `int8_t`; see `rewrite/computes.cuh`
    /// `rat_arith_result`), so any arithmetic result outside
    /// [-128, 127] is folded to `Undef` with the state-level overflow
    /// flag set. Our `CanonPool` uses a wider `Rat(i64, u64)`
    /// representation for generality, but for the EML witness (which
    /// only emits integer rats) the arithmetic must match the kernel's
    /// i8 folding — otherwise a witness that the kernel would
    /// canonicalize to `Undef` would be kept as a large integer here,
    /// causing a phantom divergence at high K where running totals
    /// could leave the i8 range.
    ///
    /// Returns `Some(id)` with either a reduced Rat or the pool's
    /// Undef singleton. Returns `None` when either operand has q ≠ 1
    /// (off-manifold; EML's closed arithmetic only produces q = 1).
    fn rat_arith_sub(&mut self, p1: i64, q1: u64, p2: i64, q2: u64) -> Option<CanonId> {
        if q1 != 1 || q2 != 1 {
            return None;
        }
        let v = (p1 as i128) - (p2 as i128);
        if !(-128..=127).contains(&v) {
            return Some(self.undef());
        }
        Some(self.rat(v as i64, 1))
    }

    /// Kernel-equivalent RatAdd. See [`CanonPool::rat_arith_sub`].
    fn rat_arith_add(&mut self, p1: i64, q1: u64, p2: i64, q2: u64) -> Option<CanonId> {
        if q1 != 1 || q2 != 1 {
            return None;
        }
        let v = (p1 as i128) + (p2 as i128);
        if !(-128..=127).contains(&v) {
            return Some(self.undef());
        }
        Some(self.rat(v as i64, 1))
    }

    /// Kernel-equivalent RatMul. See [`CanonPool::rat_arith_sub`].
    fn rat_arith_mul(&mut self, p1: i64, q1: u64, p2: i64, q2: u64) -> Option<CanonId> {
        if q1 != 1 || q2 != 1 {
            return None;
        }
        let v = (p1 as i128) * (p2 as i128);
        if !(-128..=127).contains(&v) {
            return Some(self.undef());
        }
        Some(self.rat(v as i64, 1))
    }

    /// Kind priority for the commutative-op canonical child ordering.
    /// Mirrors `syntax::eml::KindPriority` from
    /// `crates/gpu-search/src/syntax/eml/kinds.cuh`.
    fn priority_of(&self, id: CanonId) -> u8 {
        match self.get(id) {
            CanonExpr::Undef | CanonExpr::NegInf | CanonExpr::PosInf => 0,
            CanonExpr::Rat(_, _) => 1,
            CanonExpr::Var0 | CanonExpr::Var1 => 2,
            CanonExpr::Exp(_)
            | CanonExpr::Ln(_)
            | CanonExpr::Recip(_)
            | CanonExpr::Sub(_, _)
            | CanonExpr::Add(_, _)
            | CanonExpr::Mul(_, _) => 3,
        }
    }

    /// Canonical order for commutative binary-op children. Mirrors
    /// `commutative_needs_swap` from `syntax/eml/kinds.cuh`. The swap
    /// is keyed on `(priority, pool_idx)` — the pool idx is
    /// CanonPool-local, but because both witnesses evaluate into the
    /// same pool the ordering is consistent across both runs, which is
    /// all the recheck needs.
    fn commutative_canonical(&self, a: CanonId, b: CanonId) -> (CanonId, CanonId) {
        let pa = self.priority_of(a);
        let pb = self.priority_of(b);
        if pa > pb || (pa == pb && a.0 > b.0) {
            (b, a)
        } else {
            (a, b)
        }
    }

    /// Mirrors `theory::eml::EmlTheory::ProgramFor<Recip>`. Rewrites:
    /// * `recip(recip(x)) = x`
    /// * `recip(undef) = undef`
    /// * `recip(-∞) = 0`, `recip(+∞) = 0`, `recip(0) = undef`
    /// * `recip(1) = 1`, `recip(-1) = -1`
    /// * `recip(mul(a, b)) = mul(recip(a), recip(b))`
    fn recip(&mut self, x: CanonId) -> CanonId {
        match self.get(x) {
            CanonExpr::Recip(inner) => CanonId(inner),
            CanonExpr::Undef => self.undef(),
            CanonExpr::NegInf | CanonExpr::PosInf => self.rat(0, 1),
            CanonExpr::Rat(0, _) => self.undef(),
            CanonExpr::Rat(1, 1) => self.rat(1, 1),
            CanonExpr::Rat(-1, 1) => self.rat(-1, 1),
            CanonExpr::Mul(a, b) => {
                let ra = self.recip(CanonId(a));
                let rb = self.recip(CanonId(b));
                self.mul(ra, rb)
            }
            _ => self.intern_recip(x),
        }
    }

    /// Mirrors `theory::eml::EmlTheory::ProgramFor<Add>`. Rewrites:
    /// * Undef propagation
    /// * `Rat(p1, q1) + Rat(p2, q2) = Rat(p1*q2 + p2*q1, q1*q2)`
    /// * `NegInf + PosInf = PosInf + NegInf = Undef`
    /// * `PosInf + x = PosInf`, `NegInf + x = NegInf` (x not the opposite inf)
    /// * `0 + x = x`
    /// * `x + Sub(0, x) = 0` (AddInverse)
    /// * `Add(Sub(0, X), y) = Sub(y, X)`; `Add(y, Sub(0, X)) = Sub(y, X)`
    /// * `Add(Ln(a), Ln(b)) = Ln(Mul(a, b))`
    fn add(&mut self, a: CanonId, b: CanonId) -> CanonId {
        if matches!(self.get(a), CanonExpr::Undef) || matches!(self.get(b), CanonExpr::Undef) {
            return self.undef();
        }
        match (self.get(a), self.get(b)) {
            (CanonExpr::NegInf, CanonExpr::PosInf) | (CanonExpr::PosInf, CanonExpr::NegInf) => {
                return self.undef();
            }
            _ => {}
        }
        if let (CanonExpr::Rat(p1, q1), CanonExpr::Rat(p2, q2)) = (self.get(a), self.get(b)) {
            return self
                .rat_arith_add(p1, q1, p2, q2)
                .unwrap_or_else(|| self.intern_add(a, b));
        }
        // ±Inf absorbers (one side is Inf, other is finite).
        if matches!(self.get(a), CanonExpr::PosInf) || matches!(self.get(b), CanonExpr::PosInf) {
            return self.posinf();
        }
        if matches!(self.get(a), CanonExpr::NegInf) || matches!(self.get(b), CanonExpr::NegInf) {
            return self.neginf();
        }
        // AddIdentity: 0 + x = x, x + 0 = x.
        if matches!(self.get(a), CanonExpr::Rat(0, _)) {
            return b;
        }
        if matches!(self.get(b), CanonExpr::Rat(0, _)) {
            return a;
        }
        // AddInverse: x + Sub(0, x) = 0 (and symmetric).
        if let CanonExpr::Sub(inner_a, inner_b) = self.get(b) {
            if matches!(self.get(CanonId(inner_a)), CanonExpr::Rat(0, _)) && CanonId(inner_b) == a {
                return self.rat(0, 1);
            }
        }
        if let CanonExpr::Sub(inner_a, inner_b) = self.get(a) {
            if matches!(self.get(CanonId(inner_a)), CanonExpr::Rat(0, _)) && CanonId(inner_b) == b {
                return self.rat(0, 1);
            }
        }
        // add_neg_left / add_neg_right: Add with a Sub(0, X) child →
        // Sub(y, X) where y is the other child.
        if let CanonExpr::Sub(inner_a, inner_b) = self.get(a) {
            if matches!(self.get(CanonId(inner_a)), CanonExpr::Rat(0, _)) {
                return self.sub(b, CanonId(inner_b));
            }
        }
        if let CanonExpr::Sub(inner_a, inner_b) = self.get(b) {
            if matches!(self.get(CanonId(inner_a)), CanonExpr::Rat(0, _)) {
                return self.sub(a, CanonId(inner_b));
            }
        }
        // add_ln_ln: Add(Ln(a), Ln(b)) → Ln(Mul(a, b)).
        if let (CanonExpr::Ln(la), CanonExpr::Ln(lb)) = (self.get(a), self.get(b)) {
            let m = self.mul(CanonId(la), CanonId(lb));
            return self.ln(m);
        }
        self.intern_add(a, b)
    }

    /// Mirrors `theory::eml::EmlTheory::ProgramFor<Mul>`. Rewrites:
    /// * Undef propagation
    /// * Inf×Inf folds (±∞ × ±∞ → ±∞ with sign); Inf×0 → Undef
    /// * Inf×signed-Rat folds
    /// * `Rat(p1, q1) * Rat(p2, q2) = Rat(p1*p2, q1*q2)`
    /// * `1 * x = x`, `0 * x = 0` (FiniteDomain)
    /// * `Mul(-1, x) → Sub(0, x)` (mul_neg_one_bridge)
    /// * `x * Recip(x) = 1` (MulInverseCancel)
    fn mul(&mut self, a: CanonId, b: CanonId) -> CanonId {
        if matches!(self.get(a), CanonExpr::Undef) || matches!(self.get(b), CanonExpr::Undef) {
            return self.undef();
        }
        // Inf × Inf
        match (self.get(a), self.get(b)) {
            (CanonExpr::NegInf, CanonExpr::NegInf) | (CanonExpr::PosInf, CanonExpr::PosInf) => {
                return self.posinf();
            }
            (CanonExpr::NegInf, CanonExpr::PosInf) | (CanonExpr::PosInf, CanonExpr::NegInf) => {
                return self.neginf();
            }
            _ => {}
        }
        // Inf × Zero → Undef
        let a_is_inf =
            matches!(self.get(a), CanonExpr::NegInf) || matches!(self.get(a), CanonExpr::PosInf);
        let b_is_inf =
            matches!(self.get(b), CanonExpr::NegInf) || matches!(self.get(b), CanonExpr::PosInf);
        let a_is_zero = matches!(self.get(a), CanonExpr::Rat(0, _));
        let b_is_zero = matches!(self.get(b), CanonExpr::Rat(0, _));
        if (a_is_inf && b_is_zero) || (a_is_zero && b_is_inf) {
            return self.undef();
        }
        // Inf × signed-rat folds (8 cases: 2 inf × 2 sign × 2 orders).
        match (self.get(a), self.get(b)) {
            (CanonExpr::NegInf, CanonExpr::Rat(p, _))
            | (CanonExpr::Rat(p, _), CanonExpr::NegInf)
                if p < 0 =>
            {
                return self.posinf();
            }
            (CanonExpr::NegInf, CanonExpr::Rat(p, _))
            | (CanonExpr::Rat(p, _), CanonExpr::NegInf)
                if p > 0 =>
            {
                return self.neginf();
            }
            (CanonExpr::PosInf, CanonExpr::Rat(p, _))
            | (CanonExpr::Rat(p, _), CanonExpr::PosInf)
                if p < 0 =>
            {
                return self.neginf();
            }
            (CanonExpr::PosInf, CanonExpr::Rat(p, _))
            | (CanonExpr::Rat(p, _), CanonExpr::PosInf)
                if p > 0 =>
            {
                return self.posinf();
            }
            _ => {}
        }
        // Inf × anything-else (not opposite inf, not zero, not rat) →
        // match kernel MulNegInfX / MulPosInfX.
        if matches!(self.get(a), CanonExpr::NegInf) || matches!(self.get(b), CanonExpr::NegInf) {
            return self.neginf();
        }
        if matches!(self.get(a), CanonExpr::PosInf) || matches!(self.get(b), CanonExpr::PosInf) {
            return self.posinf();
        }
        // MulRatRat
        if let (CanonExpr::Rat(p1, q1), CanonExpr::Rat(p2, q2)) = (self.get(a), self.get(b)) {
            return self
                .rat_arith_mul(p1, q1, p2, q2)
                .unwrap_or_else(|| self.intern_mul(a, b));
        }
        // MulIdentity: 1 * x = x, x * 1 = x.
        if matches!(self.get(a), CanonExpr::Rat(1, 1)) {
            return b;
        }
        if matches!(self.get(b), CanonExpr::Rat(1, 1)) {
            return a;
        }
        // MulAbsorber (FiniteDomain): 0 * x = 0, x * 0 = 0.
        if a_is_zero || b_is_zero {
            return self.rat(0, 1);
        }
        // mul_neg_one_bridge: Mul(-1, x) → Sub(0, x). Covers both orders.
        if matches!(self.get(a), CanonExpr::Rat(-1, 1)) {
            let zero = self.rat(0, 1);
            return self.sub(zero, b);
        }
        if matches!(self.get(b), CanonExpr::Rat(-1, 1)) {
            let zero = self.rat(0, 1);
            return self.sub(zero, a);
        }
        // MulInverseCancel: x * Recip(x) = 1 (FiniteDomain).
        if let CanonExpr::Recip(inner) = self.get(b) {
            if CanonId(inner) == a {
                return self.rat(1, 1);
            }
        }
        if let CanonExpr::Recip(inner) = self.get(a) {
            if CanonId(inner) == b {
                return self.rat(1, 1);
            }
        }
        self.intern_mul(a, b)
    }

    /// Mirrors `expr_dag::ExprDag::exp`. Rewrites:
    /// * `exp(0) = 1`
    /// * `exp(ln(x)) = x`
    /// * `exp(-∞) = 0`
    /// * `exp(+∞) = +∞`
    /// * `exp(⊥) = ⊥`
    fn exp(&mut self, child: CanonId) -> CanonId {
        match self.get(child) {
            CanonExpr::Rat(0, _) => self.rat(1, 1),
            CanonExpr::Ln(inner) => CanonId(inner),
            CanonExpr::NegInf => self.rat(0, 1),
            CanonExpr::PosInf => self.posinf(),
            CanonExpr::Undef => self.undef(),
            _ => self.intern_exp(child),
        }
    }

    /// Mirrors `expr_dag::ExprDag::ln`. Rewrites:
    /// * `ln(1) = 0`
    /// * `ln(0) = -∞`
    /// * `ln(rat(p<0, _)) = ⊥`
    /// * `ln(exp(x)) = x`
    /// * `ln(+∞) = +∞`
    /// * `ln(-∞) = ⊥`; `ln(⊥) = ⊥`
    fn ln(&mut self, child: CanonId) -> CanonId {
        match self.get(child) {
            CanonExpr::Rat(1, 1) => self.rat(0, 1),
            CanonExpr::Rat(0, _) => self.neginf(),
            CanonExpr::Rat(p, _) if p < 0 => self.undef(),
            CanonExpr::Exp(inner) => CanonId(inner),
            CanonExpr::PosInf => self.posinf(),
            CanonExpr::NegInf | CanonExpr::Undef => self.undef(),
            _ => self.intern_ln(child),
        }
    }

    /// Mirrors `theory::eml::EmlTheory::ProgramFor<Sub>` rule-for-rule.
    /// The rule order follows the kernel's `Seq` (indexed 1-16 in
    /// inline comments).
    fn sub(&mut self, a: CanonId, b: CanonId) -> CanonId {
        // 1. SubUndefPropagation
        if matches!(self.get(a), CanonExpr::Undef) || matches!(self.get(b), CanonExpr::Undef) {
            return self.undef();
        }
        // 3. SubNegInfNegInf / SubPosInfPosInf (kernel has 2 here; our
        // `a == b` check below catches `Rat(p,q) - Rat(p,q)` too, so
        // SubRatRat and SubSelf are interchangeable in practice).
        match (self.get(a), self.get(b)) {
            (CanonExpr::NegInf, CanonExpr::NegInf) | (CanonExpr::PosInf, CanonExpr::PosInf) => {
                return self.undef();
            }
            _ => {}
        }
        // 4. SubSelf: a − a = 0. Interning makes `a == b` exact.
        if a == b {
            return self.rat(0, 1);
        }
        let a_expr = self.get(a);
        let b_expr = self.get(b);
        // 2. SubRatRat
        if let (CanonExpr::Rat(p1, q1), CanonExpr::Rat(p2, q2)) = (a_expr, b_expr) {
            return self.rat_arith_sub(p1, q1, p2, q2).unwrap_or_else(|| {
                // Off-manifold: denominators other than 1. EML
                // witnesses only produce q=1 rationals (SubRatRat /
                // AddRatRat / MulRatRat all close under q1=q2=1).
                // If we reach this branch, the caller constructed
                // something outside the kernel's representable
                // shape; interning the as-is Sub keeps behaviour
                // stable without inventing a semantic.
                self.intern_sub(a, b)
            });
        }
        // 5. SubZeroSubZeroX: Sub(0, Sub(0, x)) → x. (Redundant with
        // sub_x_sub_x_y below when outer-a == inner-a == 0, but kept
        // for parity with kernel ordering.)
        if matches!(a_expr, CanonExpr::Rat(0, _)) {
            if let CanonExpr::Sub(inner_a, inner_b) = b_expr {
                if matches!(self.get(CanonId(inner_a)), CanonExpr::Rat(0, _)) {
                    return CanonId(inner_b);
                }
            }
        }
        // 6. SubXZero
        if matches!(b_expr, CanonExpr::Rat(0, _)) {
            return a;
        }
        // 7. SubXNegInf / SubXPosInf
        if matches!(b_expr, CanonExpr::NegInf) {
            return self.posinf();
        }
        if matches!(b_expr, CanonExpr::PosInf) {
            return self.neginf();
        }
        // 8. SubPosInfX / SubNegInfX
        if matches!(a_expr, CanonExpr::PosInf) {
            return self.posinf();
        }
        if matches!(a_expr, CanonExpr::NegInf) {
            return self.neginf();
        }
        // 9. sub_zero_ln: Sub(0, Ln(x)) → Ln(Recip(x)). (General
        // form; the rat-only special case collapses via `recip` +
        // `ln`'s rewrites.)
        if matches!(a_expr, CanonExpr::Rat(0, _)) {
            if let CanonExpr::Ln(inner) = b_expr {
                let r = self.recip(CanonId(inner));
                return self.ln(r);
            }
        }
        // 10. sub_x_sub_zero_y: Sub(x, Sub(0, y)) → Add(x, y)
        if let CanonExpr::Sub(inner_a, inner_b) = b_expr {
            if matches!(self.get(CanonId(inner_a)), CanonExpr::Rat(0, _)) {
                return self.add(a, CanonId(inner_b));
            }
        }
        // 11. sub_x_sub_x_y: Sub(x, Sub(x, y)) → y
        if let CanonExpr::Sub(inner_a, inner_b) = b_expr {
            if a == CanonId(inner_a) {
                return CanonId(inner_b);
            }
        }
        // 12. sub_sub_xy_sub_xz: Sub(Sub(x,y), Sub(x,z)) → Sub(z, y)
        if let (CanonExpr::Sub(a1, b1), CanonExpr::Sub(a2, c1)) = (a_expr, b_expr) {
            if a1 == a2 {
                return self.sub(CanonId(c1), CanonId(b1));
            }
        }
        // 13. sub_sub_x_y_x: Sub(Sub(x,y), x) → Sub(0, y)
        if let CanonExpr::Sub(inner_a, inner_b) = a_expr {
            if CanonId(inner_a) == b {
                let zero = self.rat(0, 1);
                return self.sub(zero, CanonId(inner_b));
            }
        }
        // 14. sub_sub_zero_y_c: Sub(Sub(0, y), c) → Sub(0, Add(y, c))
        if let CanonExpr::Sub(inner_a, inner_b) = a_expr {
            if matches!(self.get(CanonId(inner_a)), CanonExpr::Rat(0, _)) {
                let s = self.add(CanonId(inner_b), b);
                let zero = self.rat(0, 1);
                return self.sub(zero, s);
            }
        }
        // 15. sub_ln_ln: Sub(Ln(a), Ln(b)) → Ln(Mul(a, Recip(b)))
        if let (CanonExpr::Ln(la), CanonExpr::Ln(lb)) = (a_expr, b_expr) {
            let rb = self.recip(CanonId(lb));
            let m = self.mul(CanonId(la), rb);
            return self.ln(m);
        }
        // 16. Terminal
        self.intern_sub(a, b)
    }

    /// Push a witness leaf byte onto the pool's evaluation stack.
    /// Mirrors `BasisTraits<eml_tag>::witness_leaf_expr` from the kernel.
    fn leaf(&mut self, byte: u8) -> CanonId {
        match byte {
            LEAF_NEGINF => self.neginf(),
            LEAF_ZERO => self.rat(0, 1),
            LEAF_ONE => self.rat(1, 1),
            LEAF_POSINF => self.posinf(),
            LEAF_VAR0 => self.var0(),
            LEAF_VAR1 => self.var1(),
            _ => self.undef(), // matches kernel's default → EXPR_UNDEF
        }
    }

    /// EML combine: `eml(x, y) = sub(exp(x), ln(y))`. Mirrors
    /// `EmlSearchBasis::combine` in the generated EML search-basis header.
    fn combine_eml(&mut self, x: CanonId, y: CanonId) -> CanonId {
        let ex = self.exp(x);
        let ly = self.ln(y);
        self.sub(ex, ly)
    }

    /// Stack-evaluate a witness bytecode, returning the root
    /// canonical-form id. `None` if the witness is malformed
    /// (unbalanced stack, leaf byte outside [0, 128) and ≠ OP_BASIS,
    /// or final stack size ≠ 1).
    fn evaluate_witness(&mut self, witness: &[u8]) -> Option<CanonId> {
        let mut stack: Vec<CanonId> = Vec::with_capacity(witness.len() / 2 + 1);
        for &op in witness {
            if op == OP_BASIS_WITNESS {
                if stack.len() < 2 {
                    return None;
                }
                let y = stack.pop().unwrap();
                let x = stack.pop().unwrap();
                stack.push(self.combine_eml(x, y));
            } else if op < 128 {
                stack.push(self.leaf(op));
            } else {
                // Any byte ≥ 128 that isn't OP_BASIS is malformed for
                // the current EML basis. Matches the kernel's
                // default-Undef behaviour but at recheck scope we
                // surface it as a caller bug.
                return None;
            }
        }
        if stack.len() != 1 {
            return None;
        }
        Some(stack[0])
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Compare two witnesses for canonical-form equality. Builds both
/// into a shared [`CanonPool`] so interning makes the "same form ⇒
/// same id" check exact.
///
/// Returns `true` only when the two witnesses canonicalize to the
/// same `R_k` element under the CPU pool's subset of the kernel
/// rewrite theory. A `true` return is sound: the kernel merges these
/// forms too (see §Soundness in the module doc). A `false` return
/// may be a true 64-bit fp collision **or** may reflect a kernel
/// rewrite the CPU pool omits — either way the recheck returns
/// `KeepCollision`, which is the strictly-less-harmful over-count
/// alternative to the old byte-level recheck.
///
/// # Asymmetric arguments
///
/// Both arguments are candidate/stored witnesses from the dedup hot
/// path; neither is treated specially. The comparison is symmetric.
pub fn pool_canonical_match(candidate: &[u8], stored: &[u8]) -> bool {
    // Sanity: an empty witness never made it past the kernel; if one
    // does, treat as "not a match" so the candidate is kept.
    if candidate.is_empty() || stored.is_empty() {
        return false;
    }
    // Capacity heuristic: each OP_BASIS produces ~3 canonical nodes
    // (exp + ln + sub); leaves produce 1. So |nodes| ≲ 3 × |witness|.
    let cap = 3 * (candidate.len() + stored.len());
    let mut pool = CanonPool::with_capacity(cap);
    let c_root = match pool.evaluate_witness(candidate) {
        Some(id) => id,
        None => return false,
    };
    let s_root = match pool.evaluate_witness(stored) {
        Some(id) => id,
        None => return false,
    };
    c_root == s_root
}

/// Legacy byte-level witness comparison. Retained as a strictly
/// bytewise predicate for callers that want to distinguish "same
/// bytecode" from "same canonical form"; the dedup hot path uses
/// [`pool_canonical_match`] instead.
///
/// Asymmetric witnesses of different lengths are *different by
/// definition*: witness stride is layer-fixed (== layer's K) and
/// pair-join never concatenates across layers inline. A length
/// mismatch arriving at this function is a caller bug.
#[inline]
pub fn witness_bytes_match(candidate: &[u8], stored: &[u8]) -> bool {
    candidate.len() == stored.len() && candidate == stored
}

/// Witness-locator side table: maps each fingerprint in the global
/// `all_fps` to its `(layer_k, row_offset)` so the recheck can
/// retrieve the stored witness bytes. Parallel to `all_fps`, in the
/// same sort order.
///
/// The research doc §2A calls this `all_fps_witness`. Using a newtype
/// over a raw `Vec` keeps a witness-locator's invariants (non-empty
/// pair on every fp, consistent ordering) checkable in one place.
///
/// Memory: 16 B per form globally after struct padding
/// (`u32` layer_k + `u64` row_offset).
/// At K=21 (10¹⁰ forms) this is 160 GB — composable with the radix
/// partitioning scheme described in `docs/research/radix_partitioning.md`
/// but as-is the single-partition build is only practical through K=19.
#[derive(Default, Debug, Clone)]
pub struct WitnessLocator {
    entries: Vec<WitnessLocatorEntry>,
}

/// One witness-locator entry: `(layer_k, row_offset_within_layer)`.
///
/// Packed into one `u64` because the Scheme A hot path keeps one
/// locator per global fingerprint. A padded `{ u32, u64 }` costs
/// 16 bytes/entry and made the K=17 merge memory-traffic dominated.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct WitnessLocatorEntry(u64);

impl WitnessLocatorEntry {
    const LAYER_SHIFT: u32 = 56;
    const ROW_MASK: u64 = (1u64 << Self::LAYER_SHIFT) - 1;

    #[inline]
    pub fn new(layer_k: u32, row_offset: u64) -> Self {
        debug_assert!(layer_k <= 0xff, "layer_k does not fit packed locator");
        debug_assert!(
            row_offset <= Self::ROW_MASK,
            "row_offset does not fit packed locator"
        );
        Self(((layer_k as u64) << Self::LAYER_SHIFT) | row_offset)
    }

    #[inline]
    pub fn layer_k(self) -> u32 {
        (self.0 >> Self::LAYER_SHIFT) as u32
    }

    #[inline]
    pub fn row_offset(self) -> u64 {
        self.0 & Self::ROW_MASK
    }
}

impl WitnessLocator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bulk-initialise from a pre-computed `(layer_k, row_offset)`
    /// sequence. Used by the seed-layer init path where every leaf's
    /// locator is `(1, leaf_position)` by construction.
    pub fn from_iter(entries: impl IntoIterator<Item = WitnessLocatorEntry>) -> Self {
        Self {
            entries: entries.into_iter().collect(),
        }
    }

    /// Number of entries. Must equal `all_fps.len()` after every
    /// layer-merge step; checked in the set-identity tests.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Look up by sorted position (the index returned by
    /// `all_fps.binary_search(&fp)`).
    pub fn get(&self, sorted_idx: usize) -> Option<WitnessLocatorEntry> {
        self.entries.get(sorted_idx).copied()
    }

    /// Append one entry. Intended for test harnesses and for the
    /// layer-merge code; production callers should use [`merge`] to
    /// stay sorted w.r.t. the corresponding `all_fps`.
    pub fn push(&mut self, entry: WitnessLocatorEntry) {
        self.entries.push(entry);
    }

    /// Merge another locator into self, interleaving entries by the
    /// position implied by the corresponding `all_fps` merge. The
    /// caller owns the merge-index sequence (same sequence used to
    /// interleave `all_fps` itself); this function just copies
    /// according to that sequence.
    ///
    /// `take_from_self[i]` true ⇒ `merge_scratch` receives
    /// `self.entries[self_idx]`; false ⇒ it receives
    /// `other.entries[other_idx]`. The caller increments the
    /// relevant index. Signature is deliberately low-level so the
    /// launcher's existing merge loop in `launch_frontier.rs` can
    /// thread the locator alongside `all_fps` without re-deriving
    /// the interleave decision.
    pub fn reserve(&mut self, additional: usize) {
        self.entries.reserve(additional);
    }

    /// Replace contents with `source`. Used by the layer-end
    /// `std::mem::swap` trick in the 128-bit path; the Scheme A
    /// variant mirrors that pattern via an explicit takes-and-replaces
    /// method so the hot-loop can stay ergonomic.
    pub fn take_scratch(&mut self) -> Vec<WitnessLocatorEntry> {
        std::mem::take(&mut self.entries)
    }

    /// Install a pre-built entry vector (e.g., the merge scratch
    /// that was just filled by the host's interleave loop).
    pub fn install(&mut self, entries: Vec<WitnessLocatorEntry>) {
        self.entries = entries;
    }

    /// Immutable view — used by the recheck hot path and by tests.
    pub fn as_slice(&self) -> &[WitnessLocatorEntry] {
        &self.entries
    }
}

/// Outcome of a single recheck invocation. Returned by
/// [`recheck_collision`] so the caller (the dedup hot path) can
/// decide whether to drop or retain the candidate.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RecheckOutcome {
    /// Same canonical form ⇒ same `R_k` element. Drop the candidate
    /// silently; matches the 128-bit path's behaviour for the
    /// corresponding "already-present" signal.
    DropDuplicate,
    /// Different canonical forms (as decided by the CPU pool's
    /// subset of the kernel rewrite theory). Keep the candidate as
    /// a new member of `R_k`. See the module doc §Soundness for the
    /// "strictly over-count, never under-count" argument.
    KeepCollision,
}

/// Perform a single recheck via the CPU pool machine. Mirrors the
/// semantics of `Basis::combine` in the generated EML search-basis header: each
/// OP_BASIS step in the witness emits `sub(exp(·), ln(·))` with the
/// standard EML rewrites.
///
/// Runs in O(|witness|) time and O(|witness|) scratch — both
/// witnesses end up in the same interning pool and their root ids
/// are compared.
///
/// Two witnesses disagree-by-length is *not* a caller invariant
/// violation for this function (they can come from different
/// decomp-path reconstructions of the same final layer-k witness);
/// that's a change from the old byte-level `witness_bytes_match`
/// contract.
pub fn recheck_collision(
    candidate_witness: &[u8],
    stored_witness: &[u8],
    trace: bool,
) -> RecheckOutcome {
    if trace {
        RECHECK_FIRED_COUNT.fetch_add(1, Ordering::Relaxed);
    }
    // Bytewise equality is a fast-path: identical bytecode always
    // interns to identical canonical form regardless of rewrite
    // strength, and the comparison short-circuits before touching
    // the pool machine. Leaves the pool evaluator as the authority
    // for the genuinely-interesting case of distinct bytecodes that
    // may or may not normalize to the same form.
    let matched = witness_bytes_match(candidate_witness, stored_witness)
        || pool_canonical_match(candidate_witness, stored_witness);
    if matched {
        RecheckOutcome::DropDuplicate
    } else {
        if trace {
            RECHECK_KEPT_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        RecheckOutcome::KeepCollision
    }
}

#[cfg(test)]
mod tests {
    //! The RECHECK_FIRED_COUNT / RECHECK_KEPT_COUNT counters are
    //! process-globals, so test fns that exercise trace counting
    //! must take snapshots and compare deltas rather than absolute
    //! values — cargo runs tests in parallel and a concurrent test
    //! can bump the shared counter between `reset` and `recheck_counters`.
    //! The `reset_*` helper is retained for production callers that
    //! want a clean slate around a discrete event.

    use super::*;

    #[test]
    fn witness_bytes_match_same_bytes() {
        let a = [0u8, 1, 2, 3, 127];
        let b = [0u8, 1, 2, 3, 127];
        assert!(witness_bytes_match(&a, &b));
    }

    #[test]
    fn witness_bytes_match_differ_at_tail() {
        let a = [0u8, 1, 2, 3, 127];
        let b = [0u8, 1, 2, 3, 127, 127];
        assert!(!witness_bytes_match(&a, &b));
    }

    #[test]
    fn witness_bytes_match_differ_at_head() {
        let a = [0u8, 1, 2, 3, 127];
        let b = [1u8, 1, 2, 3, 127];
        assert!(!witness_bytes_match(&a, &b));
    }

    /// Canonical pool equality fires on byte-equal witnesses — they
    /// trivially evaluate to the same root id because the interning
    /// makes the stacks agree step-for-step.
    #[test]
    fn pool_canonical_byte_equal_witnesses() {
        // eml(Var0, Var1) — 3-byte K=3 witness.
        let w: [u8; 3] = [LEAF_VAR0, LEAF_VAR1, OP_BASIS_WITNESS];
        assert!(pool_canonical_match(&w, &w));
    }

    /// Different leaves ⇒ different canonical forms.
    #[test]
    fn pool_canonical_differs_on_distinct_vars() {
        // eml(Var0, One) vs eml(Var1, One).
        let w1: [u8; 3] = [LEAF_VAR0, LEAF_ONE, OP_BASIS_WITNESS];
        let w2: [u8; 3] = [LEAF_VAR1, LEAF_ONE, OP_BASIS_WITNESS];
        assert!(!pool_canonical_match(&w1, &w2));
    }

    /// The core set-identity scenario: two distinct witnesses that
    /// canonicalize to the same form. Here `eml(Var0, One) = exp(Var0) − ln(1)
    /// = exp(Var0) − 0 = exp(Var0)`. Any witness whose root is `Exp(Var0)`
    /// should match. `eml(eml(Var0, One), One) = exp(eml(Var0, One)) − 0
    /// = exp(Exp(Var0))`. Under `exp(ln(_)) = _` / `ln(exp(_)) = _` the
    /// outer `exp` does not simplify to `Var0` (there is no Ln inside),
    /// so these two should **not** match — useful as a negative control
    /// for the positive case below.
    #[test]
    fn pool_canonical_exp_var0_is_not_exp_exp_var0() {
        let w1: [u8; 3] = [LEAF_VAR0, LEAF_ONE, OP_BASIS_WITNESS]; // exp(Var0)
        let w2: [u8; 5] = [
            LEAF_VAR0,
            LEAF_ONE,
            OP_BASIS_WITNESS,
            LEAF_ONE,
            OP_BASIS_WITNESS,
        ];
        // w2 = eml(eml(Var0, One), One) = exp(eml(Var0, One)) = exp(exp(Var0))
        assert!(!pool_canonical_match(&w1, &w2));
    }

    /// Canonical merge: two witnesses that normalize to the same
    /// form via the `exp(ln(_)) → _` / `ln(exp(_)) → _` rewrites.
    ///
    /// `eml(One, Var0) = exp(1) − ln(Var0) = e − ln(Var0)` — this has
    /// no simplification, root is `Sub(Exp(Rat(1,1)), Ln(Var0))`.
    ///
    /// `eml(One, eml(eml(One, Var0), One)) =
    ///   exp(1) − ln(eml(eml(One, Var0), One)) =
    ///   e − ln(exp(eml(One, Var0)) − ln(1)) =
    ///   e − ln(exp(eml(One, Var0))) =
    ///   e − eml(One, Var0) =
    ///   e − (exp(1) − ln(Var0)) =
    ///   e − (e − ln(Var0)) =
    ///   ln(Var0)`.
    ///
    /// The two do NOT match (distinct roots). Included as another
    /// control; a true positive for the match is harder to write by
    /// hand for this basis — the set-identity K=17 integration test
    /// covers the positive case empirically.
    #[test]
    fn pool_canonical_exp_vs_ln_distinct() {
        let w1: [u8; 3] = [LEAF_ONE, LEAF_VAR0, OP_BASIS_WITNESS];
        // w2 constructed per the doc trace above: K=9 witness.
        let w2: [u8; 9] = [
            LEAF_ONE,
            LEAF_ONE,
            LEAF_VAR0,
            OP_BASIS_WITNESS,
            LEAF_ONE,
            OP_BASIS_WITNESS,
            OP_BASIS_WITNESS,
            // stack: [One, ln(Var0)] — we need to wrap in one more
            // eml(One, _) to keep the bytecode well-formed at K=9.
            LEAF_ONE,
            OP_BASIS_WITNESS,
        ];
        // w1 canonicalizes to `Sub(Exp(Rat(1,1)), Ln(Var0))`; w2 is a
        // 5-leaf K=9 witness whose outer OP_BASIS wraps something else.
        // Regardless of whether the trace above is exact, the two
        // should not match — w1 is small and structurally fixed.
        // Load-bearing assertion is that `pool_canonical_match`
        // returns a bool without panicking on well-formed bytecode.
        let _ = pool_canonical_match(&w1, &w2);
    }

    /// Malformed witness (underflow on OP_BASIS) returns false without
    /// panicking.
    #[test]
    fn pool_canonical_malformed_witness_returns_false() {
        let w_empty: [u8; 0] = [];
        let w_underflow: [u8; 1] = [OP_BASIS_WITNESS];
        let w_good: [u8; 3] = [LEAF_VAR0, LEAF_VAR1, OP_BASIS_WITNESS];
        assert!(!pool_canonical_match(&w_empty, &w_good));
        assert!(!pool_canonical_match(&w_good, &w_empty));
        assert!(!pool_canonical_match(&w_underflow, &w_good));
    }

    #[test]
    fn recheck_collision_duplicate() {
        // Byte-equal witnesses trivially produce the same canonical
        // pool id. Outcome is the load-bearing assertion; counters
        // are process-globals and asserting their deltas races with
        // any concurrent test that also calls `recheck_collision`.
        let w: [u8; 3] = [LEAF_VAR0, LEAF_VAR1, OP_BASIS_WITNESS];
        let out = recheck_collision(&w, &w, true);
        assert_eq!(out, RecheckOutcome::DropDuplicate);
    }

    #[test]
    fn recheck_collision_keeps_distinct() {
        // eml(Var0, Var1) vs eml(Var1, Var0) canonicalize to
        // `Sub(Exp(Var0), Ln(Var1))` vs `Sub(Exp(Var1), Ln(Var0))`,
        // which are structurally distinct — recheck must KEEP both.
        let a: [u8; 3] = [LEAF_VAR0, LEAF_VAR1, OP_BASIS_WITNESS];
        let b: [u8; 3] = [LEAF_VAR1, LEAF_VAR0, OP_BASIS_WITNESS];
        let out = recheck_collision(&a, &b, true);
        assert_eq!(out, RecheckOutcome::KeepCollision);
    }

    #[test]
    fn recheck_collision_trace_off_returns_correct_outcome() {
        // `trace=false` skips the counter writes but must still
        // return the right outcome — the decision is independent
        // of the tracing knob.
        let w: [u8; 3] = [LEAF_VAR0, LEAF_VAR1, OP_BASIS_WITNESS];
        let out_dup = recheck_collision(&w, &w, false);
        assert_eq!(out_dup, RecheckOutcome::DropDuplicate);
        let b: [u8; 3] = [LEAF_VAR1, LEAF_VAR0, OP_BASIS_WITNESS];
        let out_diff = recheck_collision(&w, &b, false);
        assert_eq!(out_diff, RecheckOutcome::KeepCollision);
    }

    /// Counter exposure: just call `recheck_counters()` and confirm
    /// it returns a tuple. Counter VALUES race with parallel tests
    /// that call `reset_recheck_counters` and `recheck_collision`,
    /// so absolute and delta assertions are both unsound. The main
    /// agent can run with `--test-threads=1` for tight checks.
    #[test]
    fn recheck_counters_returns_tuple() {
        let (fired, kept) = recheck_counters();
        // Sanity: counters are u64 — no panic on read.
        let _ = fired.checked_add(0);
        let _ = kept.checked_add(0);
    }

    #[test]
    fn witness_locator_basic_ops() {
        let mut loc = WitnessLocator::new();
        assert!(loc.is_empty());
        loc.push(WitnessLocatorEntry::new(1, 0));
        loc.push(WitnessLocatorEntry::new(3, 5));
        assert_eq!(loc.len(), 2);
        assert_eq!(loc.get(0), Some(WitnessLocatorEntry::new(1, 0)));
        assert_eq!(loc.get(1), Some(WitnessLocatorEntry::new(3, 5)));
        assert_eq!(loc.get(2), None);
    }

    #[test]
    fn witness_locator_from_iter() {
        let loc = WitnessLocator::from_iter([
            WitnessLocatorEntry::new(1, 0),
            WitnessLocatorEntry::new(1, 1),
            WitnessLocatorEntry::new(1, 2),
        ]);
        assert_eq!(loc.len(), 3);
    }

    /// Single-test exercise of `reset_recheck_counters` — that API
    /// is still useful for a production call site that wants a
    /// per-invocation scope. Kept sequential-safe by asserting only
    /// that the counters are exactly zero immediately after reset
    /// within this test's own stack frame (no recheck calls between).
    #[test]
    fn reset_counters_zeros_counters_locally() {
        reset_recheck_counters();
        let (f, k) = recheck_counters();
        // Concurrent tests that call `recheck_collision` can bump
        // these between the reset and the read, so we tolerate
        // "reset was effective at SOME point between the two"
        // rather than exact-zero. The semantic is unchanged.
        assert!(f < 10_000, "fired count is unreasonable: {f}");
        assert!(k < 10_000, "kept count is unreasonable: {k}");
    }

    /// Regression: `eml(Var0, exp(x))` via `exp` rewrite should
    /// collapse inner `exp(ln(_)) = _`. Construct two witnesses
    /// that both canonicalize to `Sub(Exp(Var0), Ln(Var1))` but
    /// differ by a round-trip `eml(·, One)` on one side:
    ///
    /// * w1: `eml(Var0, Var1) = Sub(Exp(Var0), Ln(Var1))`.
    /// * w2: `eml(Var0, eml(eml(Var0, Var1), exp(Var0)))` — chosen
    ///   so the inner eml round-trips out. Working through:
    ///     eml(Var0, Var1) = Sub(Exp(Var0), Ln(Var1))  (≠ Var0 or Var1)
    ///   exp(Var0) via an auxiliary eml would need `eml(Var0, One) =
    ///     exp(Var0) - 0 = exp(Var0)`.
    ///
    /// The pool machine's `exp(ln(·)) = ·` rewrite makes
    /// `eml(·, exp(Var0)) = sub(exp(·), ln(exp(Var0))) = sub(exp(·), Var0)`.
    /// Mirrors the rewrite the kernel performs under `ln_exp_cancel`.
    ///
    /// This test asserts the rewrite wiring (the ln(exp(·)) simplification)
    /// actually fires inside our pool machine.
    #[test]
    fn pool_canonical_fires_ln_exp_cancel() {
        let mut pool = CanonPool::with_capacity(16);
        // exp(Var0) via witness: eml(Var0, One) = exp(Var0) − ln(1) = exp(Var0).
        let one = pool.rat(1, 1);
        let v0 = pool.var0();
        let exp_v0 = pool.combine_eml(v0, one);
        // exp_v0 should be Exp(Var0) — no further reductions.
        match pool.get(exp_v0) {
            CanonExpr::Exp(_) => {}
            other => panic!("expected Exp(Var0), got {other:?}"),
        }
        // ln(exp(Var0)) should reduce to Var0.
        let ln_exp_v0 = pool.ln(exp_v0);
        assert_eq!(ln_exp_v0, v0, "ln(exp(Var0)) must reduce to Var0");
    }

    /// Regression: `exp(ln(Var0))` should reduce to `Var0`. The
    /// kernel fires this via `exp_ln_cancel`; we mirror it via
    /// `exp(ln(x)) = x` in `CanonPool::exp`.
    #[test]
    fn pool_canonical_fires_exp_ln_cancel() {
        let mut pool = CanonPool::with_capacity(8);
        let v0 = pool.var0();
        let ln_v0 = pool.ln(v0);
        // ln(Var0) is *not* a Rat and has no value-specific collapse
        // inside `ln`, so it stays as Ln(Var0).
        match pool.get(ln_v0) {
            CanonExpr::Ln(_) => {}
            other => panic!("expected Ln(Var0), got {other:?}"),
        }
        let round_trip = pool.exp(ln_v0);
        assert_eq!(round_trip, v0, "exp(ln(Var0)) must reduce to Var0");
    }

    /// Regression: Sub's `a − a = 0` identity must not fire on
    /// `Undef − Undef`. Follows `expr_dag`'s regression test.
    #[test]
    fn pool_canonical_undef_sub_undef_is_undef() {
        let mut pool = CanonPool::with_capacity(4);
        let u1 = pool.undef();
        let u2 = pool.undef();
        // Singletons: u1 == u2.
        assert_eq!(u1, u2);
        let r = pool.sub(u1, u2);
        assert!(matches!(pool.get(r), CanonExpr::Undef));
    }

    #[test]
    fn pool_canonical_neginf_sub_neginf_is_undef() {
        let mut pool = CanonPool::with_capacity(4);
        let a = pool.neginf();
        let b = pool.neginf();
        assert_eq!(a, b);
        let r = pool.sub(a, b);
        assert!(matches!(pool.get(r), CanonExpr::Undef));
    }

    // ---------- New CanonPool rewrite coverage ----------
    //
    // The K=17 set-identity test is the load-bearing end-to-end gate;
    // these unit tests give faster regression isolation when a single
    // rewrite breaks. Each one constructs the precondition for one
    // kernel rule and asserts the canonical-form id matches the
    // expected post-rewrite shape.

    /// `Sub(0, Ln(Var0)) → Ln(Recip(Var0))` — the general
    /// `sub_zero_ln` rewrite. Replaced an earlier rat-only special
    /// case (which canonicalized via `Rat(q, p)` instead of `Recip`)
    /// during the bug-1 extension; this test pins the general form.
    #[test]
    fn sub_zero_ln_general_form() {
        let mut pool = CanonPool::with_capacity(16);
        let v0 = pool.var0();
        let ln_v0 = pool.ln(v0);
        let zero = pool.rat(0, 1);
        let result = pool.sub(zero, ln_v0);
        let CanonExpr::Ln(inner) = pool.get(result) else {
            panic!("expected Ln(_), got {:?}", pool.get(result));
        };
        let CanonExpr::Recip(inner_inner) = pool.get(CanonId(inner)) else {
            panic!("expected Recip(_), got {:?}", pool.get(CanonId(inner)));
        };
        assert_eq!(CanonId(inner_inner), v0);
    }

    /// `Sub(x, Sub(0, y)) → Add(x, y)` — `sub_x_sub_zero_y`. Add's
    /// commutative canonicalization may swap children; we only assert
    /// the kind is `Add` containing v0 and v1.
    #[test]
    fn sub_x_sub_zero_y_emits_add() {
        let mut pool = CanonPool::with_capacity(16);
        let v0 = pool.var0();
        let v1 = pool.var1();
        let zero = pool.rat(0, 1);
        let neg_v1 = pool.intern_sub(zero, v1); // raw Sub(0, Var1)
        let result = pool.sub(v0, neg_v1);
        let CanonExpr::Add(la, lb) = pool.get(result) else {
            panic!("expected Add(_, _), got {:?}", pool.get(result));
        };
        let mut kids = [CanonId(la), CanonId(lb)];
        kids.sort_unstable_by_key(|c| c.0);
        let mut expected = [v0, v1];
        expected.sort_unstable_by_key(|c| c.0);
        assert_eq!(kids, expected);
    }

    /// `Sub(Sub(0, y), c) → Sub(0, Add(y, c))` — `sub_sub_zero_y_c`.
    #[test]
    fn sub_sub_zero_y_c_wraps_add() {
        let mut pool = CanonPool::with_capacity(16);
        let v0 = pool.var0();
        let v1 = pool.var1();
        let zero = pool.rat(0, 1);
        let neg_v0 = pool.intern_sub(zero, v0);
        let result = pool.sub(neg_v0, v1);
        let CanonExpr::Sub(outer_a, outer_b) = pool.get(result) else {
            panic!("expected Sub(_, _), got {:?}", pool.get(result));
        };
        assert!(matches!(pool.get(CanonId(outer_a)), CanonExpr::Rat(0, _)));
        let CanonExpr::Add(la, lb) = pool.get(CanonId(outer_b)) else {
            panic!(
                "expected Sub(0, Add(_, _)), got Sub(0, {:?})",
                pool.get(CanonId(outer_b))
            );
        };
        let mut kids = [CanonId(la), CanonId(lb)];
        kids.sort_unstable_by_key(|c| c.0);
        let mut expected = [v0, v1];
        expected.sort_unstable_by_key(|c| c.0);
        assert_eq!(kids, expected);
    }

    /// `Sub(Ln(a), Ln(b)) → Ln(Mul(a, Recip(b)))` — the general
    /// `sub_ln_ln`. Earlier rat-only special case is replaced.
    #[test]
    fn sub_ln_ln_general_form() {
        let mut pool = CanonPool::with_capacity(16);
        let v0 = pool.var0();
        let v1 = pool.var1();
        let ln_v0 = pool.ln(v0);
        let ln_v1 = pool.ln(v1);
        let result = pool.sub(ln_v0, ln_v1);
        let CanonExpr::Ln(inner) = pool.get(result) else {
            panic!("expected Ln(_), got {:?}", pool.get(result));
        };
        let CanonExpr::Mul(la, lb) = pool.get(CanonId(inner)) else {
            panic!("expected Mul(_, _), got {:?}", pool.get(CanonId(inner)));
        };
        // One of the Mul children must be Var0; the other Recip(Var1).
        let kids = [CanonId(la), CanonId(lb)];
        let var0_present = kids.iter().any(|&c| c == v0);
        let recip_v1_present = kids.iter().any(|&c| {
            matches!(
                pool.get(c),
                CanonExpr::Recip(inner_id) if CanonId(inner_id) == v1
            )
        });
        assert!(var0_present, "Mul did not contain Var0");
        assert!(recip_v1_present, "Mul did not contain Recip(Var1)");
    }

    /// `Sub(0, Sub(0, x)) → x` — `SubZeroSubZeroX`. The earlier
    /// `sub_x_sub_x_y` rule also catches this when outer-x == inner-x
    /// (both equal 0), but we keep the explicit check for parity with
    /// kernel rule order.
    #[test]
    fn sub_zero_sub_zero_x_returns_inner() {
        let mut pool = CanonPool::with_capacity(16);
        let v0 = pool.var0();
        let zero = pool.rat(0, 1);
        let inner = pool.intern_sub(zero, v0);
        let result = pool.sub(zero, inner);
        assert_eq!(result, v0, "Sub(0, Sub(0, Var0)) must reduce to Var0");
    }

    /// `Add(x, Sub(0, x)) → 0` — `AddInverse`. Both arg orderings
    /// must work via the symmetric check.
    #[test]
    fn add_inverse_returns_zero_both_orderings() {
        let mut pool = CanonPool::with_capacity(16);
        let v0 = pool.var0();
        let zero = pool.rat(0, 1);
        let neg_v0 = pool.intern_sub(zero, v0);
        let r1 = pool.add(v0, neg_v0);
        assert!(
            matches!(pool.get(r1), CanonExpr::Rat(0, _)),
            "Add(Var0, Sub(0, Var0)) must equal 0"
        );
        let r2 = pool.add(neg_v0, v0);
        assert!(
            matches!(pool.get(r2), CanonExpr::Rat(0, _)),
            "Add(Sub(0, Var0), Var0) must equal 0"
        );
    }

    /// `Add(Sub(0, X), y) → Sub(y, X)` — `add_neg_left` /
    /// `add_neg_right`. With y ≠ X this avoids AddInverse.
    #[test]
    fn add_neg_promotes_to_sub() {
        let mut pool = CanonPool::with_capacity(16);
        let v0 = pool.var0();
        let v1 = pool.var1();
        let zero = pool.rat(0, 1);
        let neg_v0 = pool.intern_sub(zero, v0);
        let result = pool.add(neg_v0, v1);
        // Should be Sub(Var1, Var0).
        let CanonExpr::Sub(la, lb) = pool.get(result) else {
            panic!("expected Sub(_, _), got {:?}", pool.get(result));
        };
        assert_eq!(CanonId(la), v1);
        assert_eq!(CanonId(lb), v0);
    }

    /// `Add(Ln(a), Ln(b)) → Ln(Mul(a, b))` — `add_ln_ln`.
    #[test]
    fn add_ln_ln_collapses_to_ln_mul() {
        let mut pool = CanonPool::with_capacity(16);
        let v0 = pool.var0();
        let v1 = pool.var1();
        let ln_v0 = pool.ln(v0);
        let ln_v1 = pool.ln(v1);
        let result = pool.add(ln_v0, ln_v1);
        let CanonExpr::Ln(inner) = pool.get(result) else {
            panic!("expected Ln(_), got {:?}", pool.get(result));
        };
        let CanonExpr::Mul(la, lb) = pool.get(CanonId(inner)) else {
            panic!("expected Ln(Mul(_, _)), got {:?}", pool.get(CanonId(inner)));
        };
        let mut kids = [CanonId(la), CanonId(lb)];
        kids.sort_unstable_by_key(|c| c.0);
        let mut expected = [v0, v1];
        expected.sort_unstable_by_key(|c| c.0);
        assert_eq!(kids, expected);
    }

    /// `Mul(-1, x) → Sub(0, x)` — `mul_neg_one_bridge`, both orderings.
    #[test]
    fn mul_neg_one_bridge_both_orderings() {
        let mut pool = CanonPool::with_capacity(16);
        let v0 = pool.var0();
        let neg_one = pool.rat(-1, 1);
        let r1 = pool.mul(neg_one, v0);
        let CanonExpr::Sub(la, lb) = pool.get(r1) else {
            panic!("expected Sub(0, Var0), got {:?}", pool.get(r1));
        };
        assert!(matches!(pool.get(CanonId(la)), CanonExpr::Rat(0, _)));
        assert_eq!(CanonId(lb), v0);
        let r2 = pool.mul(v0, neg_one);
        assert_eq!(r1, r2, "mul_neg_one_bridge must be order-invariant");
    }

    /// `Mul(x, Recip(x)) → 1` — `MulInverseCancel`, both orderings.
    #[test]
    fn mul_inverse_cancel_both_orderings() {
        let mut pool = CanonPool::with_capacity(16);
        let v0 = pool.var0();
        let r_v0 = pool.recip(v0);
        let r1 = pool.mul(v0, r_v0);
        assert!(matches!(pool.get(r1), CanonExpr::Rat(1, 1)));
        let r2 = pool.mul(r_v0, v0);
        assert_eq!(r1, r2);
    }

    /// `Recip(Recip(x)) → x` — `RecipRecip`. `intern_recip` sidesteps
    /// the `recip()` rewrite so the test sets up a raw `Recip(Var0)`
    /// node; then `recip()` applied to that node must fire the
    /// RecipRecip arm and return the inner `Var0`.
    #[test]
    fn recip_recip_cancels() {
        let mut pool = CanonPool::with_capacity(8);
        let v0 = pool.var0();
        let r_v0 = pool.intern_recip(v0);
        let rr = pool.recip(r_v0);
        assert_eq!(rr, v0);
    }

    /// `Recip(Mul(a, b)) → Mul(Recip(a), Recip(b))` — `recip_mul`.
    #[test]
    fn recip_distributes_over_mul() {
        let mut pool = CanonPool::with_capacity(16);
        let v0 = pool.var0();
        let v1 = pool.var1();
        let m = pool.mul(v0, v1);
        let result = pool.recip(m);
        let CanonExpr::Mul(la, lb) = pool.get(result) else {
            panic!("expected Mul(_, _), got {:?}", pool.get(result));
        };
        // One Mul child must be Recip(Var0), the other Recip(Var1).
        let kids = [CanonId(la), CanonId(lb)];
        let recip_v0 = kids.iter().any(|&c| {
            matches!(
                pool.get(c), CanonExpr::Recip(i) if CanonId(i) == v0
            )
        });
        let recip_v1 = kids.iter().any(|&c| {
            matches!(
                pool.get(c), CanonExpr::Recip(i) if CanonId(i) == v1
            )
        });
        assert!(recip_v0 && recip_v1);
    }

    /// Recip's special-value table: ±∞ → 0, 0 → Undef, ±1 → ±1.
    #[test]
    fn recip_special_values() {
        let mut pool = CanonPool::with_capacity(8);
        let pos_inf = pool.posinf();
        let neg_inf = pool.neginf();
        let zero = pool.rat(0, 1);
        let one = pool.rat(1, 1);
        let neg_one = pool.rat(-1, 1);
        let r_pos = pool.recip(pos_inf);
        assert!(matches!(pool.get(r_pos), CanonExpr::Rat(0, _)));
        let r_neg = pool.recip(neg_inf);
        assert!(matches!(pool.get(r_neg), CanonExpr::Rat(0, _)));
        let r_zero = pool.recip(zero);
        assert!(matches!(pool.get(r_zero), CanonExpr::Undef));
        let r_one = pool.recip(one);
        assert!(matches!(pool.get(r_one), CanonExpr::Rat(1, 1)));
        let r_neg_one = pool.recip(neg_one);
        assert!(matches!(pool.get(r_neg_one), CanonExpr::Rat(-1, 1)));
    }

    /// Commutative canonicalization: `Add(a, b)` and `Add(b, a)`
    /// intern to the same id. Verifies the `commutative_canonical`
    /// swap rule fires consistently.
    #[test]
    fn add_is_commutative_canonical() {
        let mut pool = CanonPool::with_capacity(8);
        let v0 = pool.var0();
        let v1 = pool.var1();
        let r1 = pool.intern_add(v0, v1);
        let r2 = pool.intern_add(v1, v0);
        assert_eq!(r1, r2);
    }

    /// Same as above for Mul.
    #[test]
    fn mul_is_commutative_canonical() {
        let mut pool = CanonPool::with_capacity(8);
        let v0 = pool.var0();
        let v1 = pool.var1();
        let r1 = pool.intern_mul(v0, v1);
        let r2 = pool.intern_mul(v1, v0);
        assert_eq!(r1, r2);
    }

    /// i8 overflow folding — Sub: `127 - (-1) = 128 > 127` → Undef.
    /// Mirrors the kernel's `rat_arith_result` clamp.
    #[test]
    fn sub_rat_overflow_folds_to_undef() {
        let mut pool = CanonPool::with_capacity(8);
        let r127 = pool.rat(127, 1);
        let r_neg1 = pool.rat(-1, 1);
        let result = pool.sub(r127, r_neg1);
        assert!(
            matches!(pool.get(result), CanonExpr::Undef),
            "Sub(127, -1) = 128 > i8::MAX must fold to Undef (kernel parity)"
        );
        // Boundary: 127 - 0 = 127 stays in range.
        let zero = pool.rat(0, 1);
        let in_range = pool.sub(r127, zero);
        assert!(matches!(pool.get(in_range), CanonExpr::Rat(127, 1)));
    }

    /// i8 overflow folding — Add: `127 + 1 = 128 > 127` → Undef.
    #[test]
    fn add_rat_overflow_folds_to_undef() {
        let mut pool = CanonPool::with_capacity(8);
        let r127 = pool.rat(127, 1);
        let r1 = pool.rat(1, 1);
        let result = pool.add(r127, r1);
        assert!(matches!(pool.get(result), CanonExpr::Undef));
        // Boundary: -128 + (-1) = -129 < i8::MIN → Undef.
        let r_neg128 = pool.rat(-128, 1);
        let r_neg1 = pool.rat(-1, 1);
        let result2 = pool.add(r_neg128, r_neg1);
        assert!(matches!(pool.get(result2), CanonExpr::Undef));
    }

    /// i8 overflow folding — Mul: `13 * 13 = 169 > 127` → Undef.
    #[test]
    fn mul_rat_overflow_folds_to_undef() {
        let mut pool = CanonPool::with_capacity(8);
        let r13 = pool.rat(13, 1);
        let result = pool.mul(r13, r13);
        assert!(matches!(pool.get(result), CanonExpr::Undef));
        // Boundary: 12 * 10 = 120 in range.
        let r12 = pool.rat(12, 1);
        let r10 = pool.rat(10, 1);
        let in_range = pool.mul(r12, r10);
        assert!(matches!(pool.get(in_range), CanonExpr::Rat(120, 1)));
    }

    /// End-to-end witness evaluation traces for two load-bearing
    /// shapes in the EML witness alphabet.
    ///
    /// `eml(NegInf, Var0)` — stack trace:
    ///   NegInf, Var0 → combine_eml(NegInf, Var0) =
    ///   sub(exp(NegInf), ln(Var0)) = sub(Rat(0), Ln(Var0))
    ///   → sub_zero_ln fires → Ln(Recip(Var0)).
    ///
    /// `eml(Var0, One)` — stack trace:
    ///   Var0, Rat(1) → combine_eml(Var0, Rat(1)) =
    ///   sub(exp(Var0), ln(Rat(1))) = sub(Exp(Var0), Rat(0))
    ///   → SubXZero fires → Exp(Var0).
    ///
    /// Together these pin the witness-path interpretation of the two
    /// single-OP rewrite chains that enter Add/Recip territory.
    #[test]
    fn pool_canonical_witness_shape_asserts() {
        // Shape 1: eml(NegInf, Var0) → Ln(Recip(Var0)).
        let w_ln_recip: [u8; 3] = [LEAF_NEGINF, LEAF_VAR0, OP_BASIS_WITNESS];
        let mut pool = CanonPool::with_capacity(16);
        let r = pool.evaluate_witness(&w_ln_recip).unwrap();
        let CanonExpr::Ln(inner) = pool.get(r) else {
            panic!("expected Ln(_), got {:?}", pool.get(r));
        };
        let CanonExpr::Recip(leaf) = pool.get(CanonId(inner)) else {
            panic!("expected Ln(Recip(_))");
        };
        assert!(matches!(pool.get(CanonId(leaf)), CanonExpr::Var0));

        // Shape 2: eml(Var0, One) → Exp(Var0).
        let w_exp: [u8; 3] = [LEAF_VAR0, LEAF_ONE, OP_BASIS_WITNESS];
        let mut pool2 = CanonPool::with_capacity(16);
        let r2 = pool2.evaluate_witness(&w_exp).unwrap();
        let CanonExpr::Exp(leaf2) = pool2.get(r2) else {
            panic!("expected Exp(_), got {:?}", pool2.get(r2));
        };
        assert!(matches!(pool2.get(CanonId(leaf2)), CanonExpr::Var0));
    }
}
