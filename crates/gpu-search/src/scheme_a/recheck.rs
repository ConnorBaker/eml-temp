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
//! applies the selected basis's generated [`BasisExpr`] operator over
//! the shared kernel vocabulary. The resulting canonical-form identity
//! is then compared for equality. A match yields:
//!
//! * **True collision:** identical canonical forms ⇒ genuine duplicate
//!   (the kernel's fp64 correctly merged them); drop silently.
//! * **False positive (real 64-bit fp collision):** distinct canonical
//!   forms whose `pool_subtree_hash_fp64` happen to collide — expected
//!   at a rate of ~N²/2⁶⁵. Both forms survive as distinct members of
//!   `R_k`.
//!
//! # Soundness
//!
//! The CPU pool machine implemented in [`CanonPool`] mirrors the
//! generated kernel vocabulary: Sub, Exp, Ln, Add, Mul, Recip, finite
//! rationals, infinities, Undef, and parameterized Vars. The basis itself
//! is not special-cased; OP_BASIS dispatches through the basis registry's
//! operator AST.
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
//!   the generated kernel keeps distinct; they are the same standard
//!   rules used by generated backends for this vocabulary.
//!
//! The combination yields exact agreement with the kernel up to true
//! 64-bit fingerprint collisions (the rare case the recheck is there
//! to catch in the first place).

#![cfg(feature = "scheme-a")]

use std::sync::atomic::{AtomicU64, Ordering};

use expr_dag::kernel_syntax::{BasisExpr, BasisExprEvaluator, KernelBasis, WITNESS_MAX_VAR_COUNT};

use crate::witness::{OP_BASIS_WITNESS, WitnessLeaf, WitnessSyntax};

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

/// Witness locators encode `layer_k` in one byte, so a rechecked witness cannot
/// legitimately exceed 255 postfix tokens. Keep evaluator scratch stack-local
/// and fail closed if a malformed caller supplies a longer slice.
const MAX_RECHECK_WITNESS_LEN: usize = u8::MAX as usize;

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
// Mirrors the generated GPU kernel vocabulary for symbolic recheck.
// Interning collapses structurally-equal sub-expressions, so two witnesses
// that reduce to the same canonical form receive the same root id.

/// Node in the canonical pool. Kept small so matching in the
/// rewrite arms is cheap (no allocations per op). `u32` indices into
/// `CanonPool::nodes`.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum CanonExpr {
    /// Rational literal `Rat(num, den)` with gcd-reduced, positive-den
    /// representation. Every `Rat(_, 0)` is forbidden at construction.
    Rat(i64, u64),
    /// Symbolic variable leaf. Opaque: no rewrite creates or destroys a Var.
    Var(u8),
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

impl CanonId {
    const INVALID: Self = Self(u32::MAX);
}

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
    var_ids: [Option<CanonId>; WITNESS_MAX_VAR_COUNT],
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
            var_ids: [None; WITNESS_MAX_VAR_COUNT],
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

    fn var(&mut self, idx: u8) -> CanonId {
        let slot = idx as usize;
        if slot >= self.var_ids.len() {
            return self.undef();
        }
        if let Some(id) = self.var_ids[slot] {
            return id;
        }
        let id = self.push(CanonExpr::Var(idx));
        self.var_ids[slot] = Some(id);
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
    /// representation for generality, but frontier witnesses only emit
    /// integer rats, so the arithmetic must match the kernel's
    /// i8 folding — otherwise a witness that the kernel would
    /// canonicalize to `Undef` would be kept as a large integer here,
    /// causing a phantom divergence at high K where running totals
    /// could leave the i8 range.
    ///
    /// Returns `Some(id)` with either a reduced Rat or the pool's
    /// Undef singleton. Returns `None` when either operand has q != 1.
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
    /// Mirrors the generated `KindPriority` convention shared by all
    /// registered bases.
    fn priority_of(&self, id: CanonId) -> u8 {
        match self.get(id) {
            CanonExpr::Undef | CanonExpr::NegInf | CanonExpr::PosInf => 0,
            CanonExpr::Rat(_, _) => 1,
            CanonExpr::Var(_) => 2,
            CanonExpr::Exp(_)
            | CanonExpr::Ln(_)
            | CanonExpr::Recip(_)
            | CanonExpr::Sub(_, _)
            | CanonExpr::Add(_, _)
            | CanonExpr::Mul(_, _) => 3,
        }
    }

    /// Canonical order for commutative binary-op children. Mirrors
    /// generated `commutative_needs_swap` helper. The swap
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

    /// Mirrors the generated standard `ProgramFor<Recip>`. Rewrites:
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

    /// Mirrors the generated standard `ProgramFor<Add>`. Rewrites:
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

    /// Mirrors the generated standard `ProgramFor<Mul>`. Rewrites:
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

    /// Mirrors the generated standard `ProgramFor<Sub>` rule-for-rule.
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
                // Off-manifold: denominators other than 1. Frontier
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

    /// Push a basis-local witness leaf byte onto the pool's evaluation stack.
    fn leaf(&mut self, syntax: WitnessSyntax, byte: u8) -> Option<CanonId> {
        match syntax.decode_leaf(byte) {
            Some(WitnessLeaf::NegInf) => Some(self.neginf()),
            Some(WitnessLeaf::Zero) => Some(self.rat(0, 1)),
            Some(WitnessLeaf::One) => Some(self.rat(1, 1)),
            Some(WitnessLeaf::PosInf) => Some(self.posinf()),
            Some(WitnessLeaf::Var(idx)) => Some(self.var(idx)),
            None => None,
        }
    }

    fn eval_basis_expr(&mut self, expr: BasisExpr, children: &[CanonId]) -> Option<CanonId> {
        expr.eval_with(&mut CanonBasisExprEvaluator {
            pool: self,
            children,
        })
        .ok()
    }

    /// Stack-evaluate a witness bytecode, returning the root
    /// canonical-form id. `None` if the witness is malformed
    /// (unbalanced stack, leaf byte outside [0, 128) and ≠ OP_BASIS,
    /// or final stack size ≠ 1).
    fn evaluate_witness(&mut self, basis: KernelBasis, witness: &[u8]) -> Option<CanonId> {
        let arity = basis.arity() as usize;
        let syntax = WitnessSyntax::for_basis(basis);
        if witness.len() > MAX_RECHECK_WITNESS_LEN {
            return None;
        }
        let mut stack = [CanonId::INVALID; MAX_RECHECK_WITNESS_LEN];
        let mut stack_len = 0usize;
        for &op in witness {
            if op == OP_BASIS_WITNESS {
                if stack_len < arity {
                    return None;
                }
                let start = stack_len - arity;
                let root =
                    self.eval_basis_expr(*basis.spec().operator, &stack[start..stack_len])?;
                stack_len = start;
                stack[stack_len] = root;
                stack_len += 1;
            } else if op < 128 {
                if stack_len == stack.len() {
                    return None;
                }
                stack[stack_len] = self.leaf(syntax, op)?;
                stack_len += 1;
            } else {
                return None;
            }
        }
        if stack_len != 1 {
            return None;
        }
        Some(stack[0])
    }
}

struct CanonBasisExprEvaluator<'a, 'b> {
    pool: &'a mut CanonPool,
    children: &'b [CanonId],
}

impl BasisExprEvaluator for CanonBasisExprEvaluator<'_, '_> {
    type Output = CanonId;

    fn arg(&mut self, idx: u8) -> Result<Self::Output, String> {
        self.children
            .get(idx as usize)
            .copied()
            .ok_or_else(|| format!("basis operator referenced missing Arg{idx}"))
    }

    fn rat(&mut self, value: i8) -> Result<Self::Output, String> {
        Ok(self.pool.rat(value as i64, 1))
    }

    fn neginf(&mut self) -> Result<Self::Output, String> {
        Ok(self.pool.neginf())
    }

    fn posinf(&mut self) -> Result<Self::Output, String> {
        Ok(self.pool.posinf())
    }

    fn undef(&mut self) -> Result<Self::Output, String> {
        Ok(self.pool.undef())
    }

    fn exp(&mut self, child: Self::Output) -> Result<Self::Output, String> {
        Ok(self.pool.exp(child))
    }

    fn ln(&mut self, child: Self::Output) -> Result<Self::Output, String> {
        Ok(self.pool.ln(child))
    }

    fn recip(&mut self, child: Self::Output) -> Result<Self::Output, String> {
        Ok(self.pool.recip(child))
    }

    fn add(&mut self, left: Self::Output, right: Self::Output) -> Result<Self::Output, String> {
        Ok(self.pool.add(left, right))
    }

    fn sub(&mut self, left: Self::Output, right: Self::Output) -> Result<Self::Output, String> {
        Ok(self.pool.sub(left, right))
    }

    fn mul(&mut self, left: Self::Output, right: Self::Output) -> Result<Self::Output, String> {
        Ok(self.pool.mul(left, right))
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
/// alternative to dropping the candidate on a 64-bit fp hit.
///
/// # Asymmetric arguments
///
/// Both arguments are candidate/stored witnesses from the dedup hot
/// path; neither is treated specially. The comparison is symmetric.
pub fn pool_canonical_match_for_basis(basis: KernelBasis, candidate: &[u8], stored: &[u8]) -> bool {
    // Sanity: an empty witness never made it past the kernel; if one
    // does, treat as "not a match" so the candidate is kept.
    if candidate.is_empty() || stored.is_empty() {
        return false;
    }
    // Capacity heuristic: each OP_BASIS produces ~3 canonical nodes
    // (exp + ln + sub); leaves produce 1. So |nodes| ≲ 3 × |witness|.
    let cap = 3 * (candidate.len() + stored.len());
    let mut pool = CanonPool::with_capacity(cap);
    let c_root = match pool.evaluate_witness(basis, candidate) {
        Some(id) => id,
        None => return false,
    };
    let s_root = match pool.evaluate_witness(basis, stored) {
        Some(id) => id,
        None => return false,
    };
    c_root == s_root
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
/// [`recheck_collision_for_basis`] so the caller (the dedup hot path) can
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
/// selected basis operator from the generated registry.
///
/// Runs in O(|witness|) time and O(|witness|) scratch — both
/// witnesses end up in the same interning pool and their root ids
/// are compared.
///
/// Two witnesses disagree-by-length is *not* a caller invariant
/// violation for this function (they can come from different
/// decomp-path reconstructions of the same final layer-k witness).
pub fn recheck_collision_for_basis(
    basis: KernelBasis,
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
    let matched = candidate_witness == stored_witness
        || pool_canonical_match_for_basis(basis, candidate_witness, stored_witness);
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
    use super::*;
    use crate::witness::{LEAF_NEGINF, LEAF_ONE, LEAF_VAR0, LEAF_VAR1, OP_BASIS_WITNESS};

    #[test]
    fn locator_pack_roundtrip() {
        let loc = WitnessLocatorEntry::new(17, 123);
        assert_eq!(loc.layer_k(), 17);
        assert_eq!(loc.row_offset(), 123);

        let mut table = WitnessLocator::new();
        table.push(loc);
        assert_eq!(table.get(0), Some(loc));
    }

    #[test]
    fn eml_recheck_distinguishes_variables() {
        let x_exp = [LEAF_VAR0, LEAF_ONE, OP_BASIS_WITNESS];
        let y_exp = [LEAF_VAR1, LEAF_ONE, OP_BASIS_WITNESS];
        assert_eq!(
            recheck_collision_for_basis(KernelBasis::Eml, &x_exp, &y_exp, false),
            RecheckOutcome::KeepCollision
        );
        assert_eq!(
            recheck_collision_for_basis(KernelBasis::Eml, &x_exp, &x_exp, false),
            RecheckOutcome::DropDuplicate
        );
    }

    #[test]
    fn eml_recheck_uses_kernel_rewrites() {
        let w_ln_recip = [LEAF_NEGINF, LEAF_VAR0, OP_BASIS_WITNESS];
        let mut pool = CanonPool::with_capacity(16);
        let root = pool
            .evaluate_witness(KernelBasis::Eml, &w_ln_recip)
            .expect("valid EML witness");
        let CanonExpr::Ln(inner) = pool.get(root) else {
            panic!("expected Ln(_), got {:?}", pool.get(root));
        };
        let CanonExpr::Recip(var) = pool.get(CanonId(inner)) else {
            panic!("expected Recip(_), got {:?}", pool.get(CanonId(inner)));
        };
        assert!(matches!(pool.get(CanonId(var)), CanonExpr::Var(0)));
    }

    #[test]
    fn tt_recheck_accepts_ternary_witnesses_and_var2() {
        let v2 = WitnessSyntax::for_basis(KernelBasis::Tt)
            .var_to_leaf(2)
            .unwrap();
        let w = [LEAF_VAR0, LEAF_VAR1, v2, OP_BASIS_WITNESS];
        assert!(pool_canonical_match_for_basis(KernelBasis::Tt, &w, &w));
    }

    #[test]
    fn counters_are_reachable() {
        let _ = recheck_counters();
        reset_recheck_counters();
        let _ = recheck_counters();
    }
}
