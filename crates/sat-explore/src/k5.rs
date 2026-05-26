//! K=5 EML synthesis SAT encoding.
//!
//! A K=5 EML tree has two Catalan shapes:
//!
//! * **Right-heavy** — `EML(L0, EML(L1, L2))`
//! * **Left-heavy**  — `EML(EML(L0, L1), L2)`
//!
//! Each shape has three leaf slots, drawn from the K=3 alphabet
//! `{One, Var0, NegInf}`, giving 27 leaf assignments per shape and 54
//! candidate trees total. The reference K=5 reductions in
//! `bases/eml/reductions.csv` are:
//!
//! ```text
//! neg     (EML (NegInf) (EML (Var 0) (One)))    right-heavy
//! recip   (EML (EML (NegInf) (Var 0)) (One))    left-heavy
//! ```
//!
//! ## Strategy
//!
//! We continue the K=3 pattern from `lib.rs`: precompute the canonical
//! polynomial-hash fingerprint for each (shape, leaf-assignment) pair,
//! then encode "exactly one (shape, assignment) is active and its
//! constant equals the bit-vector `tree_hash`" as 54 implications, each
//! 31 ternary clauses.
//!
//! Why not encode the polynomial-hash arithmetic in CNF (option 2 in
//! the round-7 brief)? Canonicalization is structural pattern-matching
//! on the *tree shape*, not on the *hash bits*; encoding the hash
//! arithmetic does not avoid the precomputed table for the leaves —
//! the leaf hashes are constants either way, and the canonical form
//! emitted depends on which rewrite rules fire (not on hash bits).
//! The honest dividing line between option 1 and option 2 is whether
//! the canonicalization decision lives in CNF (it does not here, and
//! it likely never should — pattern-matching K-many rules in CNF is
//! exponential in K). The hash-arithmetic encoding only buys you a
//! shared arithmetic circuit across many trees, which matters at K ≥ 11
//! (10⁷ candidates) but not at K=5 (54 candidates).
//!
//! ## Canonicalization rules applied here
//!
//! Citing `crates/gpu-search/src/theory/common/standard_rules.cuh`:
//!
//! * `LnOne` (line 543): `Ln(1) → 0`
//! * `LnExp` (line 514): `Ln(Exp(x)) → x`
//! * `LnNegInf` (line 529): `Ln(-∞) → Undef`
//! * `ExpNegInf` (line 584): `Exp(-∞) → 0`
//! * `ExpLn` (line 569): `Exp(Ln(x)) → x`
//! * `SubXZero` (line 300): `Sub(x, 0) → x`
//! * `SubSelf` (line 279): `Sub(x, x) → 0`
//! * `SubZeroLn` (line 340): `Sub(0, Ln(x)) → Ln(Recip(x))`
//! * `SubUndefPropagation` (line 245): `Sub(*, Undef) → Undef`
//!
//! The EML→{Sub, Exp, Ln} expansion comes from `crates/dag/src/basis_registry.rs:13`:
//! `EML(x, y) = Sub(Exp(x), Ln(y))`.

#[cfg(feature = "sat")]
use anyhow::Result;
#[cfg(feature = "sat")]
use rustsat::instances::{BasicVarManager, SatInstance};
#[cfg(feature = "sat")]
use rustsat::solvers::{Solve, SolverResult};
#[cfg(feature = "sat")]
use rustsat::types::constraints::CardConstraint;
#[cfg(feature = "sat")]
use rustsat::types::{TernaryVal, Var};
#[cfg(feature = "sat")]
use rustsat_cadical::CaDiCaL;

#[cfg(feature = "sat")]
use crate::{CnfStats, HASH_BITS};
use crate::{
    DISC_EXP, DISC_NEGINF, DISC_ONE, DISC_VAR0, DISC_VAR1, LeafKind, poly_hash_leaf, poly_hash_node,
};

// --- Extra discriminants for the K=5 canonical vocabulary ----------------
//
// K=5 reductions can produce nodes from the kernel vocabulary {Sub, Ln,
// Recip} in addition to {Exp} and the leaf alphabet. We assign each its
// own discriminant; distinct values keep the polynomial hash injective on
// constructor identity.

/// Discriminant for `Sub`.
pub const DISC_SUB: u64 = 30;
/// Discriminant for `Ln`.
pub const DISC_LN: u64 = 40;
/// Discriminant for `Recip`.
pub const DISC_RECIP: u64 = 50;
/// Discriminant for the literal rational zero (`Rat 0`). K=3 only needed
/// `One`/`Var0`/`NegInf`; K=5 introduces `0` via `Ln(1) → 0`.
pub const DISC_ZERO: u64 = 60;
/// Discriminant for positive infinity (`+∞`). The proof alphabet does not use
/// `PosInf` as a leaf, but kernel-faithful extended-real rules can produce it.
pub const DISC_POSINF: u64 = 65;
/// Discriminant for the canonical `Undef` sentinel (e.g. `Ln(-∞)`).
pub const DISC_UNDEF: u64 = 70;
/// Discriminant for `Mul`. Introduced at K=7 via `SubLnLn` collapse
/// (`Sub(Ln a, Ln b) → Ln(Mul a (Recip b))`).
pub const DISC_MUL: u64 = 80;
/// Discriminant for `Add`. Introduced at K=7 via `SubXSubZeroY` collapse
/// (`Sub(x, Sub(0, y)) → Add(x, y)`).
pub const DISC_ADD: u64 = 90;

/// Two Catalan shapes for a K=5 EML tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum K5Shape {
    /// `EML(EML(L0, L1), L2)`.
    LeftHeavy,
    /// `EML(L0, EML(L1, L2))`.
    RightHeavy,
}

impl K5Shape {
    pub const ALL: [K5Shape; 2] = [K5Shape::LeftHeavy, K5Shape::RightHeavy];
}

// --- Canonical-form algebra ----------------------------------------------
//
// `Canon` is a tiny abstract syntax for the K=5-reachable canonical forms,
// expressed in the kernel vocabulary {Exp, Ln, Sub, Recip} + leaves. We
// canonicalize at the *AST* level (applying the rules cited above), then
// hash the resulting AST with the polynomial recurrence from `lib.rs`. The
// hash bits the SAT solver sees are the bits of `canon_hash(canonicalize(...))`.

/// Canonical-form AST for everything reachable at K=5 and K=7.
///
/// K=7 adds `Mul` and `Add` because the kernel-faithful rules `SubLnLn`
/// (`Sub(Ln a, Ln b) → Ln(Mul a (Recip b))`) and `SubXSubZeroY`
/// (`Sub(x, Sub(0, y)) → Add(x, y)`) can fire on K=7 trees. K=5 trees
/// never produce `Mul` or `Add` because those two rules need a 2-level
/// `Sub` pattern that only exists at K ≥ 7.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Canon {
    One,
    Var0,
    Var1,
    NegInf,
    PosInf,
    Zero,
    Undef,
    Exp(Box<Canon>),
    Ln(Box<Canon>),
    Recip(Box<Canon>),
    Sub(Box<Canon>, Box<Canon>),
    Mul(Box<Canon>, Box<Canon>),
    Add(Box<Canon>, Box<Canon>),
}

impl Canon {
    /// Polynomial hash of a canonicalized form, using the same recurrence
    /// as `poly_hash_node` so K=5 hashes are comparable with K=3.
    pub fn hash(&self) -> u64 {
        match self {
            Canon::One => poly_hash_leaf(DISC_ONE),
            Canon::Var0 => poly_hash_leaf(DISC_VAR0),
            Canon::Var1 => poly_hash_leaf(DISC_VAR1),
            Canon::NegInf => poly_hash_leaf(DISC_NEGINF),
            Canon::PosInf => poly_hash_leaf(DISC_POSINF),
            Canon::Zero => poly_hash_leaf(DISC_ZERO),
            Canon::Undef => poly_hash_leaf(DISC_UNDEF),
            Canon::Exp(x) => poly_hash_node(DISC_EXP, x.hash(), 0),
            Canon::Ln(x) => poly_hash_node(DISC_LN, x.hash(), 0),
            Canon::Recip(x) => poly_hash_node(DISC_RECIP, x.hash(), 0),
            Canon::Sub(a, b) => poly_hash_node(DISC_SUB, a.hash(), b.hash()),
            Canon::Mul(a, b) => poly_hash_node(DISC_MUL, a.hash(), b.hash()),
            Canon::Add(a, b) => poly_hash_node(DISC_ADD, a.hash(), b.hash()),
        }
    }

    /// **AC-aware** SipHash-1-3 fingerprint of a canonicalized form.
    /// Returns a full u64 (vs `hash()`'s 31-bit polynomial output).
    ///
    /// Round-14 §13.11.14 Item 14 + §13.11.15/§13.11.16 Item 28: this
    /// method subsumes the "hash widening" concern (zero collisions
    /// measured on R_1..R_13 in `tests/ac_hash_eval.rs`) AND the AC
    /// property (`Add(a, b).ac_hash() == Add(b, a).ac_hash()`, and
    /// similarly for `Mul`). Non-commutative operators (`Sub`, unary)
    /// preserve order.
    ///
    /// **When to use this vs. `hash()`**: prefer `ac_hash` for any
    /// collision-sensitive deduplication at K≥13 (FST registry build
    /// at K=17+, audit-side equivalence dedup). The polynomial `hash()`
    /// is retained for the SAT encoding's target-pinning bit-vector
    /// because the encoding sets per-bit clauses and Canon-equality
    /// post-checks already catch hash collisions; widening
    /// `Canon::hash` to 64 bits would double every SAT instance's
    /// clause count for marginal benefit. See §13.11.16 lever 28
    /// MEASURED block for the trade-off.
    pub fn ac_hash(&self) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        fn rec(c: &Canon) -> u64 {
            let mut h = DefaultHasher::new();
            match c {
                Canon::One => DISC_ONE.hash(&mut h),
                Canon::Var0 => DISC_VAR0.hash(&mut h),
                Canon::Var1 => DISC_VAR1.hash(&mut h),
                Canon::NegInf => DISC_NEGINF.hash(&mut h),
                Canon::PosInf => DISC_POSINF.hash(&mut h),
                Canon::Zero => DISC_ZERO.hash(&mut h),
                Canon::Undef => DISC_UNDEF.hash(&mut h),
                Canon::Exp(x) => {
                    DISC_EXP.hash(&mut h);
                    rec(x).hash(&mut h);
                }
                Canon::Ln(x) => {
                    DISC_LN.hash(&mut h);
                    rec(x).hash(&mut h);
                }
                Canon::Recip(x) => {
                    DISC_RECIP.hash(&mut h);
                    rec(x).hash(&mut h);
                }
                Canon::Sub(a, b) => {
                    // Sub is non-commutative: preserve child order.
                    DISC_SUB.hash(&mut h);
                    rec(a).hash(&mut h);
                    rec(b).hash(&mut h);
                }
                Canon::Mul(a, b) => {
                    // Mul is AC: sort children before folding.
                    DISC_MUL.hash(&mut h);
                    let (ha, hb) = (rec(a), rec(b));
                    let (lo, hi) = if ha <= hb { (ha, hb) } else { (hb, ha) };
                    lo.hash(&mut h);
                    hi.hash(&mut h);
                }
                Canon::Add(a, b) => {
                    // Add is AC: sort children before folding.
                    DISC_ADD.hash(&mut h);
                    let (ha, hb) = (rec(a), rec(b));
                    let (lo, hi) = if ha <= hb { (ha, hb) } else { (hb, ha) };
                    lo.hash(&mut h);
                    hi.hash(&mut h);
                }
            }
            h.finish()
        }
        rec(self)
    }
}

pub fn leaf_canon(l: LeafKind) -> Canon {
    match l {
        LeafKind::One => Canon::One,
        LeafKind::Var0 => Canon::Var0,
        LeafKind::Var1 => Canon::Var1,
        LeafKind::NegInf => Canon::NegInf,
    }
}

/// Build `EML(left, right)` and apply *all* K=5-reachable canonicalization
/// rules, working bottom-up on a Canon AST.
///
/// Rule order matches the runtime kernel's ordered first-match pass: every
/// transformation here is a `kernel-faithful` rule from
/// `standard_rules.cuh`. No `kernel-approximate` rules are used.
pub fn canonical_eml(left: Canon, right: Canon) -> Canon {
    // EML(x, y) := Sub(Exp(x), Ln(y))   [basis_registry.rs:13]
    let exp_left = canonical_exp(left);
    let ln_right = canonical_ln(right);
    canonical_sub(exp_left, ln_right)
}

/// Apply `Exp` and its kernel-faithful canonicalization rules:
/// `ExpNegInf` (line 584), `ExpLn` (line 569).
pub fn canonical_exp(x: Canon) -> Canon {
    match x {
        // ExpNegInf: Exp(-∞) → 0
        Canon::NegInf => Canon::Zero,
        // ExpPosInf: Exp(+∞) → +∞
        Canon::PosInf => Canon::PosInf,
        // ExpLn: Exp(Ln(y)) → y
        Canon::Ln(y) => *y,
        // ExpUndef: Exp(Undef) → Undef
        Canon::Undef => Canon::Undef,
        // ExpZero: Exp(0) → 1
        Canon::Zero => Canon::One,
        other => Canon::Exp(Box::new(other)),
    }
}

/// Apply `Ln` and its kernel-faithful canonicalization rules:
/// `LnOne` (line 543), `LnExp` (line 514), `LnNegInf` (line 529),
/// `LnZero` (line 550).
pub fn canonical_ln(x: Canon) -> Canon {
    match x {
        // LnOne: Ln(1) → 0
        Canon::One => Canon::Zero,
        // LnExp: Ln(Exp(y)) → y
        Canon::Exp(y) => *y,
        // LnNegInf: Ln(-∞) → Undef
        Canon::NegInf => Canon::Undef,
        // LnPosInf: Ln(+∞) → +∞
        Canon::PosInf => Canon::PosInf,
        // LnZero: Ln(0) → -∞
        Canon::Zero => Canon::NegInf,
        // LnUndef: Ln(Undef) → Undef
        Canon::Undef => Canon::Undef,
        other => Canon::Ln(Box::new(other)),
    }
}

/// Apply `Sub` and its kernel-faithful canonicalization rules. K=5 only
/// needs the first four (`SubUndefPropagation` line 245, `SubXZero`
/// line 300, `SubSelf` line 279, `SubZeroLn` line 340); K=7 adds the
/// 2-level Sub patterns whose match shape requires two adjacent Sub
/// nodes (impossible at K=5 because every K=5 outer Sub has a leaf or
/// at most a single-level child after expansion).
///
/// Additional K=7 rules cited from `standard_rules.cuh`:
///
/// * `SubXSubXY` (line 361): `Sub(x, Sub(x, y)) → y` — fires on the K=7
///   `ln` reference tree.
/// * `SubLnLn` (line 402): `Sub(Ln a, Ln b) → Ln(Mul a (Recip b))`.
/// * `SubXSubZeroY` (line 350): `Sub(x, Sub(0, y)) → Add(x, y)`.
/// * `SubSubXYSubXZ` (line 370): `Sub(Sub(x, y), Sub(x, z)) → Sub(z, y)`.
/// * `SubSubXYX` (line 379): `Sub(Sub(x, y), x) → Sub(0, y)`.
/// * `SubZeroSubZeroX` (line 289): `Sub(0, Sub(0, x)) → x`.
/// * `SubSubZeroYC` (line 390): `Sub(Sub(0, y), c) → Sub(0, Add(y, c))`.
fn canonical_sub(a: Canon, b: Canon) -> Canon {
    // SubUndefPropagation: Sub(_, Undef) or Sub(Undef, _) → Undef
    if matches!(a, Canon::Undef) || matches!(b, Canon::Undef) {
        return Canon::Undef;
    }
    // SubNegInfNegInf / SubPosInfPosInf: indeterminate infinities.
    if matches!(
        (&a, &b),
        (Canon::NegInf, Canon::NegInf) | (Canon::PosInf, Canon::PosInf)
    ) {
        return Canon::Undef;
    }
    // SubSelf: Sub(x, x) → 0
    if a == b {
        return Canon::Zero;
    }
    // SubZeroSubZeroX: Sub(0, Sub(0, x)) → x
    if matches!(a, Canon::Zero) {
        if let Canon::Sub(ref bl, ref br) = b {
            if matches!(**bl, Canon::Zero) {
                return (**br).clone();
            }
        }
    }
    // SubXZero: Sub(x, 0) → x
    if matches!(b, Canon::Zero) {
        return a;
    }
    // Extended-real fallbacks. These must precede the deeper Sub/Ln patterns,
    // matching the generated kernel program order.
    if matches!(b, Canon::NegInf) {
        return Canon::PosInf;
    }
    if matches!(b, Canon::PosInf) {
        return Canon::NegInf;
    }
    if matches!(a, Canon::PosInf) {
        return Canon::PosInf;
    }
    if matches!(a, Canon::NegInf) {
        return Canon::NegInf;
    }
    // SubZeroLn: Sub(0, Ln(y)) → Ln(Recip(y))
    if matches!(a, Canon::Zero) {
        if let Canon::Ln(y) = b {
            return canonical_ln(canonical_recip(*y));
        }
    }
    // SubXSubXY: Sub(x, Sub(x, y)) → y    (covers SubSelf-of-the-outer too)
    if let Canon::Sub(ref bl, ref br) = b {
        if **bl == a {
            return (**br).clone();
        }
    }
    // SubXSubZeroY: Sub(x, Sub(0, y)) → Add(x, y)
    if let Canon::Sub(ref bl, ref br) = b {
        if matches!(**bl, Canon::Zero) {
            let y = (**br).clone();
            return canonical_add(a, y);
        }
    }
    // SubSubXYSubXZ: Sub(Sub(x, y), Sub(x, z)) → Sub(z, y)
    if let (Canon::Sub(al, ar), Canon::Sub(bl, br)) = (&a, &b) {
        if al == bl {
            let z = (**br).clone();
            let y = (**ar).clone();
            return canonical_sub(z, y);
        }
    }
    // SubSubXYX: Sub(Sub(x, y), x) → Sub(0, y)
    if let Canon::Sub(ref al, ref ar) = a {
        if **al == b {
            let y = (**ar).clone();
            return canonical_sub(Canon::Zero, y);
        }
    }
    // SubSubZeroYC: Sub(Sub(0, y), c) → Sub(0, Add(y, c))
    if let Canon::Sub(ref al, ref ar) = a {
        if matches!(**al, Canon::Zero) {
            let y = (**ar).clone();
            return canonical_sub(Canon::Zero, canonical_add(y, b));
        }
    }
    // SubLnLn: Sub(Ln a, Ln b) → Ln(Mul a (Recip b))
    if let (Canon::Ln(la), Canon::Ln(lb)) = (a.clone(), b.clone()) {
        return canonical_ln(canonical_mul(*la, canonical_recip(*lb)));
    }
    Canon::Sub(Box::new(a), Box::new(b))
}

/// Kernel-mirror priority for commutative-AST child sorting.
///
/// Matches the GPU kernel's `KindPriority` table (`crates/gpu-search/build.rs:898-905`):
/// nonfinite (Undef, NegInf, PosInf) = 0, Rat = 1, Var = 2, compound = 3.
/// The kernel's `commutative_needs_swap` (`build.rs:916-921`) reads:
///     `(pri_a, idx_a) > (pri_b, idx_b)  ⟹  swap`
/// where `idx` is the kernel's FlatPool insertion index. In the
/// `sat-explore` Rust mirror there is no pool; the canonical polynomial
/// hash provides a deterministic stand-in tiebreaker. Within each priority
/// band the hash induces a stable total order, which is all that's needed
/// to make `canonical_add`/`canonical_mul` insensitive to caller argument
/// order — the goal §13.11.10 (lever 4 Part A revision) sets.
#[inline]
fn canon_priority(c: &Canon) -> u8 {
    match c {
        Canon::Undef | Canon::NegInf | Canon::PosInf => 0,
        Canon::Zero | Canon::One => 1,
        Canon::Var0 | Canon::Var1 => 2,
        Canon::Exp(_)
        | Canon::Ln(_)
        | Canon::Recip(_)
        | Canon::Sub(_, _)
        | Canon::Mul(_, _)
        | Canon::Add(_, _) => 3,
    }
}

/// Mirror of the kernel's `commutative_needs_swap` (`build.rs:916-921`)
/// applied to `Canon`. Returns `true` iff `(pri_a, hash_a) > (pri_b, hash_b)`.
#[inline]
fn commutative_needs_swap(a: &Canon, b: &Canon) -> bool {
    let pa = canon_priority(a);
    let pb = canon_priority(b);
    if pa != pb {
        return pa > pb;
    }
    a.hash() > b.hash()
}

/// Apply `Mul` and its kernel-faithful canonicalization rules.
///
/// Cited rules: `MulIdentity` (line 202), `MulAbsorber` (line 211),
/// `MulInverseCancel` (line 231), `MulUndefPropagation` (line 87),
/// `MulNegInfX` (line 176). Children are pre-sorted by `commutative_needs_swap`
/// so the canonical form is order-independent (`§13.11.10` mirror fix).
pub fn canonical_mul(a: Canon, b: Canon) -> Canon {
    let (a, b) = if commutative_needs_swap(&a, &b) {
        (b, a)
    } else {
        (a, b)
    };
    // MulUndefPropagation: Mul(_, Undef) or Mul(Undef, _) → Undef
    if matches!(a, Canon::Undef) || matches!(b, Canon::Undef) {
        return Canon::Undef;
    }
    // Infinite products before zero absorption: 0 * ±∞ is undefined.
    if matches!(
        (&a, &b),
        (Canon::NegInf, Canon::NegInf) | (Canon::PosInf, Canon::PosInf)
    ) {
        return Canon::PosInf;
    }
    if matches!(
        (&a, &b),
        (Canon::NegInf, Canon::PosInf) | (Canon::PosInf, Canon::NegInf)
    ) {
        return Canon::NegInf;
    }
    if (matches!(a, Canon::NegInf | Canon::PosInf) && matches!(b, Canon::Zero))
        || (matches!(b, Canon::NegInf | Canon::PosInf) && matches!(a, Canon::Zero))
    {
        return Canon::Undef;
    }
    // MulAbsorber: Mul(0, x) → 0 for finite x (and symmetric)
    if matches!(a, Canon::Zero) || matches!(b, Canon::Zero) {
        return Canon::Zero;
    }
    // MulIdentity: Mul(1, x) → x (and symmetric)
    if matches!(a, Canon::One) {
        return b;
    }
    if matches!(b, Canon::One) {
        return a;
    }
    // MulInverseCancel: Mul(x, Recip(x)) → 1
    if let Canon::Recip(ref rb) = b {
        if **rb == a {
            return Canon::One;
        }
    }
    if let Canon::Recip(ref ra) = a {
        if **ra == b {
            return Canon::One;
        }
    }
    // MulNegInfX: Mul(-∞, x) → -∞ (and symmetric for finite-domain EML)
    if matches!(a, Canon::NegInf) || matches!(b, Canon::NegInf) {
        return Canon::NegInf;
    }
    if matches!(a, Canon::PosInf) || matches!(b, Canon::PosInf) {
        return Canon::PosInf;
    }
    Canon::Mul(Box::new(a), Box::new(b))
}

/// Apply `Add` and its kernel-faithful canonicalization rules.
///
/// Cited rules: `AddIdentity` (line 458), `AddUndefPropagation` (line 418),
/// `AddInverse` (line 467), `AddNegInfX` (line 451). Children are pre-sorted
/// by `commutative_needs_swap` so the canonical form is order-independent
/// (`§13.11.10` mirror fix).
pub fn canonical_add(a: Canon, b: Canon) -> Canon {
    let (a, b) = if commutative_needs_swap(&a, &b) {
        (b, a)
    } else {
        (a, b)
    };
    // AddUndefPropagation: Add(_, Undef) or Add(Undef, _) → Undef
    if matches!(a, Canon::Undef) || matches!(b, Canon::Undef) {
        return Canon::Undef;
    }
    // AddNegInfPosInf: opposite infinities are indeterminate.
    if matches!(
        (&a, &b),
        (Canon::NegInf, Canon::PosInf) | (Canon::PosInf, Canon::NegInf)
    ) {
        return Canon::Undef;
    }
    // AddIdentity: Add(0, x) → x (and symmetric)
    if matches!(a, Canon::Zero) {
        return b;
    }
    if matches!(b, Canon::Zero) {
        return a;
    }
    // AddInverse: Add(x, Sub(0, x)) → 0  — pre-swap ensures
    // any Sub(0, x) compound sits on the RIGHT when the other child has
    // priority < 3, matching the kernel's `AddInverse` positional shape.
    if let Canon::Sub(ref bl, ref br) = b {
        if matches!(**bl, Canon::Zero) && **br == a {
            return Canon::Zero;
        }
    }
    // AddNegInfX: Add(-∞, x) → -∞
    if matches!(a, Canon::NegInf) || matches!(b, Canon::NegInf) {
        return Canon::NegInf;
    }
    // AddPosInfX: Add(+∞, x) → +∞
    if matches!(a, Canon::PosInf) || matches!(b, Canon::PosInf) {
        return Canon::PosInf;
    }
    Canon::Add(Box::new(a), Box::new(b))
}

/// Apply `Recip` and its kernel-faithful canonicalization rules.
pub fn canonical_recip(x: Canon) -> Canon {
    match x {
        Canon::Recip(y) => *y, // RecipRecip (line 609): Recip(Recip(y)) → y
        Canon::Undef => Canon::Undef,
        Canon::NegInf | Canon::PosInf => Canon::Zero,
        Canon::Zero => Canon::Undef,
        Canon::One => Canon::One,
        // RecipMul (line 660): Recip(Mul(a, b)) → Mul(Recip(a), Recip(b)).
        // Kernel-faithful per `standard_rules.cuh::RecipMul` and the
        // generated egglog rule `recip_mul` in `kernel_syntax.rs:1165`.
        // Omitting this caused `Recip(Mul(V0,V1))` and
        // `Mul(Recip(V0), Recip(V1))` to register as distinct canons,
        // diverging from the GPU canonicalizer (see
        // `crates/sat-explore/docs/kernel_approximate_inversion.md`).
        Canon::Mul(a, b) => canonical_mul(canonical_recip(*a), canonical_recip(*b)),
        other => Canon::Recip(Box::new(other)),
    }
}

/// Build the canonical-form AST for a K=5 tree.
pub fn build_k5_canon(shape: K5Shape, l0: LeafKind, l1: LeafKind, l2: LeafKind) -> Canon {
    let (outer_left, outer_right) = match shape {
        K5Shape::LeftHeavy => {
            // EML(EML(L0, L1), L2)
            let inner = canonical_eml(leaf_canon(l0), leaf_canon(l1));
            (inner, leaf_canon(l2))
        }
        K5Shape::RightHeavy => {
            // EML(L0, EML(L1, L2))
            let inner = canonical_eml(leaf_canon(l1), leaf_canon(l2));
            (leaf_canon(l0), inner)
        }
    };
    canonical_eml(outer_left, outer_right)
}

/// Canonical hash of a complete K=5 tree, given its shape and three
/// leaves.
pub fn canonical_k5_hash(shape: K5Shape, l0: LeafKind, l1: LeafKind, l2: LeafKind) -> u64 {
    build_k5_canon(shape, l0, l1, l2).hash()
}

// --- SAT encoding --------------------------------------------------------

/// Result of a K=5 synthesis solve.
#[cfg(feature = "sat")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct K5Solution {
    pub shape: K5Shape,
    pub leaves: [LeafKind; 3],
}

/// Choice literals returned to callers so they can decode the model.
#[cfg(feature = "sat")]
pub struct K5Choice {
    pub shape_left: Var,            // true = LeftHeavy, false = RightHeavy
    pub leaf_choice: [[Var; 3]; 3], // leaf_choice[pos][leaf_kind_idx]
    pub tree_hash: [Var; HASH_BITS],
}

/// Build the K=5 EML synthesis CNF. Strategy mirrors `encode_k3_synthesis`
/// from `lib.rs`:
///
/// 1. Allocate one Boolean `shape_left`.
/// 2. Allocate 3 × 3 leaf choice vars with exactly-one cardinality per
///    position.
/// 3. Allocate the 31-bit `tree_hash` bit-vector, pinned to the target.
/// 4. For each of the 54 (shape, l0, l1, l2) combinations, emit 31
///    ternary-clause implications `(shape_sign ∧ l0 ∧ l1 ∧ l2) →
///    tree_hash == canonical_k5_hash(...)`.
///
/// Step 4's implication has 4 antecedents but is lowered as one 5-literal
/// clause per bit; we keep the K=3 structure by introducing the implication
/// directly via `add_clause` rather than building intermediate AND gates.
#[cfg(feature = "sat")]
pub fn encode_k5_synthesis(target_hash: u64) -> (SatInstance<BasicVarManager>, K5Choice) {
    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();

    let shape_left = instance.new_var();
    let leaf_choice: [[Var; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| instance.new_var()));
    let tree_hash: [Var; HASH_BITS] = std::array::from_fn(|_| instance.new_var());

    // Exactly-one leaf per position.
    for pos in 0..3 {
        instance.add_card_constr(CardConstraint::new_eq(
            leaf_choice[pos].iter().map(|v| v.pos_lit()),
            1,
        ));
    }

    // Pin tree_hash to the target constant (same as K=3 — keeps the
    // bit-vector machinery in shape for K=7+ which will want it for
    // collision-resistant double-lane hashing).
    for (bit, var) in tree_hash.iter().enumerate() {
        let lit = if (target_hash >> bit) & 1 == 1 {
            var.pos_lit()
        } else {
            !var.pos_lit()
        };
        instance.add_unit(lit);
    }

    // For each (shape, l0, l1, l2), force tree_hash to the canonical
    // form's hash via a 5-literal clause per bit.
    for &shape in &K5Shape::ALL {
        let shape_lit = match shape {
            K5Shape::LeftHeavy => shape_left.pos_lit(),
            K5Shape::RightHeavy => !shape_left.pos_lit(),
        };
        for (l0_idx, &l0) in LeafKind::ALL.iter().enumerate() {
            for (l1_idx, &l1) in LeafKind::ALL.iter().enumerate() {
                for (l2_idx, &l2) in LeafKind::ALL.iter().enumerate() {
                    let combo_hash = canonical_k5_hash(shape, l0, l1, l2);
                    let l0_lit = leaf_choice[0][l0_idx].pos_lit();
                    let l1_lit = leaf_choice[1][l1_idx].pos_lit();
                    let l2_lit = leaf_choice[2][l2_idx].pos_lit();
                    for (bit, &hash_var) in tree_hash.iter().enumerate() {
                        let target_bit = (combo_hash >> bit) & 1 == 1;
                        // (shape_lit ∧ l0_lit ∧ l1_lit ∧ l2_lit) →
                        //     (hash_var iff target_bit)
                        // ≡  ¬shape_lit ∨ ¬l0 ∨ ¬l1 ∨ ¬l2 ∨ (±hash_var)
                        let bit_lit = if target_bit {
                            hash_var.pos_lit()
                        } else {
                            !hash_var.pos_lit()
                        };
                        instance.add_clause(rustsat::clause![
                            !shape_lit, !l0_lit, !l1_lit, !l2_lit, bit_lit
                        ]);
                    }
                }
            }
        }
    }

    (
        instance,
        K5Choice {
            shape_left,
            leaf_choice,
            tree_hash,
        },
    )
}

/// Solve the K=5 synthesis instance for an arbitrary target hash.
#[cfg(feature = "sat")]
pub fn solve_k5_synthesis(target_hash: u64) -> Result<Option<K5Solution>> {
    let (instance, choice) = encode_k5_synthesis(target_hash);

    let cnf = instance.into_cnf().0;
    let mut solver = CaDiCaL::default();
    solver.add_cnf(cnf)?;

    match solver.solve()? {
        SolverResult::Sat => {
            let model = solver.full_solution()?;
            let shape = if model[choice.shape_left] == TernaryVal::True {
                K5Shape::LeftHeavy
            } else {
                K5Shape::RightHeavy
            };
            let mut leaves = [LeafKind::One; 3];
            for (pos, slot) in choice.leaf_choice.iter().enumerate() {
                let mut found = None;
                for (i, &kind) in LeafKind::ALL.iter().enumerate() {
                    if model[slot[i]] == TernaryVal::True {
                        found = Some(kind);
                        break;
                    }
                }
                leaves[pos] =
                    found.ok_or_else(|| anyhow::anyhow!("no leaf assigned at position {pos}"))?;
            }
            Ok(Some(K5Solution { shape, leaves }))
        }
        SolverResult::Unsat => Ok(None),
        SolverResult::Interrupted => anyhow::bail!("solver returned Interrupted"),
    }
}

/// CNF size for a K=5 instance — independent of the target.
#[cfg(feature = "sat")]
pub fn k5_cnf_stats(target_hash: u64) -> CnfStats {
    let (instance, _) = encode_k5_synthesis(target_hash);
    let n_vars = instance.n_vars();
    let (cnf, _vm) = instance.into_cnf();
    CnfStats {
        n_vars,
        n_clauses: cnf.len(),
        n_cards: 3, // one exactly-one per leaf position
    }
}

/// Canonical hash of the reference `neg` tree `EML(NegInf, EML(Var0, One))`
/// (right-heavy). Used by the test as the SAT target.
pub fn target_neg_hash() -> u64 {
    canonical_k5_hash(
        K5Shape::RightHeavy,
        LeafKind::NegInf,
        LeafKind::Var0,
        LeafKind::One,
    )
}

/// Canonical hash of the reference `recip` tree
/// `EML(EML(NegInf, Var0), One)` (left-heavy).
pub fn target_recip_hash() -> u64 {
    canonical_k5_hash(
        K5Shape::LeftHeavy,
        LeafKind::NegInf,
        LeafKind::Var0,
        LeafKind::One,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neg_canonicalizes_to_sub_zero_var0() {
        // EML(NegInf, EML(Var0, One)) should reduce to Sub(0, Var0).
        let inner = canonical_eml(leaf_canon(LeafKind::Var0), leaf_canon(LeafKind::One));
        let outer = canonical_eml(leaf_canon(LeafKind::NegInf), inner);
        assert_eq!(
            outer,
            Canon::Sub(Box::new(Canon::Zero), Box::new(Canon::Var0)),
            "neg must canonicalize to Sub(0, Var0)"
        );
    }

    #[test]
    fn recip_canonicalizes_to_recip_var0() {
        // EML(EML(NegInf, Var0), One) should reduce to Recip(Var0).
        let inner = canonical_eml(leaf_canon(LeafKind::NegInf), leaf_canon(LeafKind::Var0));
        let outer = canonical_eml(inner, leaf_canon(LeafKind::One));
        assert_eq!(
            outer,
            Canon::Recip(Box::new(Canon::Var0)),
            "recip must canonicalize to Recip(Var0)"
        );
    }

    #[test]
    fn sub_x_neginf_canonicalizes_to_posinf() {
        // EML(Var0, EML(NegInf, One)) reduces the right subtree to zero,
        // then the outer `Ln(0)` exposes Sub(_, -inf) -> +inf.
        let inner = canonical_eml(leaf_canon(LeafKind::NegInf), leaf_canon(LeafKind::One));
        let outer = canonical_eml(leaf_canon(LeafKind::Var0), inner);
        assert_eq!(outer, Canon::PosInf);
    }

    #[test]
    fn target_hashes_in_range() {
        for h in [target_neg_hash(), target_recip_hash()] {
            assert!(h < crate::POLY_MOD);
        }
    }

    #[test]
    fn k5_hash_distinguishes_neg_and_recip() {
        assert_ne!(target_neg_hash(), target_recip_hash());
    }
}
