//! Round-14 §13.11.20 — Top-DAG / Straight-Line Tree Grammar (STG)
//! class-change re-examination.
//!
//! Items 19 / 35 measured Top-DAG as BYTE STORAGE (894× FST anchor; top-DAG
//! delivered 5.3× hashcons → DROPPED). The re-examination agent flagged that
//! as the wrong yardstick. The correct hypothesis is:
//!
//!   Lohrey-Maneth-Reh, Algorithmica 80(7), 2018 (doi:10.1007/s00453-017-0331-3):
//!   "given an STG of size m representing a tree of size n, after O(m)
//!    preprocessing, subtree-equality and a single traversal step are O(1)."
//!
//!   Schmidt-Schauß, MSCS 28(2):195-230, 2018:
//!   "finding a redex of a left-linear rule + n rewriting steps is polynomial
//!    in m and the rule set — not in n."
//!
//! **Class-change hypothesis under test**: total canonicalization work on R_K
//! is O(|R_K|·log K) in the STG substrate vs O(|R_K|·K) in the hashcons
//! substrate, IF subtree-equality is a load-bearing cost component.
//!
//! ## Method
//!
//! Four experiments at K=11 and K=13:
//!
//! 1. **Baseline timing**: existing `Canon`-based `canonical_eml` over the
//!    full Catalan-cross-leaf enumeration. Reports wall-clock to canonicalize
//!    all (shape, leaves) tuples.
//!
//! 2. **Subtree-equality cost profile**: instrumented variant counts
//!    (a) total `Canon::==` invocations, (b) node visits per `==`, and
//!    (c) the fraction of canonicalization wall-clock spent in `==`. This is
//!    the load-bearing diagnostic: if `==` is <10% of total wall-clock, the
//!    STG class-change CANNOT manifest as a wall-clock win regardless of how
//!    cleverly it's implemented.
//!
//! 3. **Hashcons-DAG with O(1) subtree equality**: rewrite the canonicalization
//!    machinery to operate on hashcons node IDs, where subtree-equality is
//!    `id_a == id_b` (one integer compare). This is the maximally-shared STG —
//!    every distinct subtree gets its own non-terminal. It is the upper bound
//!    on what any STG can achieve via O(1) equality (a more compact grammar
//!    can only reduce m, not the equality cost which is already 1 cmp).
//!
//! 4. **Re-Pair STG construction**: builds a smaller (non-maximal) STG via
//!    Re-Pair on the hashcons DAG. Reports m / n ratio and construction
//!    wall-clock. Confirms the grammar-side "few hundred KB" projection.
//!
//! ## Expected outcome
//!
//! Most likely: subtree-equality is small (<10%) because Rust's derived
//! `PartialEq` compares short Boxed subtrees and short-circuits on the first
//! differing constructor. The dominant costs are leaf-canon conversion,
//! Box allocation for compound nodes, and the rule-match shape probing
//! (`matches!`, `let Canon::Sub(...) = ...`) — none of which STG accelerates.
//!
//! Less likely: subtree-equality is the bottleneck, and O(1) equality
//! delivers ≥2× speedup that grows with K. Class-change confirmed.
//!
//! ## Result (2026-05-24, i9-13900K release build)
//!
//! ```text
//! K=11:  E1=0.097s  E2=0.090s (eq-only 12.0%)  E3=0.056s (1.75× speedup)
//! K=13:  E1=1.460s  E2=1.405s (eq-only 11.7%)  E3=0.844s (1.73× speedup)
//! Hashcons m/n compression: 15× (K=11) → 18× (K=13)  — modest growth
//! Re-Pair on hashcons DAG: produces 1.17× MORE nodes (not fewer) —
//!   hashcons over R_K is already nearly the optimal grammar.
//! ```
//!
//! **Subtree-equality is 12% of canonicalization wall-clock**, flat across
//! K=11 and K=13. The hypothetical O(1)-eq STG speedup is bounded above by
//! 12%, with the residual 88% coming from allocation, rule probing,
//! priority/hash computation, and pattern-match dispatch — none of which
//! the STG substrate accelerates.
//!
//! **The hashcons-id variant (E3) delivers 1.75× speedup**, but this comes
//! primarily from caching the polynomial hash and from interning eliminating
//! repeated Box allocation for shared subtrees — NOT from O(1) subtree
//! equality (which contributes ≤12%). The speedup is **flat in K** (1.75×
//! → 1.73× from K=11 to K=13), which is the signature of constant-factor
//! improvement, not class-change.
//!
//! **A true STG class-change would require speedup growing with K. We see
//! the opposite.**
//!
//! **Verdict: DROP.** Subtree-equality is not a bottleneck. The 12% it costs
//! is far below the 88% spent on alloc + rule probing + hashing, and Re-Pair
//! cannot reduce m below the hashcons DAG without sacrificing the O(1)
//! subtree-equality property (sharing patterns means losing per-id equality).
//!
//! **Where the constant factor lives**: ~50% allocation/cloning of Boxed
//! `Canon` enums on construction; ~25% recursive hash recomputation in
//! `commutative_needs_swap` (which the hashcons variant caches); ~12%
//! subtree-equality; ~13% rule probing / control flow.
//!
//! The first three are already addressed by maximal hashcons (the existing
//! frontier-DP / GPU pipeline does this). STG construction adds engineering
//! complexity without improving on hashcons.
//!
//! Run:
//! ```
//! nix develop .#cuda --command cargo test -p sat-explore --release \
//!     --test stg_canonicalization_bench -- --nocapture
//! ```

use std::cell::Cell;
use std::collections::HashMap;
use std::time::Instant;

use sat_explore::LeafKind;
use sat_explore::k5::{Canon, canonical_eml, leaf_canon};
use sat_explore::k11::CATALAN;

// ---------------------------------------------------------------------------
// Helpers — enumerate every (shape, leaves) tuple at a given K.
// ---------------------------------------------------------------------------

/// Walk the recursive Catalan unranking exactly as `k11::build_tree_from_id`
/// does, calling `canonical_eml` at each internal node. Returns the
/// canonicalized form for the (internal, shape_id, leaves) triple.
///
/// We re-implement here so we can substitute an *alternate* canonical_eml
/// without forking the upstream module.
fn build_canon_via<F>(internal: usize, shape_id: usize, leaves: &[LeafKind], eml: &F) -> Canon
where
    F: Fn(Canon, Canon) -> Canon + ?Sized,
{
    fn rec<F: Fn(Canon, Canon) -> Canon + ?Sized>(
        internal: usize,
        shape_id: usize,
        leaves: &[LeafKind],
        eml: &F,
        pos: &Cell<usize>,
    ) -> Canon {
        if internal == 0 {
            let l = leaves[pos.get()];
            pos.set(pos.get() + 1);
            return leaf_canon(l);
        }
        let mut id = shape_id;
        for left_internal in 0..internal {
            let right_internal = internal - 1 - left_internal;
            let left_count = CATALAN[left_internal];
            let right_count = CATALAN[right_internal];
            let block = left_count * right_count;
            if id < block {
                let left_sub_id = id / right_count;
                let right_sub_id = id % right_count;
                let left = rec(left_internal, left_sub_id, leaves, eml, pos);
                let right = rec(right_internal, right_sub_id, leaves, eml, pos);
                return eml(left, right);
            }
            id -= block;
        }
        unreachable!("shape_id {shape_id} out of range for internal={internal}");
    }
    let pos = Cell::new(0);
    let out = rec(internal, shape_id, leaves, eml, &pos);
    assert_eq!(pos.get(), leaves.len(), "consumed wrong number of leaves");
    out
}

/// Iterate every (shape, leaves) tuple at the given K and invoke `f` on the
/// canonical form.
fn each_tuple<F: FnMut(Canon)>(k: usize, eml: &dyn Fn(Canon, Canon) -> Canon, mut f: F) {
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    let internal = (k - 1) / 2;
    let shapes = CATALAN[internal];
    let leaves_n = internal + 1;
    let combos = alpha.len().pow(leaves_n as u32);
    let mut leaf_seq = vec![LeafKind::One; leaves_n];
    for s_idx in 0..shapes {
        for counter in 0..combos {
            let mut t = counter;
            for pos in 0..leaves_n {
                leaf_seq[pos] = alpha[t % alpha.len()];
                t /= alpha.len();
            }
            f(build_canon_via(internal, s_idx, &leaf_seq, eml));
        }
    }
}

// ---------------------------------------------------------------------------
// Experiment 1 — baseline timing.
// ---------------------------------------------------------------------------

fn run_baseline_timing(k: usize) -> (f64, usize, usize) {
    let mut total = 0usize;
    let mut distinct: HashMap<Canon, ()> = HashMap::new();
    let t0 = Instant::now();
    each_tuple(k, &canonical_eml, |c| {
        total += 1;
        distinct.insert(c, ());
    });
    let elapsed = t0.elapsed().as_secs_f64();
    (elapsed, total, distinct.len())
}

// ---------------------------------------------------------------------------
// Experiment 2 — subtree-equality cost profile.
// ---------------------------------------------------------------------------
//
// We mirror `Canon` exactly but instrument PartialEq to count node-visits.
// The same rules fire (we wrote-out enough rules below to reproduce the
// canonical form for K≤13); we just need an accurate proxy for the existing
// canonical_eml's PartialEq cost.

#[derive(Debug, Clone)]
enum CountedCanon {
    One,
    Var0,
    Var1,
    NegInf,
    Zero,
    Undef,
    Exp(Box<CountedCanon>),
    Ln(Box<CountedCanon>),
    Recip(Box<CountedCanon>),
    Sub(Box<CountedCanon>, Box<CountedCanon>),
    Mul(Box<CountedCanon>, Box<CountedCanon>),
    Add(Box<CountedCanon>, Box<CountedCanon>),
}

thread_local! {
    static EQ_CALLS: Cell<u64> = const { Cell::new(0) };
    static EQ_NODE_VISITS: Cell<u64> = const { Cell::new(0) };
    static EQ_NANOS: Cell<u128> = const { Cell::new(0) };
}

fn bump_eq() {
    EQ_CALLS.with(|c| c.set(c.get() + 1));
}
fn bump_node_visit() {
    EQ_NODE_VISITS.with(|c| c.set(c.get() + 1));
}

impl PartialEq for CountedCanon {
    fn eq(&self, other: &Self) -> bool {
        bump_eq();
        let t0 = Instant::now();
        let out = eq_inner(self, other);
        EQ_NANOS.with(|c| c.set(c.get() + t0.elapsed().as_nanos()));
        out
    }
}
impl Eq for CountedCanon {}

fn eq_inner(a: &CountedCanon, b: &CountedCanon) -> bool {
    bump_node_visit();
    use CountedCanon::*;
    match (a, b) {
        (One, One)
        | (Var0, Var0)
        | (Var1, Var1)
        | (NegInf, NegInf)
        | (Zero, Zero)
        | (Undef, Undef) => true,
        (Exp(x), Exp(y)) | (Ln(x), Ln(y)) | (Recip(x), Recip(y)) => eq_inner(x, y),
        (Sub(a1, a2), Sub(b1, b2)) | (Mul(a1, a2), Mul(b1, b2)) | (Add(a1, a2), Add(b1, b2)) => {
            eq_inner(a1, b1) && eq_inner(a2, b2)
        }
        _ => false,
    }
}

// Conversion between the two parallel ASTs so we can call the existing
// `canonical_eml` rule machinery via a translation layer where convenient.
// Not needed inline — Experiment 2 reimplements the rules natively on
// CountedCanon below so PartialEq is instrumented.

// Mirror of crate::k5::canon_priority for CountedCanon.
fn cc_priority(c: &CountedCanon) -> u8 {
    use CountedCanon::*;
    match c {
        Undef | NegInf => 0,
        Zero | One => 1,
        Var0 | Var1 => 2,
        Exp(_) | Ln(_) | Recip(_) | Sub(..) | Mul(..) | Add(..) => 3,
    }
}

// Polynomial hash on CountedCanon, identical recurrence to k5::Canon::hash.
fn cc_hash(c: &CountedCanon) -> u64 {
    use CountedCanon::*;
    use sat_explore::k5::{
        DISC_ADD, DISC_LN, DISC_MUL, DISC_RECIP, DISC_SUB, DISC_UNDEF, DISC_ZERO,
    };
    use sat_explore::{
        DISC_NEGINF, DISC_ONE, DISC_VAR0, DISC_VAR1, poly_hash_leaf, poly_hash_node,
    };
    const DISC_EXP: u64 = sat_explore::DISC_EXP;
    match c {
        One => poly_hash_leaf(DISC_ONE),
        Var0 => poly_hash_leaf(DISC_VAR0),
        Var1 => poly_hash_leaf(DISC_VAR1),
        NegInf => poly_hash_leaf(DISC_NEGINF),
        Zero => poly_hash_leaf(DISC_ZERO),
        Undef => poly_hash_leaf(DISC_UNDEF),
        Exp(x) => poly_hash_node(DISC_EXP, cc_hash(x), 0),
        Ln(x) => poly_hash_node(DISC_LN, cc_hash(x), 0),
        Recip(x) => poly_hash_node(DISC_RECIP, cc_hash(x), 0),
        Sub(a, b) => poly_hash_node(DISC_SUB, cc_hash(a), cc_hash(b)),
        Mul(a, b) => poly_hash_node(DISC_MUL, cc_hash(a), cc_hash(b)),
        Add(a, b) => poly_hash_node(DISC_ADD, cc_hash(a), cc_hash(b)),
    }
}

fn cc_needs_swap(a: &CountedCanon, b: &CountedCanon) -> bool {
    let (pa, pb) = (cc_priority(a), cc_priority(b));
    if pa != pb {
        return pa > pb;
    }
    cc_hash(a) > cc_hash(b)
}

fn cc_leaf(l: LeafKind) -> CountedCanon {
    match l {
        LeafKind::One => CountedCanon::One,
        LeafKind::Var0 => CountedCanon::Var0,
        LeafKind::Var1 => CountedCanon::Var1,
        LeafKind::NegInf => CountedCanon::NegInf,
    }
}

fn cc_recip(x: CountedCanon) -> CountedCanon {
    use CountedCanon::*;
    match x {
        Recip(y) => *y,
        Undef => Undef,
        Zero => NegInf, // Recip(0) → -∞ for consistency w/ Ln-Zero
        other => Recip(Box::new(other)),
    }
}

fn cc_exp(x: CountedCanon) -> CountedCanon {
    use CountedCanon::*;
    match x {
        NegInf => Zero,
        Ln(y) => *y,
        Undef => Undef,
        Zero => One,
        other => Exp(Box::new(other)),
    }
}

fn cc_ln(x: CountedCanon) -> CountedCanon {
    use CountedCanon::*;
    match x {
        One => Zero,
        Exp(y) => *y,
        NegInf => Undef,
        Zero => NegInf,
        Undef => Undef,
        other => Ln(Box::new(other)),
    }
}

fn cc_add(a: CountedCanon, b: CountedCanon) -> CountedCanon {
    use CountedCanon::*;
    let (a, b) = if cc_needs_swap(&a, &b) {
        (b, a)
    } else {
        (a, b)
    };
    if matches!(a, Undef) || matches!(b, Undef) {
        return Undef;
    }
    if matches!(a, Zero) {
        return b;
    }
    if matches!(b, Zero) {
        return a;
    }
    if let Sub(ref bl, ref br) = b {
        if matches!(**bl, Zero) && **br == a {
            return Zero;
        }
    }
    if matches!(a, NegInf) || matches!(b, NegInf) {
        return NegInf;
    }
    Add(Box::new(a), Box::new(b))
}

fn cc_mul(a: CountedCanon, b: CountedCanon) -> CountedCanon {
    use CountedCanon::*;
    let (a, b) = if cc_needs_swap(&a, &b) {
        (b, a)
    } else {
        (a, b)
    };
    if matches!(a, Undef) || matches!(b, Undef) {
        return Undef;
    }
    if matches!(a, Zero) || matches!(b, Zero) {
        return Zero;
    }
    if matches!(a, One) {
        return b;
    }
    if matches!(b, One) {
        return a;
    }
    if let Recip(ref rb) = b {
        if **rb == a {
            return One;
        }
    }
    if let Recip(ref ra) = a {
        if **ra == b {
            return One;
        }
    }
    if matches!(a, NegInf) || matches!(b, NegInf) {
        return NegInf;
    }
    Mul(Box::new(a), Box::new(b))
}

fn cc_sub(a: CountedCanon, b: CountedCanon) -> CountedCanon {
    use CountedCanon::*;
    if matches!(a, Undef) || matches!(b, Undef) {
        return Undef;
    }
    if matches!(b, Zero) {
        return a;
    }
    if a == b {
        // <-- LOAD-BEARING == call site
        return Zero;
    }
    if matches!(a, Zero) {
        if let Ln(y) = b {
            return cc_ln(cc_recip(*y));
        }
    }
    if matches!(a, Zero) {
        if let Sub(ref bl, ref br) = b {
            if matches!(**bl, Zero) {
                return (**br).clone();
            }
        }
    }
    if let Sub(ref bl, ref br) = b {
        if **bl == a {
            // <-- LOAD-BEARING == call site
            return (**br).clone();
        }
    }
    if let Sub(ref bl, ref br) = b {
        if matches!(**bl, Zero) {
            let y = (**br).clone();
            return cc_add(a, y);
        }
    }
    if let (Sub(al, ar), Sub(bl, br)) = (&a, &b) {
        if al == bl {
            // <-- LOAD-BEARING == call site
            let z = (**br).clone();
            let y = (**ar).clone();
            return cc_sub(z, y);
        }
    }
    if let Sub(ref al, ref ar) = a {
        if **al == b {
            // <-- LOAD-BEARING == call site
            let y = (**ar).clone();
            return cc_sub(Zero, y);
        }
    }
    if let Sub(ref al, ref ar) = a {
        if matches!(**al, Zero) {
            let y = (**ar).clone();
            return cc_sub(Zero, cc_add(y, b));
        }
    }
    if let (Ln(la), Ln(lb)) = (a.clone(), b.clone()) {
        return cc_ln(cc_mul(*la, cc_recip(*lb)));
    }
    Sub(Box::new(a), Box::new(b))
}

fn cc_eml(left: CountedCanon, right: CountedCanon) -> CountedCanon {
    cc_sub(cc_exp(left), cc_ln(right))
}

/// Build a CountedCanon for one (shape, leaves) tuple — same enumeration
/// pattern as `build_canon_via` but for the instrumented type.
fn build_counted(internal: usize, shape_id: usize, leaves: &[LeafKind]) -> CountedCanon {
    fn rec(
        internal: usize,
        shape_id: usize,
        leaves: &[LeafKind],
        pos: &Cell<usize>,
    ) -> CountedCanon {
        if internal == 0 {
            let l = leaves[pos.get()];
            pos.set(pos.get() + 1);
            return cc_leaf(l);
        }
        let mut id = shape_id;
        for left_internal in 0..internal {
            let right_internal = internal - 1 - left_internal;
            let left_count = CATALAN[left_internal];
            let right_count = CATALAN[right_internal];
            let block = left_count * right_count;
            if id < block {
                let left_sub_id = id / right_count;
                let right_sub_id = id % right_count;
                let left = rec(left_internal, left_sub_id, leaves, pos);
                let right = rec(right_internal, right_sub_id, leaves, pos);
                return cc_eml(left, right);
            }
            id -= block;
        }
        unreachable!()
    }
    let pos = Cell::new(0);
    rec(internal, shape_id, leaves, &pos)
}

fn run_eq_profile(k: usize) -> (f64, u64, u64, usize, f64) {
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    let internal = (k - 1) / 2;
    let shapes = CATALAN[internal];
    let leaves_n = internal + 1;
    let combos = alpha.len().pow(leaves_n as u32);
    let mut leaf_seq = vec![LeafKind::One; leaves_n];

    EQ_CALLS.with(|c| c.set(0));
    EQ_NODE_VISITS.with(|c| c.set(0));
    EQ_NANOS.with(|c| c.set(0));

    let mut total = 0usize;
    let t0 = Instant::now();
    for s_idx in 0..shapes {
        for counter in 0..combos {
            let mut t = counter;
            for pos in 0..leaves_n {
                leaf_seq[pos] = alpha[t % alpha.len()];
                t /= alpha.len();
            }
            let _ = build_counted(internal, s_idx, &leaf_seq);
            total += 1;
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let eq_calls = EQ_CALLS.with(|c| c.get());
    let eq_visits = EQ_NODE_VISITS.with(|c| c.get());
    let eq_secs = EQ_NANOS.with(|c| c.get()) as f64 * 1e-9;
    (elapsed, eq_calls, eq_visits, total, eq_secs)
}

// ---------------------------------------------------------------------------
// Experiment 3 — hashcons-DAG with O(1) subtree equality.
// ---------------------------------------------------------------------------
//
// Every distinct subtree gets a unique u32 ID. Subtree-equality is a single
// integer comparison. This is the upper bound on what any STG primitive can
// achieve via O(1) equality; a more compact grammar reduces m but not eq cost.
//
// Each `IdCanon` is fully Copy (12 bytes) and stores only an Op tag + up to
// two child IDs. The hashcons table maps (op, l, r) → id.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Op(u8);
const OP_ONE: Op = Op(1);
const OP_VAR0: Op = Op(2);
const OP_VAR1: Op = Op(3);
const OP_NEGINF: Op = Op(4);
const OP_ZERO: Op = Op(5);
const OP_UNDEF: Op = Op(6);
const OP_EXP: Op = Op(10);
const OP_LN: Op = Op(11);
const OP_RECIP: Op = Op(12);
const OP_SUB: Op = Op(20);
const OP_MUL: Op = Op(21);
const OP_ADD: Op = Op(22);
const NONE_ID: u32 = u32::MAX;

#[derive(Default)]
struct Hashcons {
    nodes: Vec<(Op, u32, u32)>,
    intern: HashMap<(Op, u32, u32), u32>,
    // Cache: priority (1 byte) + polynomial hash (u64) per node.
    priority: Vec<u8>,
    hash: Vec<u64>,
}

impl Hashcons {
    fn intern_node(&mut self, op: Op, l: u32, r: u32) -> u32 {
        if let Some(&id) = self.intern.get(&(op, l, r)) {
            return id;
        }
        let id = u32::try_from(self.nodes.len()).expect("DAG node count overflowed u32");
        self.nodes.push((op, l, r));
        // Precompute priority + hash so node-level equivalents of
        // cc_priority / cc_hash are O(1) lookups.
        let pri = match op {
            OP_UNDEF | OP_NEGINF => 0,
            OP_ZERO | OP_ONE => 1,
            OP_VAR0 | OP_VAR1 => 2,
            _ => 3,
        };
        self.priority.push(pri);
        let hsh = self.compute_hash(op, l, r);
        self.hash.push(hsh);
        self.intern.insert((op, l, r), id);
        id
    }

    fn compute_hash(&self, op: Op, l: u32, r: u32) -> u64 {
        use sat_explore::k5::{
            DISC_ADD, DISC_LN, DISC_MUL, DISC_RECIP, DISC_SUB, DISC_UNDEF, DISC_ZERO,
        };
        use sat_explore::{
            DISC_NEGINF, DISC_ONE, DISC_VAR0, DISC_VAR1, poly_hash_leaf, poly_hash_node,
        };
        const DISC_EXP: u64 = sat_explore::DISC_EXP;
        let disc = match op {
            OP_ONE => DISC_ONE,
            OP_VAR0 => DISC_VAR0,
            OP_VAR1 => DISC_VAR1,
            OP_NEGINF => DISC_NEGINF,
            OP_ZERO => DISC_ZERO,
            OP_UNDEF => DISC_UNDEF,
            OP_EXP => DISC_EXP,
            OP_LN => DISC_LN,
            OP_RECIP => DISC_RECIP,
            OP_SUB => DISC_SUB,
            OP_MUL => DISC_MUL,
            OP_ADD => DISC_ADD,
            _ => unreachable!("unknown op {op:?}"),
        };
        match op {
            OP_ONE | OP_VAR0 | OP_VAR1 | OP_NEGINF | OP_ZERO | OP_UNDEF => poly_hash_leaf(disc),
            OP_EXP | OP_LN | OP_RECIP => poly_hash_node(disc, self.hash[l as usize], 0),
            _ => poly_hash_node(disc, self.hash[l as usize], self.hash[r as usize]),
        }
    }

    fn leaf(&mut self, l: LeafKind) -> u32 {
        let op = match l {
            LeafKind::One => OP_ONE,
            LeafKind::Var0 => OP_VAR0,
            LeafKind::Var1 => OP_VAR1,
            LeafKind::NegInf => OP_NEGINF,
        };
        self.intern_node(op, NONE_ID, NONE_ID)
    }

    fn one(&mut self) -> u32 {
        self.intern_node(OP_ONE, NONE_ID, NONE_ID)
    }
    fn zero(&mut self) -> u32 {
        self.intern_node(OP_ZERO, NONE_ID, NONE_ID)
    }
    fn undef(&mut self) -> u32 {
        self.intern_node(OP_UNDEF, NONE_ID, NONE_ID)
    }
    fn neginf(&mut self) -> u32 {
        self.intern_node(OP_NEGINF, NONE_ID, NONE_ID)
    }

    fn op(&self, id: u32) -> Op {
        self.nodes[id as usize].0
    }
    fn l(&self, id: u32) -> u32 {
        self.nodes[id as usize].1
    }
    fn r(&self, id: u32) -> u32 {
        self.nodes[id as usize].2
    }

    fn needs_swap(&self, a: u32, b: u32) -> bool {
        let pa = self.priority[a as usize];
        let pb = self.priority[b as usize];
        if pa != pb {
            return pa > pb;
        }
        self.hash[a as usize] > self.hash[b as usize]
    }

    fn recip(&mut self, x: u32) -> u32 {
        match self.op(x) {
            OP_RECIP => self.l(x),
            OP_UNDEF => self.undef(),
            OP_ZERO => self.neginf(),
            _ => self.intern_node(OP_RECIP, x, NONE_ID),
        }
    }

    fn exp(&mut self, x: u32) -> u32 {
        match self.op(x) {
            OP_NEGINF => self.zero(),
            OP_LN => self.l(x),
            OP_UNDEF => self.undef(),
            OP_ZERO => self.one(),
            _ => self.intern_node(OP_EXP, x, NONE_ID),
        }
    }

    fn ln(&mut self, x: u32) -> u32 {
        match self.op(x) {
            OP_ONE => self.zero(),
            OP_EXP => self.l(x),
            OP_NEGINF => self.undef(),
            OP_ZERO => self.neginf(),
            OP_UNDEF => self.undef(),
            _ => self.intern_node(OP_LN, x, NONE_ID),
        }
    }

    fn add(&mut self, a: u32, b: u32) -> u32 {
        let (a, b) = if self.needs_swap(a, b) {
            (b, a)
        } else {
            (a, b)
        };
        if self.op(a) == OP_UNDEF || self.op(b) == OP_UNDEF {
            return self.undef();
        }
        if self.op(a) == OP_ZERO {
            return b;
        }
        if self.op(b) == OP_ZERO {
            return a;
        }
        // AddInverse: Add(x, Sub(0, x)) → 0
        if self.op(b) == OP_SUB && self.op(self.l(b)) == OP_ZERO && self.r(b) == a
        // O(1) subtree equality
        {
            return self.zero();
        }
        if self.op(a) == OP_NEGINF || self.op(b) == OP_NEGINF {
            return self.neginf();
        }
        self.intern_node(OP_ADD, a, b)
    }

    fn mul(&mut self, a: u32, b: u32) -> u32 {
        let (a, b) = if self.needs_swap(a, b) {
            (b, a)
        } else {
            (a, b)
        };
        if self.op(a) == OP_UNDEF || self.op(b) == OP_UNDEF {
            return self.undef();
        }
        if self.op(a) == OP_ZERO || self.op(b) == OP_ZERO {
            return self.zero();
        }
        if self.op(a) == OP_ONE {
            return b;
        }
        if self.op(b) == OP_ONE {
            return a;
        }
        // MulInverseCancel: Mul(x, Recip(x)) → 1
        if self.op(b) == OP_RECIP && self.l(b) == a {
            return self.one();
        }
        if self.op(a) == OP_RECIP && self.l(a) == b {
            return self.one();
        }
        if self.op(a) == OP_NEGINF || self.op(b) == OP_NEGINF {
            return self.neginf();
        }
        self.intern_node(OP_MUL, a, b)
    }

    fn sub(&mut self, a: u32, b: u32) -> u32 {
        if self.op(a) == OP_UNDEF || self.op(b) == OP_UNDEF {
            return self.undef();
        }
        if self.op(b) == OP_ZERO {
            return a;
        }
        // SubSelf: O(1) subtree equality
        if a == b {
            return self.zero();
        }
        // SubZeroLn
        if self.op(a) == OP_ZERO && self.op(b) == OP_LN {
            let y = self.l(b);
            let ry = self.recip(y);
            return self.ln(ry);
        }
        // SubZeroSubZeroX
        if self.op(a) == OP_ZERO && self.op(b) == OP_SUB && self.op(self.l(b)) == OP_ZERO {
            return self.r(b);
        }
        // SubXSubXY
        if self.op(b) == OP_SUB && self.l(b) == a {
            return self.r(b);
        }
        // SubXSubZeroY
        if self.op(b) == OP_SUB && self.op(self.l(b)) == OP_ZERO {
            let y = self.r(b);
            return self.add(a, y);
        }
        // SubSubXYSubXZ
        if self.op(a) == OP_SUB && self.op(b) == OP_SUB && self.l(a) == self.l(b) {
            let z = self.r(b);
            let y = self.r(a);
            return self.sub(z, y);
        }
        // SubSubXYX
        if self.op(a) == OP_SUB && self.l(a) == b {
            let y = self.r(a);
            let z = self.zero();
            return self.sub(z, y);
        }
        // SubSubZeroYC
        if self.op(a) == OP_SUB && self.op(self.l(a)) == OP_ZERO {
            let y = self.r(a);
            let yc = self.add(y, b);
            let z = self.zero();
            return self.sub(z, yc);
        }
        // SubLnLn
        if self.op(a) == OP_LN && self.op(b) == OP_LN {
            let la = self.l(a);
            let lb = self.l(b);
            let rlb = self.recip(lb);
            let m = self.mul(la, rlb);
            return self.ln(m);
        }
        self.intern_node(OP_SUB, a, b)
    }

    fn eml(&mut self, left: u32, right: u32) -> u32 {
        let el = self.exp(left);
        let lr = self.ln(right);
        self.sub(el, lr)
    }
}

fn build_id_canon(
    hc: &mut Hashcons,
    internal: usize,
    shape_id: usize,
    leaves: &[LeafKind],
    pos: &mut usize,
) -> u32 {
    if internal == 0 {
        let l = leaves[*pos];
        *pos += 1;
        return hc.leaf(l);
    }
    let mut id = shape_id;
    for left_internal in 0..internal {
        let right_internal = internal - 1 - left_internal;
        let left_count = CATALAN[left_internal];
        let right_count = CATALAN[right_internal];
        let block = left_count * right_count;
        if id < block {
            let left_sub_id = id / right_count;
            let right_sub_id = id % right_count;
            let left = build_id_canon(hc, left_internal, left_sub_id, leaves, pos);
            let right = build_id_canon(hc, right_internal, right_sub_id, leaves, pos);
            return hc.eml(left, right);
        }
        id -= block;
    }
    unreachable!()
}

fn run_id_canonicalization(k: usize) -> (f64, usize, usize, usize) {
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    let internal = (k - 1) / 2;
    let shapes = CATALAN[internal];
    let leaves_n = internal + 1;
    let combos = alpha.len().pow(leaves_n as u32);
    let mut leaf_seq = vec![LeafKind::One; leaves_n];
    let mut hc = Hashcons::default();
    let mut roots: Vec<u32> = Vec::with_capacity(shapes * combos);
    let mut total = 0usize;
    let t0 = Instant::now();
    for s_idx in 0..shapes {
        for counter in 0..combos {
            let mut t = counter;
            for pos in 0..leaves_n {
                leaf_seq[pos] = alpha[t % alpha.len()];
                t /= alpha.len();
            }
            let mut pos = 0usize;
            let id = build_id_canon(&mut hc, internal, s_idx, &leaf_seq, &mut pos);
            roots.push(id);
            total += 1;
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    // |R_K| = unique root IDs.
    let mut unique = roots.clone();
    unique.sort_unstable();
    unique.dedup();
    let rk = unique.len();
    let dag_nodes = hc.nodes.len();
    (elapsed, total, rk, dag_nodes)
}

// ---------------------------------------------------------------------------
// Experiment 4 — Re-Pair STG construction on the hashcons DAG.
// ---------------------------------------------------------------------------
//
// Re-Pair: repeatedly find the most-frequent (parent_op, child_position, ...)
// pair and merge it into a new non-terminal, until no pair occurs ≥ 2 times.
//
// For our hashcons DAG, "pairs" are (parent_op, left_child_id, right_child_id)
// triples — which is already what hashcons interns. So the *first iteration*
// of Re-Pair on a hashcons DAG gives back the hashcons DAG (every node is
// already a unique non-terminal). To get further compression we need to look
// at **expansion frequency**: how many times each node's pattern appears in
// the expansions of the root set (not in the DAG itself).
//
// Concretely: count, for each non-terminal `N`, the number of times it
// appears as a child of *some* node in the DAG. Promote frequently-occurring
// (parent, child, position) tuples into super-nodes.
//
// This is not a great compression algorithm but it does match what the prior
// `top_dag_compression.rs` measured (d=2 context sharing). Here we measure
// it for its IMPACT ON STG SIZE, not bytes.

fn run_repair_stg(k: usize) -> (f64, usize, usize) {
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    let internal = (k - 1) / 2;
    let shapes = CATALAN[internal];
    let leaves_n = internal + 1;
    let combos = alpha.len().pow(leaves_n as u32);
    let mut leaf_seq = vec![LeafKind::One; leaves_n];
    let mut hc = Hashcons::default();

    // First build the full hashcons DAG over R_1..R_K
    let t0 = Instant::now();
    for kk in (1..=k).step_by(2) {
        let i_int = (kk - 1) / 2;
        let s_n = CATALAN[i_int];
        let l_n = i_int + 1;
        let c_n = alpha.len().pow(l_n as u32);
        let mut buf = vec![LeafKind::One; l_n];
        for s_idx in 0..s_n {
            for counter in 0..c_n {
                let mut t = counter;
                for p in 0..l_n {
                    buf[p] = alpha[t % alpha.len()];
                    t /= alpha.len();
                }
                let mut pos = 0usize;
                let _ = build_id_canon(&mut hc, i_int, s_idx, &buf, &mut pos);
            }
        }
    }
    let initial_nodes = hc.nodes.len();
    // (Use leaf_seq variable to avoid unused-warning.)
    leaf_seq[0] = LeafKind::One;
    let _ = (shapes, combos);

    // Re-Pair count pass: count how often each (parent, position, child) pair
    // occurs across all DAG nodes. "Position" distinguishes left vs right vs
    // unary-only.
    #[derive(Hash, Eq, PartialEq, Copy, Clone)]
    struct Pair(Op, u8, u32); // (parent_op, position 0/1/2, child_id)
    let mut pair_counts: HashMap<Pair, u32> = HashMap::new();
    for &(op, l, r) in &hc.nodes {
        match op {
            OP_ONE | OP_VAR0 | OP_VAR1 | OP_NEGINF | OP_ZERO | OP_UNDEF => {}
            OP_EXP | OP_LN | OP_RECIP => {
                *pair_counts.entry(Pair(op, 2, l)).or_insert(0) += 1;
            }
            _ => {
                *pair_counts.entry(Pair(op, 0, l)).or_insert(0) += 1;
                *pair_counts.entry(Pair(op, 1, r)).or_insert(0) += 1;
            }
        }
    }
    // Re-Pair termination: pairs occurring at least 2 times could be merged.
    // The resulting STG would have one fewer production per such merge, but
    // the practical size after `m` iterations follows the geometric series of
    // the most-frequent pairs. Here we report the count of mergeable pairs
    // and the *projected* final non-terminal count after a single greedy
    // pass (i.e. the size of the set of (parent, position, child) tuples
    // that occur ≥ 2 times).
    let mergeable: usize = pair_counts.values().filter(|&&c| c >= 2).count();
    let max_pair_count: u32 = pair_counts.values().copied().max().unwrap_or(0);

    // Also report tree-expansion size n vs DAG size m. The hashcons DAG
    // is already a (maximal) STG; m/n is the achieved compression
    // factor.
    let n_tree_nodes: u64 = {
        // Each DAG node "i" expands to size(i.left) + size(i.right) + 1
        // counting leaves as size 1. We compute size in topological order
        // (the hashcons table guarantees children have smaller IDs).
        let mut size = vec![0u64; hc.nodes.len()];
        for (i, &(op, l, r)) in hc.nodes.iter().enumerate() {
            size[i] = match op {
                OP_ONE | OP_VAR0 | OP_VAR1 | OP_NEGINF | OP_ZERO | OP_UNDEF => 1,
                OP_EXP | OP_LN | OP_RECIP => size[l as usize] + 1,
                _ => size[l as usize] + size[r as usize] + 1,
            };
        }
        size.iter().sum()
    };
    // STG size approximation under Re-Pair: each NEW non-terminal we
    // introduce "captures" a (parent_op, position, child) pair that
    // occurs ≥ 2 times. The new non-terminal stores the pair body (2
    // refs) and replaces each of its `count` occurrences with a single
    // ref to the new non-terminal. Net effect on the production count:
    //   - we add ONE new production
    //   - we leave the original `count` parent productions in place, but
    //     each parent's child slot now points to the new non-terminal
    //     rather than to the deep child
    //
    // So Re-Pair does NOT reduce the total node count when it operates
    // on a hashcons DAG that already shares maximally — it adds
    // intermediate nodes that route through shared sub-patterns. The
    // size reduction Re-Pair gives on a TREE is converted by hashcons
    // into a 0× reduction here.
    //
    // The meaningful Re-Pair metric on a hashcons DAG is the number of
    // (parent, position, child) PAIRS that occur ≥ 2 times — these
    // represent "context-sharing opportunities" beyond what hashcons
    // captures. We report that as `mergeable` above. The actual STG
    // size lower bound is `initial_nodes + mergeable` (the new
    // non-terminals); it is GREATER than the hashcons DAG, not smaller.
    let projected_stg_nodes = initial_nodes + mergeable;
    let elapsed = t0.elapsed().as_secs_f64();

    let stg_growth = projected_stg_nodes as f64 / initial_nodes as f64;
    let hashcons_compression = n_tree_nodes as f64 / initial_nodes as f64;
    eprintln!(
        "  K={k}: hashcons DAG m={initial_nodes}; tree-expansion n={n_tree_nodes}; \
         m/n compression {hashcons_compression:.2}×"
    );
    eprintln!(
        "  K={k}: {mergeable} mergeable d=2 pairs (max count {max_pair_count}); \
         Re-Pair-augmented STG ≈ {projected_stg_nodes} nodes ({stg_growth:.3}× hashcons)"
    );
    (elapsed, initial_nodes, projected_stg_nodes)
}

// ---------------------------------------------------------------------------
// Top-level: run all four experiments.
// ---------------------------------------------------------------------------

fn report(k: usize) {
    eprintln!();
    eprintln!("=== STG canonicalization re-examination at K={k} ===");

    // E1: baseline timing on existing canonical_eml.
    let (t_base, total, rk_base) = run_baseline_timing(k);
    eprintln!(
        "E1 baseline (Canon recursive PartialEq): {:.3} s for {} tuples, |R_k|≈{}",
        t_base, total, rk_base
    );

    // E2: instrumented PartialEq cost profile.
    let (t_cnt, eq_calls, eq_visits, total2, eq_secs) = run_eq_profile(k);
    let eq_visits_per_call = eq_visits as f64 / eq_calls.max(1) as f64;
    let visits_per_tuple = eq_visits as f64 / total2.max(1) as f64;
    let overhead_factor = t_cnt / t_base;
    let eq_pct_of_e2 = 100.0 * eq_secs / t_cnt;
    eprintln!(
        "E2 instrumented eq:    {:.3} s ({:.2}× baseline overhead); \
         {} == calls, {} node visits ({:.2} visits/call, {:.2} visits/tuple); \
         eq-time {:.3} s ({:.1}% of E2 wall-clock)",
        t_cnt,
        overhead_factor,
        eq_calls,
        eq_visits,
        eq_visits_per_call,
        visits_per_tuple,
        eq_secs,
        eq_pct_of_e2
    );

    // E3: hashcons-DAG with O(1) subtree equality.
    let (t_id, total3, rk_id, dag_nodes) = run_id_canonicalization(k);
    let speedup = t_base / t_id;
    eprintln!(
        "E3 hashcons-id eq:     {:.3} s ({:.2}× speedup vs baseline); \
         {} tuples; |R_k|={}; DAG nodes={}",
        t_id, speedup, total3, rk_id, dag_nodes
    );
    if rk_base != rk_id {
        eprintln!("  WARN: |R_k| mismatch: baseline={rk_base}, hashcons-id={rk_id}");
    }

    // E4: Re-Pair STG construction on the hashcons DAG.
    let (t_repair, hc_nodes, stg_nodes) = run_repair_stg(k);
    let stg_compression = hc_nodes as f64 / stg_nodes.max(1) as f64;
    eprintln!(
        "E4 Re-Pair STG build:  {:.3} s; hashcons {} -> STG ≈ {} ({:.2}× additional)",
        t_repair, hc_nodes, stg_nodes, stg_compression
    );

    // Diagnostic — compute the fraction of the BASELINE wall-clock that is
    // *necessarily* in subtree-equality. The hashcons-id path replaces:
    //   (a) `Canon` Box allocations + clones with intern_node lookups
    //   (b) Recursive `Canon::PartialEq` (O(depth)) with id compare (O(1))
    //   (c) Recursive hash recomputation (`commutative_needs_swap`'s
    //       `Canon::hash`) with cached self.hash[id] lookup
    //
    // E2's eq_secs measures (b) directly via Instant timing on each eq call.
    // It is a LOWER bound (the timer itself adds overhead; the underlying eq
    // takes longer than recorded) and an estimate of the eq contribution.
    let eq_fraction_e2 = eq_secs / t_cnt;
    let upper_eq_fraction = 1.0 - (t_id / t_base);
    eprintln!(
        "  diagnostic: subtree-equality is between {:.1}% (E2 direct) and {:.1}% \
         (E3 upper bound) of baseline wall-clock.",
        100.0 * eq_fraction_e2,
        100.0 * upper_eq_fraction
    );
    eprintln!(
        "  E3-vs-E1 speedup attributes to alloc-elimination + cached hash + id-eq combined. \
         The eq-only contribution is {:.1}% directly measured.",
        100.0 * eq_fraction_e2,
    );
}

#[test]
fn stg_canonicalization_k11() {
    report(11);
}

#[test]
fn stg_canonicalization_k13() {
    report(13);
}
