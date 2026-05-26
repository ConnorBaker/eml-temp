//! K-minimal synthesis SAT exploration scaffolding.
//!
//! Round-5 (`docs/research/k_minimal_synthesis_strategies.md` §5.1)
//! recommends `rustsat-cadical` as the SAT back-end for the K ≤ 25
//! prototype. Round-6 §6.2 fixes the encoding strategy: a polynomial
//! hash over GF(2^31 - 1) (NOT FNV-1a, which has a 64-bit schoolbook
//! multiply that blows up under CNF lowering).
//!
//! This module exposes:
//!
//! - `poly_hash_leaf` / `poly_hash_node` — the canonical polynomial
//!   hash used both ahead-of-time (to compute target + leaf
//!   constants) and inside the SAT encoding for the chosen tree.
//! - `LeafKind` — the minimal leaf alphabet `{One, Var0, NegInf}`.
//! - `encode_k3_exp_synthesis` — builds the K=3 EML synthesis CNF
//!   asking the solver to find leaves L, R such that
//!   `EML(L, R) ≡ Exp(Var 0)` (i.e. their canonical hashes match).
//! - The two smoke tests left over from round-5 toolchain wiring.
//!
//! ## Status
//!
//! Round 6 (2026-05-22): K=3 synthesis encoding landed. K ≥ 11
//! (encoding the polynomial-hash arithmetic itself in CNF rather
//! than case-splitting on pre-computed constants) is the next
//! deliverable.

#![allow(dead_code)]

pub mod and_or;
pub mod catalan_orbits;
pub mod k11;
pub mod k13;
pub mod k15;
pub mod k5;
pub mod k7;
pub mod k9;
pub mod narrowing;
#[cfg(feature = "sat")]
pub mod proof_artifact;
pub mod smallest_grammar;
pub mod state_compatible_fta;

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

// --- Polynomial hash ------------------------------------------------------
//
// Round-6 §6.2 fixes the canonical fingerprint to a polynomial hash over
// GF(2^31 - 1) (the Mersenne prime `M31`). The recurrence per node is:
//
//   h_node = (h_acc * PRIME + disc * 2^16
//            + left * PRIME_L + right * PRIME_R) mod M31
//
// with `h_acc = 1`, a fixed multiplier, and per-constructor
// discriminants. Children get *distinct* prime multipliers so the hash
// is order-sensitive (`EML(a, b) ≢ EML(b, a)` even when their child
// hashes commute under addition); we keep all arithmetic inside
// `u64` and reduce mod `M31` at the end.
//
// The spec mentions "62-bit polynomial hash"; that wording refers to using
// a pair of 31-bit polynomial hashes for collision resistance at scale.
// At K=3 we have at most 9 distinct trees, so a single 31-bit lane is
// already overkill — we use one lane here and leave the double-lane
// variant for the K ≥ 11 work where collision probability matters.

/// Mersenne prime modulus `2^31 - 1`. Values fit in 31 bits.
pub const POLY_MOD: u64 = (1 << 31) - 1;
/// Fixed prime multiplier for the polynomial accumulator step.
pub const POLY_PRIME: u64 = 1_000_003;
/// Left-child mixing multiplier (asymmetry primer).
pub const POLY_PRIME_L: u64 = 31;
/// Right-child mixing multiplier (distinct from `POLY_PRIME_L`).
pub const POLY_PRIME_R: u64 = 37;
/// Initial accumulator value (`h_acc`) for a fresh sub-tree.
pub const POLY_INIT: u64 = 1;

/// Constructor discriminants. Distinct values per constructor so the
/// `disc * 2^16` term separates structurally-different nodes.
pub const DISC_ONE: u64 = 1;
pub const DISC_VAR0: u64 = 2;
pub const DISC_NEGINF: u64 = 3;
/// Second free variable, introduced at K=11 (the `sub` reference tree
/// from `bases/eml/reductions.csv:5` uses both `Var 0` and `Var 1`).
/// Modules at K ≤ 9 keep using the 3-element `LeafKind::ALL`; k11+
/// uses `LeafKind::ALL_WITH_VAR1`.
pub const DISC_VAR1: u64 = 4;
pub const DISC_EML: u64 = 10;
pub const DISC_EXP: u64 = 20;

/// One reduction step of the polynomial hash:
/// `(h_acc * PRIME + disc * 2^16 + left * PRIME_L + right * PRIME_R) mod M31`.
///
/// All inputs are assumed to be < `M31` (i.e. ≤ 2^31 - 2). The largest
/// intermediate fits comfortably in `u64`:
/// `1e6 * 2^31 + 2^20 + 37 * 2^31 + 37 * 2^31 < 2^52`, so we can
/// accumulate with plain `wrapping_*` and reduce once at the end.
#[inline]
pub fn poly_hash_step(h_acc: u64, disc: u64, left: u64, right: u64) -> u64 {
    let term = h_acc
        .wrapping_mul(POLY_PRIME)
        .wrapping_add(disc << 16)
        .wrapping_add(left.wrapping_mul(POLY_PRIME_L))
        .wrapping_add(right.wrapping_mul(POLY_PRIME_R));
    term % POLY_MOD
}

/// Polynomial hash of a leaf constructor (no children).
#[inline]
pub fn poly_hash_leaf(disc: u64) -> u64 {
    poly_hash_step(POLY_INIT, disc, 0, 0)
}

/// Polynomial hash of an internal node, given its children's hashes.
#[inline]
pub fn poly_hash_node(disc: u64, left: u64, right: u64) -> u64 {
    poly_hash_step(POLY_INIT, disc, left, right)
}

// --- Leaf alphabet --------------------------------------------------------

/// Leaf alphabet for the K-minimal EML synthesis problem.
///
/// K=3 through K=9 use the 3-element `LeafKind::ALL` (`One`, `Var0`,
/// `NegInf`); K=11+ uses `LeafKind::ALL_WITH_VAR1` (adds `Var1` for the
/// `sub` reference tree at K=11 which has two free variables).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafKind {
    One,
    Var0,
    NegInf,
    Var1,
}

impl LeafKind {
    /// Single-variable alphabet used by k3, k5, k7, k9.
    pub const ALL: [LeafKind; 3] = [LeafKind::One, LeafKind::Var0, LeafKind::NegInf];

    /// Two-variable alphabet used by k11+.
    pub const ALL_WITH_VAR1: [LeafKind; 4] = [
        LeafKind::One,
        LeafKind::Var0,
        LeafKind::Var1,
        LeafKind::NegInf,
    ];

    pub fn disc(self) -> u64 {
        match self {
            LeafKind::One => DISC_ONE,
            LeafKind::Var0 => DISC_VAR0,
            LeafKind::NegInf => DISC_NEGINF,
            LeafKind::Var1 => DISC_VAR1,
        }
    }

    pub fn hash(self) -> u64 {
        poly_hash_leaf(self.disc())
    }
}

/// The K=3 target: canonical form `(Exp (Var 0))`.
///
/// `Exp` is unary, so the recurrence uses `right = 0`.
pub fn target_exp_var0_hash() -> u64 {
    let h_var0 = LeafKind::Var0.hash();
    poly_hash_node(DISC_EXP, h_var0, 0)
}

/// Hash of `EML(l, r)` *after* applying the K=3-reachable canonicalization
/// rules. The only rule that fires at K=3 is `EML(x, One) → Exp(x)`:
/// `eml(x, 1) = exp(x) - ln(1) = exp(x)`. All other (l, r) combinations
/// have no K-reducing rewrite and hash to the raw `EML(l, r)` node.
///
/// This is the precomputed table referenced in round-6 §6.2 step 4 —
/// canonicalization is baked into the constants rather than encoded
/// in CNF. For K ≥ 5 the canonicalization rules will need to live in
/// the CNF too; we revisit then.
pub fn canonical_eml_hash(l: LeafKind, r: LeafKind) -> u64 {
    if r == LeafKind::One {
        // EML(x, One) → Exp(x): emit the Exp node's hash.
        poly_hash_node(DISC_EXP, l.hash(), 0)
    } else {
        poly_hash_node(DISC_EML, l.hash(), r.hash())
    }
}

// --- SAT encoding ---------------------------------------------------------

/// Bit width of the hash bit-vector (31 bits suffice for `M31`).
pub const HASH_BITS: usize = 31;

/// Result of a K=3 synthesis solve: the chosen leaf assignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct K3Solution {
    pub left: LeafKind,
    pub right: LeafKind,
}

/// Build the K=3 EML synthesis CNF asking for a tree `EML(L, R)` whose
/// polynomial hash equals `target`. Returns the instance plus the
/// per-leaf-position choice literals so the caller can decode the model.
///
/// Encoding:
///
/// * `l_choice[0..3]` / `r_choice[0..3]` — one Boolean per (position,
///   leaf-kind). "Exactly one" cardinality constraint per position.
/// * `tree_hash[0..HASH_BITS]` — Booleans for the bits of the chosen
///   tree's polynomial hash. The hash is unit-clamped to the constant
///   `target`'s bit pattern; we still allocate the bit-vector so the
///   encoding shape matches what K ≥ 5 will need.
/// * For each of the 9 (l, r) choice combinations, the implication
///   `(l_choice[l] ∧ r_choice[r]) → tree_hash == precomputed[l][r]`
///   is encoded as 31 ternary clauses (one per bit, each forcing the
///   bit to its constant value when the choice fires).
#[cfg(feature = "sat")]
pub fn encode_k3_synthesis(
    target_hash: u64,
) -> (
    SatInstance<BasicVarManager>,
    [Var; 3], // l_choice[LeafKind index]
    [Var; 3], // r_choice[LeafKind index]
    [Var; HASH_BITS],
) {
    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();

    let l_choice: [Var; 3] = std::array::from_fn(|_| instance.new_var());
    let r_choice: [Var; 3] = std::array::from_fn(|_| instance.new_var());
    let tree_hash: [Var; HASH_BITS] = std::array::from_fn(|_| instance.new_var());

    // Exactly-one leaf per position.
    instance.add_card_constr(CardConstraint::new_eq(
        l_choice.iter().map(|v| v.pos_lit()),
        1,
    ));
    instance.add_card_constr(CardConstraint::new_eq(
        r_choice.iter().map(|v| v.pos_lit()),
        1,
    ));

    // Pin the tree's hash bit-vector to the target constant.
    // (For K=3 we don't actually need the bit-vector — we could just
    // emit a unit clause per (l, r) pair when the hash matches. But the
    // bit-vector shape is what K ≥ 5 will use, so we keep it.)
    for (bit, var) in tree_hash.iter().enumerate() {
        let lit = if (target_hash >> bit) & 1 == 1 {
            var.pos_lit()
        } else {
            !var.pos_lit()
        };
        instance.add_unit(lit);
    }

    // For each of the 9 (l, r) combinations, force tree_hash to the
    // canonical-form hash of `EML(l, r)`. `canonical_eml_hash` applies
    // the K=3-reachable rewrite `EML(x, One) → Exp(x)` ahead of time;
    // SAT only sees the resulting canonical fingerprint.
    for (li, &l) in LeafKind::ALL.iter().enumerate() {
        for (ri, &r) in LeafKind::ALL.iter().enumerate() {
            let combo_hash = canonical_eml_hash(l, r);
            let l_lit = l_choice[li].pos_lit();
            let r_lit = r_choice[ri].pos_lit();
            for (bit, &hash_var) in tree_hash.iter().enumerate() {
                let target_bit = (combo_hash >> bit) & 1 == 1;
                // (l_lit ∧ r_lit) → (hash_var == target_bit)
                // ≡  ¬l_lit ∨ ¬r_lit ∨ (hash_var if target_bit else ¬hash_var)
                let bit_lit = if target_bit {
                    hash_var.pos_lit()
                } else {
                    !hash_var.pos_lit()
                };
                instance.add_ternary(!l_lit, !r_lit, bit_lit);
            }
        }
    }

    (instance, l_choice, r_choice, tree_hash)
}

/// Solve the K=3 synthesis instance and decode the chosen leaves.
#[cfg(feature = "sat")]
pub fn solve_k3_exp_synthesis() -> Result<Option<K3Solution>> {
    let target = target_exp_var0_hash();
    let (instance, l_choice, r_choice, _tree_hash) = encode_k3_synthesis(target);

    let cnf = instance.into_cnf().0;
    let mut solver = CaDiCaL::default();
    solver.add_cnf(cnf)?;

    match solver.solve()? {
        SolverResult::Sat => {
            let model = solver.full_solution()?;
            let pick = |choice: &[Var; 3]| -> Option<LeafKind> {
                for (i, &kind) in LeafKind::ALL.iter().enumerate() {
                    if model[choice[i]] == TernaryVal::True {
                        return Some(kind);
                    }
                }
                None
            };
            let left = pick(&l_choice).ok_or_else(|| anyhow::anyhow!("no left leaf assigned"))?;
            let right = pick(&r_choice).ok_or_else(|| anyhow::anyhow!("no right leaf assigned"))?;
            Ok(Some(K3Solution { left, right }))
        }
        SolverResult::Unsat => Ok(None),
        SolverResult::Interrupted => anyhow::bail!("solver returned Interrupted"),
    }
}

/// CNF size statistics for the K=3 synthesis instance.
#[derive(Debug, Clone, Copy)]
pub struct CnfStats {
    pub n_vars: u32,
    pub n_clauses: usize,
    pub n_cards: usize,
}

/// Build the K=3 instance and report its size (without solving).
#[cfg(feature = "sat")]
pub fn k3_cnf_stats() -> CnfStats {
    let target = target_exp_var0_hash();
    let (instance, _l, _r, _h) = encode_k3_synthesis(target);
    let n_vars = instance.n_vars();
    // `into_cnf` lowers cardinality constraints to clauses.
    let (cnf, _vm) = instance.into_cnf();
    CnfStats {
        n_vars,
        n_clauses: cnf.len(),
        // Two exactly-one constraints — recorded separately because
        // they get expanded inside `into_cnf`.
        n_cards: 2,
    }
}

// --- Smoke tests (kept from round-5 toolchain wiring) ---------------------

/// Build a trivial CNF and ask CaDiCaL for a model.
///
/// Formula: `(x ∨ ¬y) ∧ (¬x ∨ y)` — satisfied by `x = y` (true/true
/// or false/false). Used by the smoke test to confirm the toolchain
/// works end-to-end.
#[cfg(feature = "sat")]
pub fn smoke_test_xnor() -> Result<(TernaryVal, TernaryVal)> {
    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();
    let x = instance.new_var().pos_lit();
    let y = instance.new_var().pos_lit();

    instance.add_binary(x, !y);
    instance.add_binary(!x, y);

    let cnf = instance.into_cnf().0;
    let mut solver = CaDiCaL::default();
    solver.add_cnf(cnf)?;
    match solver.solve()? {
        SolverResult::Sat => {
            let model = solver.full_solution()?;
            Ok((model[x.var()], model[y.var()]))
        }
        SolverResult::Unsat => anyhow::bail!("smoke test returned UNSAT"),
        SolverResult::Interrupted => anyhow::bail!("smoke test returned Interrupted"),
    }
}

/// Solve a CNF that has no model. Confirms UNSAT detection works.
#[cfg(feature = "sat")]
pub fn smoke_test_unsat() -> Result<bool> {
    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();
    let x = instance.new_var().pos_lit();

    // x ∧ ¬x — trivially unsat.
    instance.add_unit(x);
    instance.add_unit(!x);

    let cnf = instance.into_cnf().0;
    let mut solver = CaDiCaL::default();
    solver.add_cnf(cnf)?;
    Ok(matches!(solver.solve()?, SolverResult::Unsat))
}
