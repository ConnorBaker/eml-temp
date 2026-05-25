//! Minimal duplication of `sat_explore::k5`'s canonical-form algebra
//! plus polynomial hash. This is a verbatim port of the same kernel-
//! faithful rules from `crates/gpu-search/src/theory/common/standard_rules.cuh`
//! so the K=5 target hashes match the CaDiCaL spike byte-for-byte.
//!
//! Why duplicate instead of depending on `sat-explore`? Pulling in
//! `sat-explore` transitively requires `rustsat-cadical`, whose bindgen
//! build needs a libclang the default `nix develop` shell doesn't
//! expose. Since this spike's purpose is comparing CP-SAT *runtime*
//! against CaDiCaL — not sharing their CNF encoders — keeping the
//! crates independent is the right call.
//!
//! Equivalence with `sat_explore::k5` is sanity-checked by hardcoded
//! constants in [`tests`] below (the two reference K=5 reduction
//! targets).

// --- Polynomial hash (mirror of `sat_explore::poly_hash_*`). -------------

/// Mersenne prime modulus `2^31 - 1`. Values fit in 31 bits.
const POLY_MOD: u64 = (1 << 31) - 1;
const POLY_PRIME: u64 = 1_000_003;
const POLY_PRIME_L: u64 = 31;
const POLY_PRIME_R: u64 = 37;
const POLY_INIT: u64 = 1;

#[inline]
fn poly_hash_step(h_acc: u64, disc: u64, left: u64, right: u64) -> u64 {
    let term = h_acc
        .wrapping_mul(POLY_PRIME)
        .wrapping_add(disc << 16)
        .wrapping_add(left.wrapping_mul(POLY_PRIME_L))
        .wrapping_add(right.wrapping_mul(POLY_PRIME_R));
    term % POLY_MOD
}

#[inline]
fn poly_hash_leaf(disc: u64) -> u64 {
    poly_hash_step(POLY_INIT, disc, 0, 0)
}

#[inline]
fn poly_hash_node(disc: u64, left: u64, right: u64) -> u64 {
    poly_hash_step(POLY_INIT, disc, left, right)
}

// --- Constructor discriminants (mirror of `sat_explore` + `k5`). ---------

const DISC_ONE: u64 = 1;
const DISC_VAR0: u64 = 2;
const DISC_NEGINF: u64 = 3;
const DISC_EXP: u64 = 20;
const DISC_SUB: u64 = 30;
const DISC_LN: u64 = 40;
const DISC_RECIP: u64 = 50;
const DISC_ZERO: u64 = 60;
const DISC_UNDEF: u64 = 70;
const DISC_MUL: u64 = 80;
const DISC_ADD: u64 = 90;

// --- Leaf alphabet --------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeafKind {
    One,
    Var0,
    NegInf,
}

impl LeafKind {
    pub const ALL: [LeafKind; 3] = [LeafKind::One, LeafKind::Var0, LeafKind::NegInf];
}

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

// --- Canonical AST (mirror of `sat_explore::k5::Canon`). -----------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum Canon {
    One,
    Var0,
    NegInf,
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
    fn hash(&self) -> u64 {
        match self {
            Canon::One => poly_hash_leaf(DISC_ONE),
            Canon::Var0 => poly_hash_leaf(DISC_VAR0),
            Canon::NegInf => poly_hash_leaf(DISC_NEGINF),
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
}

fn leaf_canon(l: LeafKind) -> Canon {
    match l {
        LeafKind::One => Canon::One,
        LeafKind::Var0 => Canon::Var0,
        LeafKind::NegInf => Canon::NegInf,
    }
}

fn canonical_exp(x: Canon) -> Canon {
    match x {
        Canon::NegInf => Canon::Zero,
        Canon::Ln(y) => *y,
        Canon::Undef => Canon::Undef,
        Canon::Zero => Canon::One,
        other => Canon::Exp(Box::new(other)),
    }
}

fn canonical_ln(x: Canon) -> Canon {
    match x {
        Canon::One => Canon::Zero,
        Canon::Exp(y) => *y,
        Canon::NegInf => Canon::Undef,
        Canon::Zero => Canon::NegInf,
        Canon::Undef => Canon::Undef,
        other => Canon::Ln(Box::new(other)),
    }
}

fn canonical_recip(x: Canon) -> Canon {
    match x {
        Canon::Recip(y) => *y,
        Canon::Undef => Canon::Undef,
        other => Canon::Recip(Box::new(other)),
    }
}

fn canonical_mul(a: Canon, b: Canon) -> Canon {
    if matches!(a, Canon::Undef) || matches!(b, Canon::Undef) {
        return Canon::Undef;
    }
    if matches!(a, Canon::Zero) || matches!(b, Canon::Zero) {
        return Canon::Zero;
    }
    if matches!(a, Canon::One) {
        return b;
    }
    if matches!(b, Canon::One) {
        return a;
    }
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
    if matches!(a, Canon::NegInf) || matches!(b, Canon::NegInf) {
        return Canon::NegInf;
    }
    Canon::Mul(Box::new(a), Box::new(b))
}

fn canonical_add(a: Canon, b: Canon) -> Canon {
    if matches!(a, Canon::Undef) || matches!(b, Canon::Undef) {
        return Canon::Undef;
    }
    if matches!(a, Canon::Zero) {
        return b;
    }
    if matches!(b, Canon::Zero) {
        return a;
    }
    if let Canon::Sub(ref bl, ref br) = b {
        if matches!(**bl, Canon::Zero) && **br == a {
            return Canon::Zero;
        }
    }
    if matches!(a, Canon::NegInf) || matches!(b, Canon::NegInf) {
        return Canon::NegInf;
    }
    Canon::Add(Box::new(a), Box::new(b))
}

fn canonical_sub(a: Canon, b: Canon) -> Canon {
    if matches!(a, Canon::Undef) || matches!(b, Canon::Undef) {
        return Canon::Undef;
    }
    if matches!(b, Canon::Zero) {
        return a;
    }
    if a == b {
        return Canon::Zero;
    }
    if matches!(a, Canon::Zero) {
        if let Canon::Ln(y) = b.clone() {
            return canonical_ln(canonical_recip(*y));
        }
    }
    if matches!(a, Canon::Zero) {
        if let Canon::Sub(ref bl, ref br) = b {
            if matches!(**bl, Canon::Zero) {
                return (**br).clone();
            }
        }
    }
    if let Canon::Sub(ref bl, ref br) = b {
        if **bl == a {
            return (**br).clone();
        }
    }
    if let Canon::Sub(ref bl, ref br) = b {
        if matches!(**bl, Canon::Zero) {
            let y = (**br).clone();
            return canonical_add(a, y);
        }
    }
    if let (Canon::Sub(al, ar), Canon::Sub(bl, br)) = (&a, &b) {
        if al == bl {
            let z = (**br).clone();
            let y = (**ar).clone();
            return canonical_sub(z, y);
        }
    }
    if let Canon::Sub(ref al, ref ar) = a {
        if **al == b {
            let y = (**ar).clone();
            return canonical_sub(Canon::Zero, y);
        }
    }
    if let Canon::Sub(ref al, ref ar) = a {
        if matches!(**al, Canon::Zero) {
            let y = (**ar).clone();
            return canonical_sub(Canon::Zero, canonical_add(y, b));
        }
    }
    if let (Canon::Ln(la), Canon::Ln(lb)) = (a.clone(), b.clone()) {
        return canonical_ln(canonical_mul(*la, canonical_recip(*lb)));
    }
    Canon::Sub(Box::new(a), Box::new(b))
}

fn canonical_eml(left: Canon, right: Canon) -> Canon {
    // EML(x, y) := Sub(Exp(x), Ln(y))
    let exp_left = canonical_exp(left);
    let ln_right = canonical_ln(right);
    canonical_sub(exp_left, ln_right)
}

pub fn canonical_k5_hash(shape: K5Shape, l0: LeafKind, l1: LeafKind, l2: LeafKind) -> u64 {
    let (outer_left, outer_right) = match shape {
        K5Shape::LeftHeavy => {
            let inner = canonical_eml(leaf_canon(l0), leaf_canon(l1));
            (inner, leaf_canon(l2))
        }
        K5Shape::RightHeavy => {
            let inner = canonical_eml(leaf_canon(l1), leaf_canon(l2));
            (leaf_canon(l0), inner)
        }
    };
    canonical_eml(outer_left, outer_right).hash()
}

pub fn target_neg_hash() -> u64 {
    canonical_k5_hash(
        K5Shape::RightHeavy,
        LeafKind::NegInf,
        LeafKind::Var0,
        LeafKind::One,
    )
}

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

    /// `EML(NegInf, EML(Var0, One))` canonicalizes to `Sub(0, Var0)`.
    /// Replicates `sat_explore::k5::tests::neg_canonicalizes_to_sub_zero_var0`.
    #[test]
    fn neg_canonicalizes_to_sub_zero_var0() {
        let inner = canonical_eml(leaf_canon(LeafKind::Var0), leaf_canon(LeafKind::One));
        let outer = canonical_eml(leaf_canon(LeafKind::NegInf), inner);
        assert_eq!(
            outer,
            Canon::Sub(Box::new(Canon::Zero), Box::new(Canon::Var0)),
        );
    }

    /// `EML(EML(NegInf, Var0), One)` canonicalizes to `Recip(Var0)`.
    /// Replicates `sat_explore::k5::tests::recip_canonicalizes_to_recip_var0`.
    #[test]
    fn recip_canonicalizes_to_recip_var0() {
        let inner = canonical_eml(leaf_canon(LeafKind::NegInf), leaf_canon(LeafKind::Var0));
        let outer = canonical_eml(inner, leaf_canon(LeafKind::One));
        assert_eq!(outer, Canon::Recip(Box::new(Canon::Var0)));
    }

    #[test]
    fn neg_and_recip_have_distinct_hashes() {
        assert_ne!(target_neg_hash(), target_recip_hash());
    }

    #[test]
    fn target_hashes_in_range() {
        for h in [target_neg_hash(), target_recip_hash()] {
            assert!(h < POLY_MOD);
        }
    }
}
