//! Exhaustive property verification for `rewrite::computes` primitives
//! (#40 / DESIGN lines 1063-1075).
//!
//! CPU replicas of the CUDA `rat_arith_result` semantics: int8 range
//! with saturation-to-Undef on overflow. Checks the declared algebraic
//! properties from `computes.cuh` over |v| <= 64 (~2^14 pairs).
//!
//! This test does NOT run on the GPU — it's a CPU reference that
//! verifies the properties_of<Prim> claims hold for Rat values. Any
//! mismatch here indicates either a buggy primitive (check the CUDA
//! apply) or a buggy property declaration.
//!
//! Verifies:
//!   RatAdd — commutative; identity 0; RatAdd(x, RatNeg(x)) == 0 (non-overflow).
//!   RatSub — (no commutativity, but identity-on-right 0 checked).
//!   RatMul — commutative; identity 1; absorber 0.
//!   RatNeg — involution (--x == x).

/// int8_t-range arithmetic matching rat_arith_result. Overflow returns
/// `None` (= Undef). Every primitive's CPU mirror uses this.
fn rat_clip(v: i32) -> Option<i8> {
    if !(-128..=127).contains(&v) {
        None
    } else {
        Some(v as i8)
    }
}

fn rat_add(a: i8, b: i8) -> Option<i8> {
    rat_clip(a as i32 + b as i32)
}
fn rat_sub(a: i8, b: i8) -> Option<i8> {
    rat_clip(a as i32 - b as i32)
}
fn rat_mul(a: i8, b: i8) -> Option<i8> {
    rat_clip(a as i32 * b as i32)
}
fn rat_neg(a: i8) -> Option<i8> {
    rat_clip(-(a as i32))
}

const RANGE: std::ops::RangeInclusive<i32> = -64..=64;

#[test]
fn rat_add_commutative_in_0_1() {
    for a in RANGE {
        for b in RANGE {
            let a = a as i8;
            let b = b as i8;
            assert_eq!(
                rat_add(a, b),
                rat_add(b, a),
                "RatAdd commutativity failed at ({a}, {b})"
            );
        }
    }
}

#[test]
fn rat_add_identity_on_zero() {
    for a in RANGE {
        let a = a as i8;
        assert_eq!(rat_add(a, 0), Some(a), "RatAdd identity-on-0 failed at {a}");
        assert_eq!(
            rat_add(0, a),
            Some(a),
            "RatAdd identity-on-0 left failed at {a}"
        );
    }
}

#[test]
fn rat_add_inverse_of_rat_neg() {
    for a in RANGE {
        let a = a as i8;
        let Some(na) = rat_neg(a) else { continue };
        assert_eq!(
            rat_add(a, na),
            Some(0),
            "RatAdd(x, RatNeg(x)) != 0 at x={a}"
        );
    }
}

#[test]
fn rat_sub_identity_on_right_zero() {
    for a in RANGE {
        let a = a as i8;
        assert_eq!(
            rat_sub(a, 0),
            Some(a),
            "RatSub right-identity-0 failed at {a}"
        );
    }
}

#[test]
fn rat_mul_commutative_in_0_1() {
    for a in RANGE {
        for b in RANGE {
            let a = a as i8;
            let b = b as i8;
            assert_eq!(
                rat_mul(a, b),
                rat_mul(b, a),
                "RatMul commutativity failed at ({a}, {b})"
            );
        }
    }
}

#[test]
fn rat_mul_identity_on_one() {
    for a in RANGE {
        let a = a as i8;
        assert_eq!(rat_mul(a, 1), Some(a), "RatMul identity-on-1 failed at {a}");
        assert_eq!(
            rat_mul(1, a),
            Some(a),
            "RatMul identity-on-1 left failed at {a}"
        );
    }
}

#[test]
fn rat_mul_absorber_on_zero() {
    for a in RANGE {
        let a = a as i8;
        assert_eq!(rat_mul(a, 0), Some(0), "RatMul absorber-on-0 failed at {a}");
        assert_eq!(
            rat_mul(0, a),
            Some(0),
            "RatMul absorber-on-0 left failed at {a}"
        );
    }
}

#[test]
fn rat_neg_involution() {
    for a in RANGE {
        let a = a as i8;
        let Some(na) = rat_neg(a) else { continue };
        let Some(nna) = rat_neg(na) else { continue };
        assert_eq!(nna, a, "RatNeg involution failed at {a}");
    }
}
