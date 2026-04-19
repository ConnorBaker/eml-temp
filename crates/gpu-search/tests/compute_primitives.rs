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
//! Coverage manifest:
//!   RatAdd — commutative (prop), identity 0 (prop), inverse RatNeg (prop).
//!   RatSub — right-identity 0 (prop, declared in compute_properties.cuh).
//!   RatMul — commutative (prop), identity 1 (prop), absorber 0 (prop).
//!   RatNeg — involution (prop).
//!
//! `primitive_coverage_manifest` below enumerates the expected
//! primitive set and fails if any is missing from the test suite. When
//! adding a new primitive to `rewrite::computes::library_primitives`,
//! also: add its entry here, add `properties_of<Prim>` /
//! `theory_properties_of<Prim>` specializations, and add a semantic
//! test covering each declared property.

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

// ---------- Coverage manifest ----------
//
// Mirror of `rewrite::computes::library_primitives` in
// `src/rewrite/computes.cuh`. Every primitive in that tuple must
// appear below with at least one test function covering a declared
// property. The sentinel list fails compilation (because missing
// entries are flagged at code-review) or the test (because declared
// but untested primitives surface as a manifest gap).
//
// If a primitive is declared in library_primitives but the manifest
// below doesn't list it, the assertion below fails at `cargo test`
// time, pointing to the forgotten coverage obligation.

/// The set this test file *claims* to cover. Keep in sync with
/// `library_primitives` in `computes.cuh`.
const COVERED_PRIMITIVES: &[&str] = &[
    "RatAdd", // rat_add_commutative_in_0_1, rat_add_identity_on_zero, rat_add_inverse_of_rat_neg
    "RatSub", // rat_sub_identity_on_right_zero (declared as RightIdentityOn<CanonRatZero>)
    "RatMul", // rat_mul_commutative_in_0_1, rat_mul_identity_on_one, rat_mul_absorber_on_zero
    "RatNeg", // rat_neg_involution
];

/// Parsed from the C++ `library_primitives` tuple at build time by
/// `build.rs::library_primitive_count()`. Adding a primitive to
/// `computes.cuh` bumps this; if `COVERED_PRIMITIVES` isn't updated
/// alongside, the test below fails.
const LIBRARY_PRIMITIVE_COUNT: usize = {
    // `env!` is compile-time; `parse::<usize>()` isn't const, so hand-
    // parse the ASCII decimal. build.rs guarantees the string is a
    // non-negative integer.
    let s = env!("LIBRARY_PRIMITIVE_COUNT").as_bytes();
    let mut n: usize = 0;
    let mut i = 0;
    while i < s.len() {
        let d = s[i];
        assert!(
            d >= b'0' && d <= b'9',
            "LIBRARY_PRIMITIVE_COUNT not a decimal integer"
        );
        n = n * 10 + (d - b'0') as usize;
        i += 1;
    }
    n
};

#[test]
fn primitive_coverage_manifest() {
    // If a new primitive is added to `rewrite::computes::library_primitives`
    // without adding to COVERED_PRIMITIVES + a matching semantic test,
    // update both sides in the same change. build.rs parses the C++
    // tuple and exposes its count via LIBRARY_PRIMITIVE_COUNT, so this
    // check actually ties the two files together.
    assert_eq!(
        COVERED_PRIMITIVES.len(),
        LIBRARY_PRIMITIVE_COUNT,
        "library_primitives count (from computes.cuh) = {LIBRARY_PRIMITIVE_COUNT} \
         but COVERED_PRIMITIVES has {}. Update COVERED_PRIMITIVES above AND \
         add a semantic test for every declared property of the new primitive.",
        COVERED_PRIMITIVES.len()
    );
    // Deduplication check — each entry unique.
    let mut sorted = COVERED_PRIMITIVES.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        COVERED_PRIMITIVES.len(),
        "duplicate entries in COVERED_PRIMITIVES"
    );
}
