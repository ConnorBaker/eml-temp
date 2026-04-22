//! Catalan unranker round-trip coverage tests.
//!
//! Exhaustive over all shapes up to `n = 7` (`C_7 = 429`, so 429
//! shapes per size); covers `n ∈ [0, 7]` in full. Also verifies
//! a deterministic sample at `n = 8` (`C_8 = 1430`, K=17 case),
//! `n = 9` (`C_9 = 4862`, K=19), `n = 10` (`C_10 = 16796`, K=21).
//!
//! Invariant: `rank(unrank(r, n)) = r` for all `r ∈ [0, C_n)`.
//! Bijectivity implies `unrank(rank(shape), n) = shape` too.

use encoding_bench::catalan::{CATALAN, Shape, rank, unrank};

#[test]
fn exhaustive_roundtrip_up_to_n7() {
    for n in 0..=7u32 {
        let total = CATALAN[n as usize];
        for r in 0..total {
            let shape = unrank(r, n).expect("rank in range");
            assert_eq!(
                shape.internal_count(),
                n,
                "shape size mismatch at n={n}, r={r}"
            );
            let rr = rank(&shape);
            assert_eq!(
                rr, r,
                "rank round-trip failed at n={n}, r={r}, shape={shape:?}"
            );
        }
    }
}

#[test]
fn exhaustive_roundtrip_n8_k17() {
    // C_8 = 1430, K=17 case — still exhaustive.
    let n = 8u32;
    let total = CATALAN[n as usize];
    for r in 0..total {
        let shape = unrank(r, n).expect("rank in range");
        assert_eq!(shape.internal_count(), n);
        let rr = rank(&shape);
        assert_eq!(rr, r, "round-trip failed at n=8, r={r}");
    }
}

#[test]
fn sampled_roundtrip_n9_n10() {
    // Deterministic xorshift64 samples at C_9 and C_10 (K=19, K=21).
    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    let mut seed: u64 = 0x2026_0422_C471_1a11 | 1;

    for &n in &[9u32, 10] {
        let total = CATALAN[n as usize];
        for _ in 0..4096 {
            let r = xorshift64(&mut seed) % total;
            let shape = unrank(r, n).expect("rank in range");
            assert_eq!(shape.internal_count(), n);
            let rr = rank(&shape);
            assert_eq!(rr, r, "round-trip failed at n={n}, r={r}");
        }
    }
}

#[test]
fn unrank_rejects_out_of_range() {
    for n in 0..=5u32 {
        let c = CATALAN[n as usize];
        assert!(unrank(c, n).is_none());
        assert!(unrank(c + 7, n).is_none());
    }
}

#[test]
fn leaf_count_matches_internal_plus_one() {
    for n in 0..=6u32 {
        for r in 0..CATALAN[n as usize] {
            let shape = unrank(r, n).unwrap();
            assert_eq!(shape.leaf_count(), n + 1);
        }
    }
}

#[test]
fn shape_is_self_consistent() {
    // A hand-built small shape to pin orientation expectations.
    let s = Shape::Internal(
        Box::new(Shape::Internal(
            Box::new(Shape::Leaf),
            Box::new(Shape::Leaf),
        )),
        Box::new(Shape::Leaf),
    );
    assert_eq!(s.internal_count(), 2);
    assert_eq!(s.leaf_count(), 3);
}
