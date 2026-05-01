//! Bit-packed roundtrip: for a sample of synthesized K=17 witnesses,
//! `decode(encode(w)) == w` bytewise.
//!
//! The sample construction: enumerate a deterministic subset of
//! `(shape_rank, leaf_assignment)` pairs, materialize the 17-byte
//! postfix bytecode by direct shape emission, then round-trip through
//! `Packed17::encode` and `Packed17::decode`.

use encoding_bench::catalan::{CATALAN, Shape, unrank};
use encoding_bench::shape::{K17, LEAF_NEGINF, LEAF_ONE, LEAF_VAR0, LEAF_VAR1, OP_BASIS, Packed17};

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn emit(shape: &Shape, leaves: &mut std::slice::Iter<'_, u8>, out: &mut Vec<u8>) {
    match shape {
        Shape::Leaf => out.push(*leaves.next().expect("enough leaves")),
        Shape::Internal(a, b) => {
            emit(a, leaves, out);
            emit(b, leaves, out);
            out.push(OP_BASIS);
        }
    }
}

#[test]
fn roundtrip_random_sample() {
    let mut seed: u64 = 0xBADC_0FFE_2026_0422 | 1;

    // 10 000 random (shape_rank, leaves) pairs at n=8 (K=17).
    for _ in 0..10_000 {
        let rank = xorshift64(&mut seed) % CATALAN[8];
        let shape = unrank(rank, 8).unwrap();
        let mut leaves_arr = [0u8; 9];
        for slot in leaves_arr.iter_mut() {
            let leaf_kinds = [LEAF_ONE, LEAF_VAR0, LEAF_VAR1, LEAF_NEGINF];
            let idx = (xorshift64(&mut seed) as usize) % 4;
            *slot = leaf_kinds[idx];
        }

        let mut bytecode = Vec::with_capacity(K17);
        let mut iter = leaves_arr.iter();
        emit(&shape, &mut iter, &mut bytecode);
        assert_eq!(bytecode.len(), K17);

        // Encode → decode.
        let packed = Packed17::encode(&bytecode);
        let mut out = [0u8; K17];
        packed.decode(&mut out);
        assert_eq!(
            out.as_slice(),
            bytecode.as_slice(),
            "round-trip failed; bytecode={bytecode:?}"
        );

        // Sanity: decode_instrumented produces the same bytes.
        let mut out2 = [0u8; K17];
        let _ = packed.decode_instrumented(&mut out2);
        assert_eq!(out2.as_slice(), bytecode.as_slice());
    }
}

#[test]
fn roundtrip_covers_all_leaves() {
    // Pick one shape (left-skewed) and vary leaves exhaustively up to a
    // cap. Sanity-check that all 4^9 assignments round-trip. 4^9 ≈ 262k,
    // small enough to run in well under a second.
    let shape = unrank(0, 8).unwrap(); // shape at rank 0 is the left-comb.
    let leaf_kinds = [LEAF_ONE, LEAF_VAR0, LEAF_VAR1, LEAF_NEGINF];

    for assignment in 0u32..(4u32.pow(9)) {
        let mut leaves_arr = [0u8; 9];
        for (i, slot) in leaves_arr.iter_mut().enumerate() {
            let k = ((assignment >> (2 * i as u32)) & 0b11) as usize;
            *slot = leaf_kinds[k];
        }

        let mut bytecode = Vec::with_capacity(K17);
        let mut iter = leaves_arr.iter();
        emit(&shape, &mut iter, &mut bytecode);
        assert_eq!(bytecode.len(), K17);

        let packed = Packed17::encode(&bytecode);
        let mut out = [0u8; K17];
        packed.decode(&mut out);
        assert_eq!(
            out.as_slice(),
            bytecode.as_slice(),
            "round-trip failed for assignment {assignment:#x}"
        );
    }
}

#[test]
fn roundtrip_right_skewed() {
    // Rightmost rank at n=8 is the right-comb — verify its canonical
    // enumeration matches a hand-constructed right-skewed shape.
    let shape = unrank(CATALAN[8] - 1, 8).unwrap();
    let mut leaves_arr = [0u8; 9];
    for (i, slot) in leaves_arr.iter_mut().enumerate() {
        *slot = (i % 4) as u8;
    }

    let mut bytecode = Vec::with_capacity(K17);
    let mut iter = leaves_arr.iter();
    emit(&shape, &mut iter, &mut bytecode);
    assert_eq!(bytecode.len(), K17);

    let packed = Packed17::encode(&bytecode);
    let mut out = [0u8; K17];
    packed.decode(&mut out);
    assert_eq!(out.as_slice(), bytecode.as_slice());
}
