//! Runtime trust-base property tests for `intern_for<Op>` (DESIGN
//! §1142-1160, invariants I1-I3).
//!
//! intern's C++ logic is `__device__`-only and can't be linked as a
//! host function. These tests instead exercise a Rust reference port
//! of the pool-intern rule and property-verify the three invariants
//! against it. The compile-time canonicalization rule
//! (`commutative_needs_swap`) is covered directly by static_asserts
//! in `src/syntax/eml/kinds.cuh`; this file covers the pool-state
//! invariants that are inherently runtime.
//!
//! Correspondence with `src/flat_pool_machine.cuh:intern`:
//!   * both scan the pool linearly for an equal Node; return existing
//!     idx on hit (I1 idempotence),
//!   * both grow the pool by one entry on miss (I3 consistency),
//!   * commutative canonicalization happens in `intern_binary` before
//!     `intern` is called, using the same priority table.
//!
//! A C++ regression that removes dedupe would fail GPU search
//! end-to-end (pool overflow); this test guards the SPEC so the Rust
//! reference matches the C++ logic, making any future divergence
//! visible in a unit test rather than a search-time crash.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Node {
    disc: u8,
    c1: i8,
    c2: u8,
}

struct Pool {
    nodes: Vec<Node>,
    cap: usize,
    intern_cap: usize,
    overflowed: bool,
}

impl Pool {
    /// `cap` mirrors `POOL_SIZE` (128 in rewrite_kernel_config.cuh).
    /// `intern_cap` mirrors `INTERN_CAP` (32) — the per-disc quota.
    fn new(cap: usize, intern_cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(cap),
            cap,
            intern_cap,
            overflowed: false,
        }
    }

    /// Mirror of `backend::gpu::intern` in flat_pool_machine.cuh (lines
    /// 51-67). Per the C++: the scan counts how many nodes share the
    /// requested `disc` and rejects on either per-disc cap or total cap.
    fn intern(&mut self, disc: u8, c1: i8, c2: u8) -> Option<u8> {
        let target = Node { disc, c1, c2 };
        let mut disc_count = 0usize;
        for (i, n) in self.nodes.iter().enumerate() {
            if *n == target {
                return Some(i as u8);
            }
            if n.disc == disc {
                disc_count += 1;
            }
        }
        if disc_count >= self.intern_cap || self.nodes.len() >= self.cap {
            self.overflowed = true;
            return None;
        }
        let idx = self.nodes.len() as u8;
        self.nodes.push(target);
        Some(idx)
    }
}

/// Production constants from `rewrite_kernel_config.cuh`.
const POOL_SIZE: usize = 128;
const INTERN_CAP: usize = 32;

/// Priority table mirrors `syntax::eml::KindPriority`.
/// Kinds = <Undef, NegInf, PosInf, Var0, Var1, Rat, Exp, Ln, Recip, Sub, Add, Mul>.
const PRIORITY_OF_DISC: [u8; 12] = [0, 0, 0, 2, 2, 1, 3, 3, 3, 3, 3, 3];

fn commutative_needs_swap(a_disc: u8, a_idx: u8, b_disc: u8, b_idx: u8) -> bool {
    let a_pri = PRIORITY_OF_DISC[a_disc as usize];
    let b_pri = PRIORITY_OF_DISC[b_disc as usize];
    (a_pri > b_pri) || (a_pri == b_pri && a_idx > b_idx)
}

fn intern_binary_canon(pool: &mut Pool, op_disc: u8, c1: (u8, u8), c2: (u8, u8)) -> Option<u8> {
    // Canonicalize before intern.
    let (lhs, rhs) = if commutative_needs_swap(c1.0, c1.1, c2.0, c2.1) {
        (c2, c1)
    } else {
        (c1, c2)
    };
    pool.intern(op_disc, lhs.1 as i8, rhs.1)
}

// ---------- I1: Idempotence ----------
// Interning the same (disc, c1, c2) twice returns the same idx and does
// not grow the pool.

#[test]
fn i1_idempotence_unary() {
    let mut pool = Pool::new(POOL_SIZE, INTERN_CAP);
    let a = pool.intern(5, 7, 0).unwrap();
    let b = pool.intern(5, 7, 0).unwrap();
    assert_eq!(a, b, "I1: second intern must return same idx");
    assert_eq!(pool.nodes.len(), 1, "I1: pool must not grow on re-intern");
}

#[test]
fn i1_idempotence_binary() {
    let mut pool = Pool::new(POOL_SIZE, INTERN_CAP);
    // Seed a few leaf entries first.
    let leaf_a = pool.intern(5, 3, 0).unwrap();
    let leaf_b = pool.intern(5, 4, 0).unwrap();
    let size_after_leaves = pool.nodes.len();

    let x = pool.intern(11, leaf_a as i8, leaf_b).unwrap();
    let y = pool.intern(11, leaf_a as i8, leaf_b).unwrap();
    assert_eq!(x, y, "I1: binary re-intern must return same idx");
    assert_eq!(
        pool.nodes.len(),
        size_after_leaves + 1,
        "I1: binary re-intern must not grow pool"
    );
}

// ---------- I2: Commutative canonicalization ----------
// For a commutative Op, intern_binary_canon(Op, a, b) returns the same
// node as intern_binary_canon(Op, b, a).

#[test]
fn i2_commutative_swap_produces_same_node() {
    let mut pool = Pool::new(POOL_SIZE, INTERN_CAP);
    let a = pool.intern(5, 3, 0).unwrap();
    let b = pool.intern(5, 4, 0).unwrap();

    // Mul (disc 11) is commutative.
    let lhs = intern_binary_canon(&mut pool, 11, (5, a), (5, b)).unwrap();
    let rhs = intern_binary_canon(&mut pool, 11, (5, b), (5, a)).unwrap();
    assert_eq!(lhs, rhs, "I2: commutative intern must canonicalize");
}

#[test]
fn i2_commutative_cross_priority() {
    let mut pool = Pool::new(POOL_SIZE, INTERN_CAP);
    // Undef (disc 0) has priority 0; Var0 (disc 3) has priority 2.
    let u = pool.intern(0, 0, 0).unwrap();
    let v = pool.intern(3, 0, 0).unwrap();

    // Add (disc 10) is commutative. Undef must always land at position 0.
    let ab = intern_binary_canon(&mut pool, 10, (0, u), (3, v)).unwrap();
    let ba = intern_binary_canon(&mut pool, 10, (3, v), (0, u)).unwrap();
    assert_eq!(
        ab, ba,
        "I2: cross-priority swap must normalize both orderings"
    );
    // And verify the canonical form really has Undef at c1:
    let node = pool.nodes[ab as usize];
    assert_eq!(
        node.c1 as u8, u,
        "I2: lower-priority kind must be at position 0"
    );
}

// ---------- I3: Consistency ----------
// Two distinct (disc, c1, c2) triples produce distinct pool indices.
// The returned Expr's `disc` field matches the request's disc.

#[test]
fn i3_distinct_requests_distinct_idx() {
    let mut pool = Pool::new(POOL_SIZE, INTERN_CAP);
    let a = pool.intern(5, 1, 0).unwrap();
    let b = pool.intern(5, 2, 0).unwrap();
    let c = pool.intern(5, 3, 0).unwrap();
    assert_ne!(a, b);
    assert_ne!(b, c);
    assert_ne!(a, c);
    assert_eq!(pool.nodes.len(), 3);
}

#[test]
fn i3_overflow_on_pool_capacity() {
    // Small synthetic pool so the test doesn't need ≥POOL_SIZE unique
    // Nodes to trigger overflow. Per-disc cap is loose (8) so it doesn't
    // fire first.
    let mut pool = Pool::new(4, 8);
    for i in 0..4i8 {
        assert!(pool.intern(5, i, 0).is_some());
    }
    let r = pool.intern(5, 99, 0);
    assert!(r.is_none(), "I3: full pool must return None");
    assert!(pool.overflowed, "I3: full pool must set overflow flag");
}

#[test]
fn i3_overflow_on_per_disc_intern_cap() {
    // Mirror `flat_pool_machine.cuh:60`: even if POOL_SIZE has room,
    // hitting INTERN_CAP for a single disc rejects further inserts of
    // that disc. The Rust port originally omitted the per-disc counter;
    // this test was added after a review caught the gap.
    let mut pool = Pool::new(POOL_SIZE, INTERN_CAP);
    for i in 0..INTERN_CAP as i8 {
        assert!(
            pool.intern(5, i, 0).is_some(),
            "intern of disc=5 #{i} should succeed below INTERN_CAP"
        );
    }
    assert_eq!(pool.nodes.len(), INTERN_CAP);

    // One more disc=5 — must be rejected even though pool has room for
    // (POOL_SIZE - INTERN_CAP) more nodes of other discs.
    let r = pool.intern(5, INTERN_CAP as i8, 0);
    assert!(
        r.is_none(),
        "I3: INTERN_CAP exceeded for disc=5 must return None"
    );
    assert!(pool.overflowed, "I3: per-disc overflow must set flag");

    // A different disc must still be acceptable — per-disc quota
    // doesn't block unrelated discs.
    let mut pool = Pool::new(POOL_SIZE, INTERN_CAP);
    for i in 0..INTERN_CAP as i8 {
        pool.intern(5, i, 0).unwrap();
    }
    assert!(
        pool.intern(6, 0, 0).is_some(),
        "different disc not bounded by disc=5's cap"
    );
}

// ---------- Antisymmetry of commutative_needs_swap (mirrors
// the kinds.cuh static_asserts; duplicated here so a spec drift in
// the Rust port also surfaces).

#[test]
fn swap_antisymmetry() {
    let cases = [
        (11u8, 5u8, 5u8, 2u8), // Mul idx 5 vs Rat idx 2 (cross-priority)
        (3u8, 3u8, 4u8, 1u8),  // Var0 vs Var1 (same priority)
        (8u8, 7u8, 11u8, 3u8), // Recip idx 7 vs Mul idx 3 (same priority)
    ];
    for (ad, ai, bd, bi) in cases {
        let ab = commutative_needs_swap(ad, ai, bd, bi);
        let ba = commutative_needs_swap(bd, bi, ad, ai);
        assert_ne!(ab, ba, "antisymmetry for ({ad},{ai}) vs ({bd},{bi})");
    }
}

#[test]
fn swap_reflexive_same_pair() {
    // (disc, idx) pairs that are identical must not trigger swap.
    assert!(!commutative_needs_swap(5, 7, 5, 7));
    assert!(!commutative_needs_swap(3, 2, 3, 2));
}
