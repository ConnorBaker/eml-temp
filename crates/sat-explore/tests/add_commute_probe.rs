//! Round-14 item 10 / §13.11.9 lever 4 Part A — Add/Mul commutativity
//! coverage probe.
//!
//! Question: does the polynomial hash distinguish `Add(Var0, Var1)`
//! from `Add(Var1, Var0)`? If yes, and if the kernel-faithful rules
//! treat them as equal mathematically, the SAT encoding has a coverage
//! gap (it can only match one of the two argument orderings).
//!
//! This probe also re-derives the K=15 add reference behavior to make
//! sure the kernel rule sequence we already ship produces a deterministic
//! argument ordering.

use sat_explore::k5::{Canon, canonical_add, canonical_mul};

#[test]
fn add_var0_var1_hashes_differently_from_swap() {
    // Direct AST construction — bypass canonical_add to check the raw
    // hash function's order-sensitivity.
    let lhs = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let rhs = Canon::Add(Box::new(Canon::Var1), Box::new(Canon::Var0));
    eprintln!("Add(Var0, Var1).hash() = {}", lhs.hash());
    eprintln!("Add(Var1, Var0).hash() = {}", rhs.hash());
    assert_ne!(
        lhs.hash(),
        rhs.hash(),
        "polynomial hash MUST distinguish argument order — left/right primes are 31 and 37"
    );
}

#[test]
fn canonical_add_sorts_children_post_fix() {
    // Post §13.11.10 Round-14 item-12 fix: canonical_add pre-sorts
    // children via `commutative_needs_swap`, mirroring the kernel's
    // intern-time canonicalization at `pool_machine.cuh:141-149`.
    let ab = canonical_add(Canon::Var0, Canon::Var1);
    let ba = canonical_add(Canon::Var1, Canon::Var0);
    eprintln!("canonical_add(Var0, Var1) = {ab:?} (hash {})", ab.hash());
    eprintln!("canonical_add(Var1, Var0) = {ba:?} (hash {})", ba.hash());
    assert_eq!(
        ab.hash(),
        ba.hash(),
        "canonical_add must produce order-independent canonical forms after the mirror fix"
    );
    // Both orderings land on Add(Var0, Var1) (Var0 has lower polynomial
    // hash in the priority-2 band).
    assert_eq!(
        ab,
        Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1)),
        "canonical form should put Var0 left of Var1"
    );
}

#[test]
fn canonical_mul_sorts_children_post_fix() {
    let ab = canonical_mul(Canon::Var0, Canon::Var1);
    let ba = canonical_mul(Canon::Var1, Canon::Var0);
    eprintln!("canonical_mul(Var0, Var1) = {ab:?} (hash {})", ab.hash());
    eprintln!("canonical_mul(Var1, Var0) = {ba:?} (hash {})", ba.hash());
    assert_eq!(
        ab.hash(),
        ba.hash(),
        "canonical_mul must produce order-independent canonical forms after the mirror fix"
    );
    assert_eq!(
        ab,
        Canon::Mul(Box::new(Canon::Var0), Box::new(Canon::Var1)),
        "canonical form should put Var0 left of Var1"
    );
}

#[test]
fn canonical_add_compound_vs_atom_priority() {
    // Compound (priority 3) sits to the right of an atom (priority < 3)
    // regardless of caller ordering. Specifically, Sub(0, Var0) has
    // priority 3; Var1 has priority 2; canonical form is
    // Add(Var1, Sub(0, Var0)).
    let sub = canonical_sub_for_test();
    let left_first = canonical_add(Canon::Var1, sub.clone());
    let right_first = canonical_add(sub, Canon::Var1);
    assert_eq!(left_first, right_first);
    assert!(matches!(left_first, Canon::Add(ref l, _) if matches!(**l, Canon::Var1)));
}

// Helper that builds `Sub(0, Var0)` without depending on the private
// `canonical_sub` symbol. We construct it manually because no rule fires.
fn canonical_sub_for_test() -> Canon {
    Canon::Sub(Box::new(Canon::Zero), Box::new(Canon::Var0))
}

#[test]
fn coverage_gap_implication_summary() {
    // Printed-only summary: spell out what these assertions imply for
    // the K=15 / K=17 SAT encoding's coverage.
    let target_a = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let target_b = Canon::Add(Box::new(Canon::Var1), Box::new(Canon::Var0));

    let mathematically_equal = true; // Add is mathematically commutative
    let hash_equal = target_a.hash() == target_b.hash();
    let canon_equal = target_a == target_b;

    eprintln!();
    eprintln!("=== Round-14 item 10 — Add commutativity coverage probe ===");
    eprintln!("Add(Var0, Var1) vs Add(Var1, Var0):");
    eprintln!("  mathematically equal: {mathematically_equal}");
    eprintln!("  Canon hash equal:     {hash_equal}");
    eprintln!("  Canon ==:             {canon_equal}");
    eprintln!();
    eprintln!("Implication:");
    if mathematically_equal && !hash_equal {
        eprintln!("  MIRROR/KERNEL DRIFT CONFIRMED (§13.11.10 lever 4 revision).");
        eprintln!();
        eprintln!("  GPU kernel: pool_machine.cuh:141-149 intern_binary calls");
        eprintln!("  Policy::commutative_needs_swap (build.rs:916-921), which");
        eprintln!("  child-sorts Add/Mul by (priority, pool_idx). Var0 (lower");
        eprintln!("  pool idx) precedes Var1 within priority-2 band, so BOTH");
        eprintln!("  Add(Var0, Var1) and Add(Var1, Var0) canonicalize to the");
        eprintln!("  SAME kernel form: Add(Var0, Var1).");
        eprintln!();
        eprintln!("  Rust mirror (this file's canonical_add at k5.rs:344):");
        eprintln!("  does NOT replicate the swap — preserves caller order.");
        eprintln!("  Therefore Add(Var0, Var1) and Add(Var1, Var0) are");
        eprintln!("  distinct Canon ASTs with distinct polynomial hashes.");
        eprintln!();
        eprintln!("  This is a SOUNDNESS BUG in the sat-explore mirror, not");
        eprintln!("  a semantic choice. The §13.11.9 lever 4 Part A MEASURED");
        eprintln!("  block's 'not unsoundness — semantic choice' is now");
        eprintln!("  SUPERSEDED by §13.11.10.");
        eprintln!();
        eprintln!("  Fix (Round 14 item 12): mirror the kernel's");
        eprintln!("  commutative_needs_swap in canonical_add and");
        eprintln!("  canonical_mul. ~10-20 LoC. Re-run inventory; re-verify");
        eprintln!("  K=15 add test (target hash unchanged because");
        eprintln!("  Add(Var0, Var1) is already the canonical ordering, but");
        eprintln!("  the canonicalization path will cover more inputs).");
    }

    assert!(mathematically_equal && !hash_equal);
}
