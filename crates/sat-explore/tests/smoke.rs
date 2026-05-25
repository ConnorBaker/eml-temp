#![cfg(feature = "sat")]
//! Toolchain smoke tests. If these pass, `rustsat-cadical` builds and
//! runs end-to-end on the host. The next step (round 6) is designing
//! an actual EML synthesis encoding; until then these tests are the
//! crate's only purpose.

use rustsat::types::TernaryVal;
use sat_explore::{smoke_test_unsat, smoke_test_xnor};

#[test]
fn xnor_finds_consistent_assignment() {
    let (x, y) = smoke_test_xnor().expect("solver call failed");
    // The formula is satisfied iff x == y. Both must be definite, and
    // they must agree.
    assert!(x != TernaryVal::DontCare, "x should be assigned");
    assert!(y != TernaryVal::DontCare, "y should be assigned");
    assert_eq!(x, y, "smoke test (x ∨ ¬y) ∧ (¬x ∨ y) requires x = y");
}

#[test]
fn contradiction_returns_unsat() {
    let was_unsat = smoke_test_unsat().expect("solver call failed");
    assert!(was_unsat, "x ∧ ¬x must be unsat");
}
