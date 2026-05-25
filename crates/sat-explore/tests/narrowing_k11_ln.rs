//! Narrowing class-change at K=11 Ln (3-rule fan-in stress test).
//!
//! Companion to `tests/narrowing_k15_add.rs`. Where K=15 add and K=17 Mul
//! exercise unique-rule narrowing paths, Ln-at-root has THREE source rules
//! (default Sub collapse, SubZeroLn, SubLnLn). The current `narrow_split_canon`
//! disambiguates by inspecting the Ln argument: `Ln(Recip(_))` or
//! `Ln(Mul(_, _))` falls through to `None`, but other Ln args take the
//! unique default-Sub-collapse path.
//!
//! ## Target
//!
//! `Ln(Var0)` is K-minimal at K=7. We test it at K=11 (4 EML nodes above
//! K-minimal). The narrowing decomposition is
//! `narrow(Ln(Var0), 11) → narrow(NegInf, 1) × narrow(Var0, 9)`.
//!
//! `narrow(Var0, 9)` is non-K-minimal (Var0 is K=1-minimal) but valid:
//! K=9 syntactic trees can canonicalize back to `Var0` via collapse chains.
//! It hits `enumerate_for_canon` (K=9 ≤ ENUM_THRESHOLD=9) which scans
//! 14 × 4^5 = 14,336 trees.
//!
//! ## Why K=11 Ln matters
//!
//! Ln-at-root is the only non-Sub-rooted target where the static rule
//! fan-in is > 1. If the structural-disambiguation hack in
//! `narrow_split_canon` (matching on the Ln argument) holds empirically,
//! then narrowing should be fast even at K=11. If it doesn't — if the
//! disambiguation is unsound and the K=9 enumeration burns a long time
//! looking for a non-existent K-minimal sub-form — that's a real
//! generalization defect to report.
//!
//! ## Baseline
//!
//! No published Ln-target SAT baseline exists. The closest peer is K=11
//! Sub (`tests/k11_sub.rs`); pruned-SAT for K=11 Sub finishes in ~0.9 s on
//! the i9-13900K target. Acceptance: narrowing < 0.09 s = 10× of that
//! anchor.

use std::time::Instant;

use sat_explore::k5::Canon;
use sat_explore::k15::canon_size_class;
use sat_explore::narrowing::{NarrowCtx, SyntacticTree};

#[test]
fn narrowing_k11_ln_var0() {
    let target = Canon::Ln(Box::new(Canon::Var0));

    eprintln!("=== Narrowing class-change K=11 Ln ===");
    eprintln!("Target: {target:?}");
    eprintln!();

    // K=11 Ln narrows to (NegInf, 1) × (Var0, 9). Both sub-targets fall
    // within the K≤13 size_class, so the cheaper canon_size_class()
    // suffices (no K=15 build needed).
    let t_warm = Instant::now();
    let size_class = canon_size_class();
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "canon_size_class first-build: {warm_ms:.0} ms, {} distinct canons",
        size_class.len()
    );
    eprintln!();

    let start = Instant::now();
    let mut ctx = NarrowCtx::new(size_class);
    let tree = ctx.narrow(&target, 11);
    let elapsed = start.elapsed();

    eprintln!("Wall-clock: {:?}", elapsed);
    eprintln!("Memo-table size: {}", ctx.memo.len());

    let tree = tree.expect("narrow returned None for Ln(Var0) at K=11");

    eprintln!();
    eprintln!("Returned tree:");
    print_tree(&tree, 2);

    let canon = tree.canonicalize();
    let size = tree.size();
    eprintln!();
    eprintln!("Size verification: tree.size() = {size}, expected 11");
    eprintln!("Canon verification: tree.canonicalize() = {canon:?}");

    assert_eq!(size, 11, "narrow returned tree of wrong size");
    assert_eq!(
        canon, target,
        "narrow returned tree canonicalizing to wrong canon"
    );

    eprintln!();
    eprintln!("Baseline comparison:");
    eprintln!("  k11_sub pruned-SAT anchor: ~0.9 s");
    eprintln!(
        "  narrowing (this test):     {:.6} s",
        elapsed.as_secs_f64()
    );
    if elapsed.as_secs_f64() > 0.0 {
        eprintln!(
            "  speedup vs Sub anchor:     {:.0}x",
            0.9 / elapsed.as_secs_f64()
        );
    }
    eprintln!();

    // Acceptance: < 0.09 s = PROMOTE (10× of Sub anchor),
    // < 0.9 s = TRACK, > 0.9 s = DROP.
    let secs = elapsed.as_secs_f64();
    let verdict = if secs < 0.09 {
        "PROMOTE"
    } else if secs < 0.9 {
        "TRACK"
    } else {
        "DROP"
    };
    eprintln!("Verdict: {verdict}");
}

fn print_tree(t: &SyntacticTree, indent: usize) {
    let pad = " ".repeat(indent);
    match t {
        SyntacticTree::Leaf(l) => eprintln!("{pad}Leaf({l:?})"),
        SyntacticTree::Eml(l, r) => {
            eprintln!("{pad}Eml(");
            print_tree(l, indent + 2);
            print_tree(r, indent + 2);
            eprintln!("{pad})");
        }
    }
}
