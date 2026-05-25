//! Narrowing class-change measurement at K=15 add.
//!
//! Pruned-SAT baseline (`k15_add_pruned_parallel.rs`): 11.37 s wall-clock
//! on the i9-13900K target.
//!
//! Goal: narrowing < 1.0 s (≥10× speedup). Anything < 5 s is already a
//! strong class-change signal.
//!
//! Pipeline:
//! 1. Warm `canon_size_class` (K ∈ {1, 3, 5, 7, 9, 11, 13}).
//! 2. Time `narrow(Add(Var0, Var1), 15)`.
//! 3. Verify the returned tree has size 15 and canonicalizes to the
//!    target Canon (matching the post-SAT verification in
//!    `k15_add_pruned_parallel.rs:107`).
//! 4. Report memo-table size — the key metric for whether narrowing's
//!    fan-out is contained (< 10^6 means the structural property held).

use std::time::Instant;

use sat_explore::k5::Canon;
use sat_explore::k15::canon_size_class;
use sat_explore::narrowing::{NarrowCtx, SyntacticTree};

#[test]
fn narrowing_k15_add_var0_var1() {
    let target = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));

    eprintln!("=== Narrowing class-change K=15 add ===");
    eprintln!("Target: {target:?}");
    eprintln!();

    // Warm the size_class — same call as the pruned-SAT baseline so the
    // wall-clocks are comparable (both pay the size_class build cost).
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
    let tree = ctx.narrow(&target, 15);
    let elapsed = start.elapsed();

    eprintln!("Wall-clock: {:?}", elapsed);
    eprintln!("Memo-table size: {}", ctx.memo.len());

    let tree = tree.expect("narrow returned None for Add(Var0, Var1) at K=15");

    eprintln!();
    eprintln!("Returned tree:");
    print_tree(&tree, 2);

    let canon = tree.canonicalize();
    let size = tree.size();
    eprintln!();
    eprintln!("Size verification: tree.size() = {size}, expected 15");
    eprintln!("Canon verification: tree.canonicalize() = {canon:?}");

    assert_eq!(size, 15, "narrow returned tree of wrong size");
    assert_eq!(
        canon, target,
        "narrow returned tree canonicalizing to wrong canon"
    );

    eprintln!();
    eprintln!("Baseline comparison:");
    eprintln!("  k15_add_pruned_parallel: 11.37 s (post-§13.11.18)");
    eprintln!("  narrowing (this test):   {:.3} s", elapsed.as_secs_f64());
    if elapsed.as_secs_f64() > 0.0 {
        eprintln!("  speedup: {:.0}x", 11.37 / elapsed.as_secs_f64());
    }
    eprintln!();

    // Acceptance: < 1.0 s = PROMOTE; < 5.0 s = TRACK; otherwise DROP.
    let secs = elapsed.as_secs_f64();
    let verdict = if secs < 1.0 {
        "PROMOTE"
    } else if secs < 5.0 {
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
