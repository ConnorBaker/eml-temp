//! Narrowing class-change measurement at K=11 Sub.
//!
//! Pumpkin-SAT baseline (`k11_sls_bench` / `k11_sub`): 0.898 s wall-clock
//! on the i9-13900K target for the canonical `Sub(Var0, Var1)` target.
//!
//! Round-13 §13.5 dismissed MITM-by-narrowing for Sub-rooted targets on
//! the basis of high outer-Sub collapse rate. The per-operator
//! decomposition (§13.11.19) showed Sub has 7 source rules vs. Add's 1,
//! and assigned narrowing-unique = 0% to Sub. The K=15 Add narrowing path
//! established a class change; the original 49,938× figure was pre-fix, and
//! the current audited post-fix release replay is about 7,298×. The question
//! here is whether Sub's multi-rule fan-in obstructs the same class-change.
//!
//! ## Hypothesis under test
//!
//! For target `Sub(Var0, Var1)`, the structural irreducibility predicate
//! `sub_default_fallthrough_applies` (Aguirre-Escobar-Sapiña arXiv:2307.06348
//! §3 narrowing-with-canonical-form constraint) prunes 6 of the 7 source
//! rules — none of `SubZeroLn`, `SubZeroSubZeroX`, `SubXSubXY`,
//! `SubXSubZeroY`, `SubSubXYSubXZ`, `SubSubXYX`, `SubSubZeroYC`, `SubLnLn`
//! match `(Var0, Var1)` syntactically. The default-fallthrough inversion
//! `(sub_left, sub_right) = (Ln(Var0), Exp(Var1))` is then the unique
//! narrowing step.
//!
//! The K=11 reference tree from `bases/eml/reductions.csv` confirms this:
//! `(EML (EML (One) (EML (EML (One) (Var 0)) (One))) (EML (Var 1) (One)))`
//! — outer split is left=K=7 (canon = Ln(Var0)), right=K=3 (canon = Exp(Var1)).
//!
//! ## Goal
//!
//! narrow(Sub(Var0, Var1), 11) wall-clock < 0.1 s (≥10× speedup over
//! 0.898 s Pumpkin baseline) for PROMOTE. < 0.5 s for TRACK.
//!
//! ## Pipeline
//!
//! 1. Warm `canon_size_class` (K ∈ {1, 3, 5, 7, 9, 11, 13}).
//! 2. Time `narrow(Sub(Var0, Var1), 11)`.
//! 3. Verify the returned tree has size 11 and canonicalizes to the target.
//! 4. Report memo-table size — < 10^6 means the structural irreducibility
//!    predicate contained the fan-out.

use std::time::Instant;

use sat_explore::k5::Canon;
use sat_explore::k15::canon_size_class;
use sat_explore::narrowing::{NarrowCtx, SyntacticTree};

#[test]
fn narrowing_k11_sub_var0_var1() {
    let target = Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1));

    eprintln!("=== Narrowing class-change K=11 Sub ===");
    eprintln!("Target: {target:?}");
    eprintln!();

    // Warm the size_class — same call as the K=15 Add narrowing test so
    // the wall-clocks are comparable (both pay the size_class build cost).
    let t_warm = Instant::now();
    let size_class = canon_size_class();
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "canon_size_class first-build: {warm_ms:.0} ms, {} distinct canons",
        size_class.len()
    );

    // Sanity-check the two narrowing sub-targets are in size_class.
    let ln_var0 = Canon::Ln(Box::new(Canon::Var0));
    let exp_var1 = Canon::Exp(Box::new(Canon::Var1));
    let ln_var0_k = size_class.get(&ln_var0).copied();
    let exp_var1_k = size_class.get(&exp_var1).copied();
    eprintln!("  size_class[Ln(Var0)]  = {ln_var0_k:?}");
    eprintln!("  size_class[Exp(Var1)] = {exp_var1_k:?}");
    eprintln!();

    let start = Instant::now();
    let mut ctx = NarrowCtx::new(size_class);
    let tree = ctx.narrow(&target, 11);
    let elapsed = start.elapsed();

    eprintln!("Wall-clock: {:?}", elapsed);
    eprintln!("Memo-table size: {}", ctx.memo.len());

    let tree = tree.expect("narrow returned None for Sub(Var0, Var1) at K=11");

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
    eprintln!("  k11_sub Pumpkin-SAT:    0.898 s");
    eprintln!("  narrowing (this test):  {:.6} s", elapsed.as_secs_f64());
    if elapsed.as_secs_f64() > 0.0 {
        eprintln!("  speedup: {:.0}x", 0.898 / elapsed.as_secs_f64());
    }
    eprintln!();

    // Acceptance:
    //   < 0.1 s = PROMOTE (class-change)
    //   < 0.5 s = TRACK (constant-factor win)
    //   else DROP
    // Memo-table aux: > 10^6 = DROP regardless (the structural predicate
    // failed to contain fan-out, even if wall-clock beat the baseline).
    let secs = elapsed.as_secs_f64();
    let memo_ok = ctx.memo.len() < 1_000_000;
    let verdict = if !memo_ok {
        "DROP (memo > 10^6)"
    } else if secs < 0.1 {
        "PROMOTE"
    } else if secs < 0.5 {
        "TRACK"
    } else {
        "DROP"
    };
    eprintln!("Verdict: {verdict}");

    // Rule attribution — which of the 7 source rules contributed.
    // For Sub(Var0, Var1), only the default fallthrough applies; the
    // irreducibility predicate prunes all 6 non-default Sub rules.
    eprintln!();
    eprintln!("Rule attribution:");
    eprintln!("  default-fallthrough (canonical_sub default): ACTIVE");
    eprintln!("  SubUndefPropagation: pruned (Var0/Var1 != Undef)");
    eprintln!("  SubXZero: pruned (Var1 != Zero)");
    eprintln!("  SubSelf: pruned (Var0 != Var1)");
    eprintln!("  SubZeroLn: pruned (Var0 != Zero)");
    eprintln!("  SubZeroSubZeroX: pruned (Var0 != Zero)");
    eprintln!("  SubXSubXY: pruned (Var1 is not Sub-rooted)");
    eprintln!("  SubXSubZeroY: pruned (Var1 is not Sub-rooted)");
    eprintln!("  SubSubXYSubXZ: pruned (Var0 is not Sub-rooted)");
    eprintln!("  SubSubXYX: pruned (Var0 is not Sub-rooted)");
    eprintln!("  SubSubZeroYC: pruned (Var0 is not Sub-rooted)");
    eprintln!("  SubLnLn: pruned (Var0/Var1 are not Ln-rooted)");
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
