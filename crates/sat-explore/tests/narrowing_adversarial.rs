//! Adversarial stress test for the narrowing class-change prototype.
//!
//! Companion to `narrowing_k11_sub.rs`, `narrowing_k11_ln.rs`,
//! `narrowing_k15_add.rs`, `narrowing_k17_mul.rs`. Those tests measure
//! one canonical target each. This file runs `narrow()` against a
//! diverse adversarial battery and compares to brute-force enumeration
//! ground truth, looking for SOUNDNESS bugs (narrow returns Some(tree)
//! where tree.canonicalize() != target), COMPLETENESS bugs (narrow
//! returns None where a tree provably exists), and performance blowups
//! (memo > 10^5 entries, wall-clock > 1 s at K ≤ 11).
//!
//! ## Adversarial categories
//!
//! 1. Deeply nested Sub — challenges the "Sub-rooted is 0% narrowing-
//!    unique" assumption from round-13 §13.5. The K=11 Sub(Var0,Var1)
//!    test passed via the structural irreducibility predicate; this
//!    pushes on Sub(Sub(...),Sub(...)) where the predicate may not prune.
//! 2. Repeated leaves (non-linearity stress) — SubSelf, MulInverseCancel,
//!    and AddInverse might collapse these in unexpected ways.
//! 3. Nested Add/Mul (AC stress) — same canonical form, different
//!    syntactic representations.
//! 4. Mixed-operator targets — verifies cross-operator narrowing.
//! 5. Edge cases at K-boundaries — narrow at k_min-2, k_min, k_min+2.
//! 6. Sub-rooted with non-trivial arguments — where
//!    `sub_default_fallthrough_applies` may NOT prune.
//! 7. Targets that should fall through to enumeration (K≤9 base cases).
//!
//! ## Ground truth
//!
//! For every target we also run a brute-force enumeration over all
//! syntactic trees at K (and any K' < K via the size_class). If brute
//! finds a tree, narrow must too. If narrow finds a tree, the tree
//! must canonicalize back to the target. K-min comes from size_class.
//!
//! Brute-force is capped at K ≤ 11 (K=13 takes ~10 s per target, and
//! we want to run ~30 targets). For higher-K cases we rely on size_class.

use std::collections::HashMap;
use std::time::Instant;

use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{CATALAN, build_tree_from_id};
use sat_explore::k15::canon_size_class;
use sat_explore::narrowing::{NarrowCtx, SyntacticTree};

// --- Brute-force ground truth ----------------------------------------------

/// Brute-force scan all syntactic trees of size K. Returns Some(tree) if any
/// canonicalizes to `target`. None otherwise. Caller must ensure K ≤ 11 to
/// keep wall-clock bounded.
fn brute_force_find(target: &Canon, k_max: usize) -> Option<SyntacticTree> {
    if k_max == 1 {
        let leaf = match target {
            Canon::One => Some(LeafKind::One),
            Canon::Var0 => Some(LeafKind::Var0),
            Canon::Var1 => Some(LeafKind::Var1),
            Canon::NegInf => Some(LeafKind::NegInf),
            _ => None,
        };
        return leaf.map(SyntacticTree::Leaf);
    }
    if k_max % 2 == 0 {
        return None;
    }
    let internal = (k_max - 1) / 2;
    if internal >= CATALAN.len() {
        return None;
    }
    let shapes = CATALAN[internal];
    let leaves_n = internal + 1;
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    let alpha_len = alpha.len();
    let combos = alpha_len.pow(leaves_n as u32);
    let mut leaf_seq = vec![LeafKind::One; leaves_n];
    for s_idx in 0..shapes {
        for counter in 0..combos {
            let mut t = counter;
            for pos in 0..leaves_n {
                leaf_seq[pos] = alpha[t % alpha_len];
                t /= alpha_len;
            }
            let (canon, rest) = build_tree_from_id(internal, s_idx, &leaf_seq);
            debug_assert!(rest.is_empty());
            if &canon == target {
                let (tree, rest2) = build_syntactic_tree(internal, s_idx, &leaf_seq);
                debug_assert!(rest2.is_empty());
                return Some(tree);
            }
        }
    }
    None
}

/// Build a SyntacticTree of a given (internal count, shape ID) from a flat
/// slice of leaves. Mirror of the private `build_syntactic` in
/// `narrowing.rs`. Kept duplicated here to avoid exposing the internal.
fn build_syntactic_tree<'a>(
    internal: usize,
    shape_id: usize,
    leaves: &'a [LeafKind],
) -> (SyntacticTree, &'a [LeafKind]) {
    if internal == 0 {
        return (SyntacticTree::Leaf(leaves[0]), &leaves[1..]);
    }
    let mut id = shape_id;
    for left_internal in 0..internal {
        let right_internal = internal - 1 - left_internal;
        let left_count = CATALAN[left_internal];
        let right_count = CATALAN[right_internal];
        let block = left_count * right_count;
        if id < block {
            let left_sub_id = id / right_count;
            let right_sub_id = id % right_count;
            let (left_tree, rest) = build_syntactic_tree(left_internal, left_sub_id, leaves);
            let (right_tree, rest2) = build_syntactic_tree(right_internal, right_sub_id, rest);
            return (
                SyntacticTree::Eml(Box::new(left_tree), Box::new(right_tree)),
                rest2,
            );
        }
        id -= block;
    }
    panic!("shape_id {shape_id} out of range for internal={internal}");
}

// --- Per-target measurement ------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Success,       // narrow == brute (both Some or both None)
    Soundness,     // narrow returned Some but tree.canonicalize() != target
    Completeness,  // brute found but narrow returned None
    FalsePositive, // narrow found but brute didn't — non-K-minimal answer (OK iff verified)
    PerfBlowup,    // memo > 10^5 or wall-clock > 1 s at K ≤ 11
    SizeMismatch,  // narrow returned tree of wrong size
}

#[derive(Debug)]
struct Measurement {
    label: String,
    target: Canon,
    k_test: usize,
    narrow_some: bool,
    narrow_size: Option<usize>,
    brute_some: bool,
    elapsed_us: u128,
    memo_size: usize,
    verdict: Verdict,
    detail: String,
}

fn run_one(
    label: &str,
    target: Canon,
    k_test: usize,
    size_class: &HashMap<Canon, usize>,
    brute_check: bool,
) -> Measurement {
    let mut ctx = NarrowCtx::new(size_class);
    let start = Instant::now();
    let tree = ctx.narrow(&target, k_test);
    let elapsed = start.elapsed();

    let memo_size = ctx.memo.len();
    let elapsed_us = elapsed.as_micros();

    let narrow_some = tree.is_some();
    let narrow_size = tree.as_ref().map(|t| t.size());

    // Verify the narrow result if Some.
    let mut soundness_violation: Option<String> = None;
    let mut size_violation: Option<String> = None;
    if let Some(t) = &tree {
        let got = t.canonicalize();
        if got != target {
            soundness_violation = Some(format!(
                "tree canonicalizes to {got:?} but target was {target:?}"
            ));
        }
        if t.size() != k_test {
            size_violation = Some(format!("tree size {} but expected {}", t.size(), k_test));
        }
    }

    // Optionally cross-check with brute-force (only at K ≤ 11 for tractability).
    let mut brute_some = false;
    let mut detail = String::new();
    if brute_check && k_test <= 11 {
        let brute = brute_force_find(&target, k_test);
        brute_some = brute.is_some();
        if brute_some && !narrow_some {
            // Completeness violation. Show brute's witness.
            if let Some(ref bt) = brute {
                detail = format!("brute found tree size={}", bt.size());
            }
        }
        if !brute_some && narrow_some {
            detail = "narrow found tree but brute didn't — false positive".to_string();
        }
    }

    let verdict = if let Some(msg) = soundness_violation {
        detail = msg;
        Verdict::Soundness
    } else if let Some(msg) = size_violation {
        detail = msg;
        Verdict::SizeMismatch
    } else if k_test <= 11 && memo_size > 100_000 {
        detail = format!("memo size {memo_size} exceeded 10^5 cap at K≤11");
        Verdict::PerfBlowup
    } else if k_test <= 11 && elapsed_us > 1_000_000 {
        detail = format!("wall-clock {elapsed_us} µs exceeded 1 s at K≤11");
        Verdict::PerfBlowup
    } else if k_test == 13 && memo_size > 1_000_000 {
        detail = format!("memo size {memo_size} exceeded 10^6 cap at K=13");
        Verdict::PerfBlowup
    } else if k_test == 13 && elapsed_us > 5_000_000 {
        detail = format!("wall-clock {elapsed_us} µs exceeded 5 s at K=13");
        Verdict::PerfBlowup
    } else if brute_check && k_test <= 11 {
        if brute_some && !narrow_some {
            Verdict::Completeness
        } else if !brute_some && narrow_some {
            // OK: narrow returned a valid non-minimal tree. Verify the size mark.
            Verdict::FalsePositive
        } else {
            Verdict::Success
        }
    } else {
        Verdict::Success
    };

    Measurement {
        label: label.to_string(),
        target,
        k_test,
        narrow_some,
        narrow_size,
        brute_some,
        elapsed_us,
        memo_size,
        verdict,
        detail,
    }
}

fn k_min_from_size_class(target: &Canon, size_class: &HashMap<Canon, usize>) -> Option<usize> {
    size_class.get(target).copied()
}

// --- Canon constructors (concision) ----------------------------------------

fn v0() -> Canon {
    Canon::Var0
}
fn v1() -> Canon {
    Canon::Var1
}

fn sub(a: Canon, b: Canon) -> Canon {
    Canon::Sub(Box::new(a), Box::new(b))
}
fn add_canon(a: Canon, b: Canon) -> Canon {
    Canon::Add(Box::new(a), Box::new(b))
}
fn mul_canon(a: Canon, b: Canon) -> Canon {
    Canon::Mul(Box::new(a), Box::new(b))
}
fn ln(a: Canon) -> Canon {
    Canon::Ln(Box::new(a))
}
fn exp(a: Canon) -> Canon {
    Canon::Exp(Box::new(a))
}
fn recip(a: Canon) -> Canon {
    Canon::Recip(Box::new(a))
}

// --- Test driver -----------------------------------------------------------

#[test]
fn narrowing_adversarial_battery() {
    eprintln!("=== Adversarial narrowing battery ===");
    eprintln!();

    let t_warm = Instant::now();
    let size_class = canon_size_class();
    let warm_s = t_warm.elapsed().as_secs_f64();
    eprintln!(
        "canon_size_class build: {warm_s:.2} s, {} distinct canons",
        size_class.len()
    );
    eprintln!();

    // Quickly compute the smallest K at which each interesting canon is
    // reachable. Targets with K-min > 13 are not present in canon_size_class
    // (which only enumerates K≤13).

    let mut measurements: Vec<Measurement> = Vec::new();

    // --- Category 1: Deeply nested Sub ----
    // Round-13 §13.5 said Sub-rooted = 0% narrowing-unique. The K=11 Sub
    // test passes because the *irreducibility predicate*
    // `sub_default_fallthrough_applies` filters out all 6 non-default rules
    // for Sub(Var0, Var1). DEEPER Sub trees might have inner shapes that the
    // predicate cannot soundly invert.
    {
        // Sub(Sub(Var0, Var1), Sub(Var1, Var0)) — both sides Sub-rooted but
        // not equal, not sharing left, not Sub(0,_). The default predicate
        // SHOULD allow narrowing here.
        let t = sub(sub(v0(), v1()), sub(v1(), v0()));
        // K-min — try various K
        for &k_test in &[7usize, 9, 11] {
            measurements.push(run_one(
                &format!("Sub(Sub(V0,V1),Sub(V1,V0))@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }
    {
        // Sub(Sub(Sub(Var0, Var1), Var0), Var1) — depth-3 left chain.
        let t = sub(sub(sub(v0(), v1()), v0()), v1());
        for &k_test in &[9usize, 11] {
            measurements.push(run_one(
                &format!("Sub(Sub(Sub(V0,V1),V0),V1)@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }
    {
        // Sub(Var0, Sub(Var1, Var0)) — pattern that does NOT match
        // SubXSubXY (because bl=Var1 ≠ a=Var0), nor SubXSubZeroY (bl≠Zero),
        // so default should apply.
        let t = sub(v0(), sub(v1(), v0()));
        for &k_test in &[7usize, 9, 11] {
            measurements.push(run_one(
                &format!("Sub(V0,Sub(V1,V0))@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }

    // --- Category 2: Repeated leaves (non-linearity stress) ----
    {
        // Add(Var0, Var0). Canonically: same as 2*Var0, but in the
        // SAT-explore Canon vocabulary there's no constant other than 1,
        // Zero, NegInf. So Add(Var0, Var0) stays as a literal Add node.
        let t = add_canon(v0(), v0());
        for &k_test in &[7usize, 9, 11] {
            measurements.push(run_one(
                &format!("Add(V0,V0)@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }
    {
        // Sub(Var0, Var0) → Zero by SubSelf. The canonical form is Zero,
        // which is multi-rule sourced. Narrow should return None for Zero
        // at K>=3 (no narrowing-unique structural inverse).
        let target_zero = Canon::Zero;
        for &k_test in &[3usize, 5, 7, 9, 11] {
            measurements.push(run_one(
                &format!("Zero@K{k_test}"),
                target_zero.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }
    {
        // Mul(Var0, Var0). Pure quadratic — no kernel rule collapses it.
        let t = mul_canon(v0(), v0());
        for &k_test in &[9usize, 11] {
            measurements.push(run_one(
                &format!("Mul(V0,V0)@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }

    // --- Category 3: Nested Add/Mul (AC stress) ----
    {
        // Add(Add(Var0, Var1), Var0). Canon-level: depends on AC sorting
        // and AddInverse non-match. Should canonicalize to Add(Add(V0,V1),V0)
        // or Add(V0, Add(V0,V1)) — order determined by canon_priority + hash.
        // Build it canonically to ensure narrow gets the same target Canon.
        let inner = add_canon(v0(), v1());
        let t = add_canon(inner, v0());
        for &k_test in &[7usize, 9, 11] {
            measurements.push(run_one(
                &format!("Add(Add(V0,V1),V0)@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }
    {
        // Mul(Var0, Mul(Var0, Var1)).
        let inner = mul_canon(v0(), v1());
        let t = mul_canon(v0(), inner);
        for &k_test in &[9usize, 11] {
            measurements.push(run_one(
                &format!("Mul(V0,Mul(V0,V1))@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }

    // --- Category 4: Mixed-operator targets ----
    {
        // Recip(Add(Var0, Var1))
        let t = recip(add_canon(v0(), v1()));
        for &k_test in &[9usize, 11] {
            measurements.push(run_one(
                &format!("Recip(Add(V0,V1))@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }
    {
        // Ln(Mul(Var0, Var1)) — exercises SubLnLn-inverse path (B).
        let t = ln(mul_canon(v0(), v1()));
        for &k_test in &[9usize, 11] {
            measurements.push(run_one(
                &format!("Ln(Mul(V0,V1))@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }
    {
        // Exp(Add(Var0, Var1))
        let t = exp(add_canon(v0(), v1()));
        for &k_test in &[9usize, 11] {
            measurements.push(run_one(
                &format!("Exp(Add(V0,V1))@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }

    // --- Category 5: Edge cases at K-boundaries ----
    // For each target, find k_min via size_class and test at k_min-2 (should
    // return None), k_min (should succeed), k_min+2 (might succeed with
    // non-minimal tree).
    let boundary_targets: Vec<(&str, Canon)> = vec![
        ("Exp(V0)", exp(v0())),
        ("Ln(V0)", ln(v0())),
        ("Recip(V0)", recip(v0())),
        ("Sub(V0,V1)", sub(v0(), v1())),
        ("Add(V0,V1)", add_canon(v0(), v1())),
    ];
    for (name, t) in &boundary_targets {
        let k_min_opt = k_min_from_size_class(t, size_class);
        let Some(k_min) = k_min_opt else {
            eprintln!("[boundary] {name}: NOT in size_class — skipping");
            continue;
        };
        if k_min >= 3 {
            measurements.push(run_one(
                &format!("{name}@k_min-2={}", k_min - 2),
                t.clone(),
                k_min - 2,
                size_class,
                true,
            ));
        }
        measurements.push(run_one(
            &format!("{name}@k_min={k_min}"),
            t.clone(),
            k_min,
            size_class,
            true,
        ));
        if k_min + 2 <= 11 {
            measurements.push(run_one(
                &format!("{name}@k_min+2={}", k_min + 2),
                t.clone(),
                k_min + 2,
                size_class,
                true,
            ));
        }
    }

    // --- Category 6: Sub-rooted with non-trivial arguments ----
    {
        // Sub(Sub(Var0, Var1), Var0) — a=Sub(V0,V1), b=V0. Check SubSubXYX
        // (Sub(Sub(x,y), x) → Sub(0,y)): bl=V0, b=V0 → fires! So this canon
        // form CANNOT be produced by a default-fallthrough; canonical_sub
        // would have fired SubSubXYX. The predicate should return false.
        // Hence the target Sub(Sub(V0,V1), V0) is not a true canonical form;
        // let's check what build_canon does with that target. Skip and use
        // a more honest test:
        let t = sub(sub(v0(), v1()), v0());
        // Verify this is actually what the kernel emits (it may collapse).
        eprintln!("[debug] Sub(Sub(V0,V1),V0) form check:");
        eprintln!("  raw target: {t:?}");
        for &k_test in &[7usize, 9, 11] {
            measurements.push(run_one(
                &format!("Sub(Sub(V0,V1),V0)@K{k_test} [collapsed]"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }
    {
        // Sub(Ln(Var0), Ln(Var1)) — both Ln-rooted. SubLnLn fires (→ Ln(Mul)).
        // So the literal Sub(Ln, Ln) target is unreachable as a Canon —
        // narrow should return None.
        let t = sub(ln(v0()), ln(v1()));
        for &k_test in &[9usize, 11] {
            measurements.push(run_one(
                &format!("Sub(Ln(V0),Ln(V1))@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }
    {
        // Sub(Var0, Ln(Var1)) — predicate: SubZeroLn needs a=Zero (no, a=Var0).
        // SubXSubXY needs b=Sub(...) (no, b=Ln). So default predicate
        // returns true (no specialized rule fires). Narrow should succeed
        // when reachable.
        let t = sub(v0(), ln(v1()));
        for &k_test in &[9usize, 11] {
            measurements.push(run_one(
                &format!("Sub(V0,Ln(V1))@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }
    {
        // Sub(Exp(Var0), Var1) — symmetric.
        let t = sub(exp(v0()), v1());
        for &k_test in &[7usize, 9, 11] {
            measurements.push(run_one(
                &format!("Sub(Exp(V0),V1)@K{k_test}"),
                t.clone(),
                k_test,
                size_class,
                true,
            ));
        }
    }

    // --- Category 6b: REAL canonical forms with deep-Sub root from size_class ----
    // Round 1 of this battery showed all hand-crafted deep-Sub targets were
    // not in size_class (so they hit the fast-fail), making the test cheap
    // but uninformative for the structural narrowing path. Pull real Sub-
    // rooted canons FROM size_class to ensure the fast-fail doesn't short-
    // circuit. These are guaranteed-reachable.
    {
        // Collect Sub-rooted canons at each K and sample 10.
        for &k in &[9usize, 11] {
            let mut sub_rooted: Vec<&Canon> = size_class
                .iter()
                .filter(|&(_, &k_min)| k_min == k)
                .filter(|(c, _)| matches!(c, Canon::Sub(_, _)))
                .map(|(c, _)| c)
                .collect();
            sub_rooted.sort_by_key(|c| format!("{c:?}"));
            // Pick 5 distinct shapes — first, last, and three from middle.
            let n = sub_rooted.len();
            if n == 0 {
                continue;
            }
            let pick_idxs: Vec<usize> = if n <= 5 {
                (0..n).collect()
            } else {
                vec![0, n / 4, n / 2, 3 * n / 4, n - 1]
            };
            for &idx in &pick_idxs {
                let t = sub_rooted[idx].clone();
                let label = format!("[size_class Sub@K{k}] idx={idx}/{n}");
                measurements.push(run_one(&label, t, k, size_class, true));
            }
        }
    }

    // --- Category 6c: Real Add/Mul/Recip-rooted canons from size_class ----
    // Same as 6b but for non-Sub roots — verifies narrow handles all the
    // shapes the kernel emits at each K, not just the hand-picked ones.
    for &k in &[9usize, 11] {
        for root_tag in &["Add", "Mul", "Recip", "Ln", "Exp"] {
            let mut canons: Vec<&Canon> = size_class
                .iter()
                .filter(|&(_, &kmin)| kmin == k)
                .filter(|(c, _)| match (*root_tag, c) {
                    ("Add", Canon::Add(_, _)) => true,
                    ("Mul", Canon::Mul(_, _)) => true,
                    ("Recip", Canon::Recip(_)) => true,
                    ("Ln", Canon::Ln(_)) => true,
                    ("Exp", Canon::Exp(_)) => true,
                    _ => false,
                })
                .map(|(c, _)| c)
                .collect();
            canons.sort_by_key(|c| format!("{c:?}"));
            let n = canons.len();
            if n == 0 {
                continue;
            }
            let pick_idxs: Vec<usize> = if n <= 5 {
                (0..n).collect()
            } else {
                vec![0, n / 4, n / 2, 3 * n / 4, n - 1]
            };
            for &idx in &pick_idxs {
                let t = canons[idx].clone();
                let label = format!("[size_class {root_tag}@K{k}] idx={idx}/{n}");
                measurements.push(run_one(&label, t, k, size_class, true));
            }
        }
    }

    // --- Category 7: Enumeration fallback path ----
    // K=3, K=5, K=7 targets — narrow should hit enumerate_for_canon
    // directly (k_max ≤ ENUM_THRESHOLD=9). Verify it returns the right
    // answer for non-trivial canons.
    {
        let targets: Vec<(&str, Canon)> = vec![
            ("Exp(V0)@K3", exp(v0())),
            ("Sub(V0,V1)@K3", sub(v0(), v1())), // K-min=11, K=3 None
            ("Ln(V0)@K7", ln(v0())),
            ("Recip(V0)@K5", recip(v0())),
        ];
        for (name, t) in targets {
            // Extract the K from the name suffix.
            let k_test: usize = name.split('K').last().unwrap().parse().unwrap();
            let label = format!("[enum] {name}");
            measurements.push(run_one(&label, t, k_test, size_class, true));
        }
    }

    // --- Category 8: Non-K-minimal narrowing ----
    // For each leaf-K target, narrow at K > k_min. This forces the
    // recursive narrowing to find sub-trees that canonicalize back to
    // simpler canons via "collapse chains" (e.g., Var0 reachable at K=9
    // via EML(NegInf, EML(NegInf, ...)) → Var0). Must hit
    // `enumerate_for_canon` correctly.
    {
        for &k_test in &[5usize, 7, 9, 11] {
            for target in [Canon::One, Canon::Var0, Canon::Var1, Canon::NegInf] {
                let label = format!("[non-Kmin] {target:?}@K{k_test}");
                measurements.push(run_one(&label, target, k_test, size_class, true));
            }
        }
    }

    // --- Category 8b: Non-K-minimal narrowing for compound targets ----
    // narrow(Exp(V0), K=11) — Exp(V0) is K=3-minimal. K=11 forces narrow
    // to find a K=9 sub-target canonicalizing to V0 (via collapse chains)
    // and a K=1 right child. The K=9 sub-target requires enumeration
    // fallback because Var0 has no narrowing-unique inverse.
    {
        let targets: Vec<(&str, Canon)> = vec![
            ("Exp(V0)", exp(v0())),
            ("Ln(V0)", ln(v0())),
            ("Recip(V0)", recip(v0())),
            ("Sub(V0,V1)", sub(v0(), v1())), // k_min=11
        ];
        for (name, t) in &targets {
            let k_min = k_min_from_size_class(t, size_class).unwrap_or(99);
            for &k_test in &[9usize, 11] {
                if k_test <= k_min {
                    continue; // not non-Kmin
                }
                let label = format!("[non-Kmin compound] {name}@K{k_test} (k_min={k_min})");
                measurements.push(run_one(&label, t.clone(), k_test, size_class, true));
            }
        }
    }

    // --- Category 9: SubLnLn-inverse path B stress ----
    // Target Ln(Mul(p, c)) where (p, c) come from size_class K=5/7. The
    // narrowing produces sub_left=Ln(Ln(p)) and sub_right=q where
    // q = canonical_recip(c) (= inner if c=Recip(inner), else Recip(c)).
    // Try diverse (p, c) so we hit both branches.
    {
        let p_choices = [v0(), v1(), exp(v0()), ln(v0()), recip(v0())];
        let c_choices = [v0(), v1(), exp(v0()), recip(v0()), recip(v1())];
        for (i, p) in p_choices.iter().enumerate() {
            for (j, c) in c_choices.iter().enumerate() {
                let target = ln(mul_canon(p.clone(), c.clone()));
                // Skip if target itself isn't in size_class (canonicalizer
                // may have collapsed Mul(p,c) to something else).
                let k_min_opt = size_class.get(&target).copied();
                let label = format!("[SubLnLn-B] Ln(Mul({i},{j}))={target:?}",);
                // Test at K-min if available, otherwise at K=11 (might be None).
                let k_test = k_min_opt.unwrap_or(11);
                if k_test <= 11 {
                    measurements.push(run_one(&label, target, k_test, size_class, true));
                }
            }
        }
    }

    // --- Category 9b: K=13 size_class sample ----
    // K=13 brute is intractable (~10s/target), so this category skips brute
    // ground truth but still verifies narrow returns valid canonicalizing
    // trees. We sample 3 Sub-rooted and 3 Add-rooted canons from K=13.
    for root_tag in &["Sub", "Add", "Mul", "Ln", "Recip", "Exp"] {
        let mut canons: Vec<&Canon> = size_class
            .iter()
            .filter(|&(_, &kmin)| kmin == 13)
            .filter(|(c, _)| match (*root_tag, c) {
                ("Sub", Canon::Sub(_, _)) => true,
                ("Add", Canon::Add(_, _)) => true,
                ("Mul", Canon::Mul(_, _)) => true,
                ("Ln", Canon::Ln(_)) => true,
                ("Recip", Canon::Recip(_)) => true,
                ("Exp", Canon::Exp(_)) => true,
                _ => false,
            })
            .map(|(c, _)| c)
            .collect();
        canons.sort_by_key(|c| format!("{c:?}"));
        let n = canons.len();
        if n == 0 {
            continue;
        }
        let pick_idxs: Vec<usize> = if n <= 3 {
            (0..n).collect()
        } else {
            vec![0, n / 2, n - 1]
        };
        for &idx in &pick_idxs {
            let t = canons[idx].clone();
            let label = format!("[size_class {root_tag}@K13] idx={idx}/{n}");
            // brute_check=false (K=13 too costly).
            measurements.push(run_one(&label, t, 13, size_class, false));
        }
    }

    // --- Category 10: Memo correctness (idempotency) ----
    // Run narrow twice on the same ctx — second call should return the
    // same answer instantly. Verifies memoization is correct.
    {
        let target = Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1));
        let mut ctx = NarrowCtx::new(size_class);
        let t1 = ctx.narrow(&target, 11);
        let memo_after_first = ctx.memo.len();
        let t1_start = Instant::now();
        let t2 = ctx.narrow(&target, 11);
        let t2_us = t1_start.elapsed().as_micros();
        let memo_after_second = ctx.memo.len();

        eprintln!(
            "[memo-test] Sub(V0,V1)@K11: first call memo_size={}, second call memo_size={}, t2_us={}",
            memo_after_first, memo_after_second, t2_us
        );
        assert_eq!(
            t1.map(|t| t.canonicalize()),
            t2.clone().map(|t| t.canonicalize()),
            "memoization is not idempotent"
        );
        assert_eq!(
            memo_after_first, memo_after_second,
            "memo grew on second call — memoization not hitting cache",
        );
        assert!(
            t2_us < 100,
            "memoized second call took {t2_us} µs (expected < 100µs)",
        );
        if t2.is_some() {
            eprintln!("[memo-test] PASS: second call was a memo hit ({t2_us} µs)");
        }
    }

    // --- Category 11: Diagnostic for Recip(V0)@K11 None mystery ----
    // The narrowing rule for Recip is RightK1: k_left = K-2, k_right = 1.
    // narrow(Recip(V0), 11) → narrow(Ln(Recip(V0)), 9) × narrow(One, 1).
    // Both sub-targets should be K-feasible at those K's. If narrow returns
    // None it suggests a recursion bug.
    {
        let recip_v0 = recip(v0());
        let ln_recip_v0 = ln(recip_v0.clone());
        eprintln!(
            "[diag Recip] size_class[Recip(V0)] = {:?}",
            size_class.get(&recip_v0)
        );
        eprintln!(
            "[diag Recip] size_class[Ln(Recip(V0))] = {:?}",
            size_class.get(&ln_recip_v0)
        );
        eprintln!(
            "[diag Recip] size_class[One] = {:?}",
            size_class.get(&Canon::One)
        );

        // Direct test: narrow(Ln(Recip(V0)), 9) — sub-problem.
        let mut ctx_a = NarrowCtx::new(size_class);
        let a = ctx_a.narrow(&ln_recip_v0, 9);
        eprintln!(
            "[diag Recip] narrow(Ln(Recip(V0)), 9) = {} (memo={})",
            if a.is_some() { "Some" } else { "None" },
            ctx_a.memo.len()
        );
        // Brute-check it independently.
        let a_brute = brute_force_find(&ln_recip_v0, 9);
        eprintln!(
            "[diag Recip] brute_force_find(Ln(Recip(V0)), 9) = {}",
            if a_brute.is_some() { "Some" } else { "None" }
        );
        // What about K=3?
        let a3 = brute_force_find(&ln_recip_v0, 3);
        eprintln!(
            "[diag Recip] brute_force_find(Ln(Recip(V0)), 3) = {}",
            if a3.is_some() { "Some" } else { "None" }
        );
        // What about K=5?
        let a5 = brute_force_find(&ln_recip_v0, 5);
        eprintln!(
            "[diag Recip] brute_force_find(Ln(Recip(V0)), 5) = {}",
            if a5.is_some() { "Some" } else { "None" }
        );
        // What about K=7?
        let a7 = brute_force_find(&ln_recip_v0, 7);
        eprintln!(
            "[diag Recip] brute_force_find(Ln(Recip(V0)), 7) = {}",
            if a7.is_some() { "Some" } else { "None" }
        );

        // Direct test: narrow(Recip(V0), 7) — Recip at k_min+2.
        let mut ctx_b = NarrowCtx::new(size_class);
        let b = ctx_b.narrow(&recip_v0, 7);
        eprintln!(
            "[diag Recip] narrow(Recip(V0), 7) = {} (memo={})",
            if b.is_some() { "Some" } else { "None" },
            ctx_b.memo.len()
        );

        // Direct test: narrow(Recip(V0), 9) — Recip at k_min+4.
        let mut ctx_c = NarrowCtx::new(size_class);
        let c = ctx_c.narrow(&recip_v0, 9);
        eprintln!(
            "[diag Recip] narrow(Recip(V0), 9) = {} (memo={})",
            if c.is_some() { "Some" } else { "None" },
            ctx_c.memo.len()
        );

        // Brute force at K=11.
        let brute_11 = brute_force_find(&recip_v0, 11);
        eprintln!(
            "[diag Recip] brute_force_find(Recip(V0), 11) = {}",
            if brute_11.is_some() { "Some" } else { "None" }
        );
    }

    // --- Print summary ----
    eprintln!();
    eprintln!("=== Per-target measurements ===");
    eprintln!();
    eprintln!(
        "{:<48} {:>5} {:>10} {:>6} {:>8} {:>8} {:>12} {}",
        "label", "K", "narrow", "size", "brute", "memo", "wall(µs)", "verdict"
    );
    for m in &measurements {
        let narrow_s = if m.narrow_some { "Some" } else { "None" };
        let size_s = m
            .narrow_size
            .map(|s| s.to_string())
            .unwrap_or("-".to_string());
        let brute_s = if m.k_test <= 11 {
            if m.brute_some { "Some" } else { "None" }
        } else {
            "skip"
        };
        eprintln!(
            "{:<48} {:>5} {:>10} {:>6} {:>8} {:>8} {:>12} {:?}",
            m.label, m.k_test, narrow_s, size_s, brute_s, m.memo_size, m.elapsed_us, m.verdict,
        );
        if !m.detail.is_empty() {
            eprintln!("    detail: {}", m.detail);
        }
    }

    eprintln!();
    eprintln!("=== Verdict tally ===");

    let mut tally: HashMap<&'static str, usize> = HashMap::new();
    let mut soundness_bugs: Vec<&Measurement> = Vec::new();
    let mut completeness_bugs: Vec<&Measurement> = Vec::new();
    let mut perf_blowups: Vec<&Measurement> = Vec::new();
    let mut size_mismatches: Vec<&Measurement> = Vec::new();
    let mut false_positives: Vec<&Measurement> = Vec::new();
    for m in &measurements {
        let key = match m.verdict {
            Verdict::Success => "Success",
            Verdict::Soundness => "Soundness",
            Verdict::Completeness => "Completeness",
            Verdict::FalsePositive => "FalsePositive",
            Verdict::PerfBlowup => "PerfBlowup",
            Verdict::SizeMismatch => "SizeMismatch",
        };
        *tally.entry(key).or_insert(0) += 1;
        match m.verdict {
            Verdict::Soundness => soundness_bugs.push(m),
            Verdict::Completeness => completeness_bugs.push(m),
            Verdict::PerfBlowup => perf_blowups.push(m),
            Verdict::SizeMismatch => size_mismatches.push(m),
            Verdict::FalsePositive => false_positives.push(m),
            _ => {}
        }
    }
    for (k, v) in &tally {
        eprintln!("  {k}: {v}");
    }
    eprintln!();

    // --- Detailed bug reports ----
    if !soundness_bugs.is_empty() {
        eprintln!("=== SOUNDNESS BUGS ===");
        for m in &soundness_bugs {
            eprintln!("  {} @ K={}:", m.label, m.k_test);
            eprintln!("    target: {:?}", m.target);
            eprintln!("    detail: {}", m.detail);
        }
        eprintln!();
    }
    if !completeness_bugs.is_empty() {
        eprintln!("=== COMPLETENESS BUGS ===");
        for m in &completeness_bugs {
            eprintln!("  {} @ K={}:", m.label, m.k_test);
            eprintln!("    target: {:?}", m.target);
            eprintln!("    brute found tree, narrow returned None.");
            eprintln!("    detail: {}", m.detail);
        }
        eprintln!();
    }
    if !size_mismatches.is_empty() {
        eprintln!("=== SIZE MISMATCH BUGS ===");
        for m in &size_mismatches {
            eprintln!("  {} @ K={}:", m.label, m.k_test);
            eprintln!("    detail: {}", m.detail);
        }
        eprintln!();
    }
    if !false_positives.is_empty() {
        eprintln!("=== FALSE-POSITIVES (informational: narrow found tree at K, brute didn't) ===");
        for m in &false_positives {
            eprintln!(
                "  {} @ K={}: narrow returned a tree but brute scan didn't find one.",
                m.label, m.k_test
            );
            eprintln!("    target: {:?}", m.target);
            eprintln!("    NOTE: brute_force_find uses build_tree_from_id (same canonicalizer),");
            eprintln!("          so any FP indicates a real SOUNDNESS bug. Investigate.");
        }
        eprintln!();
    }
    if !perf_blowups.is_empty() {
        eprintln!("=== PERF BLOWUPS ===");
        for m in &perf_blowups {
            eprintln!(
                "  {} @ K={}: memo={} wall={}µs",
                m.label, m.k_test, m.memo_size, m.elapsed_us
            );
        }
        eprintln!();
    }

    // --- Assertions ----
    // Hard-fail on soundness/size bugs. Hard-fail on false positives (since
    // brute scans the same syntactic-tree space; an FP means narrow produced
    // a tree of the wrong canon — which we also check independently via the
    // tree.canonicalize() == target assertion in run_one, but a FP is still
    // a logical bug worth surfacing).
    assert!(
        soundness_bugs.is_empty(),
        "found {} soundness bugs — see eprintln output above",
        soundness_bugs.len()
    );
    assert!(
        size_mismatches.is_empty(),
        "found {} size mismatches",
        size_mismatches.len()
    );
    assert!(
        false_positives.is_empty(),
        "found {} false positives (narrow returned Some but brute didn't find any K-tree)",
        false_positives.len()
    );

    // Completeness bugs are a real defect but we surface them as warnings
    // initially because they may be expected (e.g. narrow gives up on
    // certain Sub-rooted patterns by design — the predicate's role).
    // We require ZERO completeness bugs because narrow must subsume brute
    // on tractable K.
    assert!(
        completeness_bugs.is_empty(),
        "found {} completeness bugs — see eprintln output above",
        completeness_bugs.len()
    );

    assert!(
        perf_blowups.is_empty(),
        "found {} performance blowups",
        perf_blowups.len()
    );

    eprintln!(
        "Total: {} targets tested, all passed. Adversarial battery clean.",
        measurements.len()
    );
}
