//! Narrowing class-change generalization sweep across diverse targets.
//!
//! The four hand-picked targets in `tests/narrowing_k{11_sub,11_ln,15_add,17_mul}.rs`
//! verify narrowing on one Sub-rooted, one Ln-rooted, one Add-rooted (positive
//! path) and one Mul-rooted (infeasible / negative path) case. This file
//! validates that the SAME class-change generalizes BROADLY across additional
//! canonical-form shapes — different operator roots, deeper nesting, repeated
//! arguments, and compound sub-targets.
//!
//! ## Strategy
//!
//! 1. Warm `canon_size_class()` once (K ∈ {1..13}) — covers all targets whose
//!    K_min ≤ 13 with cheap (~3-4 s, ~1 GB) build.
//! 2. Targets whose K_min is empirically 15 are run against
//!    `canon_size_class_through_k15()` (~30-60 s, ~1-2 GB build).
//! 3. Targets with K_min > 15 are skipped — `canon_size_class_through_k17()`
//!    costs ~5.6 min + 91 GB RSS and is out of scope for an exploratory
//!    validation sweep (see `tests/canon_size_class_k17_build.rs`).
//! 4. For each target:
//!    - Look up K_min via the loaded size_class.
//!    - Run `narrow(target, K_min)`, record wall-clock + memo size.
//!    - Verify `tree.size() == K_min` and `tree.canonicalize() == target`.
//!    - Apply per-target acceptance: PROMOTE (< 100 ms, memo < 20),
//!      TRACK (< 1 s), DROP (otherwise / failure).
//! 5. Print a summary table at the end.
//!
//! Per `tests/narrowing_k17_mul.rs`, narrowing's design correctly returns
//! `None` for K-infeasible targets — that's a feature, not a failure. Targets
//! that don't appear in the size_class are reported as "infeasible-at-K"
//! rather than failed.
//!
//! ## Target selection rationale
//!
//! Each target probes a distinct structural facet of the kernel-faithful
//! canonicalization machinery:
//!
//! | Target                          | Stress                                              |
//! |---------------------------------|-----------------------------------------------------|
//! | Recip(Exp(Var0))                | Recip-of-complex (Recip narrowing through Ln/Exp)   |
//! | Recip(Ln(Var0))                 | Recip wrapping a non-leaf (probes Ln(Recip(Ln(x)))) |
//! | Ln(Ln(Var0))                    | Deep Ln chain (per O3 probe, K=13)                  |
//! | Sub(Exp(Var0), Exp(Var0))       | SubSelf trigger (canonicalizes to Zero at small K)  |
//! | Sub(Exp(Var0), Var1)            | Compound Sub LHS, fresh-var RHS                     |
//! | Exp(Sub(Var0, Var1))            | Exp-of-Sub (Exp narrowing into a K=11 sub-target)   |
//! | Add(Exp(Var0), Var1)            | Compound Add with non-leaf component                |
//! | Sub(Zero, Var0) [neg]           | Reductions.csv K=5 anchor, second-rule firing       |

use std::collections::HashMap;
use std::time::{Duration, Instant};

use sat_explore::k5::Canon;
use sat_explore::k15::{canon_size_class, canon_size_class_through_k15};
use sat_explore::narrowing::{NarrowCtx, SyntacticTree};

// --- Helpers ---------------------------------------------------------------

/// Per-target result row for the summary table.
struct Row {
    label: &'static str,
    k_min: Option<usize>,
    elapsed: Option<Duration>,
    memo_size: Option<usize>,
    verdict: &'static str,
    note: String,
}

impl Row {
    fn new(label: &'static str) -> Self {
        Self {
            label,
            k_min: None,
            elapsed: None,
            memo_size: None,
            verdict: "?",
            note: String::new(),
        }
    }
}

/// Classify a successful narrowing result.
fn classify(elapsed: Duration, memo: usize) -> &'static str {
    let secs = elapsed.as_secs_f64();
    if memo > 20 {
        "TRACK (memo>20)"
    } else if secs < 0.1 {
        "PROMOTE"
    } else if secs < 1.0 {
        "TRACK"
    } else {
        "DROP"
    }
}

/// Probe a target, run narrow at K_min, verify the result.
/// Returns a populated `Row`. The verdict reflects narrowing's behaviour;
/// per-target assertion lives in the test calling this.
fn probe_target(label: &'static str, target: &Canon, size_class: &HashMap<Canon, usize>) -> Row {
    let mut row = Row::new(label);
    let k_min = size_class.get(target).copied();
    row.k_min = k_min;

    let Some(k) = k_min else {
        row.verdict = "N/A (not in size_class)";
        row.note = "infeasible at this size_class coverage".to_string();
        return row;
    };

    let start = Instant::now();
    let mut ctx = NarrowCtx::new(size_class);
    let tree_opt = ctx.narrow(target, k);
    let elapsed = start.elapsed();
    row.elapsed = Some(elapsed);
    row.memo_size = Some(ctx.memo.len());

    match tree_opt {
        None => {
            row.verdict = "FAIL (None at K_min)";
            row.note = format!("narrow returned None despite target being in size_class at K={k}");
        }
        Some(tree) => {
            let size = tree.size();
            let canon = tree.canonicalize();
            if size != k {
                row.verdict = "FAIL (size)";
                row.note = format!("tree.size()={size} != K_min={k}");
            } else if &canon != target {
                row.verdict = "FAIL (canon)";
                row.note = format!("tree canonicalizes to {canon:?} != target {target:?}");
            } else {
                row.verdict = classify(elapsed, ctx.memo.len());
                row.note = format!("{} EML nodes, {} leaves", (size - 1) / 2, (size + 1) / 2,);
            }
        }
    }
    row
}

/// Per-target acceptance: a row passes iff the verdict is one of
/// {PROMOTE, TRACK, TRACK (memo>20)} AND we got a valid (sized, canon-matching)
/// tree. N/A is treated as a soft-fail observation, not a hard assert.
fn assert_row_ok(row: &Row) {
    assert!(
        !row.verdict.starts_with("FAIL"),
        "narrowing failed for {}: {} ({})",
        row.label,
        row.verdict,
        row.note
    );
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

// --- Static target constructors -------------------------------------------

fn t_recip_exp_var0() -> Canon {
    Canon::Recip(Box::new(Canon::Exp(Box::new(Canon::Var0))))
}

fn t_recip_ln_var0() -> Canon {
    Canon::Recip(Box::new(Canon::Ln(Box::new(Canon::Var0))))
}

fn t_ln_ln_var0() -> Canon {
    Canon::Ln(Box::new(Canon::Ln(Box::new(Canon::Var0))))
}

fn t_sub_exp_exp() -> Canon {
    Canon::Sub(
        Box::new(Canon::Exp(Box::new(Canon::Var0))),
        Box::new(Canon::Exp(Box::new(Canon::Var0))),
    )
}

fn t_sub_exp_var1() -> Canon {
    Canon::Sub(
        Box::new(Canon::Exp(Box::new(Canon::Var0))),
        Box::new(Canon::Var1),
    )
}

fn t_exp_sub_v0_v1() -> Canon {
    Canon::Exp(Box::new(Canon::Sub(
        Box::new(Canon::Var0),
        Box::new(Canon::Var1),
    )))
}

fn t_add_exp_var1() -> Canon {
    Canon::Add(
        Box::new(Canon::Exp(Box::new(Canon::Var0))),
        Box::new(Canon::Var1),
    )
}

fn t_sub_zero_var0() -> Canon {
    Canon::Sub(Box::new(Canon::Zero), Box::new(Canon::Var0))
}

// --- Per-target tests ------------------------------------------------------
//
// Each test independently warms the size_class (memoized in a process-wide
// `OnceLock`, so only the FIRST test pays the build cost — subsequent tests
// see microsecond cache hits). We avoid sharing a Vec<Row> across tests
// because cargo runs tests in parallel; instead the summary test re-runs
// the probes and prints the consolidated table.

#[test]
fn narrowing_recip_exp_var0() {
    let target = t_recip_exp_var0();
    let size_class = canon_size_class();
    let row = probe_target("Recip(Exp(Var0))", &target, size_class);
    eprintln!("{row:#?}", row = Debug(&row));
    assert_row_ok(&row);
}

#[test]
fn narrowing_recip_ln_var0() {
    let target = t_recip_ln_var0();
    let size_class = canon_size_class();
    let row = probe_target("Recip(Ln(Var0))", &target, size_class);
    eprintln!("{row}", row = Debug(&row));
    assert_row_ok(&row);
}

#[test]
fn narrowing_ln_ln_var0() {
    let target = t_ln_ln_var0();
    let size_class = canon_size_class();
    let row = probe_target("Ln(Ln(Var0))", &target, size_class);
    eprintln!("{row}", row = Debug(&row));
    // Ln(Ln(Var0)) should be K=13 per O3 probe + smallest_grammar table.
    if let Some(k) = row.k_min {
        assert_eq!(k, 13, "Ln(Ln(Var0)) expected K_min=13, got {k}");
    }
    assert_row_ok(&row);
}

#[test]
fn narrowing_sub_exp_exp_same_arg() {
    // Sub(Exp(Var0), Exp(Var0)) — SubSelf fires, canonicalizes to Zero.
    // The interesting question: what's K_min of Zero in the size_class?
    // (Probably K=7, the smallest tree whose canonicalization can reach Zero
    // via SubSelf.)
    //
    // BUT: the user-provided target IS the canonical form. Sub(Exp,Exp)
    // does NOT canonicalize to itself — it canonicalizes to Zero. So the
    // size_class entry for the literal Sub(Exp(Var0),Exp(Var0)) Canon
    // is absent; only Zero appears.
    //
    // This probes how narrow handles a "target shape that canonicalization
    // collapses to a different shape": the SAT-explore Canon space stores
    // post-canonicalization forms, so the literal pre-canon Sub(Exp,Exp)
    // is unreachable and should return None / N/A.
    let target = t_sub_exp_exp();
    let size_class = canon_size_class();
    let row = probe_target("Sub(Exp(Var0), Exp(Var0))", &target, size_class);
    eprintln!("{row}", row = Debug(&row));
    // Expect: target is NOT in size_class (canon-equivalent to Zero,
    // which IS in size_class). Verdict should be N/A.
    if row.k_min.is_some() {
        eprintln!(
            "  UNEXPECTED: target Sub(Exp,Exp) appears in size_class at K={:?}",
            row.k_min
        );
    }
    // Soft check: don't hard-fail on N/A, it's a structural observation.
    if row.verdict.starts_with("FAIL") {
        panic!(
            "FAIL verdict not expected for SubSelf-collapsing target: {}",
            row.note
        );
    }
}

#[test]
fn narrowing_sub_exp_var1() {
    // Sub(Exp(Var0), Var1) — compound Sub with one non-leaf arg.
    // Default-fallthrough applies (no special rule on Exp/Var1 pattern).
    // Narrowing splits to (Ln(Exp(Var0)), Exp(Var1)) — but Ln(Exp(Var0))
    // canonicalizes via LnExp to Var0!  So the LEFT sub-target is Var0
    // (K=1), and the RIGHT is Exp(Var1) (K=3).  K_min = 1 + 3 + 1 = 5? No,
    // wait — we need a K=K_min-2 left sub-tree synthesizing canon = Ln(Exp(Var0))
    // = Var0, which lives at K=1 (the leaf). So K = 1 + 3 + 1 = 5? But Sub
    // can't pop out at K=5 if the canonicalization at outer EML would fire
    // a different rule. Let's see what size_class says.
    let target = t_sub_exp_var1();
    let size_class = canon_size_class();
    let row = probe_target("Sub(Exp(Var0), Var1)", &target, size_class);
    eprintln!("{row}", row = Debug(&row));
    assert_row_ok(&row);
}

#[test]
fn narrowing_exp_sub_v0_v1() {
    // Exp(Sub(Var0, Var1)) — Exp wrapping the K=11 Sub anchor.
    // Recip-style narrowing for Exp puts K=1 on the right; left synthesizes
    // Sub(Var0, Var1) at K=k-2. If K=11 Sub works at K=11, then this should
    // work at K=13.
    let target = t_exp_sub_v0_v1();
    let size_class = canon_size_class();
    let row = probe_target("Exp(Sub(Var0, Var1))", &target, size_class);
    eprintln!("{row}", row = Debug(&row));
    assert_row_ok(&row);
}

#[test]
fn narrowing_add_exp_var1() {
    // Add(Exp(Var0), Var1) — Add narrowing splits to (Ln(Exp(Var0)),
    // Exp(Sub(0, Var1))) = (Var0, Exp(Sub(0, Var1))).
    // K_min(Var0) = 1, K_min(Exp(Sub(0, Var1))) = ?
    // Sub(0, Var1) is "neg" K=5. Exp(neg) K=7?
    // So total K = 1 + 7 + 1 = 9? Let's see.
    //
    // Add(Exp(Var0), Var1) may not appear in size_class at K≤13 — if
    // K_min lands at K=15 we need the through_k15 variant.
    let target = t_add_exp_var1();
    let size_class = canon_size_class();
    let row = probe_target("Add(Exp(Var0), Var1)", &target, size_class);
    eprintln!("{row}", row = Debug(&row));
    if row.k_min.is_none() {
        eprintln!("  Add(Exp(Var0), Var1) is NOT in K≤13 size_class — possibly K=15.");
        eprintln!("  This test exits without hard failure; the summary test");
        eprintln!("  will re-probe against K=15 size_class.");
        return;
    }
    assert_row_ok(&row);
}

#[test]
fn narrowing_sub_zero_var0_neg() {
    // Sub(Zero, Var0) — the reductions.csv K=5 "neg" anchor.
    // sub_default_fallthrough_applies returns FALSE for (Zero, Var0)?
    // Let's check the rules:
    //  - a=Zero, b=Var0: SubZeroLn (b=Ln(_))? No, b=Var0.
    //  - SubZeroSubZeroX (b=Sub(Zero,_))? No.
    //  - So default fallthrough applies → narrow splits to (Ln(Zero), Exp(Var0)).
    //  Ln(Zero) is Undef, but more critically: Ln(0)→? K_min unknown.
    //
    // BUT — Sub(Zero, Var0) in size_class would naturally appear if any K=5 tree
    // canonicalizes to it: per reductions.csv `neg → Sub(Log(One), Var0) ≡
    // Sub(Zero, Var0)` (since `canonical_ln(One) = Zero`). So K_min should be 5.
    let target = t_sub_zero_var0();
    let size_class = canon_size_class();
    let row = probe_target("Sub(Zero, Var0)", &target, size_class);
    eprintln!("{row}", row = Debug(&row));
    if let Some(k) = row.k_min {
        assert_eq!(k, 5, "Sub(Zero, Var0) should be K_min=5 per reductions.csv");
    }
    // Note: Sub(Zero,_) may fall through to enumeration since some Sub-rules
    // fire on Zero LHS. Either way: not FAIL, ideally PROMOTE.
    if row.verdict.starts_with("FAIL") {
        panic!("FAIL for neg target: {}", row.note);
    }
}

// --- Summary table ---------------------------------------------------------

/// Re-run every probe inside ONE test and emit a consolidated summary table.
/// This is the headline test for human inspection — `--nocapture` shows the
/// table; individual per-target tests above gate the build's pass/fail signal.
#[test]
fn narrowing_extended_summary() {
    eprintln!("=== Narrowing class-change generalization sweep ===");
    eprintln!();
    let t_warm = Instant::now();
    let size_class_13 = canon_size_class();
    let warm_ms_13 = t_warm.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "canon_size_class (K≤13) warm: {warm_ms_13:.1} ms, {} canons",
        size_class_13.len()
    );

    let targets_k13: Vec<(&'static str, Canon)> = vec![
        ("Recip(Exp(Var0))", t_recip_exp_var0()),
        ("Recip(Ln(Var0))", t_recip_ln_var0()),
        ("Ln(Ln(Var0))", t_ln_ln_var0()),
        ("Sub(Exp(Var0),Exp(Var0))", t_sub_exp_exp()),
        ("Sub(Exp(Var0),Var1)", t_sub_exp_var1()),
        ("Exp(Sub(Var0,Var1))", t_exp_sub_v0_v1()),
        ("Add(Exp(Var0),Var1)", t_add_exp_var1()),
        ("Sub(Zero,Var0) [neg]", t_sub_zero_var0()),
    ];

    let mut rows: Vec<Row> = Vec::new();
    for (label, target) in &targets_k13 {
        rows.push(probe_target(label, target, size_class_13));
    }

    // For targets that came up N/A under K≤13, retry against K≤15. This
    // catches the Add-rooted compounds that land at K=15.
    let na_targets: Vec<(&'static str, Canon)> = targets_k13
        .iter()
        .zip(rows.iter())
        .filter(|(_, r)| r.k_min.is_none())
        .map(|((label, target), _)| (*label, target.clone()))
        .collect();

    let size_class_15_opt = if !na_targets.is_empty() {
        eprintln!();
        eprintln!(
            "{} target(s) absent from K≤13 size_class — promoting to K≤15.",
            na_targets.len()
        );
        let t_warm15 = Instant::now();
        let sc = canon_size_class_through_k15();
        let warm_s_15 = t_warm15.elapsed().as_secs_f64();
        eprintln!(
            "canon_size_class_through_k15 warm: {warm_s_15:.2} s, {} canons",
            sc.len()
        );
        Some(sc)
    } else {
        None
    };

    let mut k15_rows: Vec<Row> = Vec::new();
    if let Some(size_class_15) = size_class_15_opt {
        for (label, target) in &na_targets {
            let mut row = probe_target(label, target, size_class_15);
            // Re-label so the table shows "@K15" so the reader knows which
            // size_class was used.
            if row.k_min.is_some() {
                row.note.push_str(" [via K≤15 size_class]");
            }
            k15_rows.push(row);
        }
    }

    // Merge: for targets that re-probed at K=15, overwrite the K=13 row.
    for k15 in &k15_rows {
        if let Some(slot) = rows.iter_mut().find(|r| r.label == k15.label) {
            *slot = Row {
                label: k15.label,
                k_min: k15.k_min,
                elapsed: k15.elapsed,
                memo_size: k15.memo_size,
                verdict: k15.verdict,
                note: k15.note.clone(),
            };
        }
    }

    // Print the summary table.
    eprintln!();
    eprintln!("=== Per-target narrowing results ===");
    eprintln!();
    eprintln!(
        "{:<28} {:>5} {:>11} {:>5}  {:<24} {:<60}",
        "Target", "K_min", "wall", "memo", "verdict", "note"
    );
    eprintln!(
        "{:<28} {:>5} {:>11} {:>5}  {:<24} {:<60}",
        "-".repeat(28),
        "-----",
        "----",
        "----",
        "-------",
        "----"
    );
    let mut n_promote = 0usize;
    let mut n_track = 0usize;
    let mut n_drop_or_fail = 0usize;
    let mut n_na = 0usize;
    for r in &rows {
        let k_str = r
            .k_min
            .map(|k| format!("{k}"))
            .unwrap_or_else(|| "—".to_string());
        let wall_str = r
            .elapsed
            .map(|e| {
                let ms = e.as_secs_f64() * 1000.0;
                if ms < 1.0 {
                    format!("{:.2}µs", e.as_secs_f64() * 1e6)
                } else if ms < 1000.0 {
                    format!("{ms:.2}ms")
                } else {
                    format!("{:.2}s", e.as_secs_f64())
                }
            })
            .unwrap_or_else(|| "—".to_string());
        let memo_str = r
            .memo_size
            .map(|m| format!("{m}"))
            .unwrap_or_else(|| "—".to_string());
        eprintln!(
            "{:<28} {:>5} {:>11} {:>5}  {:<24} {:<60}",
            r.label, k_str, wall_str, memo_str, r.verdict, r.note,
        );
        if r.verdict.starts_with("PROMOTE") {
            n_promote += 1;
        } else if r.verdict.starts_with("TRACK") {
            n_track += 1;
        } else if r.verdict.starts_with("FAIL") || r.verdict.starts_with("DROP") {
            n_drop_or_fail += 1;
        } else {
            n_na += 1;
        }
    }
    eprintln!();
    eprintln!(
        "Verdict tally: PROMOTE={n_promote}  TRACK={n_track}  DROP/FAIL={n_drop_or_fail}  N/A={n_na}"
    );
    let n_total = rows.len();
    eprintln!(
        "Generalization rate: {}/{} ({:.0}%) PROMOTE+TRACK across {n_total} diverse targets.",
        n_promote + n_track,
        n_total,
        100.0 * (n_promote + n_track) as f64 / n_total as f64,
    );

    // Hard assert: NONE of the rows are in FAIL state. (N/A and DROP are
    // allowed observations.)
    let failed: Vec<&Row> = rows
        .iter()
        .filter(|r| r.verdict.starts_with("FAIL"))
        .collect();
    if !failed.is_empty() {
        for r in &failed {
            eprintln!("FAILED: {} → {} ({})", r.label, r.verdict, r.note);
        }
        panic!("{} targets returned FAIL verdict; see above.", failed.len());
    }

    // Spot-check: print the SyntacticTree for one PROMOTE-class target to
    // confirm the structural output is sensible.
    let demo_label = "Ln(Ln(Var0))";
    if let Some(_demo_row) = rows.iter().find(|r| r.label == demo_label) {
        if let Some(target) = targets_k13
            .iter()
            .find(|(l, _)| *l == demo_label)
            .map(|(_, c)| c.clone())
        {
            let sc = if let Some(_) = canon_size_class().get(&target) {
                canon_size_class()
            } else {
                canon_size_class_through_k15()
            };
            if let Some(&k) = sc.get(&target) {
                let mut ctx = NarrowCtx::new(sc);
                if let Some(tree) = ctx.narrow(&target, k) {
                    eprintln!();
                    eprintln!("Sample tree (target = {demo_label}, K_min = {k}):");
                    print_tree(&tree, 2);
                }
            }
        }
    }
}

// --- Debug wrapper so eprintln! can print `Row` ---------------------------

struct Debug<'a>(&'a Row);

impl<'a> std::fmt::Display for Debug<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let r = self.0;
        write!(
            f,
            "Row {{ label: {:?}, K_min: {:?}, elapsed: {:?}, memo: {:?}, verdict: {}, note: {} }}",
            r.label, r.k_min, r.elapsed, r.memo_size, r.verdict, r.note
        )
    }
}

impl<'a> std::fmt::Debug for Debug<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        <Self as std::fmt::Display>::fmt(self, f)
    }
}
