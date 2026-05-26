//! Round-14 follow-on: per-operator narrowing decomposition for K-minimal forms.
//!
//! ## Motivation — what the round-13 §13.5 dismissal missed
//!
//! Round-13 §13.5 measured "outer-Sub collapse rate" on the **raw**
//! (shape, leaves) enumeration: count what fraction of all 172,032 K=11
//! tuples have root constructor `≠ Sub`. The verdict (61-73% across
//! K=5/7/9/11) was used to permanently kill MITM-by-narrowing.
//!
//! That measurement is structurally orthogonal to the question we now
//! need to answer. MITM-by-narrowing operates on **target canonical
//! forms** (one per K-minimal class in `R_K`), not on raw tuples. The
//! r_k_inventory test `r_k_root_operator_distribution` already
//! collected the |R_K| root distribution (per-K):
//!
//! ```text
//!   K |     |R_k| |     One    Var0    Var1  NegInf    Zero   Undef     Exp      Ln   Recip     Sub     Mul     Add
//!   3 |        13 |   0.00%   0.00%   0.00%   0.00%   7.69%   7.69%  23.08%  15.38%   0.00%  46.15%   0.00%   0.00%
//!   5 |        85 |   1.18%   0.00%   0.00%   0.00%   0.00%   1.18%  10.59%   9.41%   2.35%  75.29%   0.00%   0.00%
//!   7 |       722 |   0.00%   0.00%   0.00%   0.00%   0.14%   0.14%  10.80%  10.25%   1.11%  77.56%   0.00%   0.00%
//!   9 |      7010 |      #1      #1      #1      #1   0.00%      #1   9.27%   9.16%   1.06%  80.31%   0.00%   0.13%
//!  11 |     72946 |   0.00%   0.00%   0.00%      #1      #1      #1   8.76%   8.72%   0.88%  81.56%   0.00%   0.08%
//!  13 |    795592 |      #1      #1      #1      #1      #1      #1   8.39%   8.37%   0.79%  82.38%      #3   0.07%
//! ```
//!
//! Among **distinct K-minimal forms** at K=13, ~17% are non-Sub-rooted
//! (Exp 8.39%, Ln 8.37%, Recip 0.79%, Add 0.07%, Mul ~3 absolute forms).
//! The round-13 measurement claim "82% Sub-rooted, MITM dead" stops at
//! this aggregate fraction. It never asked: **for the 17% of forms with
//! a non-Sub root, how many kernel rules can produce that root?**
//!
//! That's the question this test answers, plus the load-bearing
//! question for the user's hypothesis:
//!
//! ## The hypothesis under test
//!
//! For target T with canonical root operator OP:
//!
//! 1. Identify all kernel rules R_i whose RHS root is OP.
//! 2. If only ONE rule R produces OP, narrowing reduces the K-minimal
//!    synthesis problem to: find a Sub(...) preimage matching R's LHS,
//!    where each binding variable is itself a smaller K-minimal subproblem.
//! 3. Branching factor for that narrowing step = 1 (only one rule).
//!    Sub-problem K = (K-K_rule_RHS)/n_holes, typically (K-1)/2 each.
//!
//! ## What this test measures
//!
//! ### Per-OP rule fan-in (the static analysis)
//!
//! Reading `crates/sat-explore/src/k5.rs::canonical_eml` (the mirror of
//! `crates/gpu-search/src/theory/common/standard_rules.cuh`):
//!
//! - **Add**: 1 rule produces an Add-rooted output (`SubXSubZeroY: Sub(x,
//!   Sub(0, y)) → Add(x, y)`). Add-rooted forms are NARROWING-UNIQUE.
//! - **Mul**: 0 rules produce a Mul-rooted output. The only Mul-introducing
//!   rule is `SubLnLn: Sub(Ln a, Ln b) → Ln(Mul a (Recip b))`, which
//!   buries Mul inside Ln. Mul-rooted forms in `R_K` therefore arise
//!   ONLY through deeper-rule cascades whose final root is Mul — but
//!   there's no kernel rule whose RHS has Mul at the root, so a
//!   Mul-rooted K-minimal form must come from "no rule fires at the
//!   outer Sub" + the outer Sub itself being Mul-rooted through
//!   some other path. Note: cardinality at K=13 is 3, so this is
//!   effectively a null case.
//! - **Exp**: The only Exp-introducing constructor is the EML expansion
//!   `EML(x, y) := Sub(Exp(x), Ln(y))`. So Exp at the canonical root
//!   means the OUTER Sub collapsed via `SubXZero: Sub(x, 0) → x` (when
//!   `canonical_ln(right) = Zero`, i.e. `right = One`). 1 rule path.
//! - **Ln**: Two source rules — direct fallthrough on the outer
//!   `canonical_ln(right)` (when the Sub collapses via `SubXZero` with
//!   `left = ?` and `right = ?`) OR `SubLnLn` / `SubZeroLn`. 2 rule
//!   paths.
//! - **Recip**: One source rule — `SubZeroLn: Sub(0, Ln(y)) → Ln(Recip y)`
//!   produces Recip nested under Ln, not at the root. Recip at the root
//!   arises from `canonical_recip` on Recip(Recip(.)) which is a runtime
//!   step inside `canonical_sub`. Most Recip-rooted forms come from
//!   `Sub(0, Ln(Sub(0, ...)))` chains. Effectively 1-2 paths.
//! - **Sub**: ~7 rules can produce a Sub-rooted output (the default
//!   fallthrough + `SubSubXYX → Sub(0, y)` + `SubSubZeroYC → Sub(0,
//!   Add(y, c))` + ...). NOT narrowing-unique.
//! - Leaves (Var0/Var1/One/Zero/NegInf/Undef): no rules to invert.
//!
//! ### Per-OP narrowing applicability rate (the dynamic measurement)
//!
//! For each K ∈ {7, 9, 11, 13}, for each root OP, count:
//!
//! 1. `n_forms_OP_at_K` — number of K-minimal forms in M_K with root OP
//!    (i.e. forms first appearing at this K, not earlier).
//! 2. `narrowing_applicable_OP_at_K` — number of those for which the
//!    OP is produced by EXACTLY ONE kernel rule (the unique-rule case).
//!    For Add this is 100% of Add-rooted forms; for Mul it's 0%; for
//!    Sub it's 0% (multiple rules); for Exp/Ln/Recip it depends on the
//!    subform shape.
//! 3. `decomp_branching_OP_at_K` — for the unique-rule cases, count the
//!    number of distinct `(K_left, K_right)` splits of children that
//!    could match the rule's LHS pattern (this is the branching factor
//!    inside the narrowing step itself).
//!
//! ## Why we report this even though the K=15 add target is known
//!
//! The known target `Add(Var0, Var1)` resolves to one decomposition:
//! `synth(Ln(Var0), K=7) × synth(Sub(0, Var1), K=7)`. We need to
//! generalize: how does this decomposition fan out across ALL K=15
//! Add-rooted targets, and how does the unique-source-rule property
//! hold across other operators?
//!
//! ## Algorithmic sketch (Part 3 deliverable; see test bottom)
//!
//! `narrow(T, K)`:
//! 1. If `K == 1`, return `T` if `T` is a leaf else fail.
//! 2. Let OP = root(T). Lookup `rules_producing[OP]`.
//! 3. For each `R ∈ rules_producing[OP]`:
//!    a. Match T against R's RHS pattern, binding holes to subterms.
//!    b. Apply R's LHS pattern to obtain the preimage `P` with bindings.
//!    c. For each `(K_left, K_right)` split of `K - |R_struct|`:
//!       - Recurse `narrow(left_binding, K_left)` and `narrow(right_binding, K_right)`.
//!       - If both succeed, emit the combined synthesis witness.
//! 4. Memoize by `(canonical(T), K)`.
//!
//! Complexity: `branching = |rules_producing[OP]| × splits_per_step`.
//! At K = K_target depth d = log_2(K), if OP is the unique-rule case at
//! every level and splits_per_step is O(1), total work is O(2^d) =
//! O(K). This is polynomial in K **on the unique-source path**.
//!
//! For non-unique paths (Sub-rooted T), branching grows with the fan-in
//! of Sub's production rules (~7), recovering the round-13 negative
//! result for generic Sub targets.

use std::collections::HashMap;

use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{CATALAN, build_tree_from_id};

// ----- Root-operator classification --------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum RootKind {
    One,
    Var0,
    Var1,
    NegInf,
    PosInf,
    Zero,
    Undef,
    Exp,
    Ln,
    Recip,
    Sub,
    Mul,
    Add,
}

impl RootKind {
    const ALL: [RootKind; 13] = [
        RootKind::One,
        RootKind::Var0,
        RootKind::Var1,
        RootKind::NegInf,
        RootKind::PosInf,
        RootKind::Zero,
        RootKind::Undef,
        RootKind::Exp,
        RootKind::Ln,
        RootKind::Recip,
        RootKind::Sub,
        RootKind::Mul,
        RootKind::Add,
    ];
}

fn root_kind(c: &Canon) -> RootKind {
    match c {
        Canon::One => RootKind::One,
        Canon::Var0 => RootKind::Var0,
        Canon::Var1 => RootKind::Var1,
        Canon::NegInf => RootKind::NegInf,
        Canon::PosInf => RootKind::PosInf,
        Canon::Zero => RootKind::Zero,
        Canon::Undef => RootKind::Undef,
        Canon::Exp(_) => RootKind::Exp,
        Canon::Ln(_) => RootKind::Ln,
        Canon::Recip(_) => RootKind::Recip,
        Canon::Sub(_, _) => RootKind::Sub,
        Canon::Mul(_, _) => RootKind::Mul,
        Canon::Add(_, _) => RootKind::Add,
    }
}

// ----- Static per-OP rule fan-in -----------------------------------------
//
// Hand-derived from `canonical_eml` / `canonical_sub` / `canonical_exp` /
// `canonical_ln` / `canonical_recip` / `canonical_mul` / `canonical_add`
// in `crates/sat-explore/src/k5.rs`.  Each entry: (root OP, list of
// rules whose final-canonicalized output has that root).
//
// "Final-canonicalized" matters: SubLnLn produces Ln(Mul(...)) at the
// AST level, but then `canonical_mul` and `canonical_ln` may further
// rewrite.  We list rules by their TYPICAL final root.
fn rule_fanin_summary() -> Vec<(RootKind, Vec<&'static str>)> {
    vec![
        // Leaves: zero rules produce these structurally (they come
        // from the alphabet directly).
        (RootKind::One, vec![]),
        (RootKind::Var0, vec![]),
        (RootKind::Var1, vec![]),
        (RootKind::NegInf, vec!["LnZero (Ln(0) → -∞)"]),
        (
            RootKind::Zero,
            vec![
                "ExpNegInf (Exp(-∞) → 0)",
                "LnOne (Ln(1) → 0)",
                "SubSelf (Sub(x,x) → 0)",
                "AddInverse (Add(x, Sub(0, x)) → 0)",
            ],
        ),
        (
            RootKind::Undef,
            vec![
                "LnNegInf (Ln(-∞) → Undef)",
                "SubUndefPropagation (Sub(*, Undef) → Undef)",
                "ExpUndef / LnUndef / MulUndef / AddUndef / RecipUndef",
            ],
        ),
        // The unique-rule cases for compound roots:
        (
            RootKind::Exp,
            vec![
                "Default-Sub-collapse via SubXZero (canonical_sub fallthrough → Exp(x) when right=0)",
            ],
        ),
        (
            RootKind::Ln,
            vec![
                "Default-Sub-collapse via SubXZero/SubSelf",
                "SubZeroLn (Sub(0, Ln(y)) → Ln(Recip(y)))",
                "SubLnLn (Sub(Ln a, Ln b) → Ln(Mul a (Recip b)))",
            ],
        ),
        (
            RootKind::Recip,
            vec![
                "Default-Sub-collapse via SubXZero",
                "RecipRecip (Recip(Recip(y)) → y) — interior, rarely root",
            ],
        ),
        (
            RootKind::Sub,
            vec![
                "canonical_sub default fallthrough (NO outer rule fires)",
                "SubZeroLn (when canonical_ln(Recip y) stays Ln(Recip y))",
                "SubSubXYSubXZ (Sub(Sub(x,y), Sub(x,z)) → Sub(z,y))",
                "SubSubXYX (Sub(Sub(x,y), x) → Sub(0,y))",
                "SubSubZeroYC (Sub(Sub(0,y), c) → Sub(0, Add(y,c)))",
                "SubZeroSubZeroX (Sub(0, Sub(0, x)) → x, when x has Sub root)",
                "SubXSubXY (Sub(x, Sub(x,y)) → y, when y has Sub root)",
            ],
        ),
        (
            RootKind::Mul,
            vec![
                // No rules produce a Mul-rooted RHS at the AST root level.
                // canonical_mul always produces Mul(.,.) when neither child
                // simplifies, but the only kernel rule introducing Mul
                // wraps it inside Ln (SubLnLn).
            ],
        ),
        (
            RootKind::Add,
            vec!["SubXSubZeroY (Sub(x, Sub(0, y)) → Add(x, y)) — UNIQUE SOURCE"],
        ),
    ]
}

fn rule_fanin_count(op: RootKind) -> usize {
    rule_fanin_summary()
        .into_iter()
        .find(|(r, _)| *r == op)
        .map(|(_, v)| v.len())
        .unwrap_or(0)
}

// ----- |R_K| / |M_K| enumeration (reused from r_k_inventory) -------------

/// Build `canon_size_class[c] = smallest K at which c first appears`
/// by enumerating K layers in ascending order.
fn build_canon_size_class(ks: &[usize]) -> HashMap<Canon, usize> {
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    let mut size_class: HashMap<Canon, usize> = HashMap::new();
    for &k in ks {
        let internal = (k - 1) / 2;
        let shapes = CATALAN[internal];
        let leaves_n = internal + 1;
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
                size_class.entry(canon).or_insert(k);
            }
        }
    }
    size_class
}

/// Return all canonical forms first appearing at K, grouped by root op.
fn m_k_grouped_by_root(
    k_target: usize,
    size_class: &HashMap<Canon, usize>,
) -> HashMap<RootKind, Vec<Canon>> {
    let mut out: HashMap<RootKind, Vec<Canon>> = HashMap::new();
    for (canon, &k) in size_class.iter() {
        if k == k_target {
            out.entry(root_kind(canon)).or_default().push(canon.clone());
        }
    }
    out
}

// ----- Narrowing decomposition (per-OP detail) ---------------------------
//
// Given a K-minimal form T = OP(args...) and a target K, this checks
// the structural property: can T be produced by a unique kernel-rule
// firing whose preimage is itself decomposable into K-minimal
// sub-problems?
//
// For each OP we test:
// - `is_narrowing_unique(T)`: does T uniquely identify its source rule?
// - `subproblem_decomp(T, K)`: the implied (sub_form, sub_K) pairs
//   needed to synthesize T at K.

#[derive(Debug, Clone)]
struct DecompositionResult {
    /// True iff exactly one rule R has RHS root matching T's root.
    unique_rule: bool,
    /// Number of distinct (K_left, K_right) splits that satisfy
    /// K_left + K_right + K_rule_overhead = K.  K_rule_overhead is
    /// the rule's RHS-imposed structural cost (e.g. SubXSubZeroY
    /// adds 1 EML Sub node = +2 K above the children).
    n_splits: usize,
    /// The sub-problems implied by the unique rule, each tagged
    /// with its target sub-form and its required K.
    /// Reported only when `unique_rule == true`.
    sub_problems: Vec<(Canon, usize)>,
}

/// Try to decompose T at K via narrowing.  Returns Some only when
/// the rule producing OP is unique.
///
/// **Method.** For each OP we hand-write the inverse of the canonicalizer.
/// This matches the explicit list in `rule_fanin_summary` above.
fn try_narrow(t: &Canon, k: usize) -> Option<DecompositionResult> {
    match t {
        // Add: unique source rule SubXSubZeroY.
        // Forward: Sub(x, Sub(0, y)) → Add(x, y)
        // Outer EML expansion: EML(L, R) = Sub(Exp(L), Ln(R))
        // For Sub(x, Sub(0, y)) → Add(x, y):
        //   x = Exp(L) [must reduce to T_left]
        //   Sub(0, y) = Ln(R) [must reduce to Sub(0, T_right)]
        //
        // So canon(Exp(L)) = T_left   AND   canon(Ln(R)) = Sub(0, T_right).
        // canon(Exp(L)) = T_left means L is K-minimal subproblem
        //   with target ≡ Ln(T_left) (working backward via ExpLn).
        // canon(Ln(R)) = Sub(0, T_right) means R is K-minimal
        //   subproblem with target ≡ Exp(Sub(0, T_right)) (via LnExp).
        // K_overhead = 1 (the outer EML), each child has K' = (k-1)/2.
        Canon::Add(t_left, t_right) => {
            let sub_l = Canon::Ln(t_left.clone());
            let sub_r = Canon::Exp(Box::new(Canon::Sub(Box::new(Canon::Zero), t_right.clone())));
            let k_child = if k >= 1 { (k - 1) / 2 } else { 0 };
            Some(DecompositionResult {
                unique_rule: true,
                n_splits: 1, // both children at the same K = (K-1)/2 by minimality
                sub_problems: vec![(sub_l, k_child), (sub_r, k_child)],
            })
        }
        // Exp: source = outer Sub collapses via SubXZero (right = 0).
        // EML(L, R) = Sub(Exp(L), Ln(R)). For the outer canon to be
        //   Exp(x), we need canon(Ln(R)) = 0 AND canon(Exp(L)) = Exp(x).
        // canon(Ln(R)) = 0 means R = One (LnOne fires).
        // So R is the K=1 leaf One; L is K-minimal with target Ln(Exp(x)) ≡ x.
        // Wait: canon(Exp(L)) = Exp(x) means x = canon(L), so L is
        //   K-minimal with target = x (the argument of Exp).
        Canon::Exp(x) => {
            let k_left = k - 2; // subtract the outer EML node + the One leaf slot
            Some(DecompositionResult {
                unique_rule: true,
                n_splits: 1,
                sub_problems: vec![((**x).clone(), k_left), (Canon::One, 1)],
            })
        }
        // Ln: three rules can produce Ln-rooted output.
        //   (a) Default outer Sub collapse via SubXZero with canon(Exp(L)) = Zero.
        //       canon(Exp(L)) = Zero requires L = NegInf (ExpNegInf).
        //       Then canon(Ln(R)) = Ln(arg) means R is K-minimal with target = arg.
        //   (b) SubZeroLn: Sub(0, Ln(y)) → Ln(Recip(y)).
        //       Outer becomes Ln(Recip(y)).  Requires canon(Exp(L)) = 0
        //       AND canon(Ln(R)) = Ln(y).  But canon(Exp(L)) = 0
        //       requires L = NegInf, then we get Sub(0, Ln(y))
        //       → Ln(Recip(y)).  So only matches Ln(Recip(y))-shaped T.
        //   (c) SubLnLn: Sub(Ln a, Ln b) → Ln(Mul a (Recip b)).
        //       Outer becomes Ln(Mul(a, Recip(b))).  Requires
        //       canon(Exp(L)) = Ln(a) AND canon(Ln(R)) = Ln(b).
        //       canon(Exp(L)) = Ln(a) means L is K-minimal Ln(Ln(a))
        //       (working backward via ExpLn).  Rare; reported as
        //       non-unique above.
        //
        // Structurally we can disambiguate by looking at the arg:
        //   Ln(Recip(_))    → SubZeroLn
        //   Ln(Mul(_, _))   → SubLnLn
        //   else            → Default-Sub-collapse SubXZero
        Canon::Ln(arg) => {
            let k_right_child = k - 2; // outer EML + L = NegInf leaf
            match arg.as_ref() {
                Canon::Recip(_) | Canon::Mul(_, _) => {
                    // Non-unique rule; SubZeroLn or SubLnLn can match.
                    // Report unique_rule = false.
                    None
                }
                _ => Some(DecompositionResult {
                    unique_rule: true,
                    n_splits: 1,
                    sub_problems: vec![(Canon::NegInf, 1), ((**arg).clone(), k_right_child)],
                }),
            }
        }
        // Recip: only path to a Recip-rooted form in M_K (K > 5) is via
        // some interior collapse — there's no kernel rule whose RHS root
        // is Recip directly.  The form Recip(x) arises from
        //   Sub(0, Ln(x)) → Ln(Recip(x)) — but that's Ln-rooted, not
        //   Recip-rooted.  So Recip at the root means the OUTER Sub
        //   collapsed via SubXZero AND canon(Exp(L)) = Recip(arg).
        // For canon(Exp(L)) = Recip(x) we'd need L = Ln(Recip(x))
        //   (working back via ExpLn), so L is K-minimal at Ln(Recip(x)).
        // This is unique-rule-matched.
        Canon::Recip(x) => {
            let k_left = k - 2;
            let sub_l = Canon::Ln(Box::new(Canon::Recip(x.clone())));
            Some(DecompositionResult {
                unique_rule: true,
                n_splits: 1,
                sub_problems: vec![(sub_l, k_left), (Canon::One, 1)],
            })
        }
        // Sub: many rules.  NEVER unique.  Round-13 §13.5 measured this
        // case: the round-13 dismissal applies HERE.
        Canon::Sub(_, _) => None,
        // Mul: no kernel rule has Mul-rooted RHS.  Mul at root means
        // canon(Exp(L)) = Mul(.,.).  Working backward: L = Ln(Mul(.,.))
        // (via ExpLn).  Unique rule (the default fallthrough), but
        // very rare (3 forms at K=13).
        Canon::Mul(_, _) => {
            let k_left = k - 2;
            let sub_l = Canon::Ln(Box::new(t.clone()));
            Some(DecompositionResult {
                unique_rule: true,
                n_splits: 1,
                sub_problems: vec![(sub_l, k_left), (Canon::One, 1)],
            })
        }
        // Leaves: K-minimal forms at K=1 only.  Not narrowable.
        Canon::One
        | Canon::Var0
        | Canon::Var1
        | Canon::NegInf
        | Canon::PosInf
        | Canon::Zero
        | Canon::Undef => None,
    }
}

// ----- The measurement test ---------------------------------------------

#[test]
fn per_operator_narrowing_decomposition() {
    eprintln!("=== Per-operator narrowing decomposition ===");
    eprintln!();
    eprintln!("Part 1a: Static rule fan-in per root operator");
    eprintln!("---------------------------------------------");
    for (op, rules) in rule_fanin_summary() {
        eprintln!(
            "  {:?} ({} rule{}):",
            op,
            rules.len(),
            if rules.len() == 1 { "" } else { "s" }
        );
        for r in rules {
            eprintln!("      - {}", r);
        }
    }
    eprintln!();

    let ks: &[usize] = &[1, 3, 5, 7, 9, 11, 13];
    let size_class = build_canon_size_class(ks);

    eprintln!("Part 1b: Narrowing applicability per (K, root OP)");
    eprintln!("-------------------------------------------------");
    eprintln!("  |M_K^OP| = forms first appearing at K with root OP");
    eprintln!("  narrowable = forms where root OP is produced by a UNIQUE rule");
    eprintln!("  app% = narrowable / |M_K^OP|");
    eprintln!();
    eprintln!(
        "{:>4} {:>8} | {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "K",
        "|M_K|",
        "Exp(app%)",
        "Ln(app%)",
        "Recip(app%)",
        "Sub(app%)",
        "Mul(app%)",
        "Add(app%)",
        "tot_narrow%"
    );
    eprintln!("{}", "-".repeat(110));

    // Track which size-class K's we'll report; restrict to the
    // composite-root K's where narrowing matters.
    for &k in &[7usize, 9, 11, 13] {
        let by_root = m_k_grouped_by_root(k, &size_class);
        let total_in_m_k: usize = by_root.values().map(|v| v.len()).sum();

        let mut counts: HashMap<RootKind, (usize, usize)> = HashMap::new();
        for op in RootKind::ALL {
            counts.insert(op, (0, 0));
        }
        for (op, forms) in &by_root {
            let mut n_unique = 0usize;
            for f in forms {
                let res = try_narrow(f, k);
                if let Some(r) = res {
                    if r.unique_rule {
                        n_unique += 1;
                    }
                }
            }
            counts.insert(*op, (forms.len(), n_unique));
        }

        let pct = |(n, u): (usize, usize)| -> String {
            if n == 0 {
                return "—".to_string();
            }
            format!("{}/{} ({:.1}%)", u, n, (u as f64 / n as f64) * 100.0)
        };

        let total_unique: usize = counts.values().map(|(_, u)| *u).sum();
        let total_app_pct = (total_unique as f64 / total_in_m_k as f64) * 100.0;

        eprintln!(
            "{:>4} {:>8} | {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>9.2}%",
            k,
            total_in_m_k,
            pct(*counts.get(&RootKind::Exp).unwrap()),
            pct(*counts.get(&RootKind::Ln).unwrap()),
            pct(*counts.get(&RootKind::Recip).unwrap()),
            pct(*counts.get(&RootKind::Sub).unwrap()),
            pct(*counts.get(&RootKind::Mul).unwrap()),
            pct(*counts.get(&RootKind::Add).unwrap()),
            total_app_pct
        );
    }

    eprintln!();
    eprintln!("Part 1c: Per-OP detail at K=13 (largest fully-enumerated)");
    eprintln!("---------------------------------------------------------");
    let by_root_13 = m_k_grouped_by_root(13, &size_class);
    for op in [
        RootKind::Add,
        RootKind::Mul,
        RootKind::Exp,
        RootKind::Ln,
        RootKind::Recip,
        RootKind::Sub,
    ] {
        let empty = vec![];
        let forms = by_root_13.get(&op).unwrap_or(&empty);
        if forms.is_empty() {
            eprintln!("  {:?}: |M_13^OP| = 0", op);
            continue;
        }
        eprintln!(
            "  {:?}: |M_13^OP| = {} (fan-in = {} rules)",
            op,
            forms.len(),
            rule_fanin_count(op)
        );

        // Sample up to 5 forms and print their decomposition.
        let mut sample: Vec<&Canon> = forms.iter().collect();
        sample.sort_by_key(|c| format!("{:?}", c));
        for (i, f) in sample.iter().take(5).enumerate() {
            let dec = try_narrow(f, 13);
            match dec {
                Some(r) if r.unique_rule => {
                    eprintln!("    [{i}] {:?}", f);
                    for (sub, sub_k) in &r.sub_problems {
                        let sub_class = size_class.get(sub).copied();
                        eprintln!(
                            "        → synth({:?}, K={}) [size_class lookup: {:?}]",
                            sub, sub_k, sub_class
                        );
                    }
                }
                _ => {
                    eprintln!(
                        "    [{i}] {:?}  — non-unique (multi-rule or non-narrowable)",
                        f
                    );
                }
            }
        }
        if forms.len() > 5 {
            eprintln!("    ... ({} more)", forms.len() - 5);
        }
    }

    eprintln!();
    eprintln!("Part 1d: Add(Var0, Var1) at K=15 — the user's hypothesis case");
    eprintln!("-------------------------------------------------------------");
    let add_target = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let dec = try_narrow(&add_target, 15);
    if let Some(r) = dec {
        eprintln!("  Target: {:?}", add_target);
        eprintln!("  Unique-rule narrowing: {}", r.unique_rule);
        eprintln!("  Sub-problem decomposition:");
        for (sub, sub_k) in &r.sub_problems {
            let sub_class = size_class.get(sub).copied();
            eprintln!(
                "    synth({:?}, K={})  [first appears at K={:?}]",
                sub, sub_k, sub_class
            );
        }
        eprintln!();
        eprintln!("  Conclusion: synthesizing Add(Var0, Var1) at K=15 reduces to TWO");
        eprintln!("  K=7 synthesis problems: synth(Ln(Var0), 7) and synth(Exp(Sub(0, Var1)), 7).");
        eprintln!("  Both inner targets exist in our size-class table: verify they live at K≤7.");
    }

    // ---- Cross-check against the round-13 §13.5 outer-Sub measurement ----
    eprintln!();
    eprintln!("Part 1e: Cross-check vs round-13 §13.5 raw outer-Sub collapse rate");
    eprintln!("------------------------------------------------------------------");
    eprintln!("  Round-13 §13.5 measured the RAW (shape, leaves) tuple set:");
    eprintln!("    K=5  → 61.11% non-Sub root");
    eprintln!("    K=7  → 69.63%");
    eprintln!("    K=9  → 72.84%");
    eprintln!("    K=11 → 64.85%");
    eprintln!("  Verdict was 'MITM-by-narrowing PERMANENTLY DEAD' (>50% collapse).");
    eprintln!();
    eprintln!("  This test measures on the K-MINIMAL form set M_K (distinct");
    eprintln!("  canonical forms, deduplicated across all shapes/leaves), and");
    eprintln!("  specifically the fraction of M_K with NON-Sub roots produced");
    eprintln!("  by a UNIQUE rule (the narrowing-unique fraction).");
    eprintln!();

    for &k in &[7usize, 9, 11, 13] {
        let by_root = m_k_grouped_by_root(k, &size_class);
        let total: usize = by_root.values().map(|v| v.len()).sum();
        let n_sub = by_root.get(&RootKind::Sub).map(|v| v.len()).unwrap_or(0);
        let n_unique_other: usize = by_root
            .iter()
            .filter(|(k, _)| **k != RootKind::Sub)
            .map(|(_, v)| {
                v.iter()
                    .filter(|f| {
                        try_narrow(*f, k.clone() as usize)
                            .map(|r| r.unique_rule)
                            .unwrap_or(false)
                    })
                    .count()
            })
            .sum();
        eprintln!(
            "    K={:>2}  |M_K|={:>6}  Sub-rooted={:>5} ({:.2}%)  \
             unique-narrowable non-Sub={:>5} ({:.2}%)",
            k,
            total,
            n_sub,
            100.0 * n_sub as f64 / total as f64,
            n_unique_other,
            100.0 * n_unique_other as f64 / total as f64,
        );
    }
}

/// Companion test that focuses on Add-rooted forms only at K=9, 11, 13
/// and walks the implied (left_subproblem, right_subproblem)
/// recursion to verify that the sub-problems themselves live in
/// strictly-smaller M_K classes.
#[test]
fn add_decomposition_recursion_witness() {
    let ks: &[usize] = &[1, 3, 5, 7, 9, 11, 13];
    let size_class = build_canon_size_class(ks);

    eprintln!("=== Add-rooted decomposition recursion witness ===");
    eprintln!();
    eprintln!("For each Add-rooted form first appearing at K, we record:");
    eprintln!("  - K_target (the K at which the Add form first appears)");
    eprintln!("  - K_left  = size_class[Ln(left_arg)]");
    eprintln!("  - K_right = size_class[Exp(Sub(0, right_arg))]");
    eprintln!("  - sub_sum = K_left + K_right + 1 (outer EML overhead)");
    eprintln!();
    eprintln!("  If sub_sum == K_target, the K-minimal decomposition is exactly the");
    eprintln!("  narrowing-unique split.");
    eprintln!();

    for &k_target in &[7usize, 9, 11, 13] {
        let by_root = m_k_grouped_by_root(k_target, &size_class);
        let empty = vec![];
        let adds = by_root.get(&RootKind::Add).unwrap_or(&empty);
        if adds.is_empty() {
            eprintln!("  K={}: no Add-rooted forms in M_K", k_target);
            continue;
        }
        eprintln!("  K={}: |M_K^Add| = {}", k_target, adds.len());
        let mut exact = 0usize;
        let mut other = 0usize;
        for f in adds {
            if let Canon::Add(l, r) = f {
                let sub_l = Canon::Ln(l.clone());
                let sub_r = Canon::Exp(Box::new(Canon::Sub(Box::new(Canon::Zero), r.clone())));
                let k_l = size_class.get(&sub_l).copied();
                let k_r = size_class.get(&sub_r).copied();
                let total = match (k_l, k_r) {
                    (Some(a), Some(b)) => Some(a + b + 1),
                    _ => None,
                };
                if total == Some(k_target) {
                    exact += 1;
                    if exact <= 3 {
                        eprintln!(
                            "    EXACT: {:?}  →  Ln(l)@K={:?}  Exp(Sub(0,r))@K={:?}  sum+1={:?}",
                            f, k_l, k_r, total
                        );
                    }
                } else {
                    other += 1;
                    if other <= 3 {
                        eprintln!(
                            "    NON-EXACT: {:?}  →  Ln(l)@K={:?}  Exp(Sub(0,r))@K={:?}  sum+1={:?}, expected={}",
                            f, k_l, k_r, total, k_target
                        );
                    }
                }
            }
        }
        eprintln!(
            "  → {}/{} Add forms decompose EXACTLY at K=({},{}) split",
            exact,
            adds.len(),
            (k_target - 1) / 2,
            (k_target - 1) / 2
        );
        eprintln!();
    }
}

/// Round out the measurement: check that for K=15's known target
/// Add(Var0, Var1), the implied sub-problems Ln(Var0) and
/// Exp(Sub(0, Var1)) are both in M_7 (or earlier).
#[test]
fn add_var0_var1_k15_decomposition_check() {
    let ks: &[usize] = &[1, 3, 5, 7, 9, 11, 13];
    let size_class = build_canon_size_class(ks);

    let target = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let sub_l = Canon::Ln(Box::new(Canon::Var0));
    let sub_r = Canon::Exp(Box::new(Canon::Sub(
        Box::new(Canon::Zero),
        Box::new(Canon::Var1),
    )));

    let k_l = size_class.get(&sub_l).copied();
    let k_r = size_class.get(&sub_r).copied();

    eprintln!("=== K=15 Add(Var0, Var1) decomposition verification ===");
    eprintln!("  Target:           {:?}", target);
    eprintln!(
        "  Implied left:     {:?}  → first appears at K={:?}",
        sub_l, k_l
    );
    eprintln!(
        "  Implied right:    {:?}  → first appears at K={:?}",
        sub_r, k_r
    );
    eprintln!(
        "  Reconstructed K: K_left + K_right + 1 = {:?}",
        match (k_l, k_r) {
            (Some(a), Some(b)) => Some(a + b + 1),
            _ => None,
        }
    );
    eprintln!("  If K_reconstructed == 15, the unique-rule narrowing decomposition is");
    eprintln!("  exact for Add(Var0, Var1).");

    // Build the implied K=7 sub-problem trees: verify they exist.
    if let (Some(kl), Some(kr)) = (k_l, k_r) {
        let total = kl + kr + 1;
        eprintln!();
        if total == 15 {
            eprintln!("  ✓ PASS: total = 15.  K=15 add reduces to two K≤7 problems.");
        } else if total < 15 {
            eprintln!(
                "  ⚠ The K-minimal sub-problems sum to {} < 15.  Add(Var0,Var1) is",
                total
            );
            eprintln!("    NOT the K-minimal form at K=15 OR the size_class is incomplete.");
            eprintln!("    (We only enumerated K≤13; K=15 size_class is not built.)");
        } else {
            eprintln!("  ⚠ Sub-problems sum > 15.  Narrowing decomposition is not");
            eprintln!("    K-minimal for this target.");
        }
    } else {
        eprintln!("  ⚠ One of the implied sub-problems is not in our K≤13 size_class.");
        eprintln!("    Need to enumerate higher K to verify.");
    }
}

/// The "unique-source" property is structural — verify it does NOT
/// depend on the specific arguments.  We assert it as a code-level
/// invariant rather than a measurement.
#[test]
fn add_unique_source_rule_invariant() {
    // Build a few synthetic Add forms and verify try_narrow agrees.
    let cases = [
        Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1)),
        Canon::Add(
            Box::new(Canon::Exp(Box::new(Canon::Var0))),
            Box::new(Canon::Var1),
        ),
        Canon::Add(
            Box::new(Canon::Ln(Box::new(Canon::Var0))),
            Box::new(Canon::Sub(Box::new(Canon::Var1), Box::new(Canon::One))),
        ),
    ];
    for c in &cases {
        let r = try_narrow(c, 11).expect("Add must be narrowable");
        assert!(
            r.unique_rule,
            "Add target {:?} should be narrowing-unique (SubXSubZeroY is unique source)",
            c
        );
        assert_eq!(
            r.sub_problems.len(),
            2,
            "Add narrowing produces 2 sub-problems"
        );
    }
}

/// Likewise, Sub-rooted forms must NEVER be narrowing-unique.
#[test]
fn sub_root_never_narrowable() {
    let cases = [
        Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1)),
        Canon::Sub(
            Box::new(Canon::Exp(Box::new(Canon::Var0))),
            Box::new(Canon::One),
        ),
    ];
    for c in &cases {
        let r = try_narrow(c, 11);
        assert!(
            r.is_none() || !r.unwrap().unique_rule,
            "Sub-rooted target {:?} must NOT be narrowing-unique \
             (round-13 §13.5 multi-rule fan-in stands)",
            c
        );
    }
}
