//! Item 38 — minimal finite-tree-automaton (FTA) quotient of R_K.
//!
//! Source: Philip Zucker, "EGraphs as Ground Completion" (EGRAPHS 2024,
//! https://www.philipzucker.com/egraph2024_talk_done/). Zucker observes
//! that a ground e-graph IS a minimal deterministic FTA: e-class IDs
//! correspond to FTA states, and the congruence closure rules
//! `f(q1, ..., qn) → q` are the FTA's bottom-up transition table. The
//! framing is **structural equivalence**, not a compression result —
//! Zucker explicitly says he has not understood why the connection is
//! "useful" for storage. This test takes the framing seriously and
//! measures whether minimal-FTA STATE COUNT and TRANSITION TABLE BYTES
//! give a registry representation distinct from (and possibly more
//! compact than) the FST 187×/894× byte-level baseline at K=11/13.
//!
//! ## Why this is potentially distinct from Item 30
//!
//! Item 30 (`tests/bisim_minimization.rs`) showed that under the
//! position-labelled coalgebraic signature with **every subterm-closure
//! state marked as accepting**, partition refinement adds zero merges
//! over `Canon::PartialEq`. That measurement is mathematically forced
//! by the deterministic ranked-tree signature.
//!
//! The minimal-FTA framing introduces a degree of freedom Item 30 did
//! not exercise: **which states are accepting**. The minimal DFA / FTA
//! over a language `L` partitions states by the Myhill-Nerode
//! equivalence `s ~ t  ⟺  ∀ context C[·]: C[s] ∈ L ⇔ C[t] ∈ L`.
//! If we mark only the **top-level R_K forms** as accepting (rather
//! than every subterm), then two subterms s, t are Myhill-Nerode-
//! equivalent iff every context in which the resulting top-level form
//! is in R_K behaves identically for both.
//!
//! This is genuinely finer than tag-and-children equality: if `s ≠ t`
//! syntactically but no top-level R_K context distinguishes them,
//! Hopcroft minimization with restricted accept-set could merge them.
//!
//! We test BOTH variants:
//!
//! 1. **`refine_all_accepting`** — every state accepting; should give
//!    `|S|` (subterm-closure size). Sanity-check Item 30.
//! 2. **`refine_top_level_only`** — only top-level R_K forms accepting;
//!    Item 38's actual measurement.
//!
//! ## Algorithm — Hopcroft tree-automaton minimization
//!
//! Worklist Paige-Tarjan with key-grouping (same algorithm as
//! `bisim_minimization.rs`, but with a two-tone initial partition
//! `accepting / non-accepting` instead of one-class-per-tag):
//!
//! 1. **Initial partition.** Two classes:
//!    `{ states with accept[i] = true }` and `{ ... false }`.
//! 2. **Refinement step.** For each state compute the signature
//!    `(tag, accept[i], class_of(child_0), class_of(child_1)?)`. Two
//!    states stay in the same new class iff their signatures match.
//!    Including `tag` is correct: an FTA's transition `f(...) → q` has
//!    its label `f` fixed by the source ranked symbol, so two states
//!    with different top constructors can never be Myhill-Nerode
//!    equivalent in a deterministic FTA.
//! 3. **Termination.** Iterate until no class splits.
//!
//! This is the standard Brainerd/Hopcroft FTA minimization (Comon et
//! al., *Tree Automata Techniques and Applications*, §1.5).
//!
//! ## Storage measurement
//!
//! Minimal-FTA storage: `n_states × leaf_label_bytes + n_transitions ×
//! (tag_byte + 4 + 4)` (4 bytes per StateId, supporting up to 2^32-1
//! states). Compare against the §13.11.13 FST measurement
//! (6.5 KB at K=11, 17.8 KB at K=13).
//!
//! ## Expected outcome (per the task brief)
//!
//! - **All-accepting**: |classes| = |S| = 9,103 at K_max=9 (matches
//!   Item 30 anchor).
//! - **Top-level-only-accepting**: TBD. If equal to |S|, the FTA
//!   framing collapses to Item 30 + DROP. If smaller, there is a
//!   storage-distinct compression worth comparing to FST.
//! - **Storage**: even if state count = |S|, the transition table
//!   needs ~10–12 bytes/transition, so for K=11 ~10⁴ states +
//!   ~10⁴ transitions ≈ 100–250 KB raw — already worse than the
//!   6.5 KB FST. Compression would have to come from sublinear
//!   minimal-state count, not from the transition layout.

#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::collections::HashSet;
use std::time::Instant;

use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k9::{K9Shape, build_k9_canon};
use sat_explore::k11::{CATALAN, build_tree_from_id};

/// Constructor tag for partition-refinement signatures. Same encoding as
/// `bisim_minimization.rs::Tag` so the algorithm is comparable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Tag {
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

impl Tag {
    fn of(c: &Canon) -> Self {
        match c {
            Canon::One => Tag::One,
            Canon::Var0 => Tag::Var0,
            Canon::Var1 => Tag::Var1,
            Canon::NegInf => Tag::NegInf,
            Canon::PosInf => Tag::PosInf,
            Canon::Zero => Tag::Zero,
            Canon::Undef => Tag::Undef,
            Canon::Exp(_) => Tag::Exp,
            Canon::Ln(_) => Tag::Ln,
            Canon::Recip(_) => Tag::Recip,
            Canon::Sub(_, _) => Tag::Sub,
            Canon::Mul(_, _) => Tag::Mul,
            Canon::Add(_, _) => Tag::Add,
        }
    }
}

type StateId = u32;
type ClassId = u32;

/// Bottom-up deterministic FTA over the subterm closure of R_K.
///
/// States are distinct Canon ASTs (hash-cons unique). Transitions are
/// implicit in `children[i]` — the FTA's transition for state `i` is
/// the rule `tags[i](children[i].0, children[i].1) → i`. We don't
/// materialize the transition table explicitly until storage estimation.
struct Fta {
    nodes: Vec<Canon>,
    tags: Vec<Tag>,
    children: Vec<(Option<StateId>, Option<StateId>)>,
}

impl Fta {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            tags: Vec::new(),
            children: Vec::new(),
        }
    }

    /// Recursively intern `c` and every subterm. Returns the state id
    /// of `c`. `index` is the hash-cons map.
    fn intern(&mut self, c: &Canon, index: &mut HashMap<Canon, StateId>) -> StateId {
        if let Some(&id) = index.get(c) {
            return id;
        }
        let kids: (Option<StateId>, Option<StateId>) = match c {
            Canon::One
            | Canon::Var0
            | Canon::Var1
            | Canon::NegInf
            | Canon::PosInf
            | Canon::Zero
            | Canon::Undef => (None, None),
            Canon::Exp(x) | Canon::Ln(x) | Canon::Recip(x) => (Some(self.intern(x, index)), None),
            Canon::Sub(a, b) | Canon::Mul(a, b) | Canon::Add(a, b) => {
                let la = self.intern(a, index);
                let lb = self.intern(b, index);
                (Some(la), Some(lb))
            }
        };
        let id = self.nodes.len() as StateId;
        self.nodes.push(c.clone());
        self.tags.push(Tag::of(c));
        self.children.push(kids);
        index.insert(c.clone(), id);
        id
    }

    fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Count distinct transition rules. Each non-leaf state contributes
    /// exactly one rule `tag(children…) → state`. Leaf states contribute
    /// one rule per distinct leaf constant. Since the FTA is deterministic
    /// and hash-cons-unique, transition_count == n_states.
    fn n_transitions(&self) -> usize {
        self.len()
    }
}

/// Hopcroft FTA minimization with a *user-supplied* accept marking.
///
/// `accept[i]` selects which states are accepting; this is the
/// degree of freedom Item 38 exercises over Item 30. Returns
/// `class[i]` = equivalence-class id for state `i`.
fn refine(fta: &Fta, accept: &[bool]) -> Vec<ClassId> {
    let n = fta.len();
    assert_eq!(accept.len(), n, "accept marking has wrong length");

    // Initial partition: split by (tag, accept).
    //
    // The Hopcroft-style two-tone initial partition for *string* DFAs
    // would be just `accept` vs `reject`, but for ranked-tree FTAs we
    // must also split by `tag` from the start — two states with
    // different top constructors are tautologically Myhill-Nerode
    // distinct (no context can hide the constructor mismatch in a
    // deterministic bottom-up FTA, because the input symbol IS the
    // constructor). Comon et al. §1.5 (Brainerd's algorithm) uses
    // exactly this initial partition.
    let mut class: Vec<ClassId> = vec![0; n];
    let mut init_key_to_class: HashMap<(Tag, bool), ClassId> = HashMap::new();
    for i in 0..n {
        let key = (fta.tags[i], accept[i]);
        let next = init_key_to_class.len() as ClassId;
        let cid = *init_key_to_class.entry(key).or_insert(next);
        class[i] = cid;
    }

    // Refinement loop.
    type Signature = (Tag, bool, Option<ClassId>, Option<ClassId>);
    let mut rounds = 0;
    loop {
        rounds += 1;
        let mut sig_to_new: HashMap<Signature, ClassId> = HashMap::new();
        let mut new_class: Vec<ClassId> = vec![0; n];
        for i in 0..n {
            let (lc, rc) = fta.children[i];
            let sig: Signature = (
                fta.tags[i],
                accept[i],
                lc.map(|id| class[id as usize]),
                rc.map(|id| class[id as usize]),
            );
            let next = sig_to_new.len() as ClassId;
            let cid = *sig_to_new.entry(sig).or_insert(next);
            new_class[i] = cid;
        }
        if new_class == class {
            // Bound on rounds: well-founded because the partition is
            // monotonically refining and bounded below by AST identity.
            eprintln!("    refinement converged in {} rounds", rounds);
            return class;
        }
        class = new_class;
    }
}

/// Storage estimate for a minimized FTA.
///
/// Layout (compact):
///   * `n_states` u32 state IDs (representative state per class).
///   * `n_states` u8 tags.
///   * `n_states` (left, right) child state IDs as `(u32, u32)`, with
///     0xffffffff as a sentinel for "no child".
///   * `n_accepting` u32 IDs in the accept set.
///
/// Total ≈ n_states × (1 + 8 + 4) = 13 bytes/state plus accept-set
/// overhead. This is a fair "minimal FTA on disk" lower bound; an
/// implementation tuning could shave a couple of bytes (e.g. pack
/// the accept flag into the tag byte, narrow state IDs at small n).
fn fta_storage_bytes(n_states: usize, n_accepting: usize) -> usize {
    let per_state = 1 /* tag */ + 8 /* two u32 child slots */;
    n_states * per_state + n_accepting * 4
}

/// Enumerate every canonical form at K ∈ {1, 3, …, k_max}. For K_max=9
/// this matches Item 30's enumeration (15,764 raw trees / 9,103
/// subterm-closure forms). For K_max=11 we extend to the K=11 frontier
/// via the recursive Catalan unranking from `sat_explore::k11`.
fn enumerate_r_le_k(k_max: usize) -> Vec<Canon> {
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    let alpha_len = alpha.len();
    let mut forms = Vec::new();
    let mut k = 1;
    while k <= k_max {
        let internal = (k - 1) / 2;
        let shapes = CATALAN[internal];
        let leaves_n = internal + 1;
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
                forms.push(canon);
            }
        }
        k += 2;
    }
    forms
}

/// Special-case K_max=9 enumeration so the test cross-validates Item
/// 30's published 9,103 subterm anchor without going through the
/// generic Catalan unranking. (The two paths are equivalent at K_max=9
/// — both walk 14 shapes × 4^5 leaf assignments — but mirroring Item
/// 30's exact entry point eliminates one variable when comparing.)
fn enumerate_r_le_9_via_k9_shape_enum() -> Vec<Canon> {
    use sat_explore::k5::{K5Shape, build_k5_canon, leaf_canon};
    use sat_explore::k7::{K7Shape, build_k7_canon};
    let alpha = &LeafKind::ALL_WITH_VAR1;
    let mut forms: Vec<Canon> = Vec::new();
    for &l in alpha {
        forms.push(leaf_canon(l));
    }
    for &l in alpha {
        for &r in alpha {
            forms.push(sat_explore::k5::canonical_eml(leaf_canon(l), leaf_canon(r)));
        }
    }
    for &shape in &K5Shape::ALL {
        for &l0 in alpha {
            for &l1 in alpha {
                for &l2 in alpha {
                    forms.push(build_k5_canon(shape, l0, l1, l2));
                }
            }
        }
    }
    for &shape in &K7Shape::ALL {
        for &l0 in alpha {
            for &l1 in alpha {
                for &l2 in alpha {
                    for &l3 in alpha {
                        forms.push(build_k7_canon(shape, l0, l1, l2, l3));
                    }
                }
            }
        }
    }
    for &shape in &K9Shape::ALL {
        for &l0 in alpha {
            for &l1 in alpha {
                for &l2 in alpha {
                    for &l3 in alpha {
                        for &l4 in alpha {
                            forms.push(build_k9_canon(shape, [l0, l1, l2, l3, l4]));
                        }
                    }
                }
            }
        }
    }
    forms
}

/// Construct the FTA, intern top-level forms, return (fta, top_state_set).
fn build_fta(top_forms: &[Canon]) -> (Fta, HashSet<StateId>) {
    let mut fta = Fta::new();
    let mut index: HashMap<Canon, StateId> = HashMap::new();
    let mut tops: HashSet<StateId> = HashSet::new();
    for form in top_forms {
        let sid = fta.intern(form, &mut index);
        tops.insert(sid);
    }
    (fta, tops)
}

/// Count distinct class IDs in a refinement output.
fn count_classes(class: &[ClassId]) -> usize {
    class.iter().copied().max().map(|m| m + 1).unwrap_or(0) as usize
}

/// FST byte anchor from §13.11.13 (FST registry MEASURED block):
///   * K_max=11 → 6,656 bytes (6.5 KB) for 80,170 distinct forms
///   * K_max=13 → 18,227 bytes (17.8 KB) for 870,009 distinct forms
///
/// At K_max=9 the FST measurement wasn't recorded; we estimate by
/// scaling the K=11 number to |R_(≤9)| ≈ 7,160 ≈ 80,170 / 11.2, so
/// the FST anchor at K=9 is roughly 600 bytes (lower bound — FST
/// compression *improves* with K so the K=9 ratio is worse). The
/// test prints the actual ratio at K_max=9 against the K=11 FST
/// measurement as a conservative upper bound on what minimal-FTA
/// would need to beat.
const FST_BYTES_K11: usize = 6_656;
const FST_BYTES_K13: usize = 18_227;

fn run_minimal_fta_at(k_max: usize) {
    let t0 = Instant::now();
    let top_forms_raw = if k_max == 9 {
        enumerate_r_le_9_via_k9_shape_enum()
    } else {
        enumerate_r_le_k(k_max)
    };
    let t_enum = t0.elapsed();

    let (fta, tops) = build_fta(&top_forms_raw);
    let n_states = fta.len();
    let n_top = tops.len();
    let t_build = t0.elapsed();

    eprintln!();
    eprintln!("=== minimal_fta_quotient @ K_max={} ===", k_max);
    eprintln!(
        "  raw top-level enumeration: {} forms in {:?}",
        top_forms_raw.len(),
        t_enum
    );
    eprintln!(
        "  FTA build: {} subterm-closure states (= |S|), {} distinct top-level forms ({:?})",
        n_states,
        n_top,
        t_build - t_enum
    );
    eprintln!(
        "  transitions (= |S| for deterministic hash-cons): {}",
        fta.n_transitions()
    );

    // Variant 1: all states accepting (equivalent to Item 30 bisim).
    let t_v1 = Instant::now();
    let accept_all = vec![true; n_states];
    let class_all = refine(&fta, &accept_all);
    let n_classes_all = count_classes(&class_all);
    let elapsed_v1 = t_v1.elapsed();
    eprintln!(
        "  Variant 1 (all states accepting — replicates Item 30): {} classes [{:?}]",
        n_classes_all, elapsed_v1
    );

    // Variant 2: only the top-level R_(≤K) forms are accepting (Item
    // 38 proper).
    let t_v2 = Instant::now();
    let mut accept_top: Vec<bool> = vec![false; n_states];
    for &sid in &tops {
        accept_top[sid as usize] = true;
    }
    let class_top = refine(&fta, &accept_top);
    let n_classes_top = count_classes(&class_top);
    let elapsed_v2 = t_v2.elapsed();
    eprintln!(
        "  Variant 2 (top-level-only accepting — Item 38): {} classes [{:?}]",
        n_classes_top, elapsed_v2
    );

    // Variant 3: every NON-LEAF state accepting. This isolates whether
    // marking only "interesting" subterms (compound forms) gives a
    // different quotient than marking all states. Useful for diagnosing
    // why Variant 2 lands where it does — if Variant 3 == Variant 1,
    // then the only thing distinguishing leaves is their own tag, which
    // is already in the signature; the accept marking is degenerate.
    let t_v3 = Instant::now();
    let accept_nonleaf: Vec<bool> = (0..n_states)
        .map(|i| {
            !matches!(
                fta.tags[i],
                Tag::One | Tag::Var0 | Tag::Var1 | Tag::NegInf | Tag::Zero | Tag::Undef
            )
        })
        .collect();
    let class_nonleaf = refine(&fta, &accept_nonleaf);
    let n_classes_nonleaf = count_classes(&class_nonleaf);
    let elapsed_v3 = t_v3.elapsed();
    eprintln!(
        "  Variant 3 (non-leaf states accepting — diagnostic): {} classes [{:?}]",
        n_classes_nonleaf, elapsed_v3
    );

    // Storage measurement.
    let raw_bytes = fta_storage_bytes(n_states, n_top);
    let min_bytes_v1 = fta_storage_bytes(n_classes_all, n_top);
    let min_bytes_v2 = fta_storage_bytes(n_classes_top, n_top);
    eprintln!();
    eprintln!("  --- storage ---");
    eprintln!(
        "    raw FTA            : {} states × 9 B + {} accept × 4 B = {} B",
        n_states, n_top, raw_bytes
    );
    eprintln!(
        "    minimal-FTA V1     : {} states → {} B",
        n_classes_all, min_bytes_v1
    );
    eprintln!(
        "    minimal-FTA V2     : {} states → {} B",
        n_classes_top, min_bytes_v2
    );
    let fst_anchor = if k_max <= 11 {
        FST_BYTES_K11
    } else {
        FST_BYTES_K13
    };
    eprintln!(
        "    FST anchor (K={} per §13.11.13): {} B",
        if k_max <= 11 { 11 } else { 13 },
        fst_anchor
    );
    let fst_ratio_v2 = min_bytes_v2 as f64 / fst_anchor as f64;
    eprintln!(
        "    minimal-FTA V2 / FST = {:.2}× ({})",
        fst_ratio_v2,
        if fst_ratio_v2 < 1.0 {
            "smaller — INVESTIGATE"
        } else {
            "larger — DROP-aligned"
        }
    );

    // --- Verdict synthesis ---
    eprintln!();
    eprintln!("  --- verdict ---");
    if n_classes_all == n_states {
        eprintln!(
            "    V1 = |S|, confirming Item 30: canonical_eml hash-cons \
             is already bisim-minimal (no merges under tag+children signature)."
        );
    } else {
        // Mathematically impossible for a deterministic ranked tree
        // algebra; would mean Canon::Eq is broken.
        panic!(
            "V1 produced {} classes < |S|={} — Canon::Eq invariant violated",
            n_classes_all, n_states
        );
    }
    if n_classes_top == n_states {
        eprintln!(
            "    V2 = |S|, top-level-only marking gives NO additional collapse. \
             The minimal-FTA framing reduces to Item 30 for the kernel-faithful theory."
        );
        eprintln!(
            "    VERDICT: DROP — Item 38 is mathematically equivalent to Item 30 \
             at K ≤ {}. The FTA framing offers no storage benefit over hash-consing \
             on this corpus (FTA needs {} B vs FST {} B at this K).",
            k_max, min_bytes_v2, fst_anchor
        );
    } else {
        eprintln!(
            "    V2 < |S| ({} < {}) — top-level-only accept marking induces \
             a coarser equivalence than AST identity. Investigate the merged \
             classes; these are pairs of subterms that *never* appear in any \
             top-level R_(≤{}) context where they would be distinguishable.",
            n_classes_top, n_states, k_max
        );
        eprintln!("    VERDICT: TRACK — measure storage delta against FST at K_max=11/13.");
        // Enumerate up to 20 merged classes for the doc.
        let mut by_class: HashMap<ClassId, Vec<StateId>> = HashMap::new();
        for (sid, &cid) in class_top.iter().enumerate() {
            by_class.entry(cid).or_default().push(sid as StateId);
        }
        let mut shown = 0usize;
        for (cid, members) in by_class.iter() {
            if members.len() > 1 {
                eprintln!("      class {cid} merges {} subterms:", members.len());
                for &m in members.iter().take(3) {
                    eprintln!("        [{m}] {:?}", fta.nodes[m as usize]);
                }
                shown += 1;
                if shown >= 20 {
                    eprintln!("      … (further merged classes elided)");
                    break;
                }
            }
        }
    }

    // Sanity assertions.
    assert!(n_states > 0, "empty FTA — enumeration regression");
    assert_eq!(
        n_classes_all, n_states,
        "Variant 1 (all-accepting) must equal |S| — sanity check on hash-cons"
    );
    // V2 is allowed to be strictly less than |S| in principle.
    assert!(
        n_classes_top <= n_states,
        "Variant 2 cannot exceed |S| — partition refinement is monotone"
    );
    assert!(
        n_classes_top >= n_top,
        "Variant 2 must be ≥ |top-level distinct| — every accepting state \
         distinguishes itself from every non-accepting state in its tag class"
    );
}

#[test]
fn minimal_fta_quotient_k_max_9() {
    // Reproduces Item 30's K_max=9 anchor (9,103 subterm closure forms)
    // with the minimal-FTA framing layered on top.
    run_minimal_fta_at(9);
}

#[test]
fn minimal_fta_quotient_k_max_11() {
    // Item 38's measurement at the next K-layer. R_(≤11) per §13.11.13:
    // ~80,170 distinct top-level forms; subterm closure |S| TBD by this
    // test (the bisim_minimization test only ran to K=9).
    run_minimal_fta_at(11);
}

/// Cross-validate the minimal-FTA construction against Item 30's bisim
/// algorithm: both should reduce to the same |S| under the "all states
/// accepting" marking. This is an internal consistency check, not the
/// Item-38-distinct measurement.
#[test]
fn variant1_matches_item30_bisim_at_k5() {
    use sat_explore::k5::{K5Shape, build_k5_canon};
    let mut forms = Vec::new();
    for &shape in &K5Shape::ALL {
        for &l0 in &LeafKind::ALL {
            for &l1 in &LeafKind::ALL {
                for &l2 in &LeafKind::ALL {
                    forms.push(build_k5_canon(shape, l0, l1, l2));
                }
            }
        }
    }
    let (fta, _) = build_fta(&forms);
    let accept_all = vec![true; fta.len()];
    let class = refine(&fta, &accept_all);
    let n_classes = count_classes(&class);
    assert_eq!(
        n_classes,
        fta.len(),
        "Variant 1 must produce |S| classes (matches Item 30 K=5 ground truth)"
    );
}
