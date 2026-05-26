//! Item 41 (§13.11.15 / round-14) — **Formal Concept Analysis (FCA) on R_K**.
//!
//! Question: can we build a useful concept lattice over the canonical
//! forms in R_K with structural predicates as attributes, and does that
//! lattice support symbolic queries (e.g., "all R_K forms with Sub at
//! root AND Var0 as some leaf") faster than the FST + linear scan
//! baseline?
//!
//! **Approach.** Following Ganter & Wille, "Formal Concept Analysis"
//! (Springer 1999) and Ganter & Kuznetsov, "Pattern Structures and Their
//! Projections" (ICCS 2001 LNCS 2120):
//!
//! 1. Define a *formal context* `(G, M, I)` where
//!    - `G` (objects) = canonical forms in R_K
//!    - `M` (attributes) = structural predicates over `Canon`
//!    - `I ⊆ G × M` is the incidence relation
//! 2. Compute the concept lattice via **NextClosure** (Ganter 1984,
//!    "Two basic algorithms in concept analysis", reprinted ICFCA 2010).
//!    Output: every formal concept `(A, B)` where `A = B'` and `B = A'`
//!    (the Galois closure operators).
//! 3. Index the concepts by attribute-set so symbolic queries reduce to
//!    intersections of pre-computed extents.
//!
//! **Why this is more than "FCA doesn't compress".** The value
//! claim under evaluation is *symbolic query support*: an FST/perfect-
//! hash map only answers `canon ∈ R_K?`. FCA's pre-built lattice can
//! answer *intensional* queries — "the forms satisfying predicate
//! conjunction B" — by following the lattice's join/meet structure.
//!
//! **Scaling note.** NextClosure is `O(|G| · |M|² · |L|)` where
//! `|L|` is the number of concepts. The concept count is bounded
//! above by `2^|M|` but typically much smaller for real-world
//! contexts. We measure |L| at K=5, K=7, K=9 and extrapolate.
//!
//! Run: `cargo test -p sat-explore --release --test fca_concept_lattice -- --nocapture`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::time::Instant;

use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{CATALAN, build_tree_from_id};

// ============================================================================
// 1. Structural attributes (the `M` set).
// ============================================================================
//
// Each attribute is a boolean predicate on `Canon`. The attribute index
// is the position in `ATTRIBUTES`. Keep this set small (~16) so the
// formal context has reasonable shape and NextClosure terminates in
// seconds even at K=9.

type AttrFn = fn(&Canon) -> bool;

#[derive(Clone, Copy)]
struct Attr {
    name: &'static str,
    eval: AttrFn,
}

const ATTRIBUTES: &[Attr] = &[
    Attr {
        name: "has-Exp-anywhere",
        eval: has_exp_anywhere,
    },
    Attr {
        name: "has-Ln-anywhere",
        eval: has_ln_anywhere,
    },
    Attr {
        name: "has-Recip-anywhere",
        eval: has_recip_anywhere,
    },
    Attr {
        name: "has-Sub-anywhere",
        eval: has_sub_anywhere,
    },
    Attr {
        name: "has-Mul-anywhere",
        eval: has_mul_anywhere,
    },
    Attr {
        name: "has-Add-anywhere",
        eval: has_add_anywhere,
    },
    Attr {
        name: "Sub-at-root",
        eval: sub_at_root,
    },
    Attr {
        name: "Exp-at-root",
        eval: exp_at_root,
    },
    Attr {
        name: "Ln-at-root",
        eval: ln_at_root,
    },
    Attr {
        name: "Recip-at-root",
        eval: recip_at_root,
    },
    Attr {
        name: "has-Var0-leaf",
        eval: has_var0_leaf,
    },
    Attr {
        name: "has-Var1-leaf",
        eval: has_var1_leaf,
    },
    Attr {
        name: "has-NegInf-leaf",
        eval: has_neginf_leaf,
    },
    Attr {
        name: "has-Zero-leaf",
        eval: has_zero_leaf,
    },
    Attr {
        name: "depth-ge-2",
        eval: depth_ge_2,
    },
    Attr {
        name: "depth-ge-3",
        eval: depth_ge_3,
    },
];

fn has_exp_anywhere(c: &Canon) -> bool {
    walk_any(c, &|n| matches!(n, Canon::Exp(_)))
}
fn has_ln_anywhere(c: &Canon) -> bool {
    walk_any(c, &|n| matches!(n, Canon::Ln(_)))
}
fn has_recip_anywhere(c: &Canon) -> bool {
    walk_any(c, &|n| matches!(n, Canon::Recip(_)))
}
fn has_sub_anywhere(c: &Canon) -> bool {
    walk_any(c, &|n| matches!(n, Canon::Sub(_, _)))
}
fn has_mul_anywhere(c: &Canon) -> bool {
    walk_any(c, &|n| matches!(n, Canon::Mul(_, _)))
}
fn has_add_anywhere(c: &Canon) -> bool {
    walk_any(c, &|n| matches!(n, Canon::Add(_, _)))
}

fn sub_at_root(c: &Canon) -> bool {
    matches!(c, Canon::Sub(_, _))
}
fn exp_at_root(c: &Canon) -> bool {
    matches!(c, Canon::Exp(_))
}
fn ln_at_root(c: &Canon) -> bool {
    matches!(c, Canon::Ln(_))
}
fn recip_at_root(c: &Canon) -> bool {
    matches!(c, Canon::Recip(_))
}

fn has_var0_leaf(c: &Canon) -> bool {
    walk_any(c, &|n| matches!(n, Canon::Var0))
}
fn has_var1_leaf(c: &Canon) -> bool {
    walk_any(c, &|n| matches!(n, Canon::Var1))
}
fn has_neginf_leaf(c: &Canon) -> bool {
    walk_any(c, &|n| matches!(n, Canon::NegInf))
}
fn has_zero_leaf(c: &Canon) -> bool {
    walk_any(c, &|n| matches!(n, Canon::Zero))
}

fn depth(c: &Canon) -> u32 {
    match c {
        Canon::One
        | Canon::Var0
        | Canon::Var1
        | Canon::NegInf
        | Canon::PosInf
        | Canon::Zero
        | Canon::Undef => 0,
        Canon::Exp(x) | Canon::Ln(x) | Canon::Recip(x) => 1 + depth(x),
        Canon::Sub(a, b) | Canon::Mul(a, b) | Canon::Add(a, b) => {
            1 + std::cmp::max(depth(a), depth(b))
        }
    }
}
fn depth_ge_2(c: &Canon) -> bool {
    depth(c) >= 2
}
fn depth_ge_3(c: &Canon) -> bool {
    depth(c) >= 3
}

fn walk_any(c: &Canon, pred: &dyn Fn(&Canon) -> bool) -> bool {
    if pred(c) {
        return true;
    }
    match c {
        Canon::One
        | Canon::Var0
        | Canon::Var1
        | Canon::NegInf
        | Canon::PosInf
        | Canon::Zero
        | Canon::Undef => false,
        Canon::Exp(x) | Canon::Ln(x) | Canon::Recip(x) => walk_any(x, pred),
        Canon::Sub(a, b) | Canon::Mul(a, b) | Canon::Add(a, b) => {
            walk_any(a, pred) || walk_any(b, pred)
        }
    }
}

// ============================================================================
// 2. Formal context construction.
// ============================================================================
//
// We represent each object's attribute set as a `u32` bitmask (we have
// |M| ≤ 16). This makes the Galois closure operations trivial bitwise
// ops, which matters because NextClosure calls them O(|G| · |M|) times.

const MAX_ATTRS: usize = 32;

type AttrMask = u32;

/// Enumerate the |R_K| canonical forms reachable by K-tree trees of
/// `internal = (k-1)/2` internal EML nodes over the 4-element alphabet.
fn enumerate_r_k(k: usize) -> Vec<Canon> {
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    let alpha_len = alpha.len();
    let internal = (k - 1) / 2;
    let shapes = CATALAN[internal];
    let leaves_n = internal + 1;
    let combos = alpha_len.pow(leaves_n as u32);

    let mut distinct: HashSet<Canon> = HashSet::new();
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
            distinct.insert(canon);
        }
    }
    distinct.into_iter().collect()
}

fn build_attr_mask(c: &Canon) -> AttrMask {
    assert!(ATTRIBUTES.len() <= MAX_ATTRS);
    let mut m: AttrMask = 0;
    for (i, a) in ATTRIBUTES.iter().enumerate() {
        if (a.eval)(c) {
            m |= 1 << i;
        }
    }
    m
}

/// Formal context: object i has attribute mask `obj_attrs[i]`.
struct Context {
    objects: Vec<Canon>,
    obj_attrs: Vec<AttrMask>,
    n_attrs: usize,
    full_attr_mask: AttrMask,
}

impl Context {
    fn build(objects: Vec<Canon>) -> Self {
        let obj_attrs: Vec<AttrMask> = objects.iter().map(build_attr_mask).collect();
        let n_attrs = ATTRIBUTES.len();
        let full_attr_mask: AttrMask = if n_attrs == 32 {
            !0
        } else {
            (1u32 << n_attrs) - 1
        };
        Context {
            objects,
            obj_attrs,
            n_attrs,
            full_attr_mask,
        }
    }

    /// Galois operator `B ↦ B'` (intent → extent): set of objects whose
    /// attribute set is a *superset* of `B`. Returned as a sorted Vec of
    /// object indices (we use Vec because Vec is hashable via tuple sort,
    /// not because we need ordering for the algorithm).
    fn extent_of(&self, b: AttrMask) -> Vec<u32> {
        let mut out = Vec::new();
        for (i, &m) in self.obj_attrs.iter().enumerate() {
            if (m & b) == b {
                out.push(i as u32);
            }
        }
        out
    }

    /// Galois operator `A ↦ A'` (extent → intent): intersection of the
    /// attribute sets of all objects in `A`. If `A` is empty the result
    /// is the full attribute set (M).
    fn intent_of(&self, a: &[u32]) -> AttrMask {
        if a.is_empty() {
            return self.full_attr_mask;
        }
        let mut m = self.obj_attrs[a[0] as usize];
        for &idx in &a[1..] {
            m &= self.obj_attrs[idx as usize];
            if m == 0 {
                return 0;
            }
        }
        m
    }

    /// Closure of a candidate intent: `B'' = (B')'`. The fundamental FCA
    /// fixpoint. A set `B` is *closed* iff `B'' = B`.
    fn close(&self, b: AttrMask) -> AttrMask {
        let ext = self.extent_of(b);
        self.intent_of(&ext)
    }
}

// ============================================================================
// 3. NextClosure (Ganter 1984).
// ============================================================================
//
// Enumerate all closed attribute sets (= concept intents) in
// lectic order — i.e. in the canonical order induced by treating
// attribute sets as bit-vectors and ordering them by their "first
// differing high bit". Per Ganter & Wille 1999 Theorem 17 the algorithm
// is correct and emits each concept exactly once.
//
// Implementation matches Algorithm 1 of Ganter, "Two basic algorithms
// in concept analysis," reprinted as ICFCA 2010 LNAI 5986. Pseudocode:
//
//   start with B := {}''  (i.e. close of empty intent)
//   while B != M:
//     for i from m-1 down to 0:
//       if i ∈ B: continue (we look for places to "add" attr i)
//       D := close(B ∩ {0,...,i-1} ∪ {i})
//       if D ∖ B has its smallest element equal to i: B := D; break
//     else: stop  (no more concepts)
//
// We code attribute sets as little-endian bitmasks; "lectic <" with
// respect to attribute order 0 < 1 < ... < m-1 means "smaller in the
// lectic order"; in bitmask terms it's:
//   B <_lectic D  iff  let i = min(D ∖ B); then (B ∩ {0,...,i-1}) == (D ∩ {0,...,i-1}).

fn next_closure_step(ctx: &Context, b: AttrMask) -> Option<AttrMask> {
    // Iterate i = m-1 ... 0 looking for the largest position where we
    // can "increment" the lectic order.
    for i in (0..ctx.n_attrs).rev() {
        if b & (1 << i) != 0 {
            continue;
        }
        let prefix_mask = (1u32 << i) - 1; // bits 0..i-1
        let candidate = (b & prefix_mask) | (1 << i);
        let closed = ctx.close(candidate);
        // Check that closed's "new bit" (relative to b) is exactly i —
        // equivalently, closed ∩ {0,...,i-1} == b ∩ {0,...,i-1}.
        // (Ganter & Wille 1999 §3.2 Definition 17.)
        if (closed & prefix_mask) == (b & prefix_mask) {
            return Some(closed);
        }
    }
    None
}

/// Enumerate all closed intents starting from the bottom concept
/// (intent = close(empty)). Returns the list of concept intents in
/// lectic order.
fn enumerate_concepts(ctx: &Context) -> Vec<AttrMask> {
    let mut concepts = Vec::new();
    let mut b = ctx.close(0); // bottom concept (every M_object-derivable intent)
    concepts.push(b);
    while b != ctx.full_attr_mask {
        match next_closure_step(ctx, b) {
            Some(next) => {
                concepts.push(next);
                b = next;
            }
            None => break,
        }
    }
    concepts
}

// ============================================================================
// 4. Lattice statistics + symbolic-query interface.
// ============================================================================

/// A concept is the pair (extent, intent). We store both because
/// queries hit extents while the lattice traversal hits intents.
#[derive(Clone)]
struct Concept {
    intent: AttrMask,
    extent: Vec<u32>,
}

fn build_concepts(ctx: &Context) -> Vec<Concept> {
    enumerate_concepts(ctx)
        .into_iter()
        .map(|intent| {
            let extent = ctx.extent_of(intent);
            Concept { intent, extent }
        })
        .collect()
}

/// Format a bitmask using `ATTRIBUTES[i].name` separators.
fn fmt_intent(m: AttrMask) -> String {
    let mut parts = Vec::new();
    for (i, a) in ATTRIBUTES.iter().enumerate() {
        if m & (1u32 << i) != 0 {
            parts.push(a.name);
        }
    }
    if parts.is_empty() {
        "(empty)".into()
    } else {
        parts.join(", ")
    }
}

/// "Smallest concept containing intent `b`" = the unique concept whose
/// intent is the closure of `b`. (Galois connection: `B ⊆ B''`, and
/// `B''` is the smallest closed superset.)
fn concept_containing(ctx: &Context, concepts: &[Concept], b: AttrMask) -> usize {
    let closed = ctx.close(b);
    concepts
        .iter()
        .position(|c| c.intent == closed)
        .expect("close must return an existing concept intent")
}

// ============================================================================
// 5. Tests.
// ============================================================================

fn run_fca_at(k: usize) -> (usize, usize, std::time::Duration) {
    let t0 = Instant::now();
    let objects = enumerate_r_k(k);
    let enum_elapsed = t0.elapsed();
    let g_size = objects.len();
    eprintln!(
        "[K={}] |R_K| = {} forms (enumerate: {:?})",
        k, g_size, enum_elapsed
    );

    let ctx = Context::build(objects);

    let t1 = Instant::now();
    let concepts = build_concepts(&ctx);
    let lattice_elapsed = t1.elapsed();
    let n_concepts = concepts.len();
    eprintln!(
        "[K={}] concept lattice: {} concepts in {:?}",
        k, n_concepts, lattice_elapsed
    );

    // Lattice statistics: distribution of concept extent sizes.
    let mut extent_sizes: Vec<usize> = concepts.iter().map(|c| c.extent.len()).collect();
    extent_sizes.sort_unstable();
    let largest = *extent_sizes.last().unwrap_or(&0);
    let median = extent_sizes[extent_sizes.len() / 2];
    let smallest = *extent_sizes.first().unwrap_or(&0);
    eprintln!(
        "[K={}] extent sizes: min={}, median={}, max={}",
        k, smallest, median, largest
    );

    // Per-attribute extent size: for each attribute, how many objects
    // satisfy it? This is the marginal we'd use to predict concept
    // utility for symbolic queries.
    let mut per_attr_extent: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, a) in ATTRIBUTES.iter().enumerate() {
        let n = ctx
            .obj_attrs
            .iter()
            .filter(|m| (*m) & (1 << i) != 0)
            .count();
        per_attr_extent.insert(a.name, n);
    }
    eprintln!("[K={}] per-attribute marginals:", k);
    for (name, n) in &per_attr_extent {
        let pct = (*n as f64 / g_size as f64) * 100.0;
        eprintln!("    {:<24} {:>6} forms ({:>5.1}%)", name, n, pct);
    }

    // Show the top 5 "largest non-trivial concepts" — i.e. concepts
    // whose intent is non-empty (otherwise we just get all of R_K)
    // and whose extent is large.
    let mut nontrivial: Vec<(usize, &Concept)> = concepts
        .iter()
        .enumerate()
        .filter(|(_, c)| c.intent != 0 && c.extent.len() < g_size)
        .collect();
    nontrivial.sort_by_key(|(_, c)| std::cmp::Reverse(c.extent.len()));
    eprintln!("[K={}] top 5 largest non-trivial concepts:", k);
    for (cidx, c) in nontrivial.iter().take(5) {
        eprintln!(
            "    concept #{:>4}: |extent|={:>5} (intent = {})",
            cidx,
            c.extent.len(),
            fmt_intent(c.intent),
        );
    }

    // -- Symbolic queries --
    //
    // Q1: "Forms with Sub-at-root AND has-Var0-leaf"
    let sub_at_root_idx = ATTRIBUTES
        .iter()
        .position(|a| a.name == "Sub-at-root")
        .unwrap();
    let var0_idx = ATTRIBUTES
        .iter()
        .position(|a| a.name == "has-Var0-leaf")
        .unwrap();
    let q1_mask = (1u32 << sub_at_root_idx) | (1u32 << var0_idx);
    let t_q1 = Instant::now();
    let q1_cid = concept_containing(&ctx, &concepts, q1_mask);
    let q1_elapsed = t_q1.elapsed();
    let q1_extent = &concepts[q1_cid].extent;
    eprintln!(
        "[K={}] Q1 (Sub-at-root ∧ has-Var0): {} forms (concept #{}, lookup {:?})",
        k,
        q1_extent.len(),
        q1_cid,
        q1_elapsed
    );

    // For comparison, the FST + linear scan would take O(|R_K|) bitmask
    // ANDs. Time it:
    let t_q1_scan = Instant::now();
    let mut q1_scan = 0;
    for &m in &ctx.obj_attrs {
        if (m & q1_mask) == q1_mask {
            q1_scan += 1;
        }
    }
    let q1_scan_elapsed = t_q1_scan.elapsed();
    eprintln!(
        "[K={}] Q1 linear-scan baseline: {} forms in {:?}",
        k, q1_scan, q1_scan_elapsed
    );
    assert_eq!(q1_extent.len(), q1_scan, "Q1 mismatch");

    // Q2: "Smallest concept containing both Exp-at-root and has-Recip-anywhere"
    let exp_root_idx = ATTRIBUTES
        .iter()
        .position(|a| a.name == "Exp-at-root")
        .unwrap();
    let recip_any_idx = ATTRIBUTES
        .iter()
        .position(|a| a.name == "has-Recip-anywhere")
        .unwrap();
    let q2_mask = (1u32 << exp_root_idx) | (1u32 << recip_any_idx);
    let q2_cid = concept_containing(&ctx, &concepts, q2_mask);
    let q2 = &concepts[q2_cid];
    eprintln!(
        "[K={}] Q2 (Exp-at-root ∧ has-Recip): concept #{}, |extent|={}, full intent = {}",
        k,
        q2_cid,
        q2.extent.len(),
        fmt_intent(q2.intent)
    );

    // Q3: "Concept of `Add(Var0, Var1)`"  (k=11 only — Add doesn't appear at K=5/7)
    if k >= 9 {
        let add_var0_var1 = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
        if let Some(obj_idx) = ctx.objects.iter().position(|c| c == &add_var0_var1) {
            let obj_mask = ctx.obj_attrs[obj_idx];
            // The smallest concept containing this object as an object
            // has intent = closure of obj_mask (because obj_mask itself
            // is already a valid attribute set; closure of a *single
            // object's* intent gives the "object concept").
            let q3_cid = concept_containing(&ctx, &concepts, obj_mask);
            let q3 = &concepts[q3_cid];
            eprintln!(
                "[K={}] Q3 (concept of Add(Var0,Var1)): concept #{}, |extent|={}, intent = {}",
                k,
                q3_cid,
                q3.extent.len(),
                fmt_intent(q3.intent)
            );
        } else {
            eprintln!("[K={}] Q3: Add(Var0, Var1) not in R_K", k);
        }
    }

    (g_size, n_concepts, lattice_elapsed)
}

#[test]
fn fca_concept_lattice_r5() {
    eprintln!("\n=== Item 41: FCA concept lattice on R_5 ===");
    let (g, l, _) = run_fca_at(5);
    // Sanity: tiny test case.  Lattice can't exceed 2^|M| concepts, and
    // for R_5 it's small in practice.
    assert!(g > 0);
    assert!(l > 0);
}

#[test]
fn fca_concept_lattice_r7() {
    eprintln!("\n=== Item 41: FCA concept lattice on R_7 ===");
    let (g, l, _) = run_fca_at(7);
    assert!(g > 0);
    assert!(l > 0);
}

#[test]
fn fca_concept_lattice_r9() {
    eprintln!("\n=== Item 41: FCA concept lattice on R_9 ===");
    let (g, l, _) = run_fca_at(9);
    assert!(g > 0);
    assert!(l > 0);
}

/// Scaling probe: build the lattice at K=11 (|R_11| ≈ 72,946 per
/// §13.11.6) and report timing. This is the regime where the question
/// "does FCA scale?" actually matters — at K=5/7/9 everything is
/// effectively instant. Gated as `#[ignore]` so default `cargo test`
/// runs quickly; opt-in via `cargo test ... -- --ignored`.
#[test]
#[ignore = "K=11 lattice runs in <1s but enumeration adds noise to default test runs"]
fn fca_concept_lattice_r11_scaling() {
    eprintln!("\n=== Item 41: FCA concept lattice on R_11 (scaling probe) ===");
    let (g, l, _) = run_fca_at(11);
    assert!(g > 0);
    assert!(l > 0);
}

/// K=13 scaling probe: |R_13| ≈ 10× |R_11| per §13.11.6 projection. Gated
/// because the enumeration step is the heavy hitter (the lattice itself
/// stays small).
#[test]
#[ignore = "K=13 enumeration is multi-second; opt-in via --ignored"]
fn fca_concept_lattice_r13_scaling() {
    eprintln!("\n=== Item 41: FCA concept lattice on R_13 (scaling probe) ===");
    let (g, l, _) = run_fca_at(13);
    assert!(g > 0);
    assert!(l > 0);
}

/// Algorithmic sanity check: NextClosure must emit every concept
/// exactly once, and every emitted intent must satisfy `close(B) == B`.
#[test]
fn next_closure_emits_only_closed_intents() {
    let objects = enumerate_r_k(5);
    let ctx = Context::build(objects);
    let intents = enumerate_concepts(&ctx);

    let mut seen: BTreeSet<AttrMask> = BTreeSet::new();
    for &b in &intents {
        assert_eq!(ctx.close(b), b, "non-closed intent emitted: {:032b}", b);
        assert!(seen.insert(b), "duplicate concept emitted: {:032b}", b);
    }

    // The very first concept must be the closure of the empty set:
    // this is the "top" concept, whose extent is all of R_K (every
    // attribute that all objects satisfy).
    assert_eq!(intents[0], ctx.close(0));
}

/// The intent of the concept containing every object is the full
/// attribute set M. (Equivalent: the empty extent's intent is M.)
#[test]
fn fca_bottom_concept_intent_is_m() {
    let objects = enumerate_r_k(5);
    let ctx = Context::build(objects);
    let intents = enumerate_concepts(&ctx);
    // NextClosure terminates when it reaches the full attribute set.
    let last = *intents.last().unwrap();
    assert_eq!(last, ctx.full_attr_mask);
}
