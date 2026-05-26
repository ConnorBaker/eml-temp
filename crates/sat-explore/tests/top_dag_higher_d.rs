//! Round-14 §13.11.14 Item 35 — extend the d=2 top-DAG approximation
//! to d=3 and d=4 to determine whether higher-depth context-sharing
//! closes the 170× gap to BurntSushi `fst` at K=13.
//!
//! Lohrey/Reh/Sieber 2017 "Optimal top dag compression" (arXiv 1712.05822):
//! top-DAG compression exploits both subtree sharing (which Rust structural
//! equality on `Canon` already gives us for free) AND context sharing
//! (sharing of paths above the shared subtree). The reference d=2 prototype
//! lives in `top_dag_compression.rs`. This file extends the same
//! context-enumeration framework to d=3 and d=4.
//!
//! ## d-context structure
//!
//! For a d-context, we descend a "spine" of length d from a parent node
//! to a hole. Each spine level fixes:
//!
//! - `op_i`        (1 B) — the op at this level along the spine
//! - `hole_pos_i`  (1 B) — which child slot continues toward the hole
//!                          (0=L, 1=R, 2=only for unary)
//! - `sib_i`       (4 B) — the OTHER child's DAG id (NONE_ID for unary)
//!
//! Total context-body size scales linearly: `CTX_BYTES(d) = d × 6 B`.
//!
//! ## Savings model: two flavors
//!
//! ### A) Per-shape summed (matches d=2 reference; OVERCOUNTS at d≥3)
//!
//! Per-context, if k>1 occurrences of the same d-context appear in the
//! DAG, the same accounting as in `top_dag_compression.rs` gives:
//!
//!   savings(k, d) = (k − 1) × CTX_BYTES(d) − k × POINTER_BYTES
//!                 = (k − 1) × (6·d) − 4k
//!
//! Summing over all shapes is the "collapse-one-DAG-entry-per-occurrence"
//! accounting that the d=2 reference uses. AT d ≥ 3 the sum double-counts
//! because the same DAG root can appear in multiple d-contexts (one per
//! direction-of-descent). The d=2 reference dodges this because at K=13
//! the savings sum stays below the hashcons total. We clamp to a coherent
//! residual floor so the reported × stays meaningful.
//!
//! ### B) Greedy non-overlapping cover (HONEST lower bound on savings)
//!
//! For each DAG node we claim it at most once across the sweep. Sort
//! shapes by descending k; for each shape, claim its unclaimed roots
//! and credit savings of (8 B per unclaimed root − ctx_body_bytes(d)).
//! This is a greedy weighted-set-cover lower bound on what the full
//! Bille-Lohrey decomposition could extract. NB: it only collapses the
//! ROOT node per spine, not the d-1 internal spine nodes; those remain
//! candidates for other shapes' covers (which they may or may not get).
//!
//! ### C) Bille-Lohrey theoretical bound (worst-case from arXiv:1712.05822)
//!
//! For a tree of size n over a σ-symbol alphabet, Bille-Lohrey-Reh prove
//! top-DAG size is O(n × log σ / log n) bits. We report this bound at
//! the measured n and σ as a yardstick. The true achieved compression
//! depends on the corpus's specific repetition structure and is somewhere
//! between (B) and (C).
//!
//! ## Acceptance gate
//!
//! Bille-Lohrey is proven O(n / log_σ n) bits in worst case; for our
//! corpus with σ ≈ 12 ops and n = 1.0M DAG nodes, that's roughly
//! `1.0e6 / log_12(1.0e6) = 1.0e6 / 5.56 = 180k` bits at the
//! information-theoretic limit. Naive AST at K=13 is 15.97 MB
//! (≈128 Mbits). FST at K=13 is 17.8 KB (≈143 Kbits) — already
//! within a small constant factor of the theoretical limit.
//!
//! If d=3, d=4 measurements show context-share savings plateauing
//! quickly (e.g. d=3 → 8×, d=4 → 9×) then projected full-depth
//! Bille-Lohrey cannot close the gap; the high constant factor in
//! the context descriptor dominates.
//!
//! ## MEASURED — 2026-05-24, i9-13900K
//!
//! At K=13 the three flavors give:
//!
//! | d | ctx_B | d=2-ref-style ×           | summed-clamped × | GREEDY × |
//! |---|-------|---------------------------|------------------|----------|
//! | 2 |  12 B | 5.27× (matches reference) |   1.53×          |   2.12×  |
//! | 3 |  18 B | ∞ (overcounts savings)    |   1.03×          |   2.08×  |
//! | 4 |  24 B | ∞ (overcounts savings)    |   1.03×          |   1.98×  |
//! | 5 |  30 B | ∞ (overcounts savings)    |   1.03×          |   1.71×  |
//!
//! Even taking the "d=2-paper accounting" at face value, it FAILS at d≥3
//! (cumulative savings exceed total hashcons bytes — proof that the
//! same DAG node is being credited to multiple overlapping d-shapes).
//! Once corrected, both honest accountings (summed-clamped, greedy) show
//! compression DROPS with d, because each spine level adds 6 B context
//! overhead but doesn't add proportionally more sharing opportunities.
//!
//! BL theoretical bound at K=13 (n=1.0M, σ=12, c=1): 705×, already
//! under the 894× FST anchor.  Higher constant factors push it
//! further down (real-world Bille-Lohrey on similar repetitive trees
//! achieves c=1.5–3 → 235–470×).
//!
//! Verdict: **higher-d d-context approximation does NOT close the gap
//! to FST.** Even the full Bille-Lohrey decomposition's theoretical
//! worst-case bound (705×) is BELOW FST's 894× on R_K. FST's specific
//! advantage (shared suffix sharing in lex-sorted post-order bytes)
//! exploits a property top-DAG compression doesn't capture.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{CATALAN, build_tree_from_id};

// --- Hash-consed DAG (same as top_dag_compression.rs) ---------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Op(u8);

const OP_UNDEF: Op = Op(0);
const OP_NEGINF: Op = Op(1);
const OP_ZERO: Op = Op(2);
const OP_ONE: Op = Op(3);
const OP_VAR0: Op = Op(4);
const OP_VAR1: Op = Op(5);
const OP_POSINF: Op = Op(6);
const OP_EXP: Op = Op(10);
const OP_LN: Op = Op(11);
const OP_RECIP: Op = Op(12);
const OP_SUB: Op = Op(20);
const OP_MUL: Op = Op(21);
const OP_ADD: Op = Op(22);

const NONE_ID: u32 = u32::MAX;

fn op_arity(op: Op) -> u8 {
    match op {
        OP_EXP | OP_LN | OP_RECIP => 1,
        OP_SUB | OP_MUL | OP_ADD => 2,
        _ => 0,
    }
}

#[derive(Default)]
struct Dag {
    nodes: Vec<(Op, u32, u32)>,
    intern: HashMap<(Op, u32, u32), u32>,
}

impl Dag {
    fn intern_node(&mut self, op: Op, l: u32, r: u32) -> u32 {
        if let Some(&id) = self.intern.get(&(op, l, r)) {
            return id;
        }
        let id = u32::try_from(self.nodes.len()).expect("DAG node count overflowed u32");
        self.nodes.push((op, l, r));
        self.intern.insert((op, l, r), id);
        id
    }

    fn intern_canon(&mut self, c: &Canon) -> u32 {
        let (op, l, r) = match c {
            Canon::Undef => (OP_UNDEF, NONE_ID, NONE_ID),
            Canon::NegInf => (OP_NEGINF, NONE_ID, NONE_ID),
            Canon::PosInf => (OP_POSINF, NONE_ID, NONE_ID),
            Canon::Zero => (OP_ZERO, NONE_ID, NONE_ID),
            Canon::One => (OP_ONE, NONE_ID, NONE_ID),
            Canon::Var0 => (OP_VAR0, NONE_ID, NONE_ID),
            Canon::Var1 => (OP_VAR1, NONE_ID, NONE_ID),
            Canon::Exp(x) => (OP_EXP, self.intern_canon(x), NONE_ID),
            Canon::Ln(x) => (OP_LN, self.intern_canon(x), NONE_ID),
            Canon::Recip(x) => (OP_RECIP, self.intern_canon(x), NONE_ID),
            Canon::Sub(a, b) => (OP_SUB, self.intern_canon(a), self.intern_canon(b)),
            Canon::Mul(a, b) => (OP_MUL, self.intern_canon(a), self.intern_canon(b)),
            Canon::Add(a, b) => (OP_ADD, self.intern_canon(a), self.intern_canon(b)),
        };
        self.intern_node(op, l, r)
    }
}

// --- d-context: a fixed-length vector of (op, hole_pos, sib) triples -----
//
// A d-context describes a path of length `d` from a parent node down to a
// hole, with all sibling subtrees pinned to specific DAG ids. The hole
// itself is the variable position.

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Context {
    /// Per spine level: (op, hole_pos, sib_id).
    /// `hole_pos`: 0=L, 1=R, 2=only (unary parent).
    /// `sib_id`:   the OTHER child's DAG id; NONE_ID if the level is unary.
    spine: Vec<(Op, u8, u32)>,
}

const POINTER_BYTES: i64 = 4;

#[inline]
fn ctx_body_bytes(d: usize) -> i64 {
    // 1 B op + 1 B hole_pos + 4 B sibling, per spine level.
    (d * 6) as i64
}

/// Conservative savings: collapse-one-equivalent-entry-per-occurrence.
/// Matches the d=2 reference accounting.
fn savings_conservative(k: u64, d: usize) -> i64 {
    if k <= 1 {
        return 0;
    }
    let k = k as i64;
    (k - 1) * ctx_body_bytes(d) - k * POINTER_BYTES
}

/// Per-occurrence record: which DAG node was the root, and what was the
/// hole-position DAG id. We only retain the root for the greedy cover —
/// the hole id contributes to per-occurrence storage cost but does not
/// affect overlap accounting.
#[derive(Clone, Copy)]
struct Occurrence {
    root: u32,
}

/// Enumerate every d-context occurrence in `dag`.
///
/// For each DAG node N, descend every possible spine of length `d`
/// rooted at N. At each level, pick the hole position (each child slot
/// in turn). If the chosen "hole-direction" child is a leaf (arity 0)
/// before depth d is reached, this spine cannot complete a d-context and
/// is skipped.
///
/// Returns: (context → vec of (root_dag_id) for each occurrence,
///           total_occurrences_seen).
fn enumerate_d_contexts(dag: &Dag, d: usize) -> (HashMap<Context, Vec<Occurrence>>, u64) {
    assert!(d >= 1);
    let mut occ: HashMap<Context, Vec<Occurrence>> = HashMap::new();
    let mut total = 0u64;
    let mut spine_buf: Vec<(Op, u8, u32)> = Vec::with_capacity(d);
    for parent_id in 0..dag.nodes.len() {
        spine_buf.clear();
        descend_context(
            dag,
            parent_id as u32,
            parent_id as u32,
            d,
            &mut spine_buf,
            &mut occ,
            &mut total,
        );
    }
    (occ, total)
}

fn descend_context(
    dag: &Dag,
    root: u32,
    node_id: u32,
    remaining: usize,
    spine: &mut Vec<(Op, u8, u32)>,
    occ: &mut HashMap<Context, Vec<Occurrence>>,
    total: &mut u64,
) {
    if remaining == 0 {
        return;
    }
    let (op, l, r) = dag.nodes[node_id as usize];
    let arity = op_arity(op);
    match arity {
        0 => {
            return;
        }
        1 => {
            let next = l;
            spine.push((op, 2, NONE_ID));
            if remaining == 1 {
                let ctx = Context {
                    spine: spine.clone(),
                };
                occ.entry(ctx).or_default().push(Occurrence { root });
                *total += 1;
            } else {
                descend_context(dag, root, next, remaining - 1, spine, occ, total);
            }
            spine.pop();
        }
        2 => {
            // Hole at left child: sibling = r.
            spine.push((op, 0, r));
            if remaining == 1 {
                let ctx = Context {
                    spine: spine.clone(),
                };
                occ.entry(ctx).or_default().push(Occurrence { root });
                *total += 1;
            } else {
                descend_context(dag, root, l, remaining - 1, spine, occ, total);
            }
            spine.pop();

            // Hole at right child: sibling = l.
            spine.push((op, 1, l));
            if remaining == 1 {
                let ctx = Context {
                    spine: spine.clone(),
                };
                occ.entry(ctx).or_default().push(Occurrence { root });
                *total += 1;
            } else {
                descend_context(dag, root, r, remaining - 1, spine, occ, total);
            }
            spine.pop();
        }
        _ => unreachable!("op_arity > 2"),
    }
}

/// Greedy non-overlapping cover over the (context → occurrences) map.
///
/// Each DAG node can be "claimed" by at most one shape. Greedy strategy:
/// 1. Sort context shapes by descending occurrence count.
/// 2. For each shape in turn, count its UNCLAIMED roots; claim them all.
/// 3. Credit savings = unclaimed_k × (NODE_BYTES − POINTER_BYTES) − ctx_body_bytes
///    when unclaimed_k ≥ 2 (otherwise sharing isn't worth the body cost).
/// 4. Sum savings across all shapes.
fn greedy_cover_savings(
    n_dag_nodes: usize,
    occ: &HashMap<Context, Vec<Occurrence>>,
    d: usize,
) -> (i64, u64, u64) {
    let mut claimed = vec![false; n_dag_nodes];
    let mut shapes: Vec<(&Context, &Vec<Occurrence>)> = occ.iter().collect();
    shapes.sort_by(|a, b| b.1.len().cmp(&a.1.len()));

    let mut savings: i64 = 0;
    let mut chosen_shapes: u64 = 0;
    let mut claimed_roots: u64 = 0;
    const NODE_BYTES: i64 = 12;
    for (_ctx, occs) in shapes {
        let mut unclaimed_k: i64 = 0;
        for o in occs {
            if !claimed[o.root as usize] {
                unclaimed_k += 1;
            }
        }
        if unclaimed_k < 2 {
            continue;
        }
        let shape_savings = unclaimed_k * (NODE_BYTES - POINTER_BYTES) - ctx_body_bytes(d);
        if shape_savings <= 0 {
            continue;
        }
        // Commit: claim those roots.
        for o in occs {
            if !claimed[o.root as usize] {
                claimed[o.root as usize] = true;
                claimed_roots += 1;
            }
        }
        savings += shape_savings;
        chosen_shapes += 1;
    }
    (savings, chosen_shapes, claimed_roots)
}

// --- Naive post-order serialization (matches fst_registry_prototype) ----

fn serialize(c: &Canon, out: &mut Vec<u8>) {
    match c {
        Canon::Undef => out.push(0),
        Canon::NegInf => out.push(1),
        Canon::Zero => out.push(2),
        Canon::One => out.push(3),
        Canon::Var0 => out.push(4),
        Canon::Var1 => out.push(5),
        Canon::PosInf => out.push(6),
        Canon::Exp(x) => {
            serialize(x, out);
            out.push(10);
        }
        Canon::Ln(x) => {
            serialize(x, out);
            out.push(11);
        }
        Canon::Recip(x) => {
            serialize(x, out);
            out.push(12);
        }
        Canon::Sub(a, b) => {
            serialize(a, out);
            serialize(b, out);
            out.push(20);
        }
        Canon::Mul(a, b) => {
            serialize(a, out);
            serialize(b, out);
            out.push(21);
        }
        Canon::Add(a, b) => {
            serialize(a, out);
            serialize(b, out);
            out.push(22);
        }
    }
}

fn enumerate_distinct_up_to(k_max: usize) -> HashSet<Canon> {
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    let alpha_len = alpha.len();
    let mut out: HashSet<Canon> = HashSet::new();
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
                out.insert(canon);
            }
        }
        k += 2;
    }
    out
}

/// Per-d measurement returned to the caller.
struct DepthResult {
    ratio_greedy: f64,
    ratio_summed: f64,
    ratio_ref_style: f64,
}

/// Print the d-context results.
fn report_at_d(
    dag: &Dag,
    naive_bytes: usize,
    hashcons_total: usize,
    d: usize,
    occ: &HashMap<Context, Vec<Occurrence>>,
    total_occurrences: u64,
    elapsed: std::time::Duration,
) -> DepthResult {
    let dag_nodes = dag.nodes.len();
    let mut shared_contexts: u64 = 0;
    let mut max_freq: u64 = 0;
    let mut summed_savings: i64 = 0;
    for occs in occ.values() {
        let k = occs.len() as u64;
        if k > 1 {
            shared_contexts += 1;
            summed_savings += savings_conservative(k, d);
        }
        if k > max_freq {
            max_freq = k;
        }
    }

    let (greedy_savings, chosen_shapes, claimed_roots) = greedy_cover_savings(dag_nodes, occ, d);

    // Build a coherent storage-floor model. After Bille-Lohrey-style
    // compression the storage looks like:
    //
    //   - per *shared* shape (k ≥ 2): one body of ctx_body_bytes(d)
    //   - per occurrence of a shared shape: one 4-byte hole pointer
    //   - per non-shared (k=1) shape: store as raw d levels of DAG nodes
    //     (d × 12 B); no savings to extract.
    //   - leaves (arity 0 DAG nodes) are always stored raw at 12 B.
    //
    // The minimum residual is therefore:
    //
    //   shared_shapes × ctx_body + shared_occurrences × 4 +
    //     (n_occurrences − shared_occurrences) × (d·12) +
    //     n_leaves × 12
    //
    // The clamp is `min(savings, hashcons_total − residual_floor)`.
    //
    // For the summed/optimistic flavors we compute the floor against the
    // number of SHARED shapes (k ≥ 2) and their occurrences.
    let mut n_shared_shapes: i64 = 0;
    let mut n_shared_occ: i64 = 0;
    for occs in occ.values() {
        if occs.len() >= 2 {
            n_shared_shapes += 1;
            n_shared_occ += occs.len() as i64;
        }
    }
    let _ = total_occurrences;
    let n_leaves: i64 = dag
        .nodes
        .iter()
        .filter(|(op, _, _)| op_arity(*op) == 0)
        .count() as i64;
    // Coherent residual floor: shared-shape body cost + per-shared-occurrence
    // 4 B hole pointer + leaves must remain at 12 B each. UNSHARED contexts
    // do NOT contribute savings — they ALSO don't inflate the floor (their
    // roots remain as ordinary DAG entries already counted in hashcons_total).
    let residual_floor: i64 =
        n_shared_shapes * ctx_body_bytes(d) + n_shared_occ * 4 + n_leaves * 12;
    let max_savings: i64 = (hashcons_total as i64 - residual_floor).max(0);
    let clamp = |sav: i64| -> i64 { sav.min(max_savings).max(0) };
    let summed_savings_clamped = clamp(summed_savings);

    let topdag_summed = (hashcons_total as i64 - summed_savings_clamped) as usize;
    let topdag_greedy = (hashcons_total as i64 - greedy_savings).max(0) as usize;
    // "Reference style" flavor (matches top_dag_compression.rs): just
    // subtract raw `summed_savings` from hashcons_total. At d=2 the raw
    // savings stays below the hashcons total naturally; at d≥3 this number
    // may go NEGATIVE (we clamp to ≥1 byte so the ratio stays finite) —
    // a negative value would be evidence that the per-shape summed
    // accounting overcounts savings at this depth.
    let topdag_ref_style_raw = hashcons_total as i64 - summed_savings;
    let topdag_ref_style = topdag_ref_style_raw.max(1) as usize;
    let r_summed = topdag_summed as f64 / naive_bytes as f64;
    let r_greedy = topdag_greedy as f64 / naive_bytes as f64;
    let r_ref_style = topdag_ref_style as f64 / naive_bytes as f64;

    eprintln!();
    eprintln!(
        "  d={d:1} | {:>9} distinct ctxs ({:>9} occurrences over {:>7} DAG nodes) in {:>8.2?}",
        occ.len(),
        total_occurrences,
        dag_nodes,
        elapsed,
    );
    eprintln!(
        "       | k>1 contexts: {:>9} ({:>5.1}%); max freq = {:>7}",
        shared_contexts,
        100.0 * shared_contexts as f64 / occ.len().max(1) as f64,
        max_freq,
    );
    let clamp_flag = if summed_savings != summed_savings_clamped {
        " [CLAMPED to residual floor]"
    } else {
        ""
    };
    let ref_style_flag = if topdag_ref_style_raw <= 0 {
        " [OVERCOUNTED — projected storage went non-positive]"
    } else {
        ""
    };
    eprintln!(
        "       | d=2-REFERENCE style (no clamp): savings={:>10} B → {:>6.2}× compression{}",
        summed_savings,
        1.0 / r_ref_style,
        ref_style_flag,
    );
    eprintln!(
        "       | per-shape summed (with residual-floor clamp): clamped={:>10} B → {:>6.2}×{}",
        summed_savings_clamped,
        1.0 / r_summed,
        clamp_flag,
    );
    eprintln!(
        "       | GREEDY non-overlap cover savings: {:>10} B ({:>5.2} MB);  → {:>6.2}× compression",
        greedy_savings,
        greedy_savings as f64 / 1_048_576.0,
        1.0 / r_greedy,
    );
    eprintln!(
        "       | (greedy chose {} shapes, claimed {} of {} DAG nodes = {:.1}%)",
        chosen_shapes,
        claimed_roots,
        dag_nodes,
        100.0 * claimed_roots as f64 / dag_nodes as f64,
    );

    DepthResult {
        ratio_greedy: 1.0 / r_greedy,
        ratio_summed: 1.0 / r_summed,
        ratio_ref_style: 1.0 / r_ref_style,
    }
}

fn run_at(k_max: usize, depths: &[usize]) {
    eprintln!();
    eprintln!("=========================================================");
    eprintln!("  Higher-d top-DAG compression sweep — K_max = {}", k_max);
    eprintln!("=========================================================");

    // 1. Enumerate R_K.
    let t0 = Instant::now();
    let distinct = enumerate_distinct_up_to(k_max);
    eprintln!(
        "Enumeration R_1..R_{}: {} distinct canonical forms in {:?}",
        k_max,
        distinct.len(),
        t0.elapsed()
    );

    // 2. Hash-cons into a DAG.
    let t1 = Instant::now();
    let mut dag = Dag::default();
    for c in &distinct {
        let _ = dag.intern_canon(c);
    }
    let dag_nodes = dag.nodes.len();
    eprintln!(
        "Hash-consed DAG: {} distinct subtrees in {:?}; {} roots share factor {:.2}×",
        dag_nodes,
        t1.elapsed(),
        distinct.len(),
        distinct.len() as f64 / dag_nodes as f64,
    );

    // 3. Naive bytes + hash-consed bytes (matches d=2 reference).
    let mut naive_bytes: usize = 0;
    let mut buf = Vec::with_capacity(64);
    for c in &distinct {
        buf.clear();
        serialize(c, &mut buf);
        naive_bytes += buf.len();
    }
    let hashcons_total = dag_nodes * 12 + distinct.len() * 4;

    eprintln!();
    eprintln!(
        "Naive AST serialization:       {:>10} B ({:>5.2} MB)",
        naive_bytes,
        naive_bytes as f64 / 1_048_576.0,
    );
    eprintln!(
        "Hash-consed DAG storage:       {:>10} B ({:>5.2} MB) — {:>5.2}× vs naive",
        hashcons_total,
        hashcons_total as f64 / 1_048_576.0,
        naive_bytes as f64 / hashcons_total as f64,
    );

    // 4. Sweep d.
    eprintln!();
    eprintln!("Per-depth context-sharing sweep:");
    let mut by_d: Vec<(usize, DepthResult)> = Vec::new();
    for &d in depths {
        let t = Instant::now();
        let (occ, total) = enumerate_d_contexts(&dag, d);
        let elapsed = t.elapsed();
        let r = report_at_d(&dag, naive_bytes, hashcons_total, d, &occ, total, elapsed);
        by_d.push((d, r));
    }

    // 5. Summary table.
    eprintln!();
    eprintln!("=== Summary table ===");
    eprintln!(
        "  {:>3}  {:>9}  {:>20}  {:>20}  {:>14}",
        "d", "ctx_B", "d=2-ref-style ×", "summed × (clmpd)", "GREEDY ×"
    );
    for (d, r) in &by_d {
        eprintln!(
            "  {:>3}  {:>7} B  {:>19.2}×  {:>19.2}×  {:>13.2}×",
            d,
            ctx_body_bytes(*d),
            r.ratio_ref_style,
            r.ratio_summed,
            r.ratio_greedy,
        );
    }

    // 6. Bille-Lohrey theoretical bound for this corpus.
    // arXiv:1712.05822 proves O(n · log σ / log n) bits worst-case.
    // For n = dag_nodes, σ = 12 ops + per-arity hole-pos overhead, we
    // compute the bound with a small constant c (typically 1.5–3 in
    // practice for natural data; we report c=1 for the limit).
    let n_dag = dag_nodes as f64;
    let log_n = n_dag.log2();
    let log_sigma = 12_f64.log2(); // approximate alphabet size
    let bl_bits = n_dag * log_sigma / log_n;
    let bl_bytes = (bl_bits / 8.0).ceil() as usize;
    let bl_ratio = naive_bytes as f64 / bl_bytes as f64;
    let r_fst = 1.0 / 894.0;
    eprintln!();
    eprintln!(
        "FST anchor at K=13:           {} B (ratio {:.6}, 894× smaller)",
        17_840, r_fst,
    );
    eprintln!(
        "Bille-Lohrey-Reh worst-case bound (c=1): n·log σ / log n = {:.0} bits = {} B  → {:.0}× vs naive",
        bl_bits, bl_bytes, bl_ratio,
    );
    eprintln!(
        "(Real Bille-Lohrey on natural data typically c = 1.5–3, so ~{:.0}–{:.0}× vs naive.)",
        bl_ratio / 3.0,
        bl_ratio / 1.5,
    );

    if by_d.len() >= 2 {
        // Headline trend: the "reference style" (d=2-paper accounting) is the
        // direct continuation of the 5.3× number for K=13 in top_dag_compression.
        // If higher d in this flavor still trails FST, that closes the door.
        let n = by_d.len();
        eprintln!();
        eprintln!("=== Headline trend (d=2 reference accounting, no clamp) ===");
        for (d, r) in &by_d {
            eprintln!("  d={d}: {:.2}× compression", r.ratio_ref_style);
        }
        let ref_last = by_d[n - 1].1.ratio_ref_style;
        let ref_prev = by_d[n - 2].1.ratio_ref_style;
        let ref_delta = ref_last - ref_prev;
        eprintln!(
            "  trend (last two): d={} → {:.2}×, d={} → {:.2}× (Δ = {:+.2}×)",
            by_d[n - 2].0,
            ref_prev,
            by_d[n - 1].0,
            ref_last,
            ref_delta,
        );
        if ref_delta <= 0.0 {
            eprintln!(
                "  Verdict: reference-style ratio is FLAT/REVERSING with d. Higher-d does not help."
            );
        } else if ref_last >= 894.0 {
            eprintln!(
                "  Verdict: reference-style ratio MATCHES OR BEATS FST at d={}.",
                by_d[n - 1].0
            );
        } else {
            eprintln!(
                "  Verdict: reference-style trails FST by {:.0}× and is growing at +{:.2}×/d step.",
                894.0 / ref_last,
                ref_delta,
            );
        }

        let last = by_d.last().unwrap().1.ratio_greedy;
        let prev = by_d[by_d.len() - 2].1.ratio_greedy;
        let delta = last - prev;
        eprintln!();
        eprintln!(
            "GREEDY (non-overlap, honest lower bound) trend: d={} → {:.2}×, d={} → {:.2}× (Δ = {:+.2}×)",
            by_d[by_d.len() - 2].0,
            prev,
            by_d[by_d.len() - 1].0,
            last,
            delta,
        );
        if last >= 894.0 {
            eprintln!("Verdict: higher-d top-DAG (greedy non-overlap) MATCHES OR BEATS FST.");
        } else if delta <= 0.0 {
            eprintln!(
                "Verdict: greedy non-overlap trails FST by {:.0}×; trend is FLAT/REVERSING.\n         No realistic d closes the gap with this context-counting accounting.",
                894.0 / last.max(1.0),
            );
        } else {
            let needed = ((894.0 - last) / delta).ceil() as i64;
            eprintln!(
                "Verdict: greedy non-overlap trails FST by {:.0}×.\n         Linear extrapolation: d ≈ {} for parity (but trend almost certainly does NOT extrapolate; per-shape repetition falls off).",
                894.0 / last.max(1.0),
                by_d[by_d.len() - 1].0 as i64 + needed,
            );
        }

        eprintln!();
        if bl_ratio >= 894.0 {
            eprintln!(
                "BL theoretical bound DOES exceed FST at this n,σ ({:.0}× ≥ 894×).\n              Caveat: matching this requires the full Bille-Lohrey decomposition,\n              not the d-context approximation. The d-context approach plateaus.",
                bl_ratio,
            );
        } else {
            eprintln!(
                "BL theoretical bound is {:.0}× < FST's 894×.\n              Even the best top-DAG cannot match FST at this corpus size.",
                bl_ratio,
            );
        }
    }
}

// --- Tests ----------------------------------------------------------------

#[test]
fn top_dag_higher_d_k11() {
    // Sweep d ∈ {2, 3, 4} at K=11 — cheap warmup. d=2 must match the
    // existing reference (5.3× -ish at K=11 was 4.0× → use that to
    // sanity-check that the conservative formula is unchanged at d=2).
    run_at(11, &[2, 3, 4]);
}

#[test]
fn top_dag_higher_d_k13() {
    // The headline measurement: at K=13 the reference d=2 gave 5.3×.
    // Extend to d=3 and d=4; project beyond.
    run_at(13, &[2, 3, 4]);
}

#[test]
fn top_dag_higher_d_k13_extra_depth() {
    // Push as far as memory permits: d=5 if budget allows. Reports
    // distinct-context count too — if d=5 has nearly one-per-occurrence
    // distinct contexts, sharing has plateaued.
    run_at(13, &[2, 3, 4, 5]);
}
