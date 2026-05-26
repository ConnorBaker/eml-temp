//! Round-14 §13.11.14 Item 19 — top-DAG / context-sharing measurement.
//!
//! Lohrey/Reh/Sieber 2017 "Optimal top dag compression" (arXiv 1712.05822):
//! top-DAG compression exploits both subtree sharing (which Rust structural
//! equality on `Canon` already gives us for free) AND context sharing
//! (sharing of paths above the shared subtree). This test quantifies the
//! *additional* compression context-sharing buys on R_K.
//!
//! Approach: (1) enumerate R_1..R_K_max as in `fst_registry_prototype.rs`;
//! (2) hash-cons every Canon node into a `(op, l_id, r_id)` triple;
//! (3) count d=2 contexts where the hole — one grandchild of a parent — is
//! the variable position and (parent_op, child_op, hole_positions, sib_d1,
//! sib_d2) is the fixed key; (4) per shared-context savings:
//! `(k-1)·sizeof_ctx − k·sizeof_ptr`, where sizeof_ctx = 12 B, sizeof_ptr =
//! 4 B; (5) project combined storage and compare to FST 894× anchor.
//!
//! The d=2 approximation captures dominant repetition without implementing
//! the full Bille-Lohrey-Reh worst-case-optimal decomposition.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{CATALAN, build_tree_from_id};

// --- Hash-consed DAG over R_K --------------------------------------------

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

fn op_name(op: Op) -> &'static str {
    match op {
        OP_UNDEF => "Undef",
        OP_NEGINF => "NegInf",
        OP_ZERO => "Zero",
        OP_ONE => "One",
        OP_VAR0 => "Var0",
        OP_VAR1 => "Var1",
        OP_POSINF => "PosInf",
        OP_EXP => "Exp",
        OP_LN => "Ln",
        OP_RECIP => "Recip",
        OP_SUB => "Sub",
        OP_MUL => "Mul",
        OP_ADD => "Add",
        _ => "???",
    }
}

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

// --- 2-level context enumeration -----------------------------------------
//
//   parent_op
//   ├── (slot_a)         — fully fixed subtree, identified by `sib_d1`
//   └── child_op
//       ├── (slot_b)     — fixed grandchild, identified by `sib_d2`
//       └── (hole)       — the variable position
//
// (or mirror images). For unary parents `sib_d1` vanishes; for unary
// holed-children `sib_d2` vanishes.

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Context {
    parent_op: Op,
    child_op: Op,
    hole_pos_d1: u8, // 0=L, 1=R, 2=only (unary parent)
    hole_pos_d2: u8, // 0=L, 1=R, 2=only (unary holed child)
    sib_d1: u32,     // parent's other child; NONE_ID if parent unary
    sib_d2: u32,     // holed-child's other grandchild; NONE_ID if unary
}

const CTX_BYTES: usize = 12; // 2×u8 op + 2×u8 pos + 2×u32 sibling
const POINTER_BYTES: usize = 4;

fn emit_d2(
    counts: &mut HashMap<Context, u64>,
    parent_op: Op,
    sib_d1: u32,
    hole_pos_d1: u8,
    child_op: Op,
    gl: u32,
    gr: u32,
) {
    match op_arity(child_op) {
        0 => {} // leaf holed-child → no d=2 hole; hash-consing handles this
        1 => {
            let ctx = Context {
                parent_op,
                child_op,
                hole_pos_d1,
                hole_pos_d2: 2,
                sib_d1,
                sib_d2: NONE_ID,
            };
            *counts.entry(ctx).or_insert(0) += 1;
        }
        2 => {
            // Hole at left grandchild: sib_d2 = gr
            *counts
                .entry(Context {
                    parent_op,
                    child_op,
                    hole_pos_d1,
                    hole_pos_d2: 0,
                    sib_d1,
                    sib_d2: gr,
                })
                .or_insert(0) += 1;
            // Hole at right grandchild: sib_d2 = gl
            *counts
                .entry(Context {
                    parent_op,
                    child_op,
                    hole_pos_d1,
                    hole_pos_d2: 1,
                    sib_d1,
                    sib_d2: gl,
                })
                .or_insert(0) += 1;
        }
        _ => unreachable!("op_arity > 2"),
    }
}

fn enumerate_contexts(dag: &Dag) -> HashMap<Context, u64> {
    let mut counts: HashMap<Context, u64> = HashMap::new();
    for &(parent_op, l, r) in &dag.nodes {
        match op_arity(parent_op) {
            0 => continue,
            1 => {
                let (cop, gl, gr) = dag.nodes[l as usize];
                emit_d2(&mut counts, parent_op, NONE_ID, 2, cop, gl, gr);
            }
            2 => {
                let (lop, lgl, lgr) = dag.nodes[l as usize];
                emit_d2(&mut counts, parent_op, r, 0, lop, lgl, lgr);
                let (rop, rgl, rgr) = dag.nodes[r as usize];
                emit_d2(&mut counts, parent_op, l, 1, rop, rgl, rgr);
            }
            _ => unreachable!("op_arity > 2"),
        }
    }
    counts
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

fn fmt_pos(p: u8) -> &'static str {
    match p {
        0 => "L",
        1 => "R",
        2 => "·",
        _ => "?",
    }
}

fn fmt_id(id: u32) -> String {
    if id == NONE_ID {
        "—".into()
    } else {
        format!("{id}")
    }
}

fn run_at(k_max: usize) {
    eprintln!();
    eprintln!(
        "=== Top-DAG / context-sharing measurement at K_max={} ===",
        k_max
    );

    // 1. Enumerate R_K.
    let t0 = Instant::now();
    let distinct = enumerate_distinct_up_to(k_max);
    eprintln!(
        "Enumeration R_1..R_{}: {} distinct canonical forms in {:?}",
        k_max,
        distinct.len(),
        t0.elapsed()
    );

    // 2. Hash-cons everything into a DAG.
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

    // 3. Enumerate 2-level contexts.
    let t2 = Instant::now();
    let ctx_counts = enumerate_contexts(&dag);
    eprintln!(
        "Enumerated {} distinct d=2 contexts in {:?}",
        ctx_counts.len(),
        t2.elapsed()
    );

    // 4. Estimate context-sharing savings.
    let mut total_savings_bytes: i64 = 0;
    let mut total_occurrences: u64 = 0;
    let mut shared_contexts: u64 = 0;
    for (_, &k) in &ctx_counts {
        total_occurrences += k;
        if k > 1 {
            total_savings_bytes +=
                (k as i64 - 1) * CTX_BYTES as i64 - k as i64 * POINTER_BYTES as i64;
            shared_contexts += 1;
        }
    }
    eprintln!(
        "Of {} contexts, {} appear k>1 times ({:.1}%); {} total occurrences.",
        ctx_counts.len(),
        shared_contexts,
        100.0 * shared_contexts as f64 / ctx_counts.len() as f64,
        total_occurrences
    );
    eprintln!(
        "Context-sharing savings: {} bytes ({:.2} MB)",
        total_savings_bytes,
        total_savings_bytes as f64 / 1_048_576.0
    );

    // 5. Top-20 contexts by frequency.
    let mut ctx_sorted: Vec<(&Context, &u64)> = ctx_counts.iter().collect();
    ctx_sorted.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.parent_op.cmp(&b.0.parent_op)));
    eprintln!();
    eprintln!("Top-20 d=2 contexts (shape = parent[hole_pos_d1]/child[hole_pos_d2]):");
    eprintln!(
        "  {:>9}  {:<22}  {:<10}  {:<10}    {:>10}",
        "freq", "shape", "sib_d1", "sib_d2", "savings/B"
    );
    for (ctx, &freq) in ctx_sorted.iter().take(20).map(|e| (e.0, e.1)) {
        let shape = format!(
            "{}[{}]/{}[{}]",
            op_name(ctx.parent_op),
            fmt_pos(ctx.hole_pos_d1),
            op_name(ctx.child_op),
            fmt_pos(ctx.hole_pos_d2),
        );
        let savings: i64 = if freq > 1 {
            (freq as i64 - 1) * CTX_BYTES as i64 - freq as i64 * POINTER_BYTES as i64
        } else {
            0
        };
        eprintln!(
            "  {:>9}  {:<22}  {:<10}  {:<10}    {:>10}",
            freq,
            shape,
            fmt_id(ctx.sib_d1),
            fmt_id(ctx.sib_d2),
            savings
        );
    }

    // 6. Naive AST byte cost (matches fst_registry_prototype encoding).
    let mut naive_bytes: usize = 0;
    let mut buf = Vec::with_capacity(64);
    for c in &distinct {
        buf.clear();
        serialize(c, &mut buf);
        naive_bytes += buf.len();
    }

    // 7. Hash-consed DAG storage: 12 B/node + 4 B/root pointer.
    let hashcons_total = dag_nodes * 12 + distinct.len() * 4;

    // 8. Top-DAG projection: hash-consed bytes minus the d=2 context savings.
    let topdag_total = (hashcons_total as i64 - total_savings_bytes).max(0) as usize;

    let r_hashcons = hashcons_total as f64 / naive_bytes as f64;
    let r_topdag = topdag_total as f64 / naive_bytes as f64;
    let r_fst = 1.0_f64 / 894.0;

    eprintln!();
    eprintln!(
        "Naive AST serialization:      {} bytes ({:.2} MB)",
        naive_bytes,
        naive_bytes as f64 / 1_048_576.0
    );
    eprintln!(
        "Hash-consed DAG storage:      {} bytes ({:.2} MB) — ratio {:.4} ({:.1}× vs naive)",
        hashcons_total,
        hashcons_total as f64 / 1_048_576.0,
        r_hashcons,
        1.0 / r_hashcons
    );
    eprintln!(
        "Top-DAG (d=2) storage:        {} bytes ({:.2} MB) — ratio {:.4} ({:.1}× vs naive)",
        topdag_total,
        topdag_total as f64 / 1_048_576.0,
        r_topdag,
        1.0 / r_topdag
    );
    eprintln!(
        "Top-DAG vs hash-consed:       ratio {:.4} ({:.1}× additional)",
        topdag_total as f64 / hashcons_total as f64,
        hashcons_total as f64 / topdag_total as f64
    );

    eprintln!();
    eprintln!("=== §13.11.14 Item 19 verdict ===");
    eprintln!("FST anchor at K=13:           {:.6}  (894× smaller)", r_fst);
    if r_topdag < r_fst {
        eprintln!("Verdict: top-DAG d=2 BEATS FST by {:.2}×", r_fst / r_topdag);
    } else {
        eprintln!(
            "Verdict: top-DAG d=2 trails FST by {:.2}×",
            r_topdag / r_fst
        );
    }

    // Sanity: re-interning the same R_K must give the same node count.
    let mut dag2 = Dag::default();
    for c in &distinct {
        let _ = dag2.intern_canon(c);
    }
    assert_eq!(
        dag2.nodes.len(),
        dag_nodes,
        "re-interning R_K must yield the same node count"
    );
}

#[test]
fn top_dag_compression_k11() {
    run_at(11);
}

#[test]
fn top_dag_compression_k13() {
    run_at(13);
}
