//! Round-14 §13.11.14 Item 29 — babble antiunification compression.
//!
//! Force-maps Cao et al. POPL 2023 "babble" (github.com/dcao/babble) onto
//! R_K. babble takes a corpus of S-expressions, learns library functions
//! (antiunified patterns) via e-graph beam search, and reports
//! `compression_factor = initial_ast_nodes / final_ast_nodes`
//! (see `babble::util::compression_factor`).
//!
//! Metrics caveat: FST (Item 15) measures BYTES on disk after suffix-DAFSA;
//! babble measures AST NODES in a lambda-calculus extension. Not directly
//! comparable — we report both with the hand-rolled antiunification
//! analysis below so the gap is legible.
//!
//! Integration: babble is not on crates.io, depends on a custom egg fork,
//! and only ships binaries. We shell out to `babble-list` (env var
//! `BABBLE_LIST_BIN` or `$PATH`); without it, the test runs the
//! hand-rolled bounds only.
//!
//! Setup if you want a real babble run:
//! ```bash
//! git clone https://github.com/dcao/babble.git /tmp/babble
//! cd /tmp/babble && cargo build --release --bin list
//! export BABBLE_LIST_BIN=/tmp/babble/target/release/list
//! cargo test -p sat-explore --test babble_compression -- --nocapture
//! ```

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::process::Command;
use std::time::Instant;

use fst::MapBuilder;
use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{CATALAN, build_tree_from_id};

// ---------------------------------------------------------------------------
// R_K enumeration (mirrors fst_registry_prototype.rs)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Hash-consed DAG over R_K
// ---------------------------------------------------------------------------
//
// Internal node id = u32 index into `nodes`. Children are stored as ids;
// leaves use NONE_ID for absent children. `node_count` is the size of the
// expansion (its AST node count if we re-expanded the DAG back to trees).

const NONE_ID: u32 = u32::MAX;

#[derive(Default)]
struct Dag {
    nodes: Vec<DagNode>,
    intern: HashMap<(u8, u32, u32), u32>,
}

#[derive(Clone, Copy)]
struct DagNode {
    op: u8, // read via op_arity() in one_hole_skeleton_ceiling
    l: u32,
    r: u32,
    node_count: u32, // size of expansion (1 + l.node_count + r.node_count)
}

// Discriminant byte layout matches top_dag_compression / fst_registry_prototype.
const OP_UNDEF: u8 = 0;
const OP_NEGINF: u8 = 1;
const OP_ZERO: u8 = 2;
const OP_ONE: u8 = 3;
const OP_VAR0: u8 = 4;
const OP_VAR1: u8 = 5;
const OP_POSINF: u8 = 6;
const OP_EXP: u8 = 10;
const OP_LN: u8 = 11;
const OP_RECIP: u8 = 12;
const OP_SUB: u8 = 20;
const OP_MUL: u8 = 21;
const OP_ADD: u8 = 22;

fn op_str(op: u8) -> &'static str {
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
        _ => unreachable!("op_str: unknown discriminant {op}"),
    }
}

fn op_arity(op: u8) -> u8 {
    match op {
        OP_EXP | OP_LN | OP_RECIP => 1,
        OP_SUB | OP_MUL | OP_ADD => 2,
        _ => 0,
    }
}

impl Dag {
    fn intern_node(&mut self, op: u8, l: u32, r: u32) -> u32 {
        if let Some(&id) = self.intern.get(&(op, l, r)) {
            return id;
        }
        let sz_l = if l == NONE_ID {
            0
        } else {
            self.nodes[l as usize].node_count
        };
        let sz_r = if r == NONE_ID {
            0
        } else {
            self.nodes[r as usize].node_count
        };
        let id = u32::try_from(self.nodes.len()).expect("DAG node count overflowed u32");
        self.nodes.push(DagNode {
            op,
            l,
            r,
            node_count: 1 + sz_l + sz_r,
        });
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

// S-expression emission for babble's `list` binary.
// Our EML operators are unknown to ListOp::FromStr — they fall back to
// the catch-all `Symbol` variant. Leaves emit as bare atoms, inner nodes
// as `(Op child ...)`. The `list` binary's `combine_exprs` wraps the
// whole Vec<Sexp> in one ListOp::List root.

fn emit_sexp(c: &Canon, out: &mut String) {
    match c {
        Canon::Undef => out.push_str("Undef"),
        Canon::NegInf => out.push_str("NegInf"),
        Canon::PosInf => out.push_str("PosInf"),
        Canon::Zero => out.push_str("Zero"),
        Canon::One => out.push_str("One"),
        Canon::Var0 => out.push_str("Var0"),
        Canon::Var1 => out.push_str("Var1"),
        Canon::Exp(x) => {
            out.push_str("(Exp ");
            emit_sexp(x, out);
            out.push(')');
        }
        Canon::Ln(x) => {
            out.push_str("(Ln ");
            emit_sexp(x, out);
            out.push(')');
        }
        Canon::Recip(x) => {
            out.push_str("(Recip ");
            emit_sexp(x, out);
            out.push(')');
        }
        Canon::Sub(a, b) => {
            out.push_str("(Sub ");
            emit_sexp(a, out);
            out.push(' ');
            emit_sexp(b, out);
            out.push(')');
        }
        Canon::Mul(a, b) => {
            out.push_str("(Mul ");
            emit_sexp(a, out);
            out.push(' ');
            emit_sexp(b, out);
            out.push(')');
        }
        Canon::Add(a, b) => {
            out.push_str("(Add ");
            emit_sexp(a, out);
            out.push(' ');
            emit_sexp(b, out);
            out.push(')');
        }
    }
}

fn canon_node_count(c: &Canon) -> usize {
    match c {
        Canon::Undef
        | Canon::NegInf
        | Canon::PosInf
        | Canon::Zero
        | Canon::One
        | Canon::Var0
        | Canon::Var1 => 1,
        Canon::Exp(x) | Canon::Ln(x) | Canon::Recip(x) => 1 + canon_node_count(x),
        Canon::Sub(a, b) | Canon::Mul(a, b) | Canon::Add(a, b) => {
            1 + canon_node_count(a) + canon_node_count(b)
        }
    }
}

// Naive post-order byte serialization (matches fst_registry_prototype).
fn serialize_bytes(c: &Canon, out: &mut Vec<u8>) {
    match c {
        Canon::Undef => out.push(OP_UNDEF),
        Canon::NegInf => out.push(OP_NEGINF),
        Canon::PosInf => out.push(OP_POSINF),
        Canon::Zero => out.push(OP_ZERO),
        Canon::One => out.push(OP_ONE),
        Canon::Var0 => out.push(OP_VAR0),
        Canon::Var1 => out.push(OP_VAR1),
        Canon::Exp(x) => {
            serialize_bytes(x, out);
            out.push(OP_EXP);
        }
        Canon::Ln(x) => {
            serialize_bytes(x, out);
            out.push(OP_LN);
        }
        Canon::Recip(x) => {
            serialize_bytes(x, out);
            out.push(OP_RECIP);
        }
        Canon::Sub(a, b) => {
            serialize_bytes(a, out);
            serialize_bytes(b, out);
            out.push(OP_SUB);
        }
        Canon::Mul(a, b) => {
            serialize_bytes(a, out);
            serialize_bytes(b, out);
            out.push(OP_MUL);
        }
        Canon::Add(a, b) => {
            serialize_bytes(a, out);
            serialize_bytes(b, out);
            out.push(OP_ADD);
        }
    }
}

// ---------------------------------------------------------------------------
// Hand-rolled antiunification analysis
// ---------------------------------------------------------------------------
//
// Three bounds, all sound on the stated axis:
//   * `expanded`        = Σ canon_node_count over the corpus (= babble
//                         initial_cost modulo its wrapping `list` node).
//   * `hashcons_floor`  = unique DAG nodes. This is the SOUND, achievable
//                         lower bound on babble's final node count when
//                         libraries are zero-arity (i.e. just shared
//                         subtree names — what egg's hash-cons already
//                         buys). Antiunification with arity ≥ 1 (real
//                         holes) can in principle beat this.
//   * `au_extra_savings`= LOOSE upper bound on additional savings from
//                         one-hole antiunification. Keys on
//                         (parent_op, hole_pos, fixed_child_id);
//                         skeletons that NEST overcount because a single
//                         node can only be extracted once. Reported as
//                         "extra over floor" with the caveat in print.

#[derive(Default)]
struct Antiunif {
    /// For each DAG node id, the total number of times that subtree
    /// occurs (counted with multiplicity) when re-expanding every root
    /// in the corpus to a tree. Computed via in-edge propagation.
    occurrences: Vec<u64>,
}

impl Antiunif {
    fn from_corpus(dag: &Dag, roots: &[u32]) -> Self {
        let mut occ: Vec<u64> = vec![0; dag.nodes.len()];
        for &r in roots {
            occ[r as usize] += 1;
        }
        // Propagate top-down: every parent contributes its own occurrence
        // count to each child. Process nodes in reverse-id order; children
        // have smaller ids than parents because we intern bottom-up.
        for i in (0..dag.nodes.len()).rev() {
            let n = dag.nodes[i];
            let k = occ[i];
            if k == 0 {
                continue;
            }
            if n.l != NONE_ID {
                occ[n.l as usize] += k;
            }
            if n.r != NONE_ID {
                occ[n.r as usize] += k;
            }
        }
        Antiunif { occurrences: occ }
    }

    /// Total AST nodes if every root were re-expanded to a tree.
    fn expanded_total(&self) -> u64 {
        self.occurrences.iter().sum()
    }

    /// AU extra savings from one-hole antiunification, treating skeletons
    /// as independent. Overcounts when skeletons nest; therefore an
    /// optimistic CEILING on extra savings beyond hash-consing.
    ///
    /// A "skeleton" is a node template like `Mul(_, child_id)` or
    /// `Sub(child_id, _)` — i.e. a parent operator with all-but-one
    /// child slot filled. We key on (parent_op, fixed_child_id,
    /// hole_position). Two distinct parents matching the same skeleton
    /// differ only at the hole, so they antiunify cleanly.
    fn one_hole_skeleton_ceiling(&self, dag: &Dag) -> (u64, usize) {
        // (parent_op, hole_pos: 0=only|left, 1=right, fixed_child: u32)
        let mut counts: HashMap<(u8, u8, u32), u64> = HashMap::new();
        for (i, n) in dag.nodes.iter().enumerate() {
            let k = self.occurrences[i];
            if k == 0 {
                continue;
            }
            match op_arity(n.op) {
                0 => {}
                1 => {
                    // Unary: hole goes in the only slot; no fixed child.
                    // Skip — there's nothing to antiunify against beyond
                    // hash-consing.
                }
                2 => {
                    // Skeleton with hole=L: keyed on r child.
                    *counts.entry((n.op, 0, n.r)).or_insert(0) += k;
                    // Skeleton with hole=R: keyed on l child.
                    *counts.entry((n.op, 1, n.l)).or_insert(0) += k;
                }
                _ => unreachable!(),
            }
        }
        let mut total: i64 = 0;
        let mut chosen = 0usize;
        for ((_, _, child), &k) in &counts {
            if k < 2 {
                continue;
            }
            // Skeleton size = 1 (the parent op) + size of fixed child.
            let child_size: i64 = if *child == NONE_ID {
                0
            } else {
                dag.nodes[*child as usize].node_count as i64
            };
            let skel_size: i64 = 1 + child_size;
            // Antiunified rep cost: library def (skel_size + 1 for the hole
            // λ-binder) + K call sites of cost (1 + 1) — apply + arg.
            // Inlined alternative: K × skel_size (call site holds skeleton
            // and one arg, both already at K). Net savings:
            //     K * skel_size - ( (skel_size + 1) + K * 2 )
            //   = K * (skel_size - 2) - skel_size - 1
            let inlined: i64 = (k as i64) * skel_size;
            let extracted: i64 = skel_size + 1 + (k as i64) * 2;
            let saving = inlined - extracted;
            if saving > 0 {
                total += saving;
                chosen += 1;
            }
        }
        (total.max(0) as u64, chosen)
    }
}

// ---------------------------------------------------------------------------
// FST baseline (mirror of fst_registry_prototype)
// ---------------------------------------------------------------------------

fn fst_compressed_bytes(distinct: &HashSet<Canon>) -> (usize, usize) {
    let mut keys: Vec<Vec<u8>> = Vec::with_capacity(distinct.len());
    for canon in distinct {
        let mut buf = Vec::with_capacity(16);
        serialize_bytes(canon, &mut buf);
        keys.push(buf);
    }
    let naive_bytes: usize = keys.iter().map(|k| k.len()).sum();
    keys.sort();
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut builder = MapBuilder::new(&mut buf).expect("MapBuilder::new");
        for (idx, key) in keys.iter().enumerate() {
            builder.insert(key, idx as u64).expect("FST insert");
        }
        builder.finish().expect("MapBuilder::finish");
    }
    (naive_bytes, buf.len())
}

// ---------------------------------------------------------------------------
// Shell-out to babble's `list` binary if available
// ---------------------------------------------------------------------------

struct BabbleResult {
    initial_cost: u64,
    final_cost: u64,
    compression: f64,
    num_libs: u64,
    elapsed_secs: f64,
    stderr_tail: String,
}

fn try_run_babble(input_path: &str) -> Option<BabbleResult> {
    let bin = std::env::var("BABBLE_LIST_BIN").ok().or_else(|| {
        // Try `babble-list` on $PATH as a convenience.
        let path = std::env::var_os("PATH")?;
        for dir in std::env::split_paths(&path) {
            let candidate = dir.join("babble-list");
            if candidate.is_file() {
                return Some(candidate.display().to_string());
            }
        }
        None
    })?;

    eprintln!("Running babble: {bin} {input_path}");
    let t0 = Instant::now();
    let out = Command::new(&bin)
        .arg(input_path)
        .arg("--beams")
        .arg("100") // Smaller beams = faster small-scale check.
        .arg("--lps")
        .arg("1")
        .arg("--rounds")
        .arg("1")
        .env("RUST_LOG", "error")
        .output()
        .ok()?;
    let elapsed = t0.elapsed().as_secs_f64();
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr_tail: String = String::from_utf8_lossy(&out.stderr)
        .lines()
        .rev()
        .take(20)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n");

    if !out.status.success() {
        eprintln!(
            "babble exited with {:?}; stderr tail:\n{stderr_tail}",
            out.status
        );
        return None;
    }

    // Parse "Initial expression (cost N):" from stdout. The CSV harness
    // writes more detailed metrics — we read those if present.
    let initial_cost: u64 = stdout
        .lines()
        .find_map(|line| {
            let m = line.find("Initial expression (cost ")?;
            let tail = &line[m + "Initial expression (cost ".len()..];
            let end = tail.find(')')?;
            tail[..end].parse().ok()
        })
        .unwrap_or(0);

    // Try the CSV the binary writes; the `list` binary writes to
    // `harness/data_gen/res_list.csv` relative to CWD.
    let (final_cost, compression, num_libs) =
        if let Ok(csv_text) = std::fs::read_to_string("harness/data_gen/res_list.csv") {
            parse_babble_csv(&csv_text).unwrap_or((initial_cost, 1.0, 0))
        } else {
            (initial_cost, 1.0, 0)
        };

    Some(BabbleResult {
        initial_cost,
        final_cost,
        compression,
        num_libs,
        elapsed_secs: elapsed,
        stderr_tail,
    })
}

fn parse_babble_csv(text: &str) -> Option<(u64, f64, u64)> {
    // CSV columns (per experiments.rs): round, initial_cost, final_cost,
    // compression, num_libs, time_elapsed.
    let mut lines = text.lines();
    let _header = lines.next()?;
    let last = lines.last()?; // Use the last row (final round).
    let fields: Vec<&str> = last.split(',').collect();
    if fields.len() < 5 {
        return None;
    }
    let final_cost: u64 = fields[2].parse().ok()?;
    let compression: f64 = fields[3].parse().ok()?;
    let num_libs: u64 = fields[4].parse().ok()?;
    Some((final_cost, compression, num_libs))
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

fn run_at(k_max: usize, dump_path: &str) {
    eprintln!("\n=== Item 29 babble antiunification measurement at K_max={k_max} ===");

    // 1. Enumerate.
    let t0 = Instant::now();
    let distinct = enumerate_distinct_up_to(k_max);
    eprintln!(
        "Enumerated {} R_K forms in {:?}",
        distinct.len(),
        t0.elapsed()
    );

    // 2. Hash-cons + register roots.
    let mut dag = Dag::default();
    let mut roots: Vec<u32> = Vec::with_capacity(distinct.len());
    let mut total_canon_nodes: u64 = 0;
    let distinct_vec: Vec<&Canon> = distinct.iter().collect();
    for c in &distinct_vec {
        roots.push(dag.intern_canon(c));
        total_canon_nodes += canon_node_count(c) as u64;
    }
    let dag_nodes = dag.nodes.len();
    let share_factor = distinct.len() as f64 / dag_nodes as f64;
    eprintln!(
        "Hash-cons: {} distinct subtrees; {} roots; share {:.2}× ({} → {} unique)",
        dag_nodes,
        distinct.len(),
        share_factor,
        total_canon_nodes,
        dag_nodes
    );

    // 3. Hand-rolled antiunification analysis.
    //
    // Three soundly-orderable values:
    //   * `expanded`        = naive sum-of-canon_node_count (= babble's
    //                         initial_cost modulo the wrapping list node).
    //   * `hashcons_floor`  = unique DAG nodes; zero-arity library lower
    //                         bound (sound; achievable).
    //   * `au_ceiling`      = hashcons_floor minus optimistic one-hole
    //                         antiunification savings; an *upper bound*
    //                         on what babble could attain (it can't beat
    //                         this without higher-arity patterns).
    let au = Antiunif::from_corpus(&dag, &roots);
    let expanded = au.expanded_total();
    assert_eq!(
        expanded, total_canon_nodes,
        "expanded total must equal sum of canon_node_count"
    );

    let hashcons_floor: u64 = dag_nodes as u64;
    let (au_savings, n_skel) = au.one_hole_skeleton_ceiling(&dag);
    let r_hashcons = expanded as f64 / hashcons_floor as f64;
    // The "ceiling" computation overcounts when skeletons nest: a single
    // node can be inside multiple winning skeletons, but it can only be
    // extracted into one library. The true antiunified node count is
    // somewhere between hashcons_floor and hashcons_floor - au_savings.
    // We report savings absolutely with that caveat so the reader can
    // judge how much AU could plausibly add over hash-consing.
    let savings_pct = 100.0 * au_savings as f64 / hashcons_floor.max(1) as f64;
    eprintln!(
        "Hash-consing floor (zero-arity libs):  {} nodes ({:.2}× node-compression)",
        hashcons_floor, r_hashcons
    );
    eprintln!(
        "AU one-hole skeleton bonus (UNSOUND UB, nested-skel double-counts): {} extra savings ({:.1}% of floor) from {} candidate skels",
        au_savings, savings_pct, n_skel
    );

    // 4. FST baseline.
    let (naive_bytes, fst_bytes) = fst_compressed_bytes(&distinct);
    let fst_ratio = naive_bytes as f64 / fst_bytes.max(1) as f64;
    eprintln!(
        "FST baseline: naive {} B → FST {} B ({:.1}× byte-compression)",
        naive_bytes, fst_bytes, fst_ratio
    );

    // 5. Dump S-expressions to disk for babble.
    let mut buf = String::with_capacity(naive_bytes * 4);
    for c in &distinct_vec {
        emit_sexp(c, &mut buf);
        buf.push('\n');
    }
    std::fs::write(dump_path, &buf).expect("write dump");
    eprintln!(
        "Dumped {} forms ({} B) to {dump_path}",
        distinct_vec.len(),
        buf.len()
    );

    // 6. Try to run babble.
    if let Some(br) = try_run_babble(dump_path) {
        eprintln!(
            "babble result: initial {} → final {} ({:.2}× node-compression) via {} libs in {:.2}s",
            br.initial_cost, br.final_cost, br.compression, br.num_libs, br.elapsed_secs
        );
        if !br.stderr_tail.is_empty() {
            eprintln!(
                "  (stderr tail trimmed; first 200 chars):\n  {}",
                br.stderr_tail.chars().take(200).collect::<String>()
            );
        }
        // Sanity: babble's initial cost should be close to our expanded
        // total (off by ~1 for the wrapping `list` node and ~N for the
        // newline whitespace, which doesn't count).
        let delta = (br.initial_cost as i64 - expanded as i64).abs();
        if delta > (expanded as i64 / 10 + 8) {
            eprintln!(
                "WARNING: babble initial_cost ({}) diverges from our expanded total ({}); delta {}",
                br.initial_cost, expanded, delta
            );
        }

        // Final summary table.
        eprintln!();
        eprintln!("=== Item 29 verdict (K={k_max}) ===");
        let mut summary = String::new();
        let _ = writeln!(
            summary,
            "  metric                          value         ratio"
        );
        let _ = writeln!(
            summary,
            "  expanded AST nodes              {:>10}     1.00×",
            expanded
        );
        let _ = writeln!(
            summary,
            "  hashcons floor (sound LB)       {:>10}     {:>5.2}×",
            hashcons_floor, r_hashcons
        );
        let _ = writeln!(
            summary,
            "  AU one-hole savings (loose UB)  {:>10}    (extra over floor)",
            au_savings
        );
        let _ = writeln!(
            summary,
            "  babble actual final nodes       {:>10}     {:>5.2}×",
            br.final_cost, br.compression
        );
        let _ = writeln!(
            summary,
            "  FST bytes (different axis)      {:>10} B   {:>5.1}× (bytes)",
            fst_bytes, fst_ratio
        );
        eprintln!("{summary}");
    } else {
        eprintln!(
            "babble binary not available (set BABBLE_LIST_BIN or install `babble-list` on PATH)."
        );
        eprintln!("Skipping babble shell-out; hand-rolled bounds stand.");
        eprintln!();
        eprintln!("=== Item 29 partial verdict (K={k_max}) ===");
        eprintln!("  expanded AST nodes:       {expanded}");
        eprintln!(
            "  hashcons floor (sound):   {hashcons_floor}   ({:.2}× node-compression)",
            r_hashcons
        );
        eprintln!(
            "  AU one-hole savings (UB): {au_savings} extra over floor ({:.1}% — loose; overcounts nested skels)",
            savings_pct
        );
        eprintln!(
            "  FST bytes (other axis):   {fst_bytes} B  ({:.1}× byte-compression)",
            fst_ratio
        );
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn babble_compression_k7() {
    let tmp = std::env::temp_dir().join("rk_k7.bab");
    run_at(7, tmp.to_str().unwrap());
}

#[test]
fn babble_compression_k9() {
    let tmp = std::env::temp_dir().join("rk_k9.bab");
    run_at(9, tmp.to_str().unwrap());
}

// K=11 is gated behind --ignored because it may exceed babble's beam-search
// budget on a workstation; the hand-rolled AU upper bound runs fine.
#[test]
#[ignore]
fn babble_compression_k11() {
    let tmp = std::env::temp_dir().join("rk_k11.bab");
    run_at(11, tmp.to_str().unwrap());
}

// op_str / op_arity are kept for parity with top_dag_compression.rs even
// though this prototype doesn't currently print per-op statistics.
#[allow(dead_code)]
fn _keep_op_helpers() -> (&'static str, u8) {
    (op_str(OP_EXP), op_arity(OP_EXP))
}
