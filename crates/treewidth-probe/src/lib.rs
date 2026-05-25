//! Treewidth probe for the K-EML e-graph.
//!
//! Two paths exist:
//!
//! [`SaturationMode::SyntacticOnly`] — the fast and meaningful path.
//! Enumerates every binary EML tree with `K` nodes
//! (`K = 2*n + 1`, `n` internal `EML` constructors, `n+1` leaves
//! from `{One, NegInf, Var 0, Var 1}`), lowers each via
//! [`expr_dag::kernel_syntax::search_sexp_to_kernel`], and
//! hash-conses them directly in Rust (no egglog parse overhead).
//! This is the e-graph after structural sharing but BEFORE any
//! rewrite rules fire — the well-defined lower bound on the size
//! of any saturated e-graph.
//!
//! [`SaturationMode::Full`] — kernel-faithful saturation on top of
//! syntactic seeding. WARNING: when many EML forms are seeded
//! simultaneously, the kernel-faithful rules cascade
//! `Log(Exp x) = x`, `Sub(Exp x, ...) = ...` and friends, ultimately
//! collapsing every Expr enode into a single e-class. This mirrors
//! the CLAUDE.md note "Unguarded `Log(Exp(x)) → x` causes false
//! merges" — the audit machinery avoids it by running per-form
//! sessions. Treewidth of the resulting degenerate e-graph is
//! trivially 0, which is not what the §6.7 claim is asking.
//!
//! The structural adjacency (undirected edge `A -- B` whenever
//! some enode in class A has a child in class B) is the right
//! reduction: Goharshady/Parreaux's algorithm parameterises on
//! the treewidth of exactly this kind of graph (e-classes as
//! vertices, sharing relation as edges).
//!
//! See `docs/research/k_minimal_synthesis_strategies.md` §6.7.

use std::collections::{BTreeSet, HashMap};

use anyhow::{Context, Result, anyhow};
use egglog::EGraph;
use egglog::SerializeConfig;
use egglog::scheduler::{Matches, Scheduler};
use expr_dag::kernel_syntax::{KernelBasis, search_sexp_to_kernel};

/// Bounded scheduler mirroring `crates/dag/src/egglog_runner.rs`.
#[derive(Clone)]
struct BoundedScheduler {
    max_matches_per_rule: usize,
}

impl Scheduler for BoundedScheduler {
    fn filter_matches(&mut self, _rule: &str, _ruleset: &str, matches: &mut Matches) -> bool {
        let n = matches.match_size();
        if n <= self.max_matches_per_rule {
            matches.choose_all();
        } else {
            for i in 0..self.max_matches_per_rule {
                matches.choose(i);
            }
        }
        true
    }
}

/// Enumerate every EML s-expression with exactly `k` nodes.
///
/// `k` must be odd. Internal nodes are `(EML a b)`; leaves are drawn
/// from `LEAF_VOCAB`. The output is the search-basis s-expression
/// text (consumable by `search_sexp_to_kernel`).
pub fn enumerate_eml_trees(k: u32) -> Vec<String> {
    assert!(k % 2 == 1, "K must be odd for binary EML trees");

    // Build all tree *shapes* (Catalan(n) of them) for n = (k-1)/2 internal nodes.
    // Then assign leaves over the 4-symbol vocabulary.
    let n_internal = (k - 1) / 2;

    let shapes = generate_shapes(n_internal);

    let mut out = Vec::new();
    for shape in &shapes {
        let n_leaves = leaf_count(shape);
        let total = 4usize.pow(n_leaves as u32);
        for assignment in 0..total {
            let mut s = String::new();
            let mut leaf_idx = 0;
            render_shape(shape, &mut s, assignment, &mut leaf_idx);
            out.push(s);
        }
    }
    out
}

const LEAF_VOCAB: &[&str] = &["(One)", "(NegInf)", "(Var 0)", "(Var 1)"];

#[derive(Debug, Clone)]
enum Shape {
    Leaf,
    Internal(Box<Shape>, Box<Shape>),
}

fn generate_shapes(n_internal: u32) -> Vec<Shape> {
    if n_internal == 0 {
        return vec![Shape::Leaf];
    }
    let mut out = Vec::new();
    for left_n in 0..n_internal {
        let right_n = n_internal - 1 - left_n;
        let lefts = generate_shapes(left_n);
        let rights = generate_shapes(right_n);
        for l in &lefts {
            for r in &rights {
                out.push(Shape::Internal(Box::new(l.clone()), Box::new(r.clone())));
            }
        }
    }
    out
}

fn leaf_count(shape: &Shape) -> usize {
    match shape {
        Shape::Leaf => 1,
        Shape::Internal(l, r) => leaf_count(l) + leaf_count(r),
    }
}

fn render_shape(shape: &Shape, out: &mut String, assignment: usize, leaf_idx: &mut usize) {
    match shape {
        Shape::Leaf => {
            let symbol_idx = (assignment >> (2 * *leaf_idx)) & 0b11;
            out.push_str(LEAF_VOCAB[symbol_idx]);
            *leaf_idx += 1;
        }
        Shape::Internal(l, r) => {
            out.push_str("(EML ");
            render_shape(l, out, assignment, leaf_idx);
            out.push(' ');
            render_shape(r, out, assignment, leaf_idx);
            out.push(')');
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum SaturationMode {
    /// Seed all K-EML trees as `let` bindings. Run no kernel rules at
    /// all — measure the bare syntactic DAG (hash-consed shared
    /// subterms). This bounds-below any saturated e-graph that does
    /// not collapse the kernel theory.
    SyntacticOnly,
    /// Seed all K-EML trees and run the full kernel-faithful ruleset
    /// to fixpoint (or `max_iters` rounds). NOTE: in practice this
    /// degenerates into a single e-class for EML at K >= 7 because
    /// the kernel-faithful rules cascade through `Log(Exp x) = x`
    /// when many forms are present simultaneously — see CLAUDE.md
    /// "Unguarded Log(Exp(x)) -> x causes false merges". Use
    /// [`SaturationMode::SyntacticOnly`] for a meaningful upper bound
    /// instead.
    Full,
}

/// Build the **syntactic** e-class adjacency directly via hash
/// consing — no egglog session, no rule firings. Each distinct
/// (op, child-class-ids) tuple is an enode; each distinct value is
/// an e-class. This is the structure egglog itself would build
/// before applying any rewrites, computed in O(K * num_trees) time
/// and memory rather than going through egglog's parser.
pub fn build_syntactic_adjacency(k: u32) -> Result<EClassAdjacency> {
    let basis = KernelBasis::Eml;
    let trees = enumerate_eml_trees(k);
    eprintln!(
        "[probe] seeding {} K={} EML trees (syntactic)",
        trees.len(),
        k
    );

    // Hash-cons all kernel s-exprs. Each unique (op, child-ids) gets
    // a fresh class id; identical structural terms collapse.
    let mut intern: HashMap<(String, Vec<u32>), u32> = HashMap::new();
    let mut adj_out: Vec<BTreeSet<u32>> = Vec::new();
    let mut enode_count: Vec<usize> = Vec::new();
    let mut class_names: Vec<String> = Vec::new();
    let mut max_out_deg = 0usize;

    let mut conv_errors = 0usize;
    for tree in &trees {
        match search_sexp_to_kernel(tree, basis) {
            Ok(kernel) => {
                let _ = intern_sexp(
                    &kernel,
                    &mut intern,
                    &mut adj_out,
                    &mut enode_count,
                    &mut class_names,
                    &mut max_out_deg,
                );
            }
            Err(_) => conv_errors += 1,
        }
    }
    eprintln!(
        "[probe] hash-consed {} distinct e-classes ({} conversion errors)",
        adj_out.len(),
        conv_errors
    );

    // Convert u32 sets to usize sets.
    let adj: Vec<BTreeSet<usize>> = adj_out
        .into_iter()
        .map(|s| s.into_iter().map(|x| x as usize).collect())
        .collect();
    Ok(EClassAdjacency {
        class_ids: class_names,
        adj,
        enodes_per_class: enode_count,
        max_enode_out_degree: max_out_deg,
    })
}

fn intern_sexp(
    sexp: &str,
    intern: &mut HashMap<(String, Vec<u32>), u32>,
    adj: &mut Vec<BTreeSet<u32>>,
    enode_count: &mut Vec<usize>,
    class_names: &mut Vec<String>,
    max_out_deg: &mut usize,
) -> u32 {
    // Tokenize and parse the kernel s-exp into a structured form.
    let tokens = tokenize_sexp(sexp);
    let (id, _) = parse_and_intern(
        &tokens,
        0,
        intern,
        adj,
        enode_count,
        class_names,
        max_out_deg,
    );
    id
}

fn tokenize_sexp(s: &str) -> Vec<&str> {
    // Insert spaces around parens, then split.
    // We must not allocate Strings per token; use byte indices.
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c == b' ' || c == b'\n' || c == b'\t' {
            i += 1;
            continue;
        }
        if c == b'(' || c == b')' {
            out.push(std::str::from_utf8(&bytes[i..i + 1]).unwrap());
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() {
            let c = bytes[i];
            if c == b' ' || c == b'\n' || c == b'\t' || c == b'(' || c == b')' {
                break;
            }
            i += 1;
        }
        out.push(std::str::from_utf8(&bytes[start..i]).unwrap());
    }
    out
}

fn parse_and_intern(
    tokens: &[&str],
    pos: usize,
    intern: &mut HashMap<(String, Vec<u32>), u32>,
    adj: &mut Vec<BTreeSet<u32>>,
    enode_count: &mut Vec<usize>,
    class_names: &mut Vec<String>,
    max_out_deg: &mut usize,
) -> (u32, usize) {
    if tokens[pos] != "(" {
        // Atom (rare since most things are wrapped).
        let key = (tokens[pos].to_string(), Vec::new());
        let id = match intern.get(&key) {
            Some(&id) => {
                enode_count[id as usize] += 1;
                id
            }
            None => {
                let id = adj.len() as u32;
                adj.push(BTreeSet::new());
                enode_count.push(1);
                class_names.push(format!("{}@{}", key.0, id));
                intern.insert(key, id);
                id
            }
        };
        return (id, pos + 1);
    }
    // tokens[pos] == "("; tokens[pos+1] is the head.
    let head = tokens[pos + 1];
    let mut i = pos + 2;
    let mut children: Vec<u32> = Vec::new();
    while tokens[i] != ")" {
        let (child_id, next) = parse_and_intern(
            tokens,
            i,
            intern,
            adj,
            enode_count,
            class_names,
            max_out_deg,
        );
        children.push(child_id);
        i = next;
    }
    // Treat the (bigrat (bigint N) (bigint D)) subterm as a primitive
    // leaf: don't recurse into the integer literal classes (they're
    // primitives; egglog would store them as `BigRat-...` not `Expr`).
    let key = (head.to_string(), children.clone());
    let id = match intern.get(&key) {
        Some(&id) => {
            enode_count[id as usize] += 1;
            id
        }
        None => {
            let id = adj.len() as u32;
            adj.push(BTreeSet::new());
            enode_count.push(1);
            class_names.push(if children.is_empty() {
                head.to_string()
            } else {
                format!("{}#{}", head, id)
            });
            intern.insert(key, id);
            id
        }
    };
    if children.len() > *max_out_deg {
        *max_out_deg = children.len();
    }
    for child in children {
        if child != id {
            adj[id as usize].insert(child);
            adj[child as usize].insert(id);
        }
    }
    (id, i + 1)
}

/// Build an egglog e-graph by seeding every K-EML tree (lowered to
/// kernel syntax) and optionally saturating with the EML
/// `kernel-faithful` ruleset. Returns the live e-graph.
pub fn build_egraph(k: u32, max_iters: usize, mode: SaturationMode) -> Result<EGraph> {
    let basis = KernelBasis::Eml;
    let preamble = basis.render_kernel_rules();

    let mut egraph = EGraph::default();
    egraph.seminaive = true;

    // Load preamble (datatype + rules).
    let cmds = egraph
        .parse_program(None, &preamble)
        .map_err(|e| anyhow!("parse preamble: {e}"))?;
    egraph
        .run_program(cmds)
        .map_err(|e| anyhow!("load preamble: {e}"))?;

    // Convert and seed each tree as a fact, hash-consed into the e-graph.
    let trees = enumerate_eml_trees(k);
    eprintln!("[probe] seeding {} K={} EML trees", trees.len(), k);

    let mut converted = 0usize;
    let mut conv_errors = 0usize;
    let mut chunk = String::new();
    const CHUNK_SIZE: usize = 1024;
    let mut count_in_chunk = 0;

    for tree in trees {
        match search_sexp_to_kernel(&tree, basis) {
            Ok(kernel_sexp) => {
                // Each seeded form becomes an enode in the e-graph;
                // egglog hash-conses shared subterms automatically.
                // Use `let` so the form remains a named root.
                chunk.push_str(&format!("(let $_seed_{} {})\n", converted, kernel_sexp));
                converted += 1;
                count_in_chunk += 1;
                if count_in_chunk >= CHUNK_SIZE {
                    let cmds = egraph
                        .parse_program(None, &chunk)
                        .map_err(|e| anyhow!("parse seed chunk: {e}"))?;
                    egraph
                        .run_program(cmds)
                        .map_err(|e| anyhow!("seed chunk: {e}"))?;
                    chunk.clear();
                    count_in_chunk = 0;
                }
            }
            Err(_) => {
                conv_errors += 1;
            }
        }
    }
    if !chunk.is_empty() {
        let cmds = egraph
            .parse_program(None, &chunk)
            .map_err(|e| anyhow!("parse seed tail: {e}"))?;
        egraph
            .run_program(cmds)
            .map_err(|e| anyhow!("seed tail: {e}"))?;
    }

    eprintln!(
        "[probe] seeded {} trees, {} conversion errors, e-graph tuples={}",
        converted,
        conv_errors,
        egraph.num_tuples()
    );

    match mode {
        SaturationMode::SyntacticOnly => {
            eprintln!("[probe] skipping kernel-faithful saturation (syntactic-only mode)");
        }
        SaturationMode::Full => {
            let sched_id = egraph.add_scheduler(Box::new(BoundedScheduler {
                max_matches_per_rule: 1000,
            }));
            let mut last = egraph.num_tuples();
            let mut stable = 0;
            for iter in 0..max_iters {
                let faithful = egraph
                    .step_rules_with_scheduler(sched_id, "kernel-faithful")
                    .map_err(|e| anyhow!("kernel-faithful step: {e}"))?;
                let cur = egraph.num_tuples();
                eprintln!(
                    "[probe] saturate iter {}: tuples={} updated={}",
                    iter, cur, faithful.updated
                );
                if cur == last {
                    stable += 1;
                    if stable >= 2 {
                        break;
                    }
                } else {
                    stable = 0;
                }
                last = cur;
                if !faithful.updated {
                    break;
                }
            }
        }
    }

    Ok(egraph)
}

/// Adjacency representation of the e-class hypergraph after egglog
/// serialization. Vertices are 0..n indices; `class_ids[i]` is the
/// canonical egraph_serialize class id for vertex `i`.
pub struct EClassAdjacency {
    pub class_ids: Vec<String>,
    /// `adj[i]` = sorted set of neighbours of vertex i.
    pub adj: Vec<BTreeSet<usize>>,
    /// Number of enodes per class (informational).
    pub enodes_per_class: Vec<usize>,
    /// Max enode out-degree across the whole graph.
    pub max_enode_out_degree: usize,
}

impl EClassAdjacency {
    pub fn num_vertices(&self) -> usize {
        self.class_ids.len()
    }

    pub fn num_edges(&self) -> usize {
        self.adj.iter().map(|s| s.len()).sum::<usize>() / 2
    }
}

/// Extract the e-class adjacency graph from a serialized e-graph.
///
/// We treat the e-graph as undirected: there is an edge between
/// classes A and B iff some enode whose output class is A has a child
/// in class B (and A != B). Multi-edges collapse.
pub fn extract_adjacency(egraph: &EGraph) -> EClassAdjacency {
    let serialized = egraph.serialize(SerializeConfig::default());
    let g = &serialized.egraph;
    eprintln!(
        "[probe] serialize: {} classes, {} nodes, omitted={}",
        g.classes().len(),
        g.nodes.len(),
        serialized.omitted_description(),
    );

    // Only consider e-classes that are of the `Expr` sort. The egglog
    // ClassId format is "<SortName>-<value>"; the Expr datatype is the
    // one that participates in the e-graph as we mean it. Unit-relation
    // and primitive (BigRat) classes are noise.
    let is_expr_class = |cid: &str| cid.starts_with("Expr-");

    let mut idx_of: HashMap<String, usize> = HashMap::new();
    let mut class_ids: Vec<String> = Vec::new();

    for (cid, _class) in g.classes() {
        let key = cid.to_string();
        if is_expr_class(&key) && !idx_of.contains_key(&key) {
            idx_of.insert(key.clone(), class_ids.len());
            class_ids.push(key);
        }
    }

    let n = class_ids.len();
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    let mut enodes_per_class = vec![0usize; n];
    let mut max_enode_out_degree = 0usize;

    for (_nid, node) in g.nodes.iter() {
        let parent_cid = node.eclass.to_string();
        if !is_expr_class(&parent_cid) {
            continue;
        }
        let &parent_idx = idx_of
            .get(&parent_cid)
            .expect("expr parent class must be indexed");
        enodes_per_class[parent_idx] += 1;
        // Count out-degree only for Expr children.
        let expr_children: Vec<&str> = node
            .children
            .iter()
            .filter_map(|child_nid| {
                let ccid = g.nid_to_cid(child_nid).to_string();
                if is_expr_class(&ccid) {
                    Some(child_nid.as_ref())
                } else {
                    None
                }
            })
            .collect();
        max_enode_out_degree = max_enode_out_degree.max(expr_children.len());

        for child_nid in &node.children {
            let child_cid = g.nid_to_cid(child_nid).to_string();
            if !is_expr_class(&child_cid) {
                continue;
            }
            let &child_idx = idx_of
                .get(&child_cid)
                .expect("expr child class must be indexed");
            if child_idx != parent_idx {
                adj[parent_idx].insert(child_idx);
                adj[child_idx].insert(parent_idx);
            }
        }
    }

    EClassAdjacency {
        class_ids,
        adj,
        enodes_per_class,
        max_enode_out_degree,
    }
}

/// Min-degree elimination ordering treewidth upper bound.
///
/// Iteratively pick the vertex of minimum current degree, record it
/// as the next eliminated vertex with its current degree as a width
/// contribution, then make its neighbours a clique (fill edges).
/// Returns `max_i (degree(v_i) at time of elimination)`.
pub fn min_degree_treewidth_bound(adj: &[BTreeSet<usize>]) -> usize {
    elimination_order_width(adj, EliminationStrategy::MinDegree)
}

/// Min-fill elimination ordering treewidth upper bound.
///
/// Same procedure but the vertex chosen at each step is the one
/// whose elimination requires the fewest new fill edges. Returns
/// `max_i (degree(v_i) at time of elimination)`.
pub fn min_fill_treewidth_bound(adj: &[BTreeSet<usize>]) -> usize {
    elimination_order_width(adj, EliminationStrategy::MinFill)
}

#[derive(Clone, Copy)]
enum EliminationStrategy {
    MinDegree,
    MinFill,
}

fn elimination_order_width(adj: &[BTreeSet<usize>], strategy: EliminationStrategy) -> usize {
    let n = adj.len();
    if n == 0 {
        return 0;
    }
    let mut g: Vec<BTreeSet<usize>> = adj.to_vec();
    let mut alive: Vec<bool> = vec![true; n];
    let mut alive_count = n;
    let mut max_width = 0usize;

    // For min-degree, maintain a degree-bucket structure so we can
    // pick the next vertex in amortised O(degree). For min-fill we
    // fall back to a linear scan since fill_score is per-pick anyway.
    let mut buckets: Vec<BTreeSet<usize>> = Vec::new();
    let mut bucket_of: Vec<usize> = vec![0; n];
    let mut min_bucket = 0usize;
    if matches!(strategy, EliminationStrategy::MinDegree) {
        let mut max_deg = 0usize;
        for v in 0..n {
            max_deg = max_deg.max(g[v].len());
        }
        buckets = vec![BTreeSet::new(); max_deg + 1];
        for v in 0..n {
            let d = g[v].len();
            buckets[d].insert(v);
            bucket_of[v] = d;
        }
        min_bucket = 0;
    }

    while alive_count > 0 {
        let v = match strategy {
            EliminationStrategy::MinDegree => {
                while min_bucket < buckets.len() && buckets[min_bucket].is_empty() {
                    min_bucket += 1;
                }
                if min_bucket >= buckets.len() {
                    break;
                }
                let v = *buckets[min_bucket].iter().next().unwrap();
                buckets[min_bucket].remove(&v);
                v
            }
            EliminationStrategy::MinFill => {
                let mut best: Option<(usize, usize)> = None;
                for v in 0..n {
                    if !alive[v] {
                        continue;
                    }
                    let score = fill_score(&g, v);
                    best = Some(match best {
                        None => (score, v),
                        Some((s, _)) if score < s => (score, v),
                        Some(cur) => cur,
                    });
                }
                best.expect("alive vertex must exist").1
            }
        };

        let neighbours: Vec<usize> = g[v].iter().copied().collect();
        let degree = neighbours.len();
        if degree > max_width {
            max_width = degree;
        }

        // Fill: make neighbours a clique.
        for i in 0..neighbours.len() {
            for j in (i + 1)..neighbours.len() {
                let a = neighbours[i];
                let b = neighbours[j];
                if !g[a].contains(&b) {
                    g[a].insert(b);
                    g[b].insert(a);
                    if matches!(strategy, EliminationStrategy::MinDegree) {
                        update_bucket(&mut buckets, &mut bucket_of, a, g[a].len());
                        update_bucket(&mut buckets, &mut bucket_of, b, g[b].len());
                    }
                }
            }
        }

        // Remove v from neighbours.
        for &u in &neighbours {
            g[u].remove(&v);
            if matches!(strategy, EliminationStrategy::MinDegree) {
                update_bucket(&mut buckets, &mut bucket_of, u, g[u].len());
            }
        }
        g[v].clear();
        alive[v] = false;
        alive_count -= 1;
        if matches!(strategy, EliminationStrategy::MinDegree) {
            // v has been removed from its bucket already.
            if min_bucket > 0 {
                min_bucket = min_bucket.saturating_sub(1);
            }
        }
    }
    max_width
}

fn update_bucket(
    buckets: &mut Vec<BTreeSet<usize>>,
    bucket_of: &mut [usize],
    v: usize,
    new_deg: usize,
) {
    let old = bucket_of[v];
    if old == new_deg {
        return;
    }
    if old < buckets.len() {
        buckets[old].remove(&v);
    }
    while new_deg >= buckets.len() {
        buckets.push(BTreeSet::new());
    }
    buckets[new_deg].insert(v);
    bucket_of[v] = new_deg;
}

fn fill_score(g: &[BTreeSet<usize>], v: usize) -> usize {
    let neighbours: Vec<usize> = g[v].iter().copied().collect();
    let mut fill = 0usize;
    for i in 0..neighbours.len() {
        for j in (i + 1)..neighbours.len() {
            let a = neighbours[i];
            let b = neighbours[j];
            if !g[a].contains(&b) {
                fill += 1;
            }
        }
    }
    fill
}

/// Connected-component statistics — useful for sanity-checking that
/// the e-graph isn't trivially disconnected (which would make
/// treewidth bounds vacuously small per-component).
pub fn connected_components(adj: &[BTreeSet<usize>]) -> Vec<usize> {
    let n = adj.len();
    let mut comp = vec![usize::MAX; n];
    let mut sizes = Vec::new();
    let mut cur = 0usize;
    for s in 0..n {
        if comp[s] != usize::MAX {
            continue;
        }
        let mut stack = vec![s];
        let mut size = 0usize;
        while let Some(v) = stack.pop() {
            if comp[v] != usize::MAX {
                continue;
            }
            comp[v] = cur;
            size += 1;
            for &u in &adj[v] {
                if comp[u] == usize::MAX {
                    stack.push(u);
                }
            }
        }
        sizes.push(size);
        cur += 1;
    }
    sizes
}

/// Build an e-graph from a SINGLE form's kernel s-expression and
/// saturate kernel-faithful rules. This matches the "extract one
/// target after equality saturation" Goharshady scenario.
pub fn build_egraph_single_form(kernel_sexp: &str, max_iters: usize) -> Result<EGraph> {
    let basis = KernelBasis::Eml;
    let preamble = basis.render_kernel_rules();
    let mut egraph = EGraph::default();
    egraph.seminaive = true;

    let cmds = egraph
        .parse_program(None, &preamble)
        .map_err(|e| anyhow!("parse preamble: {e}"))?;
    egraph
        .run_program(cmds)
        .map_err(|e| anyhow!("load preamble: {e}"))?;

    let cmds = egraph
        .parse_program(None, &format!("(let $form {kernel_sexp})"))
        .map_err(|e| anyhow!("parse form: {e}"))?;
    egraph
        .run_program(cmds)
        .map_err(|e| anyhow!("seed form: {e}"))?;

    let sched_id = egraph.add_scheduler(Box::new(BoundedScheduler {
        max_matches_per_rule: 1000,
    }));

    let mut last = egraph.num_tuples();
    let mut stable = 0;
    for _ in 0..max_iters {
        let faithful = egraph
            .step_rules_with_scheduler(sched_id, "kernel-faithful")
            .map_err(|e| anyhow!("kernel-faithful step: {e}"))?;
        let cur = egraph.num_tuples();
        if cur == last {
            stable += 1;
            if stable >= 2 {
                break;
            }
        } else {
            stable = 0;
        }
        last = cur;
        if !faithful.updated {
            break;
        }
    }

    Ok(egraph)
}

/// Convenience: full pipeline that returns a report struct.
#[derive(Debug, Clone)]
pub struct ProbeReport {
    pub k: u32,
    pub seeded_trees: usize,
    pub egraph_tuples: usize,
    pub num_eclasses: usize,
    pub num_edges: usize,
    pub total_enodes: usize,
    pub max_enode_out_degree: usize,
    pub component_sizes: Vec<usize>,
    pub tw_min_degree: usize,
    pub tw_min_fill: usize,
}

pub fn run_probe(k: u32, max_iters: usize, mode: SaturationMode) -> Result<ProbeReport> {
    let (adj, tuples, seeded_trees) = match mode {
        SaturationMode::SyntacticOnly => {
            let adj = build_syntactic_adjacency(k)?;
            let total_enodes: usize = adj.enodes_per_class.iter().sum();
            // No egglog session — report enodes as "tuples".
            (adj, total_enodes, enumerate_eml_trees(k).len())
        }
        SaturationMode::Full => {
            let egraph = build_egraph(k, max_iters, mode).context("build_egraph")?;
            let tuples = egraph.num_tuples();
            (
                extract_adjacency(&egraph),
                tuples,
                enumerate_eml_trees(k).len(),
            )
        }
    };

    let comps = connected_components(&adj.adj);
    let total_enodes: usize = adj.enodes_per_class.iter().sum();

    eprintln!(
        "[probe] e-graph: {} classes, {} enodes, {} edges, top-5 components={:?}",
        adj.num_vertices(),
        total_enodes,
        adj.num_edges(),
        {
            let mut s = comps.clone();
            s.sort_unstable_by(|a, b| b.cmp(a));
            s.truncate(5);
            s
        }
    );
    // Degree distribution: top-10 highest-degree vertices.
    let mut degs: Vec<(usize, &str)> = adj
        .adj
        .iter()
        .enumerate()
        .map(|(i, s)| (s.len(), adj.class_ids[i].as_str()))
        .collect();
    degs.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    eprintln!("[probe] top-10 highest-degree e-classes:");
    for (d, name) in degs.iter().take(10) {
        eprintln!("        deg {d:>6} : {name}");
    }

    eprintln!("[probe] running min-degree treewidth heuristic...");
    let tw_min_degree = min_degree_treewidth_bound(&adj.adj);
    eprintln!("[probe] min-degree treewidth upper bound = {tw_min_degree}");

    // Min-fill is O(n^3) — gate behind size.
    let tw_min_fill = if adj.adj.len() <= 5000 {
        eprintln!("[probe] running min-fill treewidth heuristic...");
        let r = min_fill_treewidth_bound(&adj.adj);
        eprintln!("[probe] min-fill treewidth upper bound = {r}");
        r
    } else {
        eprintln!(
            "[probe] skipping min-fill heuristic (|V|={} > 5000, would be O(n^3))",
            adj.adj.len()
        );
        usize::MAX
    };

    Ok(ProbeReport {
        k,
        seeded_trees,
        egraph_tuples: tuples,
        num_eclasses: adj.num_vertices(),
        num_edges: adj.num_edges(),
        total_enodes,
        max_enode_out_degree: adj.max_enode_out_degree,
        component_sizes: comps,
        tw_min_degree,
        tw_min_fill,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerates_correct_count_k3() {
        // K=3: 1 EML, 2 leaves -> Catalan(1) * 4^2 = 1 * 16 = 16.
        let trees = enumerate_eml_trees(3);
        assert_eq!(trees.len(), 16);
        // Spot-check shape.
        assert!(trees.iter().any(|s| s == "(EML (One) (One))"));
        assert!(trees.iter().any(|s| s == "(EML (Var 0) (Var 1))"));
    }

    #[test]
    fn enumerates_correct_count_k5() {
        // K=5: 2 EML, 3 leaves -> Catalan(2) * 4^3 = 2 * 64 = 128.
        let trees = enumerate_eml_trees(5);
        assert_eq!(trees.len(), 128);
    }

    #[test]
    fn enumerates_correct_count_k7() {
        // K=7: 3 EML, 4 leaves -> Catalan(3) * 4^4 = 5 * 256 = 1280.
        let trees = enumerate_eml_trees(7);
        assert_eq!(trees.len(), 1280);
    }

    #[test]
    fn enumerates_correct_count_k11() {
        // K=11: 5 EML, 6 leaves -> Catalan(5) * 4^6 = 42 * 4096 = 172032.
        let trees = enumerate_eml_trees(11);
        assert_eq!(trees.len(), 172032);
    }

    #[test]
    fn min_degree_bound_path_graph() {
        // Path on 4 vertices: tw = 1; min-degree picks endpoints
        // first (degree 1) and continues, peak degree at elimination = 1.
        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); 4];
        adj[0].insert(1);
        adj[1].insert(0);
        adj[1].insert(2);
        adj[2].insert(1);
        adj[2].insert(3);
        adj[3].insert(2);
        assert_eq!(min_degree_treewidth_bound(&adj), 1);
        assert_eq!(min_fill_treewidth_bound(&adj), 1);
    }

    #[test]
    fn min_degree_bound_k4_clique() {
        // K_4: tw = 3; every elimination sees degree 3 (then 2, 1, 0).
        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); 4];
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    adj[i].insert(j);
                }
            }
        }
        assert_eq!(min_degree_treewidth_bound(&adj), 3);
        assert_eq!(min_fill_treewidth_bound(&adj), 3);
    }
}
