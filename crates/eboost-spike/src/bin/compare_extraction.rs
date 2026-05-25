//! Compare two extractions of the same saturated e-graph.
//!
//! Reads a JSON e-graph (egraph-serialize format), plus optionally
//! a "candidate" extraction mapping written by an external tool
//! (e-boost's `extraction_tool`, SmoothE, etc.). Reports:
//!
//! - per-e-class agreement against egglog's built-in tree-cost
//!   extractor (computed locally from the JSON e-graph)
//! - tree cost / DAG cost of the two extractions rooted at the
//!   class IDs supplied via `--root`
//!
//! The "candidate mapping" file format is one whitespace-separated
//! `class_id\tnode_id` pair per line, comments starting with `#`
//! ignored. That's the most common shape used by the published
//! extractor tooling around `egraph-serialize`.
//!
//! Without `--candidate-mapping`, the binary just walks the JSON
//! file and prints the local extractor's choices, which is useful
//! to validate the dump on its own.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result, anyhow};
use egraph_serialize::{ClassId, EGraph as SerEGraph, NodeId};

#[derive(Debug, Default)]
struct Args {
    egraph: Option<PathBuf>,
    candidate: Option<PathBuf>,
    roots: Vec<String>,
}

fn parse_args() -> Result<Args> {
    let mut args = Args::default();
    let mut argv = std::env::args().skip(1);
    while let Some(flag) = argv.next() {
        match flag.as_str() {
            "--egraph" => {
                args.egraph = Some(PathBuf::from(
                    argv.next()
                        .ok_or_else(|| anyhow!("--egraph requires a path"))?,
                ));
            }
            "--candidate-mapping" => {
                args.candidate =
                    Some(PathBuf::from(argv.next().ok_or_else(|| {
                        anyhow!("--candidate-mapping requires a path")
                    })?));
            }
            "--root" => {
                args.roots.push(
                    argv.next()
                        .ok_or_else(|| anyhow!("--root requires a class id"))?,
                );
            }
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(anyhow!("unknown flag: {other}")),
        }
    }
    if args.egraph.is_none() {
        return Err(anyhow!("missing --egraph <path>"));
    }
    Ok(args)
}

fn print_help() {
    eprintln!(
        "Usage: compare_extraction --egraph <egraph.json> \
         [--candidate-mapping <map.tsv>] [--root <class_id>]..."
    );
}

fn load_candidate_mapping(path: &Path) -> Result<HashMap<ClassId, NodeId>> {
    let mut f = std::fs::File::open(path)
        .with_context(|| format!("open candidate mapping {}", path.display()))?;
    let mut buf = String::new();
    f.read_to_string(&mut buf)
        .with_context(|| format!("read candidate mapping {}", path.display()))?;
    let mut out: HashMap<ClassId, NodeId> = HashMap::new();
    for (lineno, line) in buf.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let class = parts
            .next()
            .ok_or_else(|| anyhow!("line {}: missing class id", lineno + 1))?;
        let node = parts
            .next()
            .ok_or_else(|| anyhow!("line {}: missing node id", lineno + 1))?;
        out.insert(ClassId::from(class), NodeId::from(node));
    }
    Ok(out)
}

/// Greedy tree-cost extractor that mirrors egglog's default
/// `(extract)` policy: pick the node in each e-class with the
/// smallest tree cost, recursively. To handle cycles, do a
/// bottom-up fixed-point: a class's cost is the minimum over its
/// nodes of `node.cost + sum(child class costs)`. Unreached
/// classes remain `f64::INFINITY` and are reported as such.
fn tree_cost_extract(eg: &SerEGraph) -> (HashMap<ClassId, f64>, HashMap<ClassId, NodeId>) {
    let mut cost: HashMap<ClassId, f64> = HashMap::new();
    let mut choice: HashMap<ClassId, NodeId> = HashMap::new();
    for (cid, _) in eg.classes() {
        cost.insert(cid.clone(), f64::INFINITY);
    }
    loop {
        let mut changed = false;
        for (cid, class) in eg.classes() {
            for nid in &class.nodes {
                let node = &eg[nid];
                let mut total = node.cost.into_inner();
                let mut ok = total.is_finite();
                for child_node_id in &node.children {
                    let child_class = eg.nid_to_cid(child_node_id);
                    let c = *cost.get(child_class).unwrap_or(&f64::INFINITY);
                    if !c.is_finite() {
                        ok = false;
                        break;
                    }
                    total += c;
                }
                if ok && total < *cost.get(cid).unwrap_or(&f64::INFINITY) {
                    cost.insert(cid.clone(), total);
                    choice.insert(cid.clone(), nid.clone());
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (cost, choice)
}

fn render_choice(eg: &SerEGraph, choice: &HashMap<ClassId, NodeId>, root: &ClassId) -> String {
    fn rec(
        eg: &SerEGraph,
        choice: &HashMap<ClassId, NodeId>,
        cid: &ClassId,
        seen: &mut BTreeSet<ClassId>,
    ) -> String {
        if !seen.insert(cid.clone()) {
            return format!("<cycle:{}>", cid);
        }
        let Some(nid) = choice.get(cid) else {
            seen.remove(cid);
            return format!("<no-choice:{}>", cid);
        };
        let node = &eg[nid];
        let kids: Vec<String> = node
            .children
            .iter()
            .map(|child| rec(eg, choice, eg.nid_to_cid(child), seen))
            .collect();
        seen.remove(cid);
        if kids.is_empty() {
            node.op.clone()
        } else {
            format!("({} {})", node.op, kids.join(" "))
        }
    }
    rec(eg, choice, root, &mut BTreeSet::new())
}

fn tree_cost_for_choice(
    eg: &SerEGraph,
    choice: &HashMap<ClassId, NodeId>,
    root: &ClassId,
) -> Option<f64> {
    fn rec(
        eg: &SerEGraph,
        choice: &HashMap<ClassId, NodeId>,
        cid: &ClassId,
        seen: &mut BTreeSet<ClassId>,
    ) -> Option<f64> {
        if !seen.insert(cid.clone()) {
            return None;
        }
        let nid = choice.get(cid)?;
        let node = &eg[nid];
        let mut total = node.cost.into_inner();
        if !total.is_finite() {
            seen.remove(cid);
            return None;
        }
        for child in &node.children {
            let c = rec(eg, choice, eg.nid_to_cid(child), seen)?;
            total += c;
        }
        seen.remove(cid);
        Some(total)
    }
    rec(eg, choice, root, &mut BTreeSet::new())
}

fn dag_cost_for_choice(
    eg: &SerEGraph,
    choice: &HashMap<ClassId, NodeId>,
    root: &ClassId,
) -> Option<f64> {
    fn collect(
        eg: &SerEGraph,
        choice: &HashMap<ClassId, NodeId>,
        cid: &ClassId,
        visited: &mut BTreeSet<ClassId>,
    ) -> Option<()> {
        if !visited.insert(cid.clone()) {
            return Some(());
        }
        let nid = choice.get(cid)?;
        let node = &eg[nid];
        if !node.cost.into_inner().is_finite() {
            return None;
        }
        for child in &node.children {
            collect(eg, choice, eg.nid_to_cid(child), visited)?;
        }
        Some(())
    }
    let mut visited: BTreeSet<ClassId> = BTreeSet::new();
    collect(eg, choice, root, &mut visited)?;
    Some(
        visited
            .iter()
            .map(|cid| {
                let nid = &choice[cid];
                eg[nid].cost.into_inner()
            })
            .sum(),
    )
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e:#}");
            print_help();
            return ExitCode::from(2);
        }
    };

    let egraph_path = args.egraph.expect("checked above");
    let eg = match SerEGraph::from_json_file(&egraph_path) {
        Ok(eg) => eg,
        Err(e) => {
            eprintln!("error: load {}: {e}", egraph_path.display());
            return ExitCode::from(1);
        }
    };

    let n_classes = eg.classes().len();
    let n_nodes: usize = eg.classes().iter().map(|(_, c)| c.nodes.len()).sum();
    println!(
        "# loaded {n_classes} classes, {n_nodes} nodes from {}",
        egraph_path.display()
    );

    let (baseline_cost, baseline_choice) = tree_cost_extract(&eg);
    let baseline_finite = baseline_cost.values().filter(|c| c.is_finite()).count();
    println!(
        "# baseline (egglog-style tree-cost) reached {}/{} classes",
        baseline_finite, n_classes
    );

    let candidate = match &args.candidate {
        Some(path) => match load_candidate_mapping(path) {
            Ok(m) => Some(m),
            Err(e) => {
                eprintln!("error: load candidate mapping: {e:#}");
                return ExitCode::from(1);
            }
        },
        None => None,
    };

    // Per-class agreement report.
    if let Some(cand) = &candidate {
        let mut same: usize = 0;
        let mut differ: usize = 0;
        let mut missing_in_cand: usize = 0;
        let mut both_missing: usize = 0;
        let mut cand_only: usize = 0;
        let mut differences: Vec<(ClassId, NodeId, NodeId)> = Vec::new();
        for (cid, _) in eg.classes() {
            let b = baseline_choice.get(cid);
            let c = cand.get(cid);
            match (b, c) {
                (Some(bn), Some(cn)) => {
                    if bn == cn {
                        same += 1;
                    } else {
                        differ += 1;
                        differences.push((cid.clone(), bn.clone(), cn.clone()));
                    }
                }
                (Some(_), None) => missing_in_cand += 1,
                (None, Some(_)) => cand_only += 1,
                (None, None) => both_missing += 1,
            }
        }
        println!("# per-class extractor comparison");
        println!("  same:                {same}");
        println!("  differ:              {differ}");
        println!("  baseline-only:       {missing_in_cand}");
        println!("  candidate-only:      {cand_only}");
        println!("  unreached-by-both:   {both_missing}");

        for (cid, bn, cn) in differences.iter().take(10) {
            let b_op = &eg[bn].op;
            let c_op = &eg[cn].op;
            println!("    class {cid:>10}: baseline={b_op:<12} candidate={c_op}");
        }
        if differences.len() > 10 {
            println!("    ... ({} more)", differences.len() - 10);
        }
    }

    // Root-tree extraction reports.
    let roots = if args.roots.is_empty() {
        // Default to all classes that contain a `$candidate`-shaped let
        // binding; failing that, fall back to all classes with at least
        // one node that has no parent (proxy for "top-level").
        let mut roots: Vec<ClassId> = Vec::new();
        let mut child_classes: BTreeSet<ClassId> = BTreeSet::new();
        for (_, c) in eg.classes() {
            for nid in &c.nodes {
                for child in &eg[nid].children {
                    child_classes.insert(eg.nid_to_cid(child).clone());
                }
            }
        }
        for (cid, _) in eg.classes() {
            if !child_classes.contains(cid) {
                roots.push(cid.clone());
            }
        }
        roots
    } else {
        args.roots
            .iter()
            .map(|s| ClassId::from(s.as_str()))
            .collect()
    };

    let mut totals = BTreeMap::new();
    for root in &roots {
        let baseline_tree_cost = tree_cost_for_choice(&eg, &baseline_choice, root);
        let baseline_dag_cost = dag_cost_for_choice(&eg, &baseline_choice, root);
        let baseline_render = render_choice(&eg, &baseline_choice, root);

        println!(
            "\n# root class {root}\n  baseline render: {baseline_render}\n  baseline tree-cost: {} dag-cost: {}",
            baseline_tree_cost
                .map(|c| format!("{c}"))
                .unwrap_or_else(|| "inf".into()),
            baseline_dag_cost
                .map(|c| format!("{c}"))
                .unwrap_or_else(|| "inf".into()),
        );
        if let Some(cand) = &candidate {
            let cand_tree_cost = tree_cost_for_choice(&eg, cand, root);
            let cand_dag_cost = dag_cost_for_choice(&eg, cand, root);
            let cand_render = render_choice(&eg, cand, root);
            let delta_tree = match (baseline_tree_cost, cand_tree_cost) {
                (Some(b), Some(c)) => format!("{:+}", c - b),
                _ => "n/a".into(),
            };
            let delta_dag = match (baseline_dag_cost, cand_dag_cost) {
                (Some(b), Some(c)) => format!("{:+}", c - b),
                _ => "n/a".into(),
            };
            println!(
                "  candidate render: {cand_render}\n  candidate tree-cost: {} dag-cost: {}\n  delta tree: {delta_tree} delta dag: {delta_dag}",
                cand_tree_cost
                    .map(|c| format!("{c}"))
                    .unwrap_or_else(|| "inf".into()),
                cand_dag_cost
                    .map(|c| format!("{c}"))
                    .unwrap_or_else(|| "inf".into()),
            );
            totals.insert(root.to_string(), (baseline_tree_cost, cand_tree_cost));
        }
    }

    ExitCode::SUCCESS
}
