//! Convert an upstream `egraph_serialize` JSON dump (the format egglog
//! emits) into the fork-of-the-fork format e-boost actually consumes.
//!
//! Why this exists: e-boost (`github.com/Yu-Maryland/e-boost`) carries a
//! private fork of `egraph-serialize` at `e-boost/egraph-serialize/`
//! that diverges from the upstream crate in two material ways:
//!
//!   - `ClassId` is `u32` (upstream: opaque string).
//!   - `NodeId` is `[u32; 2]` rendered as `"a.b"` in JSON via
//!     `Display` (upstream: opaque string).
//!   - `Node.children` is `Vec<ClassId>` (upstream: `Vec<NodeId>`).
//!     This is the deepest divergence — upstream addresses specific
//!     child e-nodes; e-boost addresses child e-classes.
//!   - Each node carries a redundant `"id"` field equal to its own
//!     `NodeId` (upstream has the same information in the outer map
//!     key).
//!
//! We synthesize a `ClassId(u32)` per string class id by assigning
//! integer indices in iteration order, and a `NodeId([u32; 2])` per
//! string node id where `[0]` is the containing class index and `[1]`
//! is the node's position within that class. Mapping `children` from
//! upstream `Vec<NodeId>` to fork `Vec<ClassId>` is the lossy step:
//! we look up each child node id in the upstream `nodes` map to find
//! its `eclass` (string class id), then re-route to the new integer
//! class id.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

/// Upstream `egraph_serialize` shape — strings for everything.
#[derive(Debug, Deserialize)]
struct UpstreamEGraph {
    nodes: indexmap::IndexMap<String, UpstreamNode>,
    #[serde(default)]
    root_eclasses: Vec<String>,
    #[serde(default)]
    class_data: indexmap::IndexMap<String, UpstreamClassData>,
}

#[derive(Debug, Deserialize)]
struct UpstreamNode {
    op: String,
    #[serde(default)]
    children: Vec<String>,
    eclass: String,
    #[serde(default = "one")]
    cost: f64,
    /// Upstream `egraph_serialize` carries a `subsumed` flag the
    /// e-boost fork doesn't model. We deserialize-and-drop it so the
    /// converter accepts upstream dumps unchanged.
    #[serde(default)]
    #[allow(dead_code)]
    subsumed: bool,
}

#[derive(Debug, Deserialize)]
struct UpstreamClassData {
    #[serde(rename = "type")]
    typ: Option<String>,
}

/// e-boost fork shape — numeric ClassId, "a.b" NodeId, child class
/// references.
#[derive(Debug, Serialize)]
struct EboostEGraph {
    nodes: indexmap::IndexMap<String, EboostNode>,
    root_eclasses: Vec<u32>,
    class_data: indexmap::IndexMap<String, EboostClassData>,
}

#[derive(Debug, Serialize)]
struct EboostNode {
    op: String,
    /// Echoed in each node by the fork; we keep it consistent with the
    /// outer map key.
    id: String,
    children: Vec<u32>,
    eclass: u32,
    cost: f64,
}

#[derive(Debug, Serialize)]
struct EboostClassData {
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    typ: Option<String>,
}

fn one() -> f64 {
    1.0
}

fn convert(input: UpstreamEGraph) -> EboostEGraph {
    // Pass 1: collect string class ids in iteration order of nodes.
    let mut class_index: HashMap<String, u32> = HashMap::new();
    for (_nid, node) in &input.nodes {
        if !class_index.contains_key(&node.eclass) {
            let idx = class_index.len() as u32;
            class_index.insert(node.eclass.clone(), idx);
        }
    }
    // Also include classes that only appear in root_eclasses / class_data.
    for cid in &input.root_eclasses {
        if !class_index.contains_key(cid) {
            let idx = class_index.len() as u32;
            class_index.insert(cid.clone(), idx);
        }
    }
    for cid in input.class_data.keys() {
        if !class_index.contains_key(cid) {
            let idx = class_index.len() as u32;
            class_index.insert(cid.clone(), idx);
        }
    }

    // Pass 2: assign per-class offsets.
    let mut per_class_offset: HashMap<u32, u32> = HashMap::new();
    let mut node_str_to_fork_id: HashMap<String, String> = HashMap::new();
    let mut nid_to_class_string: HashMap<String, String> = HashMap::new();

    for (nid, node) in &input.nodes {
        let cid = class_index[&node.eclass];
        let off = per_class_offset.entry(cid).or_insert(0);
        let new_id = format!("{}.{}", cid, off);
        *off += 1;
        node_str_to_fork_id.insert(nid.clone(), new_id);
        nid_to_class_string.insert(nid.clone(), node.eclass.clone());
    }

    // Pass 3: build output, rewriting children from `NodeId` to
    // `ClassId`.
    let mut out_nodes = indexmap::IndexMap::new();
    for (nid, node) in &input.nodes {
        let fork_id = &node_str_to_fork_id[nid];
        let mut children: Vec<u32> = Vec::with_capacity(node.children.len());
        for child_nid in &node.children {
            let child_class_str = nid_to_class_string
                .get(child_nid)
                .cloned()
                .unwrap_or_else(|| child_nid.clone());
            let len_before = class_index.len() as u32;
            let cid = *class_index
                .entry(child_class_str.clone())
                .or_insert(len_before);
            children.push(cid);
        }
        out_nodes.insert(
            fork_id.clone(),
            EboostNode {
                op: node.op.clone(),
                id: fork_id.clone(),
                children,
                eclass: class_index[&node.eclass],
                cost: node.cost,
            },
        );
    }

    let root_eclasses = input
        .root_eclasses
        .iter()
        .map(|cid| class_index[cid])
        .collect();
    let class_data = input
        .class_data
        .into_iter()
        .map(|(cid, data)| {
            (
                class_index[&cid].to_string(),
                EboostClassData { typ: data.typ },
            )
        })
        .collect();
    EboostEGraph {
        nodes: out_nodes,
        root_eclasses,
        class_data,
    }
}

fn main() -> ExitCode {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut argv = std::env::args().skip(1);
    while let Some(flag) = argv.next() {
        match flag.as_str() {
            "--in" => {
                let Some(v) = argv.next() else {
                    eprintln!("--in requires a path");
                    return ExitCode::from(2);
                };
                input = Some(PathBuf::from(v));
            }
            "--out" => {
                let Some(v) = argv.next() else {
                    eprintln!("--out requires a path");
                    return ExitCode::from(2);
                };
                output = Some(PathBuf::from(v));
            }
            "--help" | "-h" => {
                eprintln!("Usage: to_eboost_format --in <upstream.json> --out <eboost.json>");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown flag: {other}");
                return ExitCode::from(2);
            }
        }
    }

    fn run(input: PathBuf, output: PathBuf) -> Result<()> {
        let raw =
            fs::read_to_string(&input).with_context(|| format!("read {}", input.display()))?;
        let upstream: UpstreamEGraph =
            serde_json::from_str(&raw).with_context(|| format!("parse {}", input.display()))?;
        let n_in_nodes = upstream.nodes.len();
        let n_in_roots = upstream.root_eclasses.len();
        let eboost = convert(upstream);
        let n_out_nodes = eboost.nodes.len();
        let n_out_roots = eboost.root_eclasses.len();
        let raw_out = serde_json::to_string_pretty(&eboost)?;
        fs::write(&output, raw_out).with_context(|| format!("write {}", output.display()))?;
        eprintln!(
            "converted {} nodes / {} roots -> {} nodes / {} roots ({})",
            n_in_nodes,
            n_in_roots,
            n_out_nodes,
            n_out_roots,
            output.display()
        );
        Ok(())
    }

    let (Some(input), Some(output)) = (input, output) else {
        eprintln!("Usage: to_eboost_format --in <upstream.json> --out <eboost.json>");
        return ExitCode::from(2);
    };
    match run(input, output) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::from(1)
        }
    }
}
