//! Round-14 §13.11.14 Item 17 — hashconsing → FST pipeline.
//!
//! Companion to `fst_registry_prototype.rs`. Where the prototype serializes
//! each `Canon` AST via the structural post-order byte encoding (one byte per
//! node plus implicit child bytes), this test first hashconses every form into
//! a maximally-shared DAG (`HConsed<HCanon>`), then serializes each root via
//! a **uid-based** post-order: each leaf emits its discriminant byte, each
//! unary/binary node emits its children's uids as little-endian u32 followed
//! by its own discriminant. Because identical subterms always share a uid in
//! the hashconsed pool, shared subtrees yield identical short byte sequences;
//! the downstream `fst::Map` can therefore exploit suffix sharing across
//! roots in a way the structural encoding cannot.
//!
//! Reports (per K_max ∈ {11, 13}):
//!
//! * distinct R_K count
//! * hashconsed pool size (distinct DAG nodes after maximal sharing)
//! * naive structural byte total  (matches `fst_registry_prototype.rs`)
//! * uid-serialized byte total
//! * FST byte total
//! * compression ratio for both serializations vs naive baseline
//!
//! Verdict band (cross-reference with §13.11.13 thresholds): if the
//! uid-based FST/naive ratio improves on the structural FST/naive ratio
//! (the 894× baseline at K=13), the hashconsing layer is worth promoting
//! as a preprocessing step ahead of FST construction.

use std::collections::HashSet;
use std::time::Instant;

use fst::MapBuilder;
use hashconsing::{HConsed, HConsign, HashConsign};
use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{CATALAN, build_tree_from_id};

/// Hashconsed shadow of `Canon`. Mirrors the structure but stores
/// `HConsed<HCanon>` in place of `Box<Canon>` so identical subterms
/// share a single physical node (and uid).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum HCanon {
    One,
    Var0,
    Var1,
    NegInf,
    PosInf,
    Zero,
    Undef,
    Exp(HConsed<HCanon>),
    Ln(HConsed<HCanon>),
    Recip(HConsed<HCanon>),
    Sub(HConsed<HCanon>, HConsed<HCanon>),
    Mul(HConsed<HCanon>, HConsed<HCanon>),
    Add(HConsed<HCanon>, HConsed<HCanon>),
}

/// Walk a `Canon` AST and produce the maximally-shared hashconsed form.
fn from_canon(c: &Canon, factory: &mut HConsign<HCanon>) -> HConsed<HCanon> {
    match c {
        Canon::One => factory.mk(HCanon::One),
        Canon::Var0 => factory.mk(HCanon::Var0),
        Canon::Var1 => factory.mk(HCanon::Var1),
        Canon::NegInf => factory.mk(HCanon::NegInf),
        Canon::PosInf => factory.mk(HCanon::PosInf),
        Canon::Zero => factory.mk(HCanon::Zero),
        Canon::Undef => factory.mk(HCanon::Undef),
        Canon::Exp(x) => {
            let cx = from_canon(x, factory);
            factory.mk(HCanon::Exp(cx))
        }
        Canon::Ln(x) => {
            let cx = from_canon(x, factory);
            factory.mk(HCanon::Ln(cx))
        }
        Canon::Recip(x) => {
            let cx = from_canon(x, factory);
            factory.mk(HCanon::Recip(cx))
        }
        Canon::Sub(a, b) => {
            let ca = from_canon(a, factory);
            let cb = from_canon(b, factory);
            factory.mk(HCanon::Sub(ca, cb))
        }
        Canon::Mul(a, b) => {
            let ca = from_canon(a, factory);
            let cb = from_canon(b, factory);
            factory.mk(HCanon::Mul(ca, cb))
        }
        Canon::Add(a, b) => {
            let ca = from_canon(a, factory);
            let cb = from_canon(b, factory);
            factory.mk(HCanon::Add(ca, cb))
        }
    }
}

/// Structural post-order byte serialization (matches
/// `fst_registry_prototype.rs::serialize`). Used as the naive baseline.
fn serialize_structural(c: &Canon, out: &mut Vec<u8>) {
    match c {
        Canon::Undef => out.push(0),
        Canon::NegInf => out.push(1),
        Canon::Zero => out.push(2),
        Canon::One => out.push(3),
        Canon::Var0 => out.push(4),
        Canon::Var1 => out.push(5),
        Canon::PosInf => out.push(6),
        Canon::Exp(x) => {
            serialize_structural(x, out);
            out.push(10);
        }
        Canon::Ln(x) => {
            serialize_structural(x, out);
            out.push(11);
        }
        Canon::Recip(x) => {
            serialize_structural(x, out);
            out.push(12);
        }
        Canon::Sub(a, b) => {
            serialize_structural(a, out);
            serialize_structural(b, out);
            out.push(20);
        }
        Canon::Mul(a, b) => {
            serialize_structural(a, out);
            serialize_structural(b, out);
            out.push(21);
        }
        Canon::Add(a, b) => {
            serialize_structural(a, out);
            serialize_structural(b, out);
            out.push(22);
        }
    }
}

/// Uid-based post-order serialization. Leaves emit a single discriminant
/// byte; unary nodes emit the child uid (LE u32) followed by their
/// discriminant byte; binary nodes emit both children's uids (LE u32 each)
/// followed by their discriminant byte. Total: leaves are 1B, unary nodes
/// are 5B, binary nodes are 9B — regardless of subtree depth, because
/// shared subtrees collapse to a single uid reference.
fn serialize_uids(node: &HConsed<HCanon>, out: &mut Vec<u8>) {
    match &**node {
        HCanon::Undef => out.push(0),
        HCanon::NegInf => out.push(1),
        HCanon::Zero => out.push(2),
        HCanon::One => out.push(3),
        HCanon::Var0 => out.push(4),
        HCanon::Var1 => out.push(5),
        HCanon::PosInf => out.push(6),
        HCanon::Exp(x) => {
            out.extend_from_slice(&(x.uid() as u32).to_le_bytes());
            out.push(10);
        }
        HCanon::Ln(x) => {
            out.extend_from_slice(&(x.uid() as u32).to_le_bytes());
            out.push(11);
        }
        HCanon::Recip(x) => {
            out.extend_from_slice(&(x.uid() as u32).to_le_bytes());
            out.push(12);
        }
        HCanon::Sub(a, b) => {
            out.extend_from_slice(&(a.uid() as u32).to_le_bytes());
            out.extend_from_slice(&(b.uid() as u32).to_le_bytes());
            out.push(20);
        }
        HCanon::Mul(a, b) => {
            out.extend_from_slice(&(a.uid() as u32).to_le_bytes());
            out.extend_from_slice(&(b.uid() as u32).to_le_bytes());
            out.push(21);
        }
        HCanon::Add(a, b) => {
            out.extend_from_slice(&(a.uid() as u32).to_le_bytes());
            out.extend_from_slice(&(b.uid() as u32).to_le_bytes());
            out.push(22);
        }
    }
}

/// Enumerate every distinct canonical form across `R_1 ∪ R_3 ∪ … ∪ R_K_max`.
/// Mirrors `fst_registry_prototype::enumerate_distinct_up_to`.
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

fn run_pipeline_at(k_max: usize) {
    let t0 = Instant::now();
    let distinct = enumerate_distinct_up_to(k_max);
    let enum_elapsed = t0.elapsed();
    eprintln!(
        "[K_max={}] Enumeration R_1..R_{}: {} distinct forms in {:?}",
        k_max,
        k_max,
        distinct.len(),
        enum_elapsed
    );

    // Hashcons every form into a shared DAG. The factory accumulates the
    // maximally-shared pool across the whole enumeration.
    let t1 = Instant::now();
    let mut factory: HConsign<HCanon> = HConsign::with_capacity(distinct.len() * 2);
    let mut roots: Vec<HConsed<HCanon>> = Vec::with_capacity(distinct.len());
    for canon in &distinct {
        roots.push(from_canon(canon, &mut factory));
    }
    let hashcons_elapsed = t1.elapsed();
    let pool_size = factory.len();
    eprintln!(
        "[K_max={}] Hashcons pool: {} distinct DAG nodes ({:.2}× the root count) in {:?}",
        k_max,
        pool_size,
        pool_size as f64 / distinct.len() as f64,
        hashcons_elapsed
    );

    // Naive structural serialization (baseline against the existing prototype).
    let t2 = Instant::now();
    let mut struct_keys: Vec<Vec<u8>> = Vec::with_capacity(distinct.len());
    for canon in &distinct {
        let mut buf = Vec::with_capacity(16);
        serialize_structural(canon, &mut buf);
        struct_keys.push(buf);
    }
    let naive_bytes: usize = struct_keys.iter().map(|k| k.len()).sum();
    struct_keys.sort();
    let struct_elapsed = t2.elapsed();
    eprintln!(
        "[K_max={}] Structural serialize+sort: {} bytes ({:.2} MB) in {:?}",
        k_max,
        naive_bytes,
        naive_bytes as f64 / 1_048_576.0,
        struct_elapsed
    );

    // Uid-based serialization of the hashconsed roots.
    let t3 = Instant::now();
    let mut uid_keys: Vec<Vec<u8>> = Vec::with_capacity(distinct.len());
    for root in &roots {
        let mut buf = Vec::with_capacity(16);
        serialize_uids(root, &mut buf);
        uid_keys.push(buf);
    }
    let uid_bytes: usize = uid_keys.iter().map(|k| k.len()).sum();
    // Deduplicate the uid keys before sorting: if two distinct Canon ASTs
    // hashcons to the same uid root they would yield identical bytes, which
    // would break the FST builder's strict-ascending requirement. By
    // construction the inputs came from a `HashSet<Canon>` so this can only
    // happen if the hashconsed identity matches the Canon identity (it
    // does — both are structural). The dedup is a belt-and-braces guard.
    uid_keys.sort();
    uid_keys.dedup();
    assert_eq!(
        uid_keys.len(),
        distinct.len(),
        "uid serialization must be injective across distinct Canon forms"
    );
    let uid_serialize_elapsed = t3.elapsed();
    eprintln!(
        "[K_max={}] Uid serialize+sort: {} bytes ({:.2} MB) in {:?}",
        k_max,
        uid_bytes,
        uid_bytes as f64 / 1_048_576.0,
        uid_serialize_elapsed
    );

    // Build the structural-keyed FST (matches the existing prototype's output).
    let t4 = Instant::now();
    let mut struct_fst_buf: Vec<u8> = Vec::new();
    {
        let mut builder = MapBuilder::new(&mut struct_fst_buf).expect("MapBuilder::new");
        for (idx, key) in struct_keys.iter().enumerate() {
            builder.insert(key, idx as u64).expect("FST insert");
        }
        builder.finish().expect("MapBuilder::finish");
    }
    let struct_fst_elapsed = t4.elapsed();
    let struct_fst_bytes = struct_fst_buf.len();

    // Build the uid-keyed FST.
    let t5 = Instant::now();
    let mut uid_fst_buf: Vec<u8> = Vec::new();
    {
        let mut builder = MapBuilder::new(&mut uid_fst_buf).expect("MapBuilder::new");
        for (idx, key) in uid_keys.iter().enumerate() {
            builder.insert(key, idx as u64).expect("FST insert");
        }
        builder.finish().expect("MapBuilder::finish");
    }
    let uid_fst_elapsed = t5.elapsed();
    let uid_fst_bytes = uid_fst_buf.len();

    let struct_ratio = struct_fst_bytes as f64 / naive_bytes as f64;
    let uid_ratio_vs_naive = uid_fst_bytes as f64 / naive_bytes as f64;
    let uid_ratio_vs_uid = uid_fst_bytes as f64 / uid_bytes as f64;

    eprintln!();
    eprintln!(
        "=== [K_max={}] §13.11.14 Item 17 hashcons → FST results ===",
        k_max
    );
    eprintln!("  distinct R_K forms        : {}", distinct.len());
    eprintln!(
        "  hashconsed pool size      : {} ({:.2}× roots)",
        pool_size,
        pool_size as f64 / distinct.len() as f64
    );
    eprintln!(
        "  naive structural bytes    : {} ({:.2} MB)",
        naive_bytes,
        naive_bytes as f64 / 1_048_576.0
    );
    eprintln!(
        "  uid-based bytes           : {} ({:.2} MB)",
        uid_bytes,
        uid_bytes as f64 / 1_048_576.0
    );
    eprintln!(
        "  structural FST bytes      : {} ({:.2} MB)  build {:?}",
        struct_fst_bytes,
        struct_fst_bytes as f64 / 1_048_576.0,
        struct_fst_elapsed
    );
    eprintln!(
        "  uid-keyed FST bytes       : {} ({:.2} MB)  build {:?}",
        uid_fst_bytes,
        uid_fst_bytes as f64 / 1_048_576.0,
        uid_fst_elapsed
    );
    eprintln!(
        "  structural FST / naive    : {:.6} ({:.1}× smaller than naive)",
        struct_ratio,
        1.0 / struct_ratio
    );
    eprintln!(
        "  uid FST / naive           : {:.6} ({:.1}× smaller than naive)",
        uid_ratio_vs_naive,
        1.0 / uid_ratio_vs_naive
    );
    eprintln!(
        "  uid FST / uid bytes       : {:.6} ({:.1}× smaller than uid stream)",
        uid_ratio_vs_uid,
        1.0 / uid_ratio_vs_uid
    );
    eprintln!(
        "  uid vs structural FST     : {:.2}× ({})",
        struct_fst_bytes as f64 / uid_fst_bytes as f64,
        if uid_fst_bytes < struct_fst_bytes {
            "uid wins"
        } else {
            "structural wins"
        }
    );
}

#[test]
fn hashcons_fst_pipeline_k11() {
    run_pipeline_at(11);
}

#[test]
fn hashcons_fst_pipeline_k13() {
    run_pipeline_at(13);
}
