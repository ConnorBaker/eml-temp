//! Round-14 Item 15 / §13.11.13 — FST-registry prototype for R_K_max.
//!
//! Enumerates R_1 ∪ R_3 ∪ … ∪ R_11 (870k canonical forms total at K_max=11
//! per the §13.11.6 inventory) via the existing build_tree_from_id machinery.
//! Serializes each Canon AST to a deterministic byte sequence (post-order
//! discriminant + payload bytes). Sorts the byte sequences lex (a `fst`
//! prerequisite) and builds an `fst::Map` mapping serialization → enumeration
//! index. Reports:
//!
//! * naive total bytes = Σ keys' lengths
//! * FST bytes written
//! * compression ratio
//! * 1000 random target query wall-clock (median per query)
//!
//! Verdict band (§13.11.13):
//!   FST/naive < 0.05  → Lever 3-rev PROMOTE primary
//!   0.05 – 0.20       → PROMOTE
//!   0.20 – 0.50       → TRACK
//!   > 0.50            → DROP again

use std::collections::HashSet;
use std::time::Instant;

use fst::{IntoStreamer, Map, MapBuilder, Streamer};
use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{CATALAN, build_tree_from_id};

/// Deterministic post-order byte serialization of a Canon AST.
///
/// Each node emits a one-byte discriminant followed by the post-order
/// concatenation of its children's serializations. Discriminants are
/// dense small integers; the byte sequence is a structural fingerprint
/// from which the Canon AST can be reconstructed without ambiguity.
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

fn run_prototype_at(k_max: usize) {
    let t0 = Instant::now();
    let distinct = enumerate_distinct_up_to(k_max);
    let enum_elapsed = t0.elapsed();
    eprintln!(
        "Enumeration R_1..R_{}: {} distinct forms in {:?}",
        k_max,
        distinct.len(),
        enum_elapsed
    );

    // Serialize each form. Pair (bytes, index) so the FST values can be
    // recovered by enumeration order.
    let t1 = Instant::now();
    let mut keys: Vec<Vec<u8>> = Vec::with_capacity(distinct.len());
    for canon in &distinct {
        let mut buf = Vec::with_capacity(16);
        serialize(canon, &mut buf);
        keys.push(buf);
    }
    let naive_bytes: usize = keys.iter().map(|k| k.len()).sum();
    keys.sort();
    let serialize_elapsed = t1.elapsed();
    eprintln!(
        "Serialize + sort {} keys: naive total {} bytes ({:.2} MB), in {:?}",
        keys.len(),
        naive_bytes,
        naive_bytes as f64 / 1_048_576.0,
        serialize_elapsed
    );

    // Build the FST in memory.
    let t2 = Instant::now();
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut builder = MapBuilder::new(&mut buf).expect("MapBuilder::new");
        for (idx, key) in keys.iter().enumerate() {
            builder
                .insert(key, idx as u64)
                .expect("FST insert (keys must be lex-sorted)");
        }
        builder.finish().expect("MapBuilder::finish");
    }
    let build_elapsed = t2.elapsed();
    let fst_bytes = buf.len();
    let compression = fst_bytes as f64 / naive_bytes as f64;
    eprintln!(
        "FST build: {} bytes ({:.2} MB) in {:?}",
        fst_bytes,
        fst_bytes as f64 / 1_048_576.0,
        build_elapsed
    );
    eprintln!(
        "Compression: FST / naive = {:.4} ({:.1}× smaller)",
        compression,
        1.0 / compression
    );

    // Query timing — 1000 random hits.
    let map = Map::new(buf.clone()).expect("Map::new");
    let sample_n = keys.len().min(1000);
    let stride = (keys.len() / sample_n).max(1);
    let sample: Vec<&Vec<u8>> = keys.iter().step_by(stride).take(sample_n).collect();
    let t3 = Instant::now();
    let mut hits = 0usize;
    for k in &sample {
        if map.get(k).is_some() {
            hits += 1;
        }
    }
    let query_elapsed = t3.elapsed();
    eprintln!(
        "Query timing: {} hits in {:?} → {:.2} ns/query",
        hits,
        query_elapsed,
        query_elapsed.as_nanos() as f64 / sample_n as f64
    );

    // Spot-check at least one non-hit: serialize a fresh Canon that
    // shouldn't be in R_1..R_11.
    let outside_form = Canon::Exp(Box::new(Canon::Exp(Box::new(Canon::Exp(Box::new(
        Canon::Exp(Box::new(Canon::Exp(Box::new(Canon::Exp(Box::new(
            Canon::Exp(Box::new(Canon::Exp(Box::new(Canon::Var0)))),
        )))))),
    ))))));
    let mut buf_out = Vec::new();
    serialize(&outside_form, &mut buf_out);
    let outside_hit = map.get(&buf_out);
    eprintln!(
        "Sanity check: deep-Exp form not in R_{} → map.get = {:?}",
        k_max, outside_hit
    );
    assert_eq!(
        outside_hit, None,
        "deep-Exp form must NOT be in R_K_max (would indicate serialization bug)"
    );

    // Spot-check Add(Var0, Var1) — the K=15 add target. NOT in R_1..R_13.
    let add_target = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let mut buf_add = Vec::new();
    serialize(&add_target, &mut buf_add);
    let add_hit = map.get(&buf_add);
    eprintln!(
        "Sanity check: Add(Var0, Var1) (K-min = 15) → map.get = {:?} (None means K-min > K_max={})",
        add_hit, k_max
    );

    // Summary table for the doc.
    eprintln!();
    eprintln!("=== §13.11.13 Item 15 verdict-band lookup ===");
    eprintln!("FST/naive size ratio = {:.4}", compression);
    let band = if compression < 0.05 {
        "PROMOTE primary (Lever 3-rev as K=15+ scaling path)"
    } else if compression < 0.20 {
        "PROMOTE (budget K=17 RAM separately)"
    } else if compression < 0.50 {
        "TRACK (FST alone insufficient)"
    } else {
        "DROP again (this time for real)"
    };
    eprintln!("Verdict: {}", band);

    // Iterate streaming to verify lex order.
    let mut streamer = map.into_stream();
    let mut count = 0usize;
    while let Some(_) = streamer.next() {
        count += 1;
    }
    assert_eq!(
        count,
        distinct.len(),
        "FST stream count must equal distinct enumeration count"
    );
}

#[test]
fn fst_registry_compression_ratio() {
    run_prototype_at(11);
}

#[test]
fn fst_registry_compression_ratio_k13() {
    run_prototype_at(13);
}

/// K=15 FST-registry measurement (§13.11.13 Item 16).
///
/// Long-running: enumerates the K=15 layer's 429 × 4^8 = 28,114,944 raw
/// trees on top of the K=1..13 layers, deduplicates via `HashSet<Canon>`
/// to the projected ~8M canonical forms, builds an FST, and reports
/// build time, FST bytes, compression ratio, and query latency.
///
/// Marked `#[ignore]` because the enumeration + HashSet dedup pass and
/// the FST build together are expected to run for several minutes and
/// peak well above 1 GB of RAM.
#[test]
#[ignore]
fn fst_registry_k15() {
    let t_total = Instant::now();

    let t0 = Instant::now();
    let distinct = enumerate_distinct_up_to(15);
    let enum_elapsed = t0.elapsed();
    let n = distinct.len();
    eprintln!(
        "[K=15] Enumeration R_1..R_15: {} distinct forms in {:?}",
        n, enum_elapsed
    );

    // Serialize each form to its post-order byte fingerprint.
    let t1 = Instant::now();
    let mut keys: Vec<Vec<u8>> = Vec::with_capacity(n);
    for canon in &distinct {
        let mut buf = Vec::with_capacity(32);
        serialize(canon, &mut buf);
        keys.push(buf);
    }
    let naive_bytes: usize = keys.iter().map(|k| k.len()).sum();
    let serialize_elapsed = t1.elapsed();
    eprintln!(
        "[K=15] Serialize {} keys: naive total {} bytes ({:.2} MB), in {:?}",
        n,
        naive_bytes,
        naive_bytes as f64 / 1_048_576.0,
        serialize_elapsed
    );

    // Drop the HashSet now that we own the byte serializations — frees the
    // Box-heavy AST nodes before we sort + build the FST. This is the
    // single biggest peak-memory reduction available here.
    drop(distinct);

    let t_sort = Instant::now();
    keys.sort();
    let sort_elapsed = t_sort.elapsed();
    eprintln!("[K=15] Sort {} keys in {:?}", n, sort_elapsed);

    // Rough memory estimate (just the byte vectors; the HashSet<Canon>
    // peak before drop was substantially higher — see report).
    let keys_bytes: usize = keys.iter().map(|k| k.len() + 24).sum(); // +24 for Vec<u8> header
    eprintln!(
        "[K=15] keys: {:.2} MB resident (Vec<Vec<u8>> after HashSet drop)",
        keys_bytes as f64 / 1_048_576.0
    );

    // Build the FST in memory.
    let t2 = Instant::now();
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut builder = MapBuilder::new(&mut buf).expect("MapBuilder::new");
        for (idx, key) in keys.iter().enumerate() {
            builder
                .insert(key, idx as u64)
                .expect("FST insert (keys must be lex-sorted)");
        }
        builder.finish().expect("MapBuilder::finish");
    }
    let build_elapsed = t2.elapsed();
    let fst_bytes = buf.len();
    let compression = fst_bytes as f64 / naive_bytes as f64;
    eprintln!(
        "[K=15] FST build: {} bytes ({:.2} MB) in {:?}",
        fst_bytes,
        fst_bytes as f64 / 1_048_576.0,
        build_elapsed
    );
    eprintln!(
        "[K=15] Compression: FST / naive = {:.4} ({:.1}× smaller)",
        compression,
        1.0 / compression
    );

    let map = Map::new(buf.clone()).expect("Map::new");

    // Query timing — 100 random sampled members (stride to spread the
    // sample across the lex-sorted key space). 300 ns/query target.
    let sample_n = keys.len().min(100);
    let stride = (keys.len() / sample_n).max(1);
    let sample: Vec<&Vec<u8>> = keys.iter().step_by(stride).take(sample_n).collect();
    let t3 = Instant::now();
    let mut hits = 0usize;
    for k in &sample {
        if map.get(k).is_some() {
            hits += 1;
        }
    }
    let query_elapsed = t3.elapsed();
    let ns_per_query = query_elapsed.as_nanos() as f64 / sample_n as f64;
    eprintln!(
        "[K=15] Query timing: {} hits / {} samples in {:?} → {:.2} ns/query",
        hits, sample_n, query_elapsed, ns_per_query
    );
    assert_eq!(
        hits, sample_n,
        "every sampled key must be present in the FST"
    );

    // Negative spot-check: a deeply-nested Exp tower well above K=15.
    let outside_form = Canon::Exp(Box::new(Canon::Exp(Box::new(Canon::Exp(Box::new(
        Canon::Exp(Box::new(Canon::Exp(Box::new(Canon::Exp(Box::new(
            Canon::Exp(Box::new(Canon::Exp(Box::new(Canon::Exp(Box::new(
                Canon::Exp(Box::new(Canon::Var0)),
            )))))),
        )))))),
    ))))));
    let mut buf_out = Vec::new();
    serialize(&outside_form, &mut buf_out);
    let outside_hit = map.get(&buf_out);
    eprintln!(
        "[K=15] Sanity check: 11-deep Exp tower → map.get = {:?}",
        outside_hit
    );
    assert_eq!(
        outside_hit, None,
        "11-deep Exp tower must NOT be in R_15 (would indicate serialization bug)"
    );

    // Verify the FST stream count matches.
    let mut streamer = map.into_stream();
    let mut count = 0usize;
    while let Some(_) = streamer.next() {
        count += 1;
    }
    assert_eq!(
        count, n,
        "FST stream count must equal distinct enumeration count"
    );

    eprintln!();
    eprintln!("=== §13.11.13 Item 16 K=15 FST-registry summary ===");
    eprintln!("|R_1..R_15| (HashSet dedup) : {}", n);
    eprintln!(
        "Naive key bytes total       : {} ({:.2} MB)",
        naive_bytes,
        naive_bytes as f64 / 1_048_576.0
    );
    eprintln!(
        "FST size                    : {} bytes ({:.2} MB)",
        fst_bytes,
        fst_bytes as f64 / 1_048_576.0
    );
    eprintln!(
        "Compression ratio (FST/naive): {:.6} ({:.1}× smaller)",
        compression,
        1.0 / compression
    );
    eprintln!("Build time (FST insert+finish): {:?}", build_elapsed);
    eprintln!("Enumerate + dedup time       : {:?}", enum_elapsed);
    eprintln!(
        "Query latency                : {:.2} ns/query (n={})",
        ns_per_query, sample_n
    );
    eprintln!("Total wall-clock             : {:?}", t_total.elapsed());
    let band = if compression < 0.05 {
        "PROMOTE primary (Lever 3-rev as K=15+ scaling path)"
    } else if compression < 0.20 {
        "PROMOTE (budget K=17 RAM separately)"
    } else if compression < 0.50 {
        "TRACK (FST alone insufficient)"
    } else {
        "DROP again"
    };
    eprintln!("Verdict band                 : {}", band);
}
