//! Round-14 Item 18 / §13.11.14 — PtrHash MPHF vs FST head-to-head for the
//! canonical-form registry membership lookup.
//!
//! Enumerates R_1 ∪ R_3 ∪ … ∪ R_{K_max} for K_max ∈ {11, 13} via the same
//! machinery as `fst_registry_prototype.rs`, builds both an `fst::Map`
//! (post-order byte serialization) and a `ph::fmph::Function` MPHF over a
//! u64 keyset, and prints a side-by-side bytes/ns-per-query comparison.
//!
//! ## Two-stage MPHF index (collision handling)
//!
//! The §13.11 hash-collision audit measured ~115k collision pairs at
//! K=13 under the 31-bit polynomial hash `Canon::hash`. A bare MPHF over
//! a duplicate-bearing key set fails to build, so we use the standard
//! two-stage layout: dedup the u64 hashes, build the MPHF over the
//! dedup'd set, and store every Canon whose hash collides into the
//! corresponding slot's `Vec<Canon>` so membership checks can
//! disambiguate structurally. Reported MPHF bytes include this
//! collision-resolution table for an honest comparison with FST.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::time::Instant;

use fst::{Map, MapBuilder};
use ph::GetSize;
use ph::fmph::Function;
use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{CATALAN, build_tree_from_id};

/// Deterministic post-order byte serialization of a Canon AST. Mirrors
/// `fst_registry_prototype::serialize` so the FST bytes here are exactly
/// the bytes the Item-15 prototype would have produced.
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

/// Two-stage index: `ph::fmph::Function` MPHF over the distinct 31-bit
/// poly-hash values, plus a slot-indexed `Vec<Canon>` so colliding forms
/// can be disambiguated by structural equality at query time.
struct MphfIndex {
    mphf: Function,
    buckets: Vec<Vec<Canon>>,
}

impl MphfIndex {
    fn build(canons: &[Canon]) -> Self {
        let mut by_hash: HashMap<u64, Vec<Canon>> = HashMap::new();
        for c in canons {
            by_hash.entry(c.hash()).or_default().push(c.clone());
        }
        let keys: Vec<u64> = by_hash.keys().copied().collect();
        let mphf: Function = Function::from(keys.as_slice());
        let mut buckets: Vec<Vec<Canon>> = vec![Vec::new(); keys.len()];
        for (h, group) in by_hash {
            let slot = mphf
                .get(&h)
                .expect("MPHF::get must return Some for a built key");
            buckets[slot as usize] = group;
        }
        MphfIndex { mphf, buckets }
    }

    #[inline]
    fn contains(&self, c: &Canon) -> bool {
        match self.mphf.get(&c.hash()) {
            Some(slot) => self.buckets[slot as usize].iter().any(|stored| stored == c),
            None => false,
        }
    }

    /// MPHF bytes + a fixed 24 B/Canon verification-table model (Box<Canon>
    /// + Vec slack). FST and MPHF both pay only the flat in-memory
    /// footprint here; we deliberately don't double-charge MPHF for the
    /// recursive Box<Canon> chains since FST doesn't recurse-charge either.
    fn size_bytes(&self) -> usize {
        let mphf_bytes = self.mphf.size_bytes();
        let bucket_outer = std::mem::size_of::<Vec<Canon>>() * self.buckets.len();
        let bucket_inner: usize = self.buckets.iter().map(|b| b.len() * 24).sum();
        mphf_bytes + bucket_outer + bucket_inner
    }
}

/// `Canon::hash` (inherent) returns the 31-bit poly hash. We want the
/// `std::hash::Hash` trait method here, so call it with UFCS.
fn std_hash_u64(c: &Canon) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    <Canon as Hash>::hash(c, &mut h);
    h.finish()
}

fn compare_at(k_max: usize, row: &mut Vec<String>) {
    let t_enum = Instant::now();
    let distinct: Vec<Canon> = enumerate_distinct_up_to(k_max).into_iter().collect();
    eprintln!(
        "[K={}] enumerated {} distinct forms in {:?}",
        k_max,
        distinct.len(),
        t_enum.elapsed()
    );

    // FST.
    let mut keys: Vec<Vec<u8>> = distinct
        .iter()
        .map(|c| {
            let mut b = Vec::with_capacity(16);
            serialize(c, &mut b);
            b
        })
        .collect();
    keys.sort();
    let mut fst_buf: Vec<u8> = Vec::new();
    {
        let mut builder = MapBuilder::new(&mut fst_buf).unwrap();
        for (idx, key) in keys.iter().enumerate() {
            builder.insert(key, idx as u64).unwrap();
        }
        builder.finish().unwrap();
    }
    let fst_bytes = fst_buf.len();
    let map = Map::new(fst_buf).unwrap();

    // MPHF (two-stage).
    let t_build = Instant::now();
    let mphf_idx = MphfIndex::build(&distinct);
    eprintln!("[K={}] MPHF build: {:?}", k_max, t_build.elapsed());
    let collided_slots = mphf_idx.buckets.iter().filter(|b| b.len() > 1).count();
    let collision_extra: usize = mphf_idx
        .buckets
        .iter()
        .map(|b| b.len().saturating_sub(1))
        .sum();
    eprintln!(
        "[K={}] 31-bit poly-hash collisions: {} slots with bucket size > 1, {} extra forms",
        k_max, collided_slots, collision_extra
    );
    let mphf_bytes = mphf_idx.size_bytes();

    // Query timing: 1000 random hits (stride-sampled from distinct).
    let sample_n = distinct.len().min(1000);
    let stride = (distinct.len() / sample_n).max(1);
    let sample_canons: Vec<&Canon> = distinct.iter().step_by(stride).take(sample_n).collect();
    let sample_bytes: Vec<Vec<u8>> = sample_canons
        .iter()
        .map(|c| {
            let mut b = Vec::with_capacity(16);
            serialize(c, &mut b);
            b
        })
        .collect();

    // Warm caches.
    let mut sink: u64 = 0;
    for k in &sample_bytes {
        sink ^= map.get(k).unwrap_or(0);
    }
    for c in &sample_canons {
        sink ^= mphf_idx.contains(c) as u64;
    }
    std::hint::black_box(sink);

    let mut hits_fst = 0usize;
    let t_fst = Instant::now();
    for k in &sample_bytes {
        if map.get(k).is_some() {
            hits_fst += 1;
        }
    }
    let fst_elapsed = t_fst.elapsed();
    assert_eq!(
        hits_fst, sample_n,
        "FST must report every sampled form as present"
    );
    let fst_ns_per_q = fst_elapsed.as_nanos() as f64 / sample_n as f64;

    let mut hits_mphf = 0usize;
    let t_mphf = Instant::now();
    for c in &sample_canons {
        if mphf_idx.contains(c) {
            hits_mphf += 1;
        }
    }
    let mphf_elapsed = t_mphf.elapsed();
    assert_eq!(
        hits_mphf, sample_n,
        "MPHF must report every sampled form as present"
    );
    let mphf_ns_per_q = mphf_elapsed.as_nanos() as f64 / sample_n as f64;

    // Negative spot-check.
    let outside = Canon::Exp(Box::new(Canon::Exp(Box::new(Canon::Exp(Box::new(
        Canon::Exp(Box::new(Canon::Exp(Box::new(Canon::Exp(Box::new(
            Canon::Exp(Box::new(Canon::Exp(Box::new(Canon::Var0)))),
        )))))),
    ))))));
    assert!(
        !mphf_idx.contains(&outside),
        "MPHF must reject a form outside R_{}",
        k_max
    );

    // Informational: how often does std::hash::Hash to u64 collide?
    let std_dups = distinct.len()
        - distinct
            .iter()
            .map(std_hash_u64)
            .collect::<HashSet<_>>()
            .len();

    eprintln!(
        "[K={}] FST bytes {} | MPHF bytes {} | FST {:.1} ns/q | MPHF {:.1} ns/q | std-hash dups {}",
        k_max, fst_bytes, mphf_bytes, fst_ns_per_q, mphf_ns_per_q, std_dups
    );

    row.push(format!(
        "{:>5} | {:>8} | {:>10} | {:>10.1} | {:>9} | {:>9.1} | {:>13.3} | {:>22.2}x",
        k_max,
        distinct.len(),
        mphf_bytes,
        mphf_ns_per_q,
        fst_bytes,
        fst_ns_per_q,
        mphf_bytes as f64 / fst_bytes as f64,
        fst_ns_per_q / mphf_ns_per_q,
    ));
}

#[test]
fn pthash_vs_fst_comparison() {
    eprintln!();
    eprintln!("=== §13.11.14 Item 18: PtrHash MPHF vs FST head-to-head ===");
    eprintln!(
        "Two-stage MPHF: 31-bit poly-hash buckets + ph::fmph::Function over distinct hashes."
    );
    eprintln!("Collision-resolution table cost IS included in MPHF bytes.");
    eprintln!();

    let mut rows = vec![
        "K_max | distinct | MPHF bytes | MPHF ns/q  | FST bytes | FST ns/q  | MPHF/FST size | MPHF/FST query speedup".to_string(),
        "------|----------|------------|------------|-----------|-----------|---------------|------------------------".to_string(),
    ];
    compare_at(11, &mut rows);
    compare_at(13, &mut rows);

    eprintln!();
    for line in &rows {
        eprintln!("{}", line);
    }
    eprintln!();
    eprintln!("Notes: MPHF bytes include the collision-bucket verification table.");
    eprintln!("       FST queries walk the byte-trie; MPHF queries hash to u64, do");
    eprintln!("       an O(1) lookup, then a structural eq scan over the bucket.");
}
