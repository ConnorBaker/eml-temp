//! Lazy recursive representation. Per-form storage:
//!
//! ```text
//! (decomp_idx: u16, pair_idx: u32) = 6 bytes
//! ```
//!
//! At K=17 there are 8 directed decompositions
//! `{(1,15), (15,1), (3,13), (13,3), (5,11), (11,5), (7,9), (9,7)}`
//! enumerated in the same order as `launch_frontier.rs`'s
//! `decomps` vector (a starts at 1 and increments by 2; for `a != b`
//! the pair `(b,a)` is appended immediately after `(a,b)`).
//!
//! Reconstruction is a parent lookup + concatenate + push OP:
//!
//! ```text
//! (k_a, k_b) = decomps[decomp_idx]
//! num_b       = |R_{k_b}|
//! i           = pair_idx / num_b
//! j           = pair_idx % num_b
//! w_a         = layer[k_a].arena[i*k_a .. (i+1)*k_a]
//! w_b         = layer[k_b].arena[j*k_b .. (j+1)*k_b]
//! output      = w_a ++ w_b ++ OP_BASIS
//! ```
//!
//! This is "recursive" in the sense that the parent witness bytes
//! themselves could be represented in the same lazy form at the
//! earlier layer, chaining all the way down to the leaves. At K=17
//! we bottom out at one step of lookup per side because the parent
//! arenas are already in RAM as flat `Vec<u8>`s — a production
//! lazy-all-the-way-down implementation would instead chase parent
//! decomp_idx/pair_idx pointers into `R_{k_a}`'s own lazy table,
//! and so on. The `max_recursion_depth` counter below records
//! which depth each access reaches when parent layers themselves
//! are materialized on demand.
//!
//! Building the `(decomp_idx, pair_idx)` table requires solving
//! "which parent index produced witness `w_a`" for every form. The
//! production pipeline (`launch_frontier.rs`) knows this during
//! the join kernel's output phase, but the dump tests don't
//! persist it. We therefore reconstruct it at setup time by
//! building a per-layer `witness_bytes → idx` hash map and
//! looking each K=17 witness up. Setup cost is not part of the
//! measured per-probe latency — it is paid once in `build`.

use std::collections::HashMap;

use rustc_hash::FxHasher;
use std::hash::BuildHasherDefault;

use crate::dump_reader::DumpBundle;
use crate::shape::{K17, OP_BASIS, split_length};

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

pub const K17_DECOMPS: [(u32, u32); 8] = [
    (1, 15),
    (15, 1),
    (3, 13),
    (13, 3),
    (5, 11),
    (11, 5),
    (7, 9),
    (9, 7),
];

pub fn decomp_of(k_a: u32) -> Option<u16> {
    for (i, (a, _)) in K17_DECOMPS.iter().enumerate() {
        if *a == k_a {
            return Some(i as u16);
        }
    }
    None
}

/// Per-form lazy record. Layout matches the `(u16, u32)` packing
/// described in the module header — 6 bytes per form, *not* the
/// natural Rust alignment (8 bytes). We store them in two parallel
/// vectors here so each individual field is aligned; the 6-B quote
/// refers to the stored information content, not struct layout.
pub struct LazyArena {
    pub num_forms: usize,
    pub decomp_idx: Vec<u16>,
    pub pair_idx: Vec<u32>,
    /// Cached `num_b` per decomp, read during probe to recover (i, j).
    pub num_b_per_decomp: Vec<u32>,
    /// Cached `(k_a, k_b)` per decomp.
    pub k_pairs: Vec<(u32, u32)>,
}

impl LazyArena {
    pub fn num_forms(&self) -> usize {
        self.num_forms
    }

    pub fn storage_bytes(&self) -> usize {
        self.decomp_idx.len() * std::mem::size_of::<u16>()
            + self.pair_idx.len() * std::mem::size_of::<u32>()
    }

    pub fn bytes_per_form(&self) -> f64 {
        self.storage_bytes() as f64 / self.num_forms as f64
    }

    /// Build the lazy table from a flat K=17 arena, given the full
    /// dump bundle (parent layers needed for the reverse index).
    ///
    /// Setup cost: O(|R_17|) hash-map lookups plus O(Σ_k |R_k|)
    /// hash-map inserts. At K=17 this is ~0.5 minutes but is a
    /// one-time cost outside the measured benchmark window.
    pub fn build(bundle: &DumpBundle) -> Self {
        let k17 = bundle.k17();
        assert_eq!(k17.stride, K17);
        let n = k17.num_forms;

        // Build per-layer reverse indexes once (witness_bytes -> idx).
        // Hash by converting the bytes to a u128 — safe at K≤17 since
        // every witness is ≤ 16 bytes (K=15 arena stride=15; we zero-pad
        // to 16 for the u128 key). For K=1..=15 this is a clean, fast
        // hash key; FxHasher on 128-bit keys runs at memory speed.
        let mut per_layer_index: Vec<Option<FxMap<u128, u32>>> =
            (0..=(17_u32 as usize + 1)).map(|_| None).collect();
        for &k in &[1u32, 3, 5, 7, 9, 11, 13, 15] {
            let layer = bundle.layer(k).expect("parent layer missing");
            let mut map: FxMap<u128, u32> = FxMap::default();
            map.reserve(layer.num_forms);
            for i in 0..layer.num_forms {
                let key = pack_witness_u128(layer.witness(i));
                map.insert(key, i as u32);
            }
            per_layer_index[k as usize] = Some(map);
        }

        let mut decomp_idx_vec = Vec::with_capacity(n);
        let mut pair_idx_vec = Vec::with_capacity(n);

        for form_i in 0..n {
            let w = k17.witness(form_i);
            // Parse split.
            let k_a = split_length(&w[..w.len() - 1]) as u32;
            let k_b = 17 - 1 - k_a;
            let w_a = &w[..k_a as usize];
            let w_b = &w[k_a as usize..(k_a + k_b) as usize];
            // OP byte is w[16], asserted below.
            debug_assert_eq!(w[16], OP_BASIS, "K=17 witness must end in OP_BASIS");

            let d_idx = decomp_of(k_a).expect("decomp must exist for k_a");
            let parent_a_map = per_layer_index[k_a as usize]
                .as_ref()
                .expect("parent layer A indexed");
            let parent_b_map = per_layer_index[k_b as usize]
                .as_ref()
                .expect("parent layer B indexed");

            let key_a = pack_witness_u128(w_a);
            let key_b = pack_witness_u128(w_b);
            let i_a = *parent_a_map
                .get(&key_a)
                .expect("parent_a witness must be in layer");
            let j_b = *parent_b_map
                .get(&key_b)
                .expect("parent_b witness must be in layer");

            let num_b = bundle.layer(k_b).expect("layer kb").num_forms as u32;
            let pair = i_a
                .checked_mul(num_b)
                .expect("pair_idx multiply")
                .checked_add(j_b)
                .expect("pair_idx add");

            decomp_idx_vec.push(d_idx);
            pair_idx_vec.push(pair);
        }

        // Precompute num_b and k_pairs for the benchmark fast path.
        let num_b_per_decomp: Vec<u32> = K17_DECOMPS
            .iter()
            .map(|(_, b)| bundle.layer(*b).expect("layer b").num_forms as u32)
            .collect();
        let k_pairs: Vec<(u32, u32)> = K17_DECOMPS.to_vec();

        LazyArena {
            num_forms: n,
            decomp_idx: decomp_idx_vec,
            pair_idx: pair_idx_vec,
            num_b_per_decomp,
            k_pairs,
        }
    }

    /// Read the `i`-th form, reconstructing the bytecode from the
    /// parent layers. `depth_counter` is incremented by 1 (one step
    /// of recursion at K=17, since we bottom out at the parent arenas
    /// themselves).
    #[inline]
    pub fn read(
        &self,
        bundle: &DumpBundle,
        i: usize,
        out: &mut [u8; K17],
        depth_counter: &mut u32,
    ) {
        *depth_counter = 1;
        let d = self.decomp_idx[i] as usize;
        let (k_a, k_b) = self.k_pairs[d];
        let num_b = self.num_b_per_decomp[d];
        let pair = self.pair_idx[i];
        let ia = pair / num_b;
        let jb = pair % num_b;

        let la = bundle.layer(k_a).expect("layer ka");
        let lb = bundle.layer(k_b).expect("layer kb");
        let ka = k_a as usize;
        let kb = k_b as usize;
        let wa = la.witness(ia as usize);
        let wb = lb.witness(jb as usize);
        out[..ka].copy_from_slice(wa);
        out[ka..ka + kb].copy_from_slice(wb);
        out[ka + kb] = OP_BASIS;
    }
}

/// Pack a witness (≤ 16 bytes at K ≤ 15, with an extra guard up to 16)
/// into a `u128` key. Used as a fast hash-map key for the reverse
/// witness→idx lookup during `LazyArena::build`.
#[inline]
pub fn pack_witness_u128(w: &[u8]) -> u128 {
    debug_assert!(w.len() <= 16, "witness too long for u128 key");
    let mut buf = [0u8; 16];
    buf[..w.len()].copy_from_slice(w);
    u128::from_le_bytes(buf)
}
