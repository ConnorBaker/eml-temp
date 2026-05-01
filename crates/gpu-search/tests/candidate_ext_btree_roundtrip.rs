//! Candidate-Ext B-tree round-trip test.
//!
//! Insert → spill → re-read gives back the same entries in the
//! expected sorted order. Complements the unit tests in
//! `src/candidate_ext/btree.rs` by exercising the real on-disk path.
//!
//! Gated behind the `candidate-ext` feature so the default build is
//! unaffected.

#![cfg(feature = "candidate-ext")]

use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;

use gpu_search::candidate_ext::{
    DISK_ENTRY_BYTES, EarlyAggBtree, Entry, SpillRun, spill::spill_file_path,
};

fn scratch_dir(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "cand_ext_rt_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn insert_spill_reread_roundtrip() {
    let dir = scratch_dir("basic");
    let mut tree = EarlyAggBtree::new(1 << 20);

    // Insert 1000 entries in random order, with some duplicates to
    // exercise the dedup path.
    let mut rng_state: u64 = 0xdead_beef_cafe_0001;
    let mut xorshift = || {
        let mut x = rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        rng_state = x;
        x
    };
    let mut inserted = Vec::new();
    for i in 0..1000 {
        let fp = (xorshift() % 500) as u128; // causes many duplicates
        tree.insert_entries(std::iter::once(Entry::new(fp, 0, i, 0)));
        inserted.push(fp);
    }

    let path = spill_file_path(&dir, 17, 0);
    {
        let file = File::create(&path).unwrap();
        let mut w = BufWriter::with_capacity(1 << 20, file);
        tree.spill_sorted(&mut w).unwrap();
    }
    assert!(tree.is_empty());

    let mut run = SpillRun::open(&path).unwrap();
    let entries = run.read_all().unwrap();

    // Should be sorted ascending.
    assert!(entries.windows(2).all(|w| w[0].fp < w[1].fp));
    // Should contain each unique fp exactly once.
    let unique_inserted: std::collections::HashSet<u128> = inserted.into_iter().collect();
    assert_eq!(entries.len(), unique_inserted.len());
    for e in &entries {
        assert!(unique_inserted.contains(&e.fp));
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn tree_clear_keeps_capacity() {
    let mut tree = EarlyAggBtree::new(1 << 20);
    for i in 0..100 {
        tree.insert_entries(std::iter::once(Entry::new(i as u128, 0, 0, 0)));
    }
    let cap_before = tree.entries.capacity();
    tree.clear();
    let cap_after = tree.entries.capacity();
    assert!(tree.is_empty());
    assert_eq!(
        cap_before, cap_after,
        "clear() should preserve the underlying Vec's capacity"
    );
}

#[test]
fn spill_of_empty_tree_writes_header_only() {
    let dir = scratch_dir("empty");
    let mut tree = EarlyAggBtree::new(1 << 20);
    let path = spill_file_path(&dir, 17, 0);
    {
        let file = File::create(&path).unwrap();
        let mut w = BufWriter::with_capacity(1 << 20, file);
        tree.spill_sorted(&mut w).unwrap();
    }
    let meta = std::fs::metadata(&path).unwrap();
    assert_eq!(meta.len(), 12);
    let run = SpillRun::open(&path).unwrap();
    assert_eq!(run.entry_count, 0);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn entry_pack_unpack_is_stable_across_calls() {
    // Same input bytes should yield the same Entry every time (no
    // endianness bugs, no uninitialised padding leaking through).
    let e = Entry::new(0xabcd_ef01_2345_6789_1122_3344_5566_7788u128, 13, 777, 4);
    let bytes_1 = e.pack_le();
    let bytes_2 = e.pack_le();
    assert_eq!(bytes_1, bytes_2);
    assert_eq!(Entry::unpack_le(&bytes_1), e);
    // Padding byte is strictly zero in the packed form.
    assert_eq!(bytes_1[DISK_ENTRY_BYTES - 1], 0);
}
