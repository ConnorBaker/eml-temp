//! Candidate-Ext k-way merge test.
//!
//! Verifies the end-to-end merge: build 3 spill runs from known
//! inputs, merge them with a hot residue, and confirm the output is
//! sorted + dedup'd + emits the correct winner-per-fp.

#![cfg(feature = "candidate-ext")]

use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use gpu_search::candidate_ext::{
    EarlyAggBtree, Entry, SpillRun, kway_merge, spill::spill_file_path,
};

fn scratch_dir(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "cand_ext_km_{}_{}_{}",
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

fn make_run(dir: &Path, seq: u32, entries: Vec<Entry>) -> SpillRun {
    let mut tree = EarlyAggBtree::new(1 << 30);
    tree.insert_entries(entries);
    let path = spill_file_path(dir, 17, seq);
    {
        let file = File::create(&path).unwrap();
        let mut w = BufWriter::with_capacity(1 << 20, file);
        tree.spill_sorted(&mut w).unwrap();
    }
    SpillRun::open(&path).unwrap()
}

#[test]
fn three_way_merge_sorted_interleaved() {
    let dir = scratch_dir("three");
    let r1 = make_run(
        &dir,
        0,
        (0..100)
            .map(|i| Entry::new(i as u128 * 3, 0, i as u64, 0))
            .collect(),
    );
    let r2 = make_run(
        &dir,
        1,
        (0..100)
            .map(|i| Entry::new(i as u128 * 3 + 1, 1, i as u64, 0))
            .collect(),
    );
    let r3 = make_run(
        &dir,
        2,
        (0..100)
            .map(|i| Entry::new(i as u128 * 3 + 2, 2, i as u64, 0))
            .collect(),
    );

    let mut out = Vec::new();
    let emitted = kway_merge(&mut [r1, r2, r3], Vec::new(), |e| out.push(e)).unwrap();
    assert_eq!(emitted, 300);
    assert_eq!(out.len(), 300);
    // Sorted + complete.
    assert!(out.windows(2).all(|w| w[0].fp < w[1].fp));
    for (i, e) in out.iter().enumerate() {
        assert_eq!(e.fp, i as u128);
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn dedup_across_runs_picks_first_source() {
    let dir = scratch_dir("dedup");
    let r1 = make_run(
        &dir,
        0,
        vec![
            Entry::new(10, 5, 50, 2),
            Entry::new(20, 5, 51, 2),
            Entry::new(30, 5, 52, 2),
        ],
    );
    let r2 = make_run(
        &dir,
        1,
        vec![
            Entry::new(10, 99, 999, 5),
            Entry::new(20, 99, 998, 5),
            Entry::new(40, 99, 997, 5),
        ],
    );

    let mut out = Vec::new();
    kway_merge(&mut [r1, r2], Vec::new(), |e| out.push(e)).unwrap();
    assert_eq!(out.len(), 4); // {10, 20, 30, 40}
    // For fp 10 and 20 the winner is the lower source_idx (run 0).
    let e10 = out.iter().find(|e| e.fp == 10).unwrap();
    assert_eq!(e10.d_idx, 5);
    assert_eq!(e10.pair_idx, 50);
    let e20 = out.iter().find(|e| e.fp == 20).unwrap();
    assert_eq!(e20.d_idx, 5);
    assert_eq!(e20.pair_idx, 51);
    // fp 30 only in run 0, fp 40 only in run 1.
    assert!(out.iter().any(|e| e.fp == 30 && e.d_idx == 5));
    assert!(out.iter().any(|e| e.fp == 40 && e.d_idx == 99));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn hot_residue_participates_in_merge() {
    let dir = scratch_dir("hot");
    let r1 = make_run(
        &dir,
        0,
        vec![Entry::new(100, 0, 0, 0), Entry::new(300, 0, 1, 0)],
    );
    let hot = vec![Entry::new(200, 7, 7, 7), Entry::new(400, 7, 8, 7)];

    let mut out = Vec::new();
    kway_merge(&mut [r1], hot, |e| out.push(e)).unwrap();
    let fps: Vec<u128> = out.iter().map(|e| e.fp).collect();
    assert_eq!(fps, vec![100, 200, 300, 400]);
    std::fs::remove_dir_all(&dir).ok();
}
