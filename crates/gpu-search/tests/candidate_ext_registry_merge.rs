//! Candidate-Ext registry streaming-merge test.
//!
//! Synthetic "layer" + "registry" fp streams exercise the 2-way
//! merge logic in [`gpu_search::candidate_ext::registry::FpRegistry`]:
//!
//! 1. Initial seed writes a sorted registry.
//! 2. `merge_layer` for a layer that partially overlaps the registry
//!    produces the correct novel file + updated registry.
//! 3. A subsequent layer on top of the updated registry sees the
//!    newly-added fps.

#![cfg(feature = "candidate-ext")]

use std::path::PathBuf;

use gpu_search::candidate_ext::{Entry, FpRegistry, registry::read_novel_file};

fn scratch_dir(tag: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "cand_ext_rm_{}_{}_{}",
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
fn merge_drops_duplicates_emits_novels() {
    let dir = scratch_dir("basic");
    let path = dir.join("all_fps_sorted.run");
    let mut reg = FpRegistry::open(&path, &dir).unwrap();

    // Registry seeded with 5 fps.
    reg.write_initial(&[100u128, 200, 300, 400, 500]).unwrap();
    assert_eq!(reg.entry_count(), 5);

    // Layer emits {150, 200, 350, 500, 600}. Novels: 150, 350, 600.
    let layer = vec![
        Entry::new(150, 0, 0, 0),
        Entry::new(200, 0, 1, 0),
        Entry::new(350, 0, 2, 0),
        Entry::new(500, 0, 3, 0),
        Entry::new(600, 0, 4, 0),
    ];
    let (novel_count, novel_path) = reg.merge_layer(3, layer.into_iter()).unwrap();
    assert_eq!(novel_count, 3);
    assert_eq!(reg.entry_count(), 8); // 5 + 3

    let merged = reg.read_all().unwrap();
    assert_eq!(merged, vec![100u128, 150, 200, 300, 350, 400, 500, 600]);

    let novels = read_novel_file(&novel_path).unwrap();
    assert_eq!(novels.len(), 3);
    assert_eq!(
        novels.iter().map(|e| e.fp).collect::<Vec<_>>(),
        vec![150u128, 350, 600]
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn registry_survives_across_layers() {
    let dir = scratch_dir("layers");
    let path = dir.join("all_fps_sorted.run");
    let mut reg = FpRegistry::open(&path, &dir).unwrap();
    reg.write_initial(&[10u128, 20, 30]).unwrap();

    // Layer 1: {15, 35}
    reg.merge_layer(
        3,
        vec![Entry::new(15, 0, 0, 0), Entry::new(35, 0, 1, 0)].into_iter(),
    )
    .unwrap();
    assert_eq!(reg.read_all().unwrap(), vec![10u128, 15, 20, 30, 35]);

    // Layer 2: {12, 35 (dup), 40}
    let (novel_count, _) = reg
        .merge_layer(
            5,
            vec![
                Entry::new(12, 0, 0, 0),
                Entry::new(35, 0, 1, 0),
                Entry::new(40, 0, 2, 0),
            ]
            .into_iter(),
        )
        .unwrap();
    assert_eq!(novel_count, 2);
    assert_eq!(
        reg.read_all().unwrap(),
        vec![10u128, 12, 15, 20, 30, 35, 40]
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn merge_into_empty_registry() {
    let dir = scratch_dir("fresh");
    let path = dir.join("all_fps_sorted.run");
    let mut reg = FpRegistry::open(&path, &dir).unwrap();

    let layer = vec![Entry::new(42, 0, 0, 0), Entry::new(100, 0, 1, 0)];
    let (novel_count, novel_path) = reg.merge_layer(3, layer.into_iter()).unwrap();
    assert_eq!(novel_count, 2);
    assert_eq!(reg.read_all().unwrap(), vec![42u128, 100]);

    let novels = read_novel_file(&novel_path).unwrap();
    assert_eq!(novels.len(), 2);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn registry_size_bytes_matches_count() {
    let dir = scratch_dir("size");
    let path = dir.join("all_fps_sorted.run");
    let mut reg = FpRegistry::open(&path, &dir).unwrap();
    reg.write_initial(&(0..1000u128).collect::<Vec<_>>())
        .unwrap();
    assert_eq!(reg.entry_count(), 1000);
    assert_eq!(reg.size_bytes(), 1000 * 16);
    let meta = std::fs::metadata(&path).unwrap();
    assert_eq!(meta.len(), 1000 * 16);
    std::fs::remove_dir_all(&dir).ok();
}
