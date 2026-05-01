//! Candidate-Ext byte-for-byte set-identity test.
//!
//! Asserts that the Candidate-Ext driver produces a
//! [`gpu_search::launch_frontier::FrontierLevel`] byte-identical to
//! the in-memory driver at K=7 for the EML minimal seed set. The tests
//! require a GPU and are `#[ignore]`d so
//! `cargo test -p gpu-search --features candidate-ext` remains fast
//! (unit tests only).
//!
//! This is the E6 correctness gate. If the two drivers disagree on
//! any of:
//! * `level.arena` contents
//! * `level.fps` contents or order
//! * `level.form_classes` contents
//! at any K ≤ 7, the test fails — the Candidate-Ext driver has not
//! preserved the dedup contract.

#![cfg(feature = "candidate-ext")]

use std::process::Command;

use expr_dag::kernel_syntax::KernelBasis;
use gpu_search::candidate_ext::{CandidateExtConfig, run_candidate_ext_search_for_basis};
use gpu_search::launch_frontier::{
    FrontierLevel, FrontierWorkspace, default_frontier_seeds_for_basis,
    run_frontier_search_for_basis_with, target_fingerprint_for_basis,
};

enum GpuState {
    Absent,
    BrokenWith(String),
    Working,
}

fn probe_gpu() -> GpuState {
    match Command::new("nvidia-smi")
        .arg("--query-gpu=name")
        .arg("--format=csv,noheader")
        .output()
    {
        Ok(o) if o.status.success() && !o.stdout.is_empty() => {
            match cudarc::driver::CudaContext::new(0) {
                Ok(_) => GpuState::Working,
                Err(e) => GpuState::BrokenWith(format!("{e:?}")),
            }
        }
        _ => GpuState::Absent,
    }
}

/// Compare two FrontierLevels byte-for-byte. Fails with a useful
/// message when they diverge.
fn assert_levels_equal(k: u32, a: &FrontierLevel, b: &FrontierLevel) {
    assert_eq!(
        a.stride, b.stride,
        "K={k}: stride mismatch — in-memory={}, cand-ext={}",
        a.stride, b.stride
    );
    assert_eq!(
        a.num_forms(),
        b.num_forms(),
        "K={k}: num_forms mismatch — in-memory={}, cand-ext={}",
        a.num_forms(),
        b.num_forms()
    );
    assert_eq!(a.fps.len(), b.fps.len(), "K={k}: fps vec length mismatch");
    assert_eq!(
        a.fps, b.fps,
        "K={k}: fps content mismatch — check sort order + dedup contract"
    );
    assert_eq!(
        a.form_classes, b.form_classes,
        "K={k}: form_classes mismatch — dedup representative choice drifted"
    );
    assert_eq!(
        a.arena.len(),
        b.arena.len(),
        "K={k}: arena length mismatch ({} vs {})",
        a.arena.len(),
        b.arena.len()
    );
    assert_eq!(
        a.arena, b.arena,
        "K={k}: arena bytes mismatch — witness-representative choice drifted between drivers"
    );
}

/// Full K=7 set-identity at the byte level. Runs both drivers on
/// the EML minimal seed set + target=mul and diffs every layer.
#[test]
#[ignore = "cand-ext set-identity requires a GPU (~2s K=7 run)"]
fn candidate_ext_set_identity_k7() {
    match probe_gpu() {
        GpuState::Absent => {
            eprintln!("candidate_ext_set_identity_k7: no GPU — skipping");
            return;
        }
        GpuState::BrokenWith(e) => panic!("GPU present but broken: {e}"),
        GpuState::Working => {}
    }

    const MAX_K: u32 = 7;
    let basis = KernelBasis::Eml;
    let seeds = default_frontier_seeds_for_basis(basis, 2);
    let target = target_fingerprint_for_basis(basis, "mul");

    // In-memory driver, with class collection enabled so the byte-level
    // comparison checks the side-channel Candidate-Ext always retains.
    let mut ws_mem = FrontierWorkspace::default();
    ws_mem.filter_enabled = true;
    ws_mem.collect_form_classes = true;
    let r_mem = run_frontier_search_for_basis_with(basis, &seeds, target, MAX_K, &mut ws_mem)
        .expect("in-memory driver");
    eprintln!("in-memory: per_level_sizes = {:?}", r_mem.per_level_sizes);

    // Candidate-Ext driver.
    let cfg = CandidateExtConfig {
        verbose: true,
        ..Default::default()
    };
    let r_ext = run_candidate_ext_search_for_basis(basis, &seeds, target, MAX_K, cfg)
        .expect("cand-ext driver");
    eprintln!("cand-ext:  per_level_sizes = {:?}", r_ext.per_level_sizes);

    // Summary counts first, so a divergent seed layer is visible
    // before the per-level deep-dive.
    assert_eq!(
        r_mem.per_level_sizes.len(),
        r_ext.per_level_sizes.len(),
        "per-level size vectors must match in length"
    );
    for (a, b) in r_mem
        .per_level_sizes
        .iter()
        .zip(r_ext.per_level_sizes.iter())
    {
        assert_eq!(a, b, "per-level size tuple mismatch");
    }

    for k in [1u32, 3, 5, 7] {
        let a = r_mem
            .index
            .level(k)
            .unwrap_or_else(|| panic!("in-memory missing level {k}"));
        let b = r_ext
            .index
            .level(k)
            .unwrap_or_else(|| panic!("cand-ext missing level {k}"));
        assert_levels_equal(k, a, b);
    }

    // Global registry must match.
    assert_eq!(
        r_mem.index.all_fps, r_ext.index.all_fps,
        "all_fps registry must match between drivers"
    );

    // Target hit must agree (K and witness bytes).
    assert_eq!(r_mem.target_k, r_ext.target_k, "target_k mismatch");
    assert_eq!(
        r_mem.target_witness, r_ext.target_witness,
        "target_witness bytes mismatch"
    );
}

/// Lightweight variant — just checks that the two drivers agree on
/// the aggregate fps count and the sorted `all_fps` vector at K=3.
/// Useful as a quick sanity probe when the main K=7 test takes too
/// long.
#[test]
#[ignore = "cand-ext set-identity K=3 requires a GPU"]
fn candidate_ext_set_identity_k3_summary() {
    match probe_gpu() {
        GpuState::Absent => return,
        GpuState::BrokenWith(e) => panic!("GPU present but broken: {e}"),
        GpuState::Working => {}
    }

    const MAX_K: u32 = 3;
    let basis = KernelBasis::Eml;
    let seeds = default_frontier_seeds_for_basis(basis, 2);
    let mut ws_mem = FrontierWorkspace::default();
    ws_mem.filter_enabled = true;
    ws_mem.collect_form_classes = true;
    let r_mem = run_frontier_search_for_basis_with(basis, &seeds, None, MAX_K, &mut ws_mem)
        .expect("in-memory");
    let r_ext = run_candidate_ext_search_for_basis(
        basis,
        &seeds,
        None,
        MAX_K,
        CandidateExtConfig::default(),
    )
    .expect("cand-ext");
    assert_eq!(r_mem.index.all_fps, r_ext.index.all_fps);
    assert_eq!(r_mem.per_level_sizes, r_ext.per_level_sizes);
}

/// TT variant of the set-identity gate. K=4 is the first ternary
/// join layer, enough to exercise the arity-generic Candidate-Ext
/// witness reconstruction without the larger K=7 cost.
#[test]
#[ignore = "TT cand-ext set-identity K=4 requires a GPU"]
fn candidate_ext_tt_set_identity_k4_summary() {
    match probe_gpu() {
        GpuState::Absent => return,
        GpuState::BrokenWith(e) => panic!("GPU present but broken: {e}"),
        GpuState::Working => {}
    }

    const MAX_K: u32 = 4;
    let basis = KernelBasis::Tt;
    let seeds = default_frontier_seeds_for_basis(basis, 2);
    let target = target_fingerprint_for_basis(basis, "mul");
    let mut ws_mem = FrontierWorkspace::default();
    ws_mem.filter_enabled = true;
    ws_mem.collect_form_classes = true;
    let r_mem = run_frontier_search_for_basis_with(basis, &seeds, target, MAX_K, &mut ws_mem)
        .expect("TT in-memory");
    let r_ext = run_candidate_ext_search_for_basis(
        basis,
        &seeds,
        target,
        MAX_K,
        CandidateExtConfig::default(),
    )
    .expect("TT cand-ext");
    assert_eq!(r_mem.index.all_fps, r_ext.index.all_fps);
    assert_eq!(r_mem.per_level_sizes, r_ext.per_level_sizes);
    assert_eq!(r_mem.target_k, r_ext.target_k);
    assert_eq!(r_mem.target_witness, r_ext.target_witness);

    for k in [1u32, 4] {
        let a = r_mem
            .index
            .level(k)
            .unwrap_or_else(|| panic!("TT in-memory missing level {k}"));
        let b = r_ext
            .index
            .level(k)
            .unwrap_or_else(|| panic!("TT cand-ext missing level {k}"));
        assert_levels_equal(k, a, b);
    }
}
