#![cfg(feature = "sat")]

//! Proof-producing smoke test for the K=11 `Sub(Var0, Var1)` lower bound.
//!
//! This intentionally lives as an ignored integration test: it emits binary
//! DRAT certificates under `target-audit/`, checks them with `drat-trim`, and
//! does enough solver work that it should be run deliberately, not as part of
//! the ordinary edit-test loop.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use rustsat::instances::{BasicVarManager, ManageVars, SatInstance};
use rustsat::solvers::{Solve, SolverResult};
use rustsat_cadical::{CaDiCaL, ProofFormat};
use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{
    CATALAN, build_k11_canon, build_tree_from_id, reference_sub_leaves, reference_sub_shape_id,
    solve_k11_synthesis, target_sub_hash,
};
use sat_explore::proof_artifact::{
    BLOCKING_ENCODING_VARIANT, CoverageStatus, ExactPins, ManifestRow,
    TRUSTED_CAKE_LPR_CHECKER_VARIANT, TRUSTED_ENCODING_VARIANT, TRUSTED_LRAT_CHECKER_VARIANT,
    TRUSTED_PROOF_CHECKER_VARIANT, TRUSTED_PROOF_VARIANT, TRUSTED_REPLAY_CHECKER_VARIANT,
    TRUSTED_SOLVER_VARIANT, apply_exact_pins, classify_k11_sub_coverage, encode_exact_synthesis,
    encode_exact_synthesis_with_encoding, read_manifest, replay_k11_sub_manifest_dir,
    replay_lrat_with_cake_lpr, replay_lrat_with_lrat_check, sha256_file,
};
use serde_json::json;

const OUT_DIR: &str = "target-audit/proof-smoke/k11_sub_minimality";
const BLOCKING_OUT_DIR: &str = "target-audit/proof-smoke/k11_sub_minimality_blocking_eval";
const SHAPE10_BLOCKING_OUT_DIR: &str = "target-audit/proof-smoke/k11_sub_shape10_blocking_eval";
const CUBE_OUT_DIR: &str = "target-audit/proof-smoke/k11_sub_cube_eval";
const SHAPE10_LEAF_SPLITS_OUT_DIR: &str =
    "target-audit/proof-smoke/k11_sub_shape10_leaf_splits_eval";
const SHAPE10_ADAPTIVE_PREFIX_OUT_DIR: &str =
    "target-audit/proof-smoke/k11_sub_shape10_adaptive_prefix_eval";
const PROP_CUBE_OUT_DIR: &str = "target-audit/proof-smoke/k11_sub_propagation_cube_eval";
const PROP_PREFIX_OUT_DIR: &str = "target-audit/proof-smoke/k11_sub_propagation_prefix_eval";
const PROP_PREFIX3_OUT_DIR: &str = "target-audit/proof-smoke/k11_sub_propagation_prefix3_eval";
const PROP_PREFIX2_OUT_DIR: &str = "target-audit/proof-smoke/k11_sub_propagation_prefix2_eval";
const DIRECT_LRAT_OUT_DIR: &str = "target-audit/proof-smoke/k11_sub_direct_lrat_prefix2_eval";
const EXTERNAL_CADICAL_LRAT_OUT_DIR: &str =
    "target-audit/proof-smoke/k11_sub_nixpkgs_cadical_lrat_prefix2_eval";
const EXTERNAL_DRAT_COMPARE_OUT_DIR: &str =
    "target-audit/proof-smoke/k11_sub_external_drat_compare_prefix2_eval";
const EXTERNAL_FRAT_RS_COMPARE_OUT_DIR: &str =
    "target-audit/proof-smoke/k11_sub_external_frat_rs_compare_prefix2_eval";
const EXTERNAL_GRAT_COMPARE_OUT_DIR: &str =
    "target-audit/proof-smoke/k11_sub_external_grat_compare_prefix2_eval";
const CRYPTOMINISAT_FRAT_OUT_DIR: &str =
    "target-audit/proof-smoke/k11_sub_cryptominisat_frat_prefix2_eval";
const CRYPTOMINISAT_FULL_FRAT_OUT_DIR: &str =
    "target-audit/proof-smoke/k11_sub_cryptominisat_frat_full";
const CHECKER_STACK_OUT_DIR: &str = "target-audit/proof-smoke/k11_sub_checker_stack_replay";
const PROP_CONTROL_OUT_DIR: &str = "target-audit/proof-smoke/k11_sub_propagation_control_eval";

const FRAT_RS_PROOF_VARIANT: &str = "binary-drat -> frat-rs -> lrat";
const FRAT_RS_PROOF_CHECKER_VARIANT: &str = "frat-rs from-drat + elab";
const FRAT_RS_REPLAY_CHECKER_VARIANT: &str = "frat-rs lratchk";

#[derive(Debug)]
struct ProofRecord {
    label: String,
    k: usize,
    internal: usize,
    shape_id: Option<usize>,
    shape_count: usize,
    leaf_pos: Option<usize>,
    leaf_choice: Option<usize>,
    leaf_pins: Vec<(usize, usize)>,
    encoding_variant: &'static str,
    n_vars: u32,
    n_clauses: usize,
    cnf_sha256: String,
    proof_bytes: u64,
    proof_sha256: String,
    solve_us: u128,
    proof_check_us: u128,
    proof_check: String,
    solver_variant: &'static str,
    proof_variant: &'static str,
    proof_checker_variant: &'static str,
    replay_checker_variant: &'static str,
    lrat_checker_variant: &'static str,
    lrat_bytes: u64,
    lrat_sha256: String,
    lrat_emit_us: u128,
    lrat_check_us: u128,
    proof_path: PathBuf,
    lrat_path: PathBuf,
}

#[derive(Debug)]
struct FratRsProofRecord {
    record: ProofRecord,
    frat_path: PathBuf,
    frat_bytes: u64,
    frat_sha256: String,
    from_drat_us: u128,
    elab_us: u128,
    frat_lratchk_us: u128,
    frat_lratchk_success: bool,
    lrat_check_success: bool,
    cake_lpr_success: bool,
}

#[derive(Debug)]
struct GratProofRecord {
    label: String,
    solver_variant: &'static str,
    k: usize,
    internal: usize,
    shape_id: Option<usize>,
    shape_count: usize,
    leaf_pins: Vec<(usize, usize)>,
    n_vars: u32,
    n_clauses: usize,
    cnf_sha256: String,
    proof_path: PathBuf,
    proof_bytes: u64,
    proof_sha256: String,
    grat_path: PathBuf,
    grat_bytes: u64,
    grat_sha256: String,
    solve_us: u128,
    gratgen_us: u128,
    gratchk_us: u128,
}

#[derive(Debug)]
struct CheckerStackRecord {
    label: String,
    k: usize,
    internal: usize,
    shape_id: Option<usize>,
    shape_count: usize,
    leaf_pins: Vec<(usize, usize)>,
    n_vars: u32,
    n_clauses: usize,
    cnf_sha256: String,
    proof_path: PathBuf,
    proof_bytes: u64,
    proof_sha256: String,
    existing_lrat_path: PathBuf,
    existing_lrat_bytes: u64,
    existing_lrat_sha256: String,
    existing_lrat_cake_lpr_us: u128,
    frat_path: PathBuf,
    frat_bytes: u64,
    frat_sha256: String,
    frat_lrat_path: PathBuf,
    frat_lrat_bytes: u64,
    frat_lrat_sha256: String,
    from_drat_us: u128,
    elab_us: u128,
    frat_lratchk_us: u128,
    frat_lrat_check_us: u128,
    frat_cake_lpr_us: u128,
    frat_lrat_check_success: bool,
    grat_path: PathBuf,
    grat_bytes: u64,
    grat_sha256: String,
    gratgen_us: u128,
    gratchk_us: u128,
}

#[test]
#[ignore = "emits DRAT proofs under target-audit and solves 18 exact-size UNSAT instances"]
fn k11_sub_minimality_binary_drat_smoke() -> Result<()> {
    let out_dir = repo_root().join(OUT_DIR);
    fs::create_dir_all(&out_dir).context("creating proof output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_reference_and_solver_witness_canonicalize(&target)?;

    let mut records = Vec::new();
    for internal in 0..4 {
        assert_no_exact_candidate_or_hash_collision(internal, &target)?;
        let label = format!("k{:02}_all", 2 * internal + 1);
        records.push(run_unsharded_unsat_proof(internal, &label, &out_dir)?);
    }

    let k9_internal = 4;
    assert_no_exact_candidate_or_hash_collision(k9_internal, &target)?;
    let shape_count = CATALAN[k9_internal];
    let mut k9_results: Vec<Result<ProofRecord>> = (0..shape_count)
        .into_par_iter()
        .map(|shape_id| {
            let label = format!("k09_shape_{shape_id:02}");
            run_shape_shard_unsat_proof(k9_internal, shape_id, &label, &out_dir)
        })
        .collect();
    for result in k9_results.drain(..) {
        records.push(result?);
    }
    records.sort_by(|a, b| a.k.cmp(&b.k).then(a.shape_id.cmp(&b.shape_id)));

    let k9_covered: Vec<_> = records
        .iter()
        .filter(|record| record.internal == k9_internal)
        .filter_map(|record| record.shape_id)
        .collect();
    assert_eq!(
        k9_covered,
        (0..shape_count).collect::<Vec<_>>(),
        "K=9 shape shards must cover every Catalan shape exactly once"
    );

    write_manifest(&out_dir, &records)?;
    write_summary(
        &out_dir,
        "k11_sub_minimality_binary_drat_smoke",
        &records,
        json!({
            "coverage": "exact K=1,3,5,7 plus every K=9 Catalan shape shard",
            "target": "Sub(Var0, Var1)",
            "target_hash": target_sub_hash(),
        }),
    )?;

    let total_proof_bytes: u64 = records.iter().map(|record| record.proof_bytes).sum();
    let total_lrat_bytes: u64 = records.iter().map(|record| record.lrat_bytes).sum();
    eprintln!(
        "wrote {} proof records, {} proof bytes, {} LRAT bytes, manifest={}",
        records.len(),
        total_proof_bytes,
        total_lrat_bytes,
        out_dir.join("manifest.tsv").display()
    );

    Ok(())
}

#[test]
#[ignore = "emits reduced target-hash blocking CNFs and DRAT proofs for the full K<11 lower bound"]
fn k11_sub_minimality_exact_blocking_smoke() -> Result<()> {
    let out_dir = repo_root().join(BLOCKING_OUT_DIR);
    fs::create_dir_all(&out_dir).context("creating blocking proof output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_reference_and_solver_witness_canonicalize(&target)?;

    let mut records = Vec::new();
    for internal in 0..=4 {
        assert_no_exact_candidate_or_hash_collision(internal, &target)?;
        let label = format!("k{:02}_all_blocking", 2 * internal + 1);
        records.push(run_blocking_unsharded_unsat_proof(
            internal, &label, &out_dir,
        )?);
    }
    records.sort_by(|a, b| a.k.cmp(&b.k));

    write_manifest(&out_dir, &records)?;
    write_summary(
        &out_dir,
        "k11_sub_minimality_exact_blocking_smoke",
        &records,
        json!({
            "coverage": "exact K=1,3,5,7,9 as five unsharded target-hash blocking rows",
            "target": "Sub(Var0, Var1)",
            "target_hash": target_sub_hash(),
            "encoding_variant": BLOCKING_ENCODING_VARIANT,
            "note": "The blocking encoding projects the fixed target hash into one blocking clause per nonmatching assignment, so shape/leaf pins structurally shrink the CNF instead of relying on unit propagation through the full hash-bit implication table.",
        }),
    )?;

    let rows = read_manifest(&out_dir.join("manifest.tsv"))?;
    let coverage = classify_k11_sub_coverage(&rows)?;
    assert_eq!(coverage.status, CoverageStatus::CompleteKLessThan11);
    let replay_summary = replay_k11_sub_manifest_dir(&out_dir)?;
    assert_eq!(
        replay_summary.coverage.status,
        CoverageStatus::CompleteKLessThan11
    );

    eprintln!(
        "wrote {} blocking proof records, manifest={}",
        records.len(),
        out_dir.join("manifest.tsv").display()
    );

    Ok(())
}

#[test]
#[ignore = "emits one reduced target-hash blocking proof row for the K=9 shape-10 shard"]
fn k9_shape10_exact_blocking_shard_smoke() -> Result<()> {
    let out_dir = repo_root().join(SHAPE10_BLOCKING_OUT_DIR);
    fs::create_dir_all(&out_dir).context("creating shape-10 blocking output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 10;
    let record = run_blocking_shape_shard_unsat_proof(
        internal,
        shape_id,
        "k09_shape_10_blocking",
        &out_dir,
    )?;
    let records = vec![record];

    write_manifest(&out_dir, &records)?;
    write_summary(
        &out_dir,
        "k9_shape10_exact_blocking_shard_smoke",
        &records,
        json!({
            "coverage": "K=9 shape 10 complete shape shard as one target-hash blocking row",
            "target": "Sub(Var0, Var1)",
            "target_hash": target_sub_hash(),
            "baseline_manifest": format!("{OUT_DIR}/manifest.tsv"),
            "baseline_shape_id": shape_id,
            "encoding_variant": BLOCKING_ENCODING_VARIANT,
        }),
    )?;

    let rows = read_manifest(&out_dir.join("manifest.tsv"))?;
    let coverage = classify_k11_sub_coverage(&rows)?;
    assert_eq!(
        coverage.status,
        CoverageStatus::CompleteShapeShard {
            internal,
            shape_id,
            split_leaf_pos: None,
        }
    );
    let replay_summary = replay_k11_sub_manifest_dir(&out_dir)?;
    assert_eq!(
        replay_summary.coverage.status,
        CoverageStatus::CompleteShapeShard {
            internal,
            shape_id,
            split_leaf_pos: None,
        }
    );

    eprintln!(
        "wrote shape-10 blocking proof record, manifest={}",
        out_dir.join("manifest.tsv").display()
    );

    Ok(())
}

#[test]
#[ignore = "regenerates CNFs from manifest metadata and replays checked proof artifacts"]
fn k11_sub_minimality_replay_manifest_verifier() -> Result<()> {
    let out_dir = repo_root().join(OUT_DIR);
    let summary = replay_k11_sub_manifest_dir(&out_dir)?;
    assert_eq!(summary.coverage.status, CoverageStatus::CompleteKLessThan11);
    Ok(())
}

#[test]
#[ignore = "cross-checks existing 18-row lower-bound artifacts with cake_lpr, frat-rs, and GRAT"]
fn k11_sub_minimality_checker_stack_replay() -> Result<()> {
    let manifest_dir = repo_root().join(OUT_DIR);
    let manifest_path = manifest_dir.join("manifest.tsv");
    let rows = read_manifest(&manifest_path)?;
    let coverage = classify_k11_sub_coverage(&rows)?;
    assert_eq!(coverage.status, CoverageStatus::CompleteKLessThan11);

    let out_dir = repo_root().join(CHECKER_STACK_OUT_DIR);
    let cnf_dir = out_dir.join("replay-cnfs");
    fs::create_dir_all(&cnf_dir).context("creating checker-stack replay CNF directory")?;
    fs::create_dir_all(&out_dir).context("creating checker-stack replay output directory")?;

    let mut records = rows
        .par_iter()
        .map(|row| run_checker_stack_replay(row, &cnf_dir, &out_dir))
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    records.sort_by(|a, b| a.k.cmp(&b.k).then(a.shape_id.cmp(&b.shape_id)));

    fs::remove_dir_all(&cnf_dir)
        .with_context(|| format!("removing checker-stack CNF directory {}", cnf_dir.display()))?;

    write_checker_stack_summary(
        &out_dir,
        "k11_sub_minimality_checker_stack_replay",
        &records,
        json!({
            "coverage": "exact K=1,3,5,7 plus every K=9 Catalan shape shard",
            "target": "Sub(Var0, Var1)",
            "target_hash": target_sub_hash(),
            "note": "Existing manifest DRAT/LRAT artifacts are replayed through cake_lpr, frat-rs from-drat/elab/lratchk, and GRAT gratgen/gratchk.",
        }),
    )?;

    eprintln!(
        "wrote {} checker-stack replay records, summary={}",
        records.len(),
        out_dir.join("summary.json").display()
    );

    Ok(())
}

#[test]
#[ignore = "emits native CryptoMiniSat FRAT for the full 18-row K<11 lower-bound artifact"]
fn k11_sub_minimality_cryptominisat_native_frat() -> Result<()> {
    let out_dir = repo_root().join(CRYPTOMINISAT_FULL_FRAT_OUT_DIR);
    fs::create_dir_all(&out_dir).context("creating CryptoMiniSat full FRAT output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_reference_and_solver_witness_canonicalize(&target)?;

    let mut records = Vec::new();
    for internal in 0..4 {
        assert_no_exact_candidate_or_hash_collision(internal, &target)?;
        let label = format!("k{:02}_all_cryptominisat_native_frat", 2 * internal + 1);
        let (instance, _) = encode_exact_synthesis(internal, target_sub_hash());
        records.push(solve_unsat_with_cryptominisat_native_frat(
            instance,
            internal,
            None,
            Vec::new(),
            &label,
            &out_dir,
        )?);
    }

    let k9_internal = 4;
    assert_no_exact_candidate_or_hash_collision(k9_internal, &target)?;
    let shape_count = CATALAN[k9_internal];
    let mut k9_results: Vec<Result<FratRsProofRecord>> = (0..shape_count)
        .into_par_iter()
        .map(|shape_id| {
            let label = format!("k09_shape_{shape_id:02}_cryptominisat_native_frat");
            let (mut instance, choice) = encode_exact_synthesis(k9_internal, target_sub_hash());
            apply_exact_pins(&mut instance, &choice, ExactPins::shape(shape_id))?;
            solve_unsat_with_cryptominisat_native_frat(
                instance,
                k9_internal,
                Some(shape_id),
                Vec::new(),
                &label,
                &out_dir,
            )
        })
        .collect();
    for result in k9_results.drain(..) {
        records.push(result?);
    }
    records.sort_by(|a, b| {
        a.record
            .k
            .cmp(&b.record.k)
            .then(a.record.shape_id.cmp(&b.record.shape_id))
    });

    write_frat_rs_summary(
        &out_dir,
        "k11_sub_minimality_cryptominisat_native_frat",
        &records,
        json!({
            "coverage": "exact K=1,3,5,7 plus every K=9 Catalan shape shard",
            "target": "Sub(Var0, Var1)",
            "target_hash": target_sub_hash(),
            "note": "Native CryptoMiniSat FRAT is elaborated with frat-rs and checked with frat-rs lratchk, lrat-check, and cake_lpr.",
        }),
    )?;

    eprintln!(
        "wrote {} native CryptoMiniSat FRAT records, summary={}",
        records.len(),
        out_dir.join("summary.json").display()
    );

    Ok(())
}

#[test]
#[ignore = "regenerates CNFs from the cube-split manifest and replays proof artifacts"]
fn k9_shape0_leaf0_cube_split_replay_manifest_verifier() -> Result<()> {
    let out_dir = repo_root().join(CUBE_OUT_DIR);
    let summary = replay_k11_sub_manifest_dir(&out_dir)?;
    assert_eq!(
        summary.coverage.status,
        CoverageStatus::CompleteShapeShard {
            internal: 4,
            shape_id: 0,
            split_leaf_pos: Some(0),
        }
    );
    Ok(())
}

#[test]
#[ignore = "regenerates CNFs from the propagation-aware cube manifest and replays proof artifacts"]
fn k9_shape10_all_but_one_completion_cube_replay_verifier() -> Result<()> {
    let out_dir = repo_root().join(PROP_CUBE_OUT_DIR);
    let summary = replay_k11_sub_manifest_dir(&out_dir)?;
    assert_eq!(summary.coverage.status, CoverageStatus::PartialCubes);
    Ok(())
}

#[test]
#[ignore = "regenerates CNFs from the true all-but-one prefix cube manifest and replays proof artifacts"]
fn k9_shape10_four_leaf_prefix_cube_replay_verifier() -> Result<()> {
    let out_dir = repo_root().join(PROP_PREFIX_OUT_DIR);
    let summary = replay_k11_sub_manifest_dir(&out_dir)?;
    assert_eq!(summary.coverage.status, CoverageStatus::PartialCubes);
    assert_eq!(
        summary
            .coverage
            .shape_cube_coverage
            .map(|coverage| coverage.covered_leaf_assignments),
        Some(LeafKind::ALL_WITH_VAR1.len())
    );
    Ok(())
}

#[test]
#[ignore = "regenerates CNFs from the three-leaf prefix cube manifest and replays proof artifacts"]
fn k9_shape10_three_leaf_prefix_cube_replay_verifier() -> Result<()> {
    let out_dir = repo_root().join(PROP_PREFIX3_OUT_DIR);
    let summary = replay_k11_sub_manifest_dir(&out_dir)?;
    assert_eq!(summary.coverage.status, CoverageStatus::PartialCubes);
    assert_eq!(
        summary
            .coverage
            .shape_cube_coverage
            .map(|coverage| coverage.covered_leaf_assignments),
        Some(LeafKind::ALL_WITH_VAR1.len().pow(2))
    );
    Ok(())
}

#[test]
#[ignore = "regenerates CNFs from the two-leaf prefix cube manifest and replays proof artifacts"]
fn k9_shape10_two_leaf_prefix_cube_replay_verifier() -> Result<()> {
    let out_dir = repo_root().join(PROP_PREFIX2_OUT_DIR);
    let summary = replay_k11_sub_manifest_dir(&out_dir)?;
    assert_eq!(summary.coverage.status, CoverageStatus::PartialCubes);
    assert_eq!(
        summary
            .coverage
            .shape_cube_coverage
            .map(|coverage| coverage.covered_leaf_assignments),
        Some(LeafKind::ALL_WITH_VAR1.len().pow(3))
    );
    Ok(())
}

#[test]
#[ignore = "regenerates CNFs from the propagation-aware control manifest and replays proof artifacts"]
fn k9_shape1_wrong_side_completion_cube_replay_verifier() -> Result<()> {
    let out_dir = repo_root().join(PROP_CONTROL_OUT_DIR);
    let summary = replay_k11_sub_manifest_dir(&out_dir)?;
    assert_eq!(summary.coverage.status, CoverageStatus::PartialCubes);
    Ok(())
}

#[test]
#[ignore = "emits proof artifacts for one true K=9 all-but-one prefix cube"]
fn k9_shape10_four_leaf_prefix_cube_smoke() -> Result<()> {
    run_shape10_prefix_cube_smoke(
        PROP_PREFIX_OUT_DIR,
        &[(0, 0), (1, 0), (2, 1), (3, 0)],
        "leaf4_free",
        "k9_shape10_four_leaf_prefix_cube_smoke",
        "K=9 shape 10 true all-but-one prefix cube: leaves 0..3 pinned to known Ln(Var0) side, leaf 4 free",
    )
}

#[test]
#[ignore = "emits proof artifacts for one K=9 three-leaf prefix cube"]
fn k9_shape10_three_leaf_prefix_cube_smoke() -> Result<()> {
    run_shape10_prefix_cube_smoke(
        PROP_PREFIX3_OUT_DIR,
        &[(0, 0), (1, 0), (2, 1)],
        "leaf3_leaf4_free",
        "k9_shape10_three_leaf_prefix_cube_smoke",
        "K=9 shape 10 three-leaf prefix cube: leaves 0..2 pinned to known Ln(Var0) side, leaves 3..4 free",
    )
}

#[test]
#[ignore = "emits proof artifacts for one K=9 two-leaf prefix cube"]
fn k9_shape10_two_leaf_prefix_cube_smoke() -> Result<()> {
    run_shape10_prefix_cube_smoke(
        PROP_PREFIX2_OUT_DIR,
        &[(0, 0), (1, 0)],
        "leaf2_leaf3_leaf4_free",
        "k9_shape10_two_leaf_prefix_cube_smoke",
        "K=9 shape 10 two-leaf prefix cube: leaves 0..1 pinned to known Ln(Var0) side, leaves 2..4 free",
    )
}

#[test]
#[ignore = "probes whether native CaDiCaL LRAT is accepted by nixpkgs lrat-check"]
fn k9_shape10_two_leaf_prefix_direct_lrat_checker_probe() -> Result<()> {
    let out_dir = repo_root().join(DIRECT_LRAT_OUT_DIR);
    fs::create_dir_all(&out_dir).context("creating direct LRAT proof output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 10;
    let leaf_pins = vec![(0, 0), (1, 0)];
    let label = "k09_shape_10_ln_left_leaf2_leaf3_leaf4_free_direct_lrat";
    let (mut instance, choice) = encode_exact_synthesis(internal, target_sub_hash());
    apply_exact_pins(
        &mut instance,
        &choice,
        ExactPins::shape_leaves(shape_id, leaf_pins.clone()),
    )?;
    let (record, lrat_check_success, lrat_check_stdout, lrat_check_stderr) =
        solve_unsat_with_direct_lrat_probe(
            instance,
            internal,
            Some(shape_id),
            leaf_pins,
            label,
            &out_dir,
        )?;

    let summary = json!({
        "schema": 1,
        "run_label": "k9_shape10_two_leaf_prefix_direct_lrat_checker_probe",
        "target": "Sub(Var0, Var1)",
        "target_hash": target_sub_hash(),
        "coverage": {
            "internal": internal,
            "shape_id": shape_id,
            "covered_leaf_assignments": LeafKind::ALL_WITH_VAR1.len().pow(3),
            "parent_leaf_assignments": LeafKind::ALL_WITH_VAR1.len().pow((internal + 1) as u32),
            "leaf_pins": record.leaf_pins,
        },
        "checker": {
            "proof_format": "CaDiCaL native LRAT ASCII",
            "lrat_check": "lrat-check",
            "hash": "sha256sum",
            "lrat_check_success": lrat_check_success,
            "lrat_check_stdout": lrat_check_stdout,
            "lrat_check_stderr": lrat_check_stderr,
        },
        "variants": proof_variant_summary(std::slice::from_ref(&record)),
        "record": proof_record_json(&record),
    });
    let text = serde_json::to_string_pretty(&summary).context("serializing direct LRAT summary")?;
    fs::write(out_dir.join("summary.json"), format!("{text}\n"))
        .context("writing direct LRAT summary")?;

    eprintln!(
        "wrote direct LRAT probe, LRAT bytes={}, lrat_check_success={}, lrat_check_us={}, summary={}",
        record.lrat_bytes,
        lrat_check_success,
        record.lrat_check_us,
        out_dir.join("summary.json").display()
    );

    Ok(())
}

#[test]
#[ignore = "records whether external nixpkgs CaDiCaL 3.0 LRAT is accepted by nixpkgs lrat-check"]
fn k9_shape10_two_leaf_prefix_nixpkgs_cadical_lrat_probe() -> Result<()> {
    let out_dir = repo_root().join(EXTERNAL_CADICAL_LRAT_OUT_DIR);
    fs::create_dir_all(&out_dir).context("creating nixpkgs CaDiCaL proof output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 10;
    let leaf_pins = vec![(0, 0), (1, 0)];
    let label = "k09_shape_10_ln_left_leaf2_leaf3_leaf4_free_nixpkgs_cadical_lrat";
    let (mut instance, choice) = encode_exact_synthesis(internal, target_sub_hash());
    apply_exact_pins(
        &mut instance,
        &choice,
        ExactPins::shape_leaves(shape_id, leaf_pins.clone()),
    )?;
    let (
        record,
        cadical_status,
        cadical_stdout,
        cadical_stderr,
        lrat_check_success,
        lrat_check_stdout,
        lrat_check_stderr,
    ) = solve_unsat_with_external_cadical_lrat_probe(
        instance,
        internal,
        Some(shape_id),
        leaf_pins,
        label,
        &out_dir,
    )?;

    let summary = json!({
        "schema": 1,
        "run_label": "k9_shape10_two_leaf_prefix_nixpkgs_cadical_lrat_probe",
        "target": "Sub(Var0, Var1)",
        "target_hash": target_sub_hash(),
        "coverage": {
            "internal": internal,
            "shape_id": shape_id,
            "covered_leaf_assignments": LeafKind::ALL_WITH_VAR1.len().pow(3),
            "parent_leaf_assignments": LeafKind::ALL_WITH_VAR1.len().pow((internal + 1) as u32),
            "leaf_pins": record.leaf_pins,
        },
        "checker": {
            "proof_format": "nixpkgs CaDiCaL 3.0 ASCII LRAT",
            "cadical": "cadical -q --lrat --externallrat=true --no-binary",
            "cadical_expected_unsat_status": 20,
            "cadical_status": cadical_status,
            "cadical_stdout": cadical_stdout,
            "cadical_stderr": cadical_stderr,
            "lrat_check": "lrat-check",
            "hash": "sha256sum",
            "lrat_check_success": lrat_check_success,
            "lrat_check_stdout": lrat_check_stdout,
            "lrat_check_stderr": lrat_check_stderr,
        },
        "variants": proof_variant_summary(std::slice::from_ref(&record)),
        "record": proof_record_json(&record),
    });
    let text =
        serde_json::to_string_pretty(&summary).context("serializing nixpkgs CaDiCaL summary")?;
    fs::write(out_dir.join("summary.json"), format!("{text}\n"))
        .context("writing nixpkgs CaDiCaL summary")?;

    eprintln!(
        "wrote nixpkgs CaDiCaL LRAT probe, LRAT bytes={}, lrat_check_success={}, lrat_check_us={}, summary={}",
        record.lrat_bytes,
        lrat_check_success,
        record.lrat_check_us,
        out_dir.join("summary.json").display()
    );

    Ok(())
}

#[test]
#[ignore = "compares external nixpkgs CaDiCaL and Kissat DRAT proofs on one real prefix CNF"]
fn k9_shape10_two_leaf_prefix_external_drat_solver_compare() -> Result<()> {
    let out_dir = repo_root().join(EXTERNAL_DRAT_COMPARE_OUT_DIR);
    fs::create_dir_all(&out_dir).context("creating external DRAT comparison output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 10;
    let leaf_pins = vec![(0, 0), (1, 0)];
    let (mut instance, choice) = encode_exact_synthesis(internal, target_sub_hash());
    apply_exact_pins(
        &mut instance,
        &choice,
        ExactPins::shape_leaves(shape_id, leaf_pins.clone()),
    )?;

    let records = solve_unsat_with_external_drat_solver_compare(
        instance,
        internal,
        Some(shape_id),
        leaf_pins,
        "k09_shape_10_ln_left_leaf2_leaf3_leaf4_free",
        &out_dir,
    )?;
    write_summary(
        &out_dir,
        "k9_shape10_two_leaf_prefix_external_drat_solver_compare",
        &records,
        json!({
            "coverage": "K=9 shape 10 two-leaf prefix cube, external solver comparison only",
            "target": "Sub(Var0, Var1)",
            "target_hash": target_sub_hash(),
            "note": "All rows share the same CNF and are checked through drat-trim -i -L plus lrat-check.",
        }),
    )?;

    eprintln!(
        "wrote {} external DRAT comparison records, summary={}",
        records.len(),
        out_dir.join("summary.json").display()
    );

    Ok(())
}

#[test]
#[ignore = "compares frat-rs DRAT->FRAT->LRAT elaboration on one real prefix CNF"]
fn k9_shape10_two_leaf_prefix_external_frat_rs_compare() -> Result<()> {
    let out_dir = repo_root().join(EXTERNAL_FRAT_RS_COMPARE_OUT_DIR);
    fs::create_dir_all(&out_dir)
        .context("creating external frat-rs comparison output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 10;
    let leaf_pins = vec![(0, 0), (1, 0)];
    let (mut instance, choice) = encode_exact_synthesis(internal, target_sub_hash());
    apply_exact_pins(
        &mut instance,
        &choice,
        ExactPins::shape_leaves(shape_id, leaf_pins.clone()),
    )?;

    let records = solve_unsat_with_external_frat_rs_compare(
        instance,
        internal,
        Some(shape_id),
        leaf_pins,
        "k09_shape_10_ln_left_leaf2_leaf3_leaf4_free",
        &out_dir,
    )?;
    write_frat_rs_summary(
        &out_dir,
        "k9_shape10_two_leaf_prefix_external_frat_rs_compare",
        &records,
        json!({
            "coverage": "K=9 shape 10 two-leaf prefix cube, external solver DRAT elaborated through frat-rs",
            "target": "Sub(Var0, Var1)",
            "target_hash": target_sub_hash(),
            "note": "All rows share the same CNF and are checked through frat-rs from-drat, frat-rs elab, frat-rs lratchk, lrat-check, and cake_lpr.",
        }),
    )?;

    eprintln!(
        "wrote {} external frat-rs comparison records, summary={}",
        records.len(),
        out_dir.join("summary.json").display()
    );

    Ok(())
}

#[test]
#[ignore = "compares GRAT checking on one real prefix CNF"]
fn k9_shape10_two_leaf_prefix_external_grat_compare() -> Result<()> {
    let out_dir = repo_root().join(EXTERNAL_GRAT_COMPARE_OUT_DIR);
    fs::create_dir_all(&out_dir).context("creating external GRAT comparison output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 10;
    let leaf_pins = vec![(0, 0), (1, 0)];
    let (mut instance, choice) = encode_exact_synthesis(internal, target_sub_hash());
    apply_exact_pins(
        &mut instance,
        &choice,
        ExactPins::shape_leaves(shape_id, leaf_pins.clone()),
    )?;

    let records = solve_unsat_with_external_grat_compare(
        instance,
        internal,
        Some(shape_id),
        leaf_pins,
        "k09_shape_10_ln_left_leaf2_leaf3_leaf4_free",
        &out_dir,
    )?;
    write_grat_summary(
        &out_dir,
        "k9_shape10_two_leaf_prefix_external_grat_compare",
        &records,
        json!({
            "coverage": "K=9 shape 10 two-leaf prefix cube, external solver DRAT checked through GRAT",
            "target": "Sub(Var0, Var1)",
            "target_hash": target_sub_hash(),
            "note": "All rows share the same CNF and are checked through gratgen -b plus gratchk unsat.",
        }),
    )?;

    eprintln!(
        "wrote {} external GRAT comparison records, summary={}",
        records.len(),
        out_dir.join("summary.json").display()
    );

    Ok(())
}

#[test]
#[ignore = "probes native CryptoMiniSat FRAT output on one real prefix CNF"]
fn k9_shape10_two_leaf_prefix_cryptominisat_native_frat_probe() -> Result<()> {
    let out_dir = repo_root().join(CRYPTOMINISAT_FRAT_OUT_DIR);
    fs::create_dir_all(&out_dir).context("creating CryptoMiniSat FRAT output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 10;
    let leaf_pins = vec![(0, 0), (1, 0)];
    let (mut instance, choice) = encode_exact_synthesis(internal, target_sub_hash());
    apply_exact_pins(
        &mut instance,
        &choice,
        ExactPins::shape_leaves(shape_id, leaf_pins.clone()),
    )?;

    let record = solve_unsat_with_cryptominisat_native_frat(
        instance,
        internal,
        Some(shape_id),
        leaf_pins,
        "k09_shape_10_ln_left_leaf2_leaf3_leaf4_free_cryptominisat_native_frat",
        &out_dir,
    )?;
    write_frat_rs_summary(
        &out_dir,
        "k9_shape10_two_leaf_prefix_cryptominisat_native_frat_probe",
        std::slice::from_ref(&record),
        json!({
            "coverage": "K=9 shape 10 two-leaf prefix cube, native CryptoMiniSat FRAT output",
            "target": "Sub(Var0, Var1)",
            "target_hash": target_sub_hash(),
            "note": "CryptoMiniSat writes native FRAT directly; LRAT is emitted by frat-rs elab and checked with frat-rs lratchk, lrat-check, and cake_lpr.",
        }),
    )?;

    eprintln!(
        "wrote CryptoMiniSat native FRAT probe, summary={}",
        out_dir.join("summary.json").display()
    );

    Ok(())
}

#[test]
#[ignore = "emits proof artifacts for a small K=9 shape/leaf cube split measurement"]
fn k9_shape0_leaf0_cube_split_binary_drat_smoke() -> Result<()> {
    let out_dir = repo_root().join(CUBE_OUT_DIR);
    fs::create_dir_all(&out_dir).context("creating cube proof output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 0;
    let leaf_pos = 0;
    let alphabet_count = LeafKind::ALL_WITH_VAR1.len();
    let mut results: Vec<Result<ProofRecord>> = (0..alphabet_count)
        .into_par_iter()
        .map(|leaf_idx| {
            let label = format!("k09_shape_{shape_id:02}_leaf{leaf_pos}_{leaf_idx}");
            run_shape_leaf_shard_unsat_proof(
                internal, shape_id, leaf_pos, leaf_idx, &label, &out_dir,
            )
        })
        .collect();

    let mut records = Vec::new();
    for result in results.drain(..) {
        records.push(result?);
    }
    records.sort_by(|a, b| a.leaf_choice.cmp(&b.leaf_choice));

    let comparison = cube_split_comparison(&records)?;
    write_manifest(&out_dir, &records)?;
    write_summary(
        &out_dir,
        "k9_shape0_leaf0_cube_split_binary_drat_smoke",
        &records,
        comparison,
    )?;

    eprintln!(
        "wrote {} cube proof records, manifest={}",
        records.len(),
        out_dir.join("manifest.tsv").display()
    );

    Ok(())
}

#[test]
#[ignore = "emits complete four-row leaf-split proof artifacts for K=9 shape 10"]
fn k9_shape10_single_leaf_cube_splits_smoke() -> Result<()> {
    let out_dir = repo_root().join(SHAPE10_LEAF_SPLITS_OUT_DIR);
    fs::create_dir_all(&out_dir).context("creating shape-10 leaf-split output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 10;
    let alphabet_count = LeafKind::ALL_WITH_VAR1.len();
    let mut leaf_summaries = Vec::new();

    for leaf_pos in 0..=internal {
        let leaf_dir = out_dir.join(format!("leaf{leaf_pos}"));
        fs::create_dir_all(&leaf_dir).with_context(|| {
            format!(
                "creating leaf-split output directory {}",
                leaf_dir.display()
            )
        })?;
        let mut results: Vec<Result<ProofRecord>> = (0..alphabet_count)
            .into_par_iter()
            .map(|leaf_idx| {
                let label = format!("k09_shape_{shape_id:02}_leaf{leaf_pos}_{leaf_idx}");
                run_shape_leaf_shard_unsat_proof(
                    internal, shape_id, leaf_pos, leaf_idx, &label, &leaf_dir,
                )
            })
            .collect();

        let mut records = Vec::new();
        for result in results.drain(..) {
            records.push(result?);
        }
        records.sort_by(|a, b| a.leaf_choice.cmp(&b.leaf_choice));

        let run_label = format!("k9_shape10_leaf{leaf_pos}_cube_split_binary_drat_smoke");
        let coverage_label =
            format!("K=9 shape 10 split into four cubes by leaf position {leaf_pos}");
        let comparison = cube_split_comparison_for(
            &records,
            &coverage_label,
            shape_id,
            CubeCoverage {
                scope: "full shape shard",
                covers_baseline_shape_shard: true,
                split_variables: &["shape_id", "one_leaf"],
                covered_leaf_assignments: alphabet_count.pow((internal + 1) as u32),
                parent_leaf_assignments: alphabet_count.pow((internal + 1) as u32),
            },
        )?;
        write_manifest(&leaf_dir, &records)?;
        write_summary(&leaf_dir, &run_label, &records, comparison)?;
        leaf_summaries.push(json!({
            "leaf_pos": leaf_pos,
            "summary_path": repo_relative_string(&leaf_dir.join("summary.json")),
            "manifest_path": repo_relative_string(&leaf_dir.join("manifest.tsv")),
            "proof_bytes": records.iter().map(|record| record.proof_bytes).sum::<u64>(),
            "lrat_bytes": records.iter().map(|record| record.lrat_bytes).sum::<u64>(),
            "solve_us": records.iter().map(|record| record.solve_us).sum::<u128>(),
            "proof_check_us": records.iter().map(|record| record.proof_check_us).sum::<u128>(),
            "lrat_check_us": records.iter().map(|record| record.lrat_check_us).sum::<u128>(),
            "max_proof_check_us": records.iter().map(|record| record.proof_check_us).max().unwrap_or(0),
            "max_lrat_bytes": records.iter().map(|record| record.lrat_bytes).max().unwrap_or(0),
            "max_proof_bytes": records.iter().map(|record| record.proof_bytes).max().unwrap_or(0),
        }));
    }

    let summary = json!({
        "schema": 1,
        "run_label": "k9_shape10_single_leaf_cube_splits_smoke",
        "target": "Sub(Var0, Var1)",
        "target_hash": target_sub_hash(),
        "coverage": "five alternative complete shape-10 covers, one four-row cover per leaf position",
        "leaf_summaries": leaf_summaries,
    });
    let text = serde_json::to_string_pretty(&summary)
        .context("serializing shape-10 leaf-split summary")?;
    fs::write(out_dir.join("summary.json"), format!("{text}\n"))
        .context("writing shape-10 leaf-split summary")?;

    eprintln!(
        "wrote shape-10 single-leaf split summaries under {}",
        out_dir.display()
    );

    Ok(())
}

#[test]
#[ignore = "emits a complete adaptive first-mismatch prefix cover for K=9 shape 10"]
fn k9_shape10_adaptive_prefix_cover_smoke() -> Result<()> {
    let out_dir = repo_root().join(SHAPE10_ADAPTIVE_PREFIX_OUT_DIR);
    fs::create_dir_all(&out_dir).context("creating shape-10 adaptive-prefix output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 10;
    let fixed_prefix = [(0, 0), (1, 0), (2, 1), (3, 0)];
    let cubes = first_mismatch_prefix_cover(&fixed_prefix, LeafKind::ALL_WITH_VAR1.len());

    let mut results: Vec<Result<ProofRecord>> = cubes
        .into_par_iter()
        .map(|leaf_pins| {
            let label = format!(
                "k09_shape_{shape_id:02}_adaptive_{}",
                format_leaf_pins(&leaf_pins).replace([':', ','], "_")
            );
            run_shape_multi_leaf_shard_unsat_proof(internal, shape_id, leaf_pins, &label, &out_dir)
        })
        .collect();

    let mut records = Vec::new();
    for result in results.drain(..) {
        records.push(result?);
    }
    records.sort_by(|a, b| a.leaf_pins.cmp(&b.leaf_pins));

    let comparison = cube_split_comparison_for(
        &records,
        "K=9 shape 10 adaptive first-mismatch cover around the known Ln(Var0)-side prefix",
        shape_id,
        CubeCoverage {
            scope: "full shape shard",
            covers_baseline_shape_shard: true,
            split_variables: &["shape_id", "first_mismatch_prefix"],
            covered_leaf_assignments: LeafKind::ALL_WITH_VAR1.len().pow((internal + 1) as u32),
            parent_leaf_assignments: LeafKind::ALL_WITH_VAR1.len().pow((internal + 1) as u32),
        },
    )?;
    write_manifest(&out_dir, &records)?;
    write_summary(
        &out_dir,
        "k9_shape10_adaptive_prefix_cover_smoke",
        &records,
        comparison,
    )?;

    eprintln!(
        "wrote {} adaptive-prefix proof records, manifest={}",
        records.len(),
        out_dir.join("manifest.tsv").display()
    );

    Ok(())
}

#[test]
#[ignore = "emits proof artifacts for K=9 all-but-one propagation-aware completion cubes"]
fn k9_shape10_all_but_one_completion_cube_smoke() -> Result<()> {
    let out_dir = repo_root().join(PROP_CUBE_OUT_DIR);
    fs::create_dir_all(&out_dir)
        .context("creating propagation-aware cube proof output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 10;
    let fixed_prefix = [(0, 0), (1, 0), (2, 1), (3, 0)];
    let alphabet_count = LeafKind::ALL_WITH_VAR1.len();
    let mut results: Vec<Result<ProofRecord>> = (0..alphabet_count)
        .into_par_iter()
        .map(|leaf4| {
            let mut leaf_pins = fixed_prefix.to_vec();
            leaf_pins.push((4, leaf4));
            let label = format!("k09_shape_{shape_id:02}_ln_left_leaf4_{leaf4}");
            run_shape_multi_leaf_shard_unsat_proof(internal, shape_id, leaf_pins, &label, &out_dir)
        })
        .collect();

    let mut records = Vec::new();
    for result in results.drain(..) {
        records.push(result?);
    }
    records.sort_by(|a, b| a.leaf_pins.cmp(&b.leaf_pins));

    let comparison = cube_split_comparison_for(
        &records,
        "K=9 shape 10 all-but-one completion cubes: leaves 0..3 pinned to known Ln(Var0) side, leaf 4 enumerated",
        shape_id,
        CubeCoverage {
            scope: "partial shape shard subspace",
            covers_baseline_shape_shard: false,
            split_variables: &["shape_id", "leaf0", "leaf1", "leaf2", "leaf3", "leaf4"],
            covered_leaf_assignments: records.len(),
            parent_leaf_assignments: LeafKind::ALL_WITH_VAR1.len().pow((internal + 1) as u32),
        },
    )?;
    write_manifest(&out_dir, &records)?;
    write_summary(
        &out_dir,
        "k9_shape10_all_but_one_completion_cube_smoke",
        &records,
        comparison,
    )?;

    eprintln!(
        "wrote {} propagation-aware cube proof records, manifest={}",
        records.len(),
        out_dir.join("manifest.tsv").display()
    );

    Ok(())
}

#[test]
#[ignore = "emits proof artifacts for a K=9 all-but-one completion-cube control"]
fn k9_shape1_wrong_side_completion_cube_smoke() -> Result<()> {
    let out_dir = repo_root().join(PROP_CONTROL_OUT_DIR);
    fs::create_dir_all(&out_dir)
        .context("creating propagation-aware control proof output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 1;
    let fixed_suffix = [(1, 0), (2, 0), (3, 1), (4, 0)];
    let alphabet_count = LeafKind::ALL_WITH_VAR1.len();
    let mut results: Vec<Result<ProofRecord>> = (0..alphabet_count)
        .into_par_iter()
        .map(|leaf0| {
            let mut leaf_pins = vec![(0, leaf0)];
            leaf_pins.extend(fixed_suffix);
            let label = format!("k09_shape_{shape_id:02}_wrong_side_leaf0_{leaf0}");
            run_shape_multi_leaf_shard_unsat_proof(internal, shape_id, leaf_pins, &label, &out_dir)
        })
        .collect();

    let mut records = Vec::new();
    for result in results.drain(..) {
        records.push(result?);
    }
    records.sort_by(|a, b| a.leaf_pins.cmp(&b.leaf_pins));

    let comparison = cube_split_comparison_for(
        &records,
        "K=9 shape 1 all-but-one completion control: Ln-like suffix pinned on the wrong side, leaf 0 enumerated",
        shape_id,
        CubeCoverage {
            scope: "partial shape shard subspace",
            covers_baseline_shape_shard: false,
            split_variables: &["shape_id", "leaf0", "leaf1", "leaf2", "leaf3", "leaf4"],
            covered_leaf_assignments: records.len(),
            parent_leaf_assignments: LeafKind::ALL_WITH_VAR1.len().pow((internal + 1) as u32),
        },
    )?;
    write_manifest(&out_dir, &records)?;
    write_summary(
        &out_dir,
        "k9_shape1_wrong_side_completion_cube_smoke",
        &records,
        comparison,
    )?;

    eprintln!(
        "wrote {} propagation-aware control proof records, manifest={}",
        records.len(),
        out_dir.join("manifest.tsv").display()
    );

    Ok(())
}

fn repo_root() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|path| path.parent())
        .expect("sat-explore lives under crates/ in the workspace")
        .to_path_buf()
}

fn sub_var0_var1() -> Canon {
    Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1))
}

fn assert_reference_and_solver_witness_canonicalize(target: &Canon) -> Result<()> {
    let reference = build_k11_canon(reference_sub_shape_id(), reference_sub_leaves());
    assert_eq!(
        &reference, target,
        "checked-in K=11 reference tree must canonicalize to Sub(Var0, Var1)"
    );

    let solution = solve_k11_synthesis(target_sub_hash())?
        .context("K=11 SAT witness solver returned UNSAT for the sub target")?;
    let solved = build_k11_canon(solution.shape_id, solution.leaves);
    assert_eq!(
        &solved, target,
        "K=11 SAT witness must post-check to the exact canonical target"
    );
    Ok(())
}

fn run_shape10_prefix_cube_smoke(
    out_dir: &str,
    fixed_prefix: &[(usize, usize)],
    suffix_label: &str,
    run_label: &str,
    coverage_label: &str,
) -> Result<()> {
    let out_dir = repo_root().join(out_dir);
    fs::create_dir_all(&out_dir).context("creating prefix-cube proof output directory")?;

    let target = sub_var0_var1();
    assert_eq!(target.hash(), target_sub_hash());
    assert_no_exact_candidate_or_hash_collision(4, &target)?;

    let internal = 4;
    let shape_id = 10;
    let label = format!("k09_shape_{shape_id:02}_ln_left_{suffix_label}");
    let record = run_shape_multi_leaf_shard_unsat_proof(
        internal,
        shape_id,
        fixed_prefix.to_vec(),
        &label,
        &out_dir,
    )?;
    let records = vec![record];

    let free_leaf_count = internal + 1 - fixed_prefix.len();
    let covered_leaf_assignments = LeafKind::ALL_WITH_VAR1.len().pow(free_leaf_count as u32);
    let split_variables = fixed_prefix
        .iter()
        .map(|(leaf_pos, _)| match leaf_pos {
            0 => "leaf0",
            1 => "leaf1",
            2 => "leaf2",
            3 => "leaf3",
            4 => "leaf4",
            _ => unreachable!("leaf positions are validated before proof generation"),
        })
        .collect::<Vec<_>>();
    let mut split_variables = vec!["shape_id"]
        .into_iter()
        .chain(split_variables)
        .collect::<Vec<_>>();

    let comparison = cube_split_comparison_for(
        &records,
        coverage_label,
        shape_id,
        CubeCoverage {
            scope: "partial shape shard prefix cube",
            covers_baseline_shape_shard: false,
            split_variables: &split_variables,
            covered_leaf_assignments,
            parent_leaf_assignments: LeafKind::ALL_WITH_VAR1.len().pow((internal + 1) as u32),
        },
    )?;
    write_manifest(&out_dir, &records)?;
    write_summary(&out_dir, run_label, &records, comparison)?;

    eprintln!(
        "wrote prefix proof record covering {} assignments, manifest={}",
        covered_leaf_assignments,
        out_dir.join("manifest.tsv").display()
    );

    split_variables.clear();
    Ok(())
}

fn run_unsharded_unsat_proof(internal: usize, label: &str, out_dir: &Path) -> Result<ProofRecord> {
    let (instance, _choice) = encode_exact_synthesis(internal, target_sub_hash());
    solve_unsat_with_proof(
        instance,
        internal,
        None,
        Vec::new(),
        label,
        out_dir,
        TRUSTED_ENCODING_VARIANT,
    )
}

fn run_shape_shard_unsat_proof(
    internal: usize,
    shape_id: usize,
    label: &str,
    out_dir: &Path,
) -> Result<ProofRecord> {
    let (mut instance, choice) = encode_exact_synthesis(internal, target_sub_hash());
    apply_exact_pins(&mut instance, &choice, ExactPins::shape(shape_id))?;
    solve_unsat_with_proof(
        instance,
        internal,
        Some(shape_id),
        Vec::new(),
        label,
        out_dir,
        TRUSTED_ENCODING_VARIANT,
    )
}

fn run_shape_leaf_shard_unsat_proof(
    internal: usize,
    shape_id: usize,
    leaf_pos: usize,
    leaf_choice: usize,
    label: &str,
    out_dir: &Path,
) -> Result<ProofRecord> {
    let (mut instance, choice) = encode_exact_synthesis(internal, target_sub_hash());
    let leaf_pins = vec![(leaf_pos, leaf_choice)];
    apply_exact_pins(
        &mut instance,
        &choice,
        ExactPins::shape_leaf(shape_id, leaf_pos, leaf_choice),
    )?;
    solve_unsat_with_proof(
        instance,
        internal,
        Some(shape_id),
        leaf_pins,
        label,
        out_dir,
        TRUSTED_ENCODING_VARIANT,
    )
}

fn run_shape_multi_leaf_shard_unsat_proof(
    internal: usize,
    shape_id: usize,
    leaf_pins: Vec<(usize, usize)>,
    label: &str,
    out_dir: &Path,
) -> Result<ProofRecord> {
    let (mut instance, choice) = encode_exact_synthesis(internal, target_sub_hash());
    apply_exact_pins(
        &mut instance,
        &choice,
        ExactPins::shape_leaves(shape_id, leaf_pins.clone()),
    )?;
    solve_unsat_with_proof(
        instance,
        internal,
        Some(shape_id),
        leaf_pins,
        label,
        out_dir,
        TRUSTED_ENCODING_VARIANT,
    )
}

fn run_blocking_unsharded_unsat_proof(
    internal: usize,
    label: &str,
    out_dir: &Path,
) -> Result<ProofRecord> {
    let (instance, _choice) = encode_exact_synthesis_with_encoding(
        internal,
        target_sub_hash(),
        ExactPins::none(),
        BLOCKING_ENCODING_VARIANT,
    )?;
    solve_unsat_with_proof(
        instance,
        internal,
        None,
        Vec::new(),
        label,
        out_dir,
        BLOCKING_ENCODING_VARIANT,
    )
}

fn run_blocking_shape_shard_unsat_proof(
    internal: usize,
    shape_id: usize,
    label: &str,
    out_dir: &Path,
) -> Result<ProofRecord> {
    let (instance, _choice) = encode_exact_synthesis_with_encoding(
        internal,
        target_sub_hash(),
        ExactPins::shape(shape_id),
        BLOCKING_ENCODING_VARIANT,
    )?;
    solve_unsat_with_proof(
        instance,
        internal,
        Some(shape_id),
        Vec::new(),
        label,
        out_dir,
        BLOCKING_ENCODING_VARIANT,
    )
}

fn first_mismatch_prefix_cover(
    fixed_prefix: &[(usize, usize)],
    alphabet_count: usize,
) -> Vec<Vec<(usize, usize)>> {
    let mut cubes = Vec::new();
    let mut matched_prefix = Vec::new();
    for &(leaf_pos, desired_choice) in fixed_prefix {
        for leaf_choice in 0..alphabet_count {
            if leaf_choice == desired_choice {
                continue;
            }
            let mut cube = matched_prefix.clone();
            cube.push((leaf_pos, leaf_choice));
            cubes.push(cube);
        }
        matched_prefix.push((leaf_pos, desired_choice));
    }
    cubes.push(matched_prefix);
    cubes
}

fn solve_unsat_with_proof(
    instance: SatInstance<BasicVarManager>,
    internal: usize,
    shape_id: Option<usize>,
    leaf_pins: Vec<(usize, usize)>,
    label: &str,
    out_dir: &Path,
    encoding_variant: &'static str,
) -> Result<ProofRecord> {
    let (cnf, vm) = instance.into_cnf();
    let n_vars = vm.n_used();
    let n_clauses = cnf.len();

    let proof_path = out_dir.join(format!("{label}.bdrat"));
    let cnf_path = out_dir.join(format!("{label}.cnf"));
    let lrat_path = out_dir.join(format!("{label}.lrat"));
    if proof_path.exists() {
        fs::remove_file(&proof_path)
            .with_context(|| format!("removing stale proof {}", proof_path.display()))?;
    }
    if cnf_path.exists() {
        fs::remove_file(&cnf_path)
            .with_context(|| format!("removing stale CNF {}", cnf_path.display()))?;
    }
    if lrat_path.exists() {
        fs::remove_file(&lrat_path)
            .with_context(|| format!("removing stale LRAT {}", lrat_path.display()))?;
    }
    cnf.write_dimacs_path(&cnf_path, n_vars)
        .with_context(|| format!("writing DIMACS CNF {}", cnf_path.display()))?;
    let cnf_sha256 = sha256_file(&cnf_path)?;

    let mut solver = CaDiCaL::default();
    solver
        .trace_proof(&proof_path, ProofFormat::Drat { binary: true })
        .with_context(|| format!("attaching proof tracer for {label}"))?;
    solver
        .add_cnf(cnf)
        .with_context(|| format!("adding CNF to solver for {label}"))?;

    let solve_start = Instant::now();
    let result = solver.solve().with_context(|| format!("solving {label}"))?;
    let solve_us = solve_start.elapsed().as_micros();
    drop(solver);

    match result {
        SolverResult::Unsat => {}
        SolverResult::Sat => bail!("{label}: expected UNSAT, solver returned SAT"),
        SolverResult::Interrupted => bail!("{label}: solver returned Interrupted"),
    }

    let check_start = Instant::now();
    let proof_bytes = fs::metadata(&proof_path)
        .with_context(|| format!("reading proof metadata for {}", proof_path.display()))?
        .len();
    if proof_bytes == 0 {
        bail!("{label}: CaDiCaL wrote an empty proof file");
    }
    let proof_sha256 = sha256_file(&proof_path)?;
    check_binary_drat_with_drat_trim(label, &cnf_path, &proof_path, &lrat_path)?;
    let proof_check_us = check_start.elapsed().as_micros();
    let lrat_emit_us = proof_check_us;
    let lrat_bytes = fs::metadata(&lrat_path)
        .with_context(|| format!("reading LRAT metadata for {}", lrat_path.display()))?
        .len();
    if lrat_bytes == 0 {
        bail!("{label}: drat-trim wrote an empty LRAT file");
    }
    let lrat_sha256 = sha256_file(&lrat_path)?;
    let lrat_check_start = Instant::now();
    replay_lrat_with_lrat_check(label, &cnf_path, &lrat_path)?;
    let lrat_check_us = lrat_check_start.elapsed().as_micros();
    fs::remove_file(&cnf_path)
        .with_context(|| format!("removing checked CNF {}", cnf_path.display()))?;

    let single_leaf_pin = if leaf_pins.len() == 1 {
        Some(leaf_pins[0])
    } else {
        None
    };

    Ok(ProofRecord {
        label: label.to_owned(),
        k: 2 * internal + 1,
        internal,
        shape_id,
        shape_count: CATALAN[internal],
        leaf_pos: single_leaf_pin.map(|(pos, _)| pos),
        leaf_choice: single_leaf_pin.map(|(_, choice)| choice),
        leaf_pins,
        encoding_variant,
        n_vars,
        n_clauses,
        cnf_sha256,
        proof_bytes,
        proof_sha256,
        solve_us,
        proof_check_us,
        proof_check: TRUSTED_PROOF_CHECKER_VARIANT.to_owned(),
        solver_variant: TRUSTED_SOLVER_VARIANT,
        proof_variant: TRUSTED_PROOF_VARIANT,
        proof_checker_variant: TRUSTED_PROOF_CHECKER_VARIANT,
        replay_checker_variant: TRUSTED_REPLAY_CHECKER_VARIANT,
        lrat_checker_variant: TRUSTED_LRAT_CHECKER_VARIANT,
        lrat_bytes,
        lrat_sha256,
        lrat_emit_us,
        lrat_check_us,
        proof_path,
        lrat_path,
    })
}

fn solve_unsat_with_direct_lrat_probe(
    instance: SatInstance<BasicVarManager>,
    internal: usize,
    shape_id: Option<usize>,
    leaf_pins: Vec<(usize, usize)>,
    label: &str,
    out_dir: &Path,
) -> Result<(ProofRecord, bool, String, String)> {
    let (cnf, vm) = instance.into_cnf();
    let n_vars = vm.n_used();
    let n_clauses = cnf.len();

    let cnf_path = out_dir.join(format!("{label}.cnf"));
    let lrat_path = out_dir.join(format!("{label}.native.lrat"));
    if cnf_path.exists() {
        fs::remove_file(&cnf_path)
            .with_context(|| format!("removing stale CNF {}", cnf_path.display()))?;
    }
    if lrat_path.exists() {
        fs::remove_file(&lrat_path)
            .with_context(|| format!("removing stale LRAT {}", lrat_path.display()))?;
    }
    cnf.write_dimacs_path(&cnf_path, n_vars)
        .with_context(|| format!("writing DIMACS CNF {}", cnf_path.display()))?;
    let cnf_sha256 = sha256_file(&cnf_path)?;

    let mut solver = CaDiCaL::default();
    solver
        .trace_proof(&lrat_path, ProofFormat::Lrat { binary: false })
        .with_context(|| format!("attaching native LRAT tracer for {label}"))?;
    solver
        .add_cnf(cnf)
        .with_context(|| format!("adding CNF to solver for {label}"))?;

    let solve_start = Instant::now();
    let result = solver.solve().with_context(|| format!("solving {label}"))?;
    let solve_us = solve_start.elapsed().as_micros();
    drop(solver);

    match result {
        SolverResult::Unsat => {}
        SolverResult::Sat => bail!("{label}: expected UNSAT, solver returned SAT"),
        SolverResult::Interrupted => bail!("{label}: solver returned Interrupted"),
    }

    let lrat_bytes = fs::metadata(&lrat_path)
        .with_context(|| format!("reading LRAT metadata for {}", lrat_path.display()))?
        .len();
    if lrat_bytes == 0 {
        bail!("{label}: CaDiCaL wrote an empty native LRAT file");
    }
    let lrat_sha256 = sha256_file(&lrat_path)?;
    let lrat_check_start = Instant::now();
    let lrat_check_output = Command::new("lrat-check")
        .arg(&cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running lrat-check; is pkgs.drat-trim in the devshell?")?;
    let lrat_check_us = lrat_check_start.elapsed().as_micros();
    let lrat_check_success = lrat_check_output.status.success();
    let lrat_check_stdout = String::from_utf8_lossy(&lrat_check_output.stdout).to_string();
    let lrat_check_stderr = String::from_utf8_lossy(&lrat_check_output.stderr).to_string();
    fs::remove_file(&cnf_path)
        .with_context(|| format!("removing checked CNF {}", cnf_path.display()))?;

    let single_leaf_pin = if leaf_pins.len() == 1 {
        Some(leaf_pins[0])
    } else {
        None
    };

    let record = ProofRecord {
        label: label.to_owned(),
        k: 2 * internal + 1,
        internal,
        shape_id,
        shape_count: CATALAN[internal],
        leaf_pos: single_leaf_pin.map(|(pos, _)| pos),
        leaf_choice: single_leaf_pin.map(|(_, choice)| choice),
        leaf_pins,
        encoding_variant: TRUSTED_ENCODING_VARIANT,
        n_vars,
        n_clauses,
        cnf_sha256,
        proof_bytes: 0,
        proof_sha256: "native-lrat-only".to_owned(),
        solve_us,
        proof_check_us: 0,
        proof_check: "CaDiCaL native LRAT + lrat-check".to_owned(),
        solver_variant: TRUSTED_SOLVER_VARIANT,
        proof_variant: "cadical-native-ascii-lrat",
        proof_checker_variant: "none",
        replay_checker_variant: "none",
        lrat_checker_variant: TRUSTED_LRAT_CHECKER_VARIANT,
        lrat_bytes,
        lrat_sha256,
        lrat_emit_us: solve_us,
        lrat_check_us,
        proof_path: lrat_path.clone(),
        lrat_path,
    };
    Ok((
        record,
        lrat_check_success,
        lrat_check_stdout,
        lrat_check_stderr,
    ))
}

fn solve_unsat_with_external_cadical_lrat_probe(
    instance: SatInstance<BasicVarManager>,
    internal: usize,
    shape_id: Option<usize>,
    leaf_pins: Vec<(usize, usize)>,
    label: &str,
    out_dir: &Path,
) -> Result<(
    ProofRecord,
    Option<i32>,
    String,
    String,
    bool,
    String,
    String,
)> {
    let (cnf, vm) = instance.into_cnf();
    let n_vars = vm.n_used();
    let n_clauses = cnf.len();

    let cnf_path = out_dir.join(format!("{label}.cnf"));
    let lrat_path = out_dir.join(format!("{label}.nixpkgs-cadical.lrat"));
    if cnf_path.exists() {
        fs::remove_file(&cnf_path)
            .with_context(|| format!("removing stale CNF {}", cnf_path.display()))?;
    }
    if lrat_path.exists() {
        fs::remove_file(&lrat_path)
            .with_context(|| format!("removing stale LRAT {}", lrat_path.display()))?;
    }
    cnf.write_dimacs_path(&cnf_path, n_vars)
        .with_context(|| format!("writing DIMACS CNF {}", cnf_path.display()))?;
    let cnf_sha256 = sha256_file(&cnf_path)?;

    let solve_start = Instant::now();
    let cadical_output = Command::new("cadical")
        .arg("-q")
        .arg("--lrat")
        .arg("--externallrat=true")
        .arg("--no-binary")
        .arg(&cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running cadical; is pkgs.cadical in the devshell?")?;
    let solve_us = solve_start.elapsed().as_micros();
    let cadical_status = cadical_output.status.code();
    let cadical_stdout = String::from_utf8_lossy(&cadical_output.stdout).to_string();
    let cadical_stderr = String::from_utf8_lossy(&cadical_output.stderr).to_string();
    if cadical_status != Some(20) {
        bail!(
            "{label}: expected cadical UNSAT exit status 20, got {:?}\nstdout:\n{}\nstderr:\n{}",
            cadical_status,
            cadical_stdout,
            cadical_stderr
        );
    }

    let lrat_bytes = fs::metadata(&lrat_path)
        .with_context(|| format!("reading LRAT metadata for {}", lrat_path.display()))?
        .len();
    if lrat_bytes == 0 {
        bail!("{label}: nixpkgs CaDiCaL wrote an empty LRAT file");
    }
    let lrat_sha256 = sha256_file(&lrat_path)?;
    let lrat_check_start = Instant::now();
    let lrat_check_output = Command::new("lrat-check")
        .arg(&cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running lrat-check; is pkgs.drat-trim in the devshell?")?;
    let lrat_check_us = lrat_check_start.elapsed().as_micros();
    let lrat_check_success = lrat_check_output.status.success();
    let lrat_check_stdout = String::from_utf8_lossy(&lrat_check_output.stdout).to_string();
    let lrat_check_stderr = String::from_utf8_lossy(&lrat_check_output.stderr).to_string();
    fs::remove_file(&cnf_path)
        .with_context(|| format!("removing checked CNF {}", cnf_path.display()))?;

    let single_leaf_pin = if leaf_pins.len() == 1 {
        Some(leaf_pins[0])
    } else {
        None
    };

    let record = ProofRecord {
        label: label.to_owned(),
        k: 2 * internal + 1,
        internal,
        shape_id,
        shape_count: CATALAN[internal],
        leaf_pos: single_leaf_pin.map(|(pos, _)| pos),
        leaf_choice: single_leaf_pin.map(|(_, choice)| choice),
        leaf_pins,
        encoding_variant: TRUSTED_ENCODING_VARIANT,
        n_vars,
        n_clauses,
        cnf_sha256,
        proof_bytes: 0,
        proof_sha256: "nixpkgs-cadical-lrat-only".to_owned(),
        solve_us,
        proof_check_us: lrat_check_us,
        proof_check: "nixpkgs cadical --lrat --externallrat=true --no-binary + lrat-check"
            .to_owned(),
        solver_variant: "nixpkgs-cadical",
        proof_variant: "cadical-external-ascii-lrat",
        proof_checker_variant: "none",
        replay_checker_variant: "none",
        lrat_checker_variant: TRUSTED_LRAT_CHECKER_VARIANT,
        lrat_bytes,
        lrat_sha256,
        lrat_emit_us: solve_us,
        lrat_check_us,
        proof_path: lrat_path.clone(),
        lrat_path,
    };
    Ok((
        record,
        cadical_status,
        cadical_stdout,
        cadical_stderr,
        lrat_check_success,
        lrat_check_stdout,
        lrat_check_stderr,
    ))
}

fn solve_unsat_with_external_drat_solver_compare(
    instance: SatInstance<BasicVarManager>,
    internal: usize,
    shape_id: Option<usize>,
    leaf_pins: Vec<(usize, usize)>,
    label_prefix: &str,
    out_dir: &Path,
) -> Result<Vec<ProofRecord>> {
    let (cnf, vm) = instance.into_cnf();
    let n_vars = vm.n_used();
    let n_clauses = cnf.len();

    let cnf_path = out_dir.join(format!("{label_prefix}.cnf"));
    if cnf_path.exists() {
        fs::remove_file(&cnf_path)
            .with_context(|| format!("removing stale CNF {}", cnf_path.display()))?;
    }
    cnf.write_dimacs_path(&cnf_path, n_vars)
        .with_context(|| format!("writing DIMACS CNF {}", cnf_path.display()))?;
    let cnf_sha256 = sha256_file(&cnf_path)?;

    let mut records = Vec::new();
    for config in [
        ExternalDratSolver {
            name: "nixpkgs_cadical_3_0",
            command: "cadical",
            args: &["-q"],
            proof_suffix: "bdrat",
            success_status: Some(20),
        },
        ExternalDratSolver {
            name: "nixpkgs_kissat_4_0_4",
            command: "kissat",
            args: &["-q"],
            proof_suffix: "bdrat",
            success_status: Some(20),
        },
    ] {
        records.push(run_external_drat_solver(
            config,
            internal,
            shape_id,
            leaf_pins.clone(),
            label_prefix,
            n_vars,
            n_clauses,
            &cnf_sha256,
            &cnf_path,
            out_dir,
        )?);
    }

    fs::remove_file(&cnf_path)
        .with_context(|| format!("removing comparison CNF {}", cnf_path.display()))?;
    Ok(records)
}

fn solve_unsat_with_external_frat_rs_compare(
    instance: SatInstance<BasicVarManager>,
    internal: usize,
    shape_id: Option<usize>,
    leaf_pins: Vec<(usize, usize)>,
    label_prefix: &str,
    out_dir: &Path,
) -> Result<Vec<FratRsProofRecord>> {
    let (cnf, vm) = instance.into_cnf();
    let n_vars = vm.n_used();
    let n_clauses = cnf.len();

    let cnf_path = out_dir.join(format!("{label_prefix}.cnf"));
    if cnf_path.exists() {
        fs::remove_file(&cnf_path)
            .with_context(|| format!("removing stale CNF {}", cnf_path.display()))?;
    }
    cnf.write_dimacs_path(&cnf_path, n_vars)
        .with_context(|| format!("writing DIMACS CNF {}", cnf_path.display()))?;
    let cnf_sha256 = sha256_file(&cnf_path)?;

    let mut records = Vec::new();
    for config in [
        ExternalDratSolver {
            name: "nixpkgs_cadical_3_0",
            command: "cadical",
            args: &["-q"],
            proof_suffix: "bdrat",
            success_status: Some(20),
        },
        ExternalDratSolver {
            name: "nixpkgs_kissat_4_0_4",
            command: "kissat",
            args: &["-q"],
            proof_suffix: "bdrat",
            success_status: Some(20),
        },
    ] {
        records.push(run_external_drat_solver_via_frat_rs(
            config,
            internal,
            shape_id,
            leaf_pins.clone(),
            label_prefix,
            n_vars,
            n_clauses,
            &cnf_sha256,
            &cnf_path,
            out_dir,
        )?);
    }

    fs::remove_file(&cnf_path)
        .with_context(|| format!("removing comparison CNF {}", cnf_path.display()))?;
    Ok(records)
}

fn solve_unsat_with_external_grat_compare(
    instance: SatInstance<BasicVarManager>,
    internal: usize,
    shape_id: Option<usize>,
    leaf_pins: Vec<(usize, usize)>,
    label_prefix: &str,
    out_dir: &Path,
) -> Result<Vec<GratProofRecord>> {
    let (cnf, vm) = instance.into_cnf();
    let n_vars = vm.n_used();
    let n_clauses = cnf.len();

    let cnf_path = out_dir.join(format!("{label_prefix}.cnf"));
    if cnf_path.exists() {
        fs::remove_file(&cnf_path)
            .with_context(|| format!("removing stale CNF {}", cnf_path.display()))?;
    }
    cnf.write_dimacs_path(&cnf_path, n_vars)
        .with_context(|| format!("writing DIMACS CNF {}", cnf_path.display()))?;
    let cnf_sha256 = sha256_file(&cnf_path)?;

    let mut records = Vec::new();
    for config in [
        ExternalDratSolver {
            name: "nixpkgs_cadical_3_0",
            command: "cadical",
            args: &["-q"],
            proof_suffix: "bdrat",
            success_status: Some(20),
        },
        ExternalDratSolver {
            name: "nixpkgs_kissat_4_0_4",
            command: "kissat",
            args: &["-q"],
            proof_suffix: "bdrat",
            success_status: Some(20),
        },
    ] {
        records.push(run_external_drat_solver_via_grat(
            config,
            internal,
            shape_id,
            leaf_pins.clone(),
            label_prefix,
            n_vars,
            n_clauses,
            &cnf_sha256,
            &cnf_path,
            out_dir,
        )?);
    }

    fs::remove_file(&cnf_path)
        .with_context(|| format!("removing comparison CNF {}", cnf_path.display()))?;
    Ok(records)
}

fn solve_unsat_with_cryptominisat_native_frat(
    instance: SatInstance<BasicVarManager>,
    internal: usize,
    shape_id: Option<usize>,
    leaf_pins: Vec<(usize, usize)>,
    label: &str,
    out_dir: &Path,
) -> Result<FratRsProofRecord> {
    let (cnf, vm) = instance.into_cnf();
    let n_vars = vm.n_used();
    let n_clauses = cnf.len();

    let cnf_path = out_dir.join(format!("{label}.cnf"));
    let frat_path = out_dir.join(format!("{label}.frat"));
    let lrat_path = out_dir.join(format!("{label}.lrat"));
    for path in [&cnf_path, &frat_path, &lrat_path] {
        if path.exists() {
            fs::remove_file(path)
                .with_context(|| format!("removing stale artifact {}", path.display()))?;
        }
    }
    cnf.write_dimacs_path(&cnf_path, n_vars)
        .with_context(|| format!("writing DIMACS CNF {}", cnf_path.display()))?;
    let cnf_sha256 = sha256_file(&cnf_path)?;

    let solve_start = Instant::now();
    let output = Command::new("cryptominisat5")
        .arg("--verb")
        .arg("0")
        .arg("--printtimes")
        .arg("0")
        .arg(&cnf_path)
        .arg(&frat_path)
        .output()
        .with_context(|| "running cryptominisat5; is pkgs.cryptominisat in the devshell?")?;
    let solve_us = solve_start.elapsed().as_micros();
    let status_code = output.status.code();
    if status_code != Some(20) {
        bail!(
            "{label}: expected cryptominisat5 UNSAT status 20, got {:?}\nstdout:\n{}\nstderr:\n{}",
            status_code,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let frat_bytes = fs::metadata(&frat_path)
        .with_context(|| format!("reading FRAT metadata for {}", frat_path.display()))?
        .len();
    if frat_bytes == 0 {
        bail!("{label}: CryptoMiniSat wrote an empty FRAT file");
    }
    let frat_sha256 = sha256_file(&frat_path)?;

    let elab_start = Instant::now();
    let elab_output = Command::new("frat-rs")
        .arg("elab")
        .arg(&frat_path)
        .arg("-m")
        .arg(&cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running frat-rs elab; is frat-rs in the devshell?")?;
    let elab_us = elab_start.elapsed().as_micros();
    if !elab_output.status.success() {
        bail!(
            "{label}: frat-rs elab failed with status {}\nstdout:\n{}\nstderr:\n{}",
            elab_output.status,
            String::from_utf8_lossy(&elab_output.stdout),
            String::from_utf8_lossy(&elab_output.stderr)
        );
    }

    let lrat_bytes = fs::metadata(&lrat_path)
        .with_context(|| format!("reading LRAT metadata for {}", lrat_path.display()))?
        .len();
    if lrat_bytes == 0 {
        bail!("{label}: frat-rs wrote an empty LRAT file");
    }
    let lrat_sha256 = sha256_file(&lrat_path)?;

    let frat_lratchk_start = Instant::now();
    let frat_lratchk_output = Command::new("frat-rs")
        .arg("lratchk")
        .arg(&cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running frat-rs lratchk; is frat-rs in the devshell?")?;
    let frat_lratchk_us = frat_lratchk_start.elapsed().as_micros();
    let frat_lratchk_success = frat_lratchk_output.status.success();
    if !frat_lratchk_success {
        fs::write(
            out_dir.join(format!("{label}.frat-rs-lratchk.stdout")),
            &frat_lratchk_output.stdout,
        )
        .with_context(|| format!("writing frat-rs lratchk stdout for {label}"))?;
        fs::write(
            out_dir.join(format!("{label}.frat-rs-lratchk.stderr")),
            &frat_lratchk_output.stderr,
        )
        .with_context(|| format!("writing frat-rs lratchk stderr for {label}"))?;
    }

    let lrat_check_start = Instant::now();
    let lrat_check_output = Command::new("lrat-check")
        .arg(&cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running lrat-check; is pkgs.drat-trim in the devshell?")?;
    let lrat_check_us = lrat_check_start.elapsed().as_micros();
    let lrat_check_success = lrat_check_output.status.success();
    if !lrat_check_success {
        fs::write(
            out_dir.join(format!("{label}.lrat-check.stdout")),
            &lrat_check_output.stdout,
        )
        .with_context(|| format!("writing lrat-check stdout for {label}"))?;
        fs::write(
            out_dir.join(format!("{label}.lrat-check.stderr")),
            &lrat_check_output.stderr,
        )
        .with_context(|| format!("writing lrat-check stderr for {label}"))?;
    }

    let cake_lpr_output = Command::new("cake_lpr")
        .arg(&cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running cake_lpr; is the local cake_lpr package in the devshell?")?;
    let cake_lpr_stdout = String::from_utf8_lossy(&cake_lpr_output.stdout);
    let cake_lpr_success =
        cake_lpr_output.status.success() && cake_lpr_stdout.contains("s VERIFIED UNSAT");
    if !cake_lpr_success {
        fs::write(
            out_dir.join(format!("{label}.cake-lpr.stdout")),
            &cake_lpr_output.stdout,
        )
        .with_context(|| format!("writing cake_lpr stdout for {label}"))?;
        fs::write(
            out_dir.join(format!("{label}.cake-lpr.stderr")),
            &cake_lpr_output.stderr,
        )
        .with_context(|| format!("writing cake_lpr stderr for {label}"))?;
    }

    fs::remove_file(&cnf_path)
        .with_context(|| format!("removing comparison CNF {}", cnf_path.display()))?;

    let single_leaf_pin = if leaf_pins.len() == 1 {
        Some(leaf_pins[0])
    } else {
        None
    };

    let record = ProofRecord {
        label: label.to_owned(),
        k: 2 * internal + 1,
        internal,
        shape_id,
        shape_count: CATALAN[internal],
        leaf_pos: single_leaf_pin.map(|(pos, _)| pos),
        leaf_choice: single_leaf_pin.map(|(_, choice)| choice),
        leaf_pins,
        encoding_variant: TRUSTED_ENCODING_VARIANT,
        n_vars,
        n_clauses,
        cnf_sha256,
        proof_bytes: frat_bytes,
        proof_sha256: frat_sha256.clone(),
        solve_us,
        proof_check_us: elab_us,
        proof_check: "cryptominisat5 native FRAT + frat-rs elab".to_owned(),
        solver_variant: "nixpkgs_cryptominisat_5_11_21",
        proof_variant: "native-frat -> frat-rs -> lrat",
        proof_checker_variant: "frat-rs elab",
        replay_checker_variant: FRAT_RS_REPLAY_CHECKER_VARIANT,
        lrat_checker_variant: combined_lrat_checker_variant(
            frat_lratchk_success,
            lrat_check_success,
            cake_lpr_success,
        ),
        lrat_bytes,
        lrat_sha256,
        lrat_emit_us: elab_us,
        lrat_check_us,
        proof_path: frat_path.clone(),
        lrat_path,
    };

    Ok(FratRsProofRecord {
        record,
        frat_path,
        frat_bytes,
        frat_sha256,
        from_drat_us: 0,
        elab_us,
        frat_lratchk_us,
        frat_lratchk_success,
        lrat_check_success,
        cake_lpr_success,
    })
}

#[derive(Clone, Copy)]
struct ExternalDratSolver {
    name: &'static str,
    command: &'static str,
    args: &'static [&'static str],
    proof_suffix: &'static str,
    success_status: Option<i32>,
}

fn run_external_drat_solver(
    config: ExternalDratSolver,
    internal: usize,
    shape_id: Option<usize>,
    leaf_pins: Vec<(usize, usize)>,
    label_prefix: &str,
    n_vars: u32,
    n_clauses: usize,
    cnf_sha256: &str,
    cnf_path: &Path,
    out_dir: &Path,
) -> Result<ProofRecord> {
    let label = format!("{label_prefix}_{}", config.name);
    let proof_path = out_dir.join(format!("{label}.{}", config.proof_suffix));
    let lrat_path = out_dir.join(format!("{label}.lrat"));
    if proof_path.exists() {
        fs::remove_file(&proof_path)
            .with_context(|| format!("removing stale proof {}", proof_path.display()))?;
    }
    if lrat_path.exists() {
        fs::remove_file(&lrat_path)
            .with_context(|| format!("removing stale LRAT {}", lrat_path.display()))?;
    }

    let solve_start = Instant::now();
    let output = Command::new(config.command)
        .args(config.args)
        .arg(cnf_path)
        .arg(&proof_path)
        .output()
        .with_context(|| format!("running external solver {}", config.command))?;
    let solve_us = solve_start.elapsed().as_micros();
    let status_code = output.status.code();
    if status_code != config.success_status {
        bail!(
            "{}: expected solver status {:?}, got {:?}\nstdout:\n{}\nstderr:\n{}",
            label,
            config.success_status,
            status_code,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let proof_bytes = fs::metadata(&proof_path)
        .with_context(|| format!("reading proof metadata for {}", proof_path.display()))?
        .len();
    if proof_bytes == 0 {
        bail!("{label}: external solver wrote an empty proof file");
    }
    let proof_sha256 = sha256_file(&proof_path)?;

    let check_start = Instant::now();
    check_binary_drat_with_drat_trim(&label, cnf_path, &proof_path, &lrat_path)?;
    let proof_check_us = check_start.elapsed().as_micros();
    let lrat_emit_us = proof_check_us;
    let lrat_bytes = fs::metadata(&lrat_path)
        .with_context(|| format!("reading LRAT metadata for {}", lrat_path.display()))?
        .len();
    if lrat_bytes == 0 {
        bail!("{label}: drat-trim wrote an empty LRAT file");
    }
    let lrat_sha256 = sha256_file(&lrat_path)?;
    let lrat_check_start = Instant::now();
    let lrat_check_output = Command::new("lrat-check")
        .arg(cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running lrat-check; is pkgs.drat-trim in the devshell?")?;
    let lrat_check_us = lrat_check_start.elapsed().as_micros();
    let lrat_check_success = lrat_check_output.status.success();
    if !lrat_check_success {
        fs::write(
            out_dir.join(format!("{label}.lrat-check.stdout")),
            &lrat_check_output.stdout,
        )
        .with_context(|| format!("writing lrat-check stdout for {label}"))?;
        fs::write(
            out_dir.join(format!("{label}.lrat-check.stderr")),
            &lrat_check_output.stderr,
        )
        .with_context(|| format!("writing lrat-check stderr for {label}"))?;
    }
    let cake_lpr_output = Command::new("cake_lpr")
        .arg(cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running cake_lpr; is the local cake_lpr package in the devshell?")?;
    let cake_lpr_stdout = String::from_utf8_lossy(&cake_lpr_output.stdout);
    let cake_lpr_success =
        cake_lpr_output.status.success() && cake_lpr_stdout.contains("s VERIFIED UNSAT");
    if !cake_lpr_success {
        fs::write(
            out_dir.join(format!("{label}.cake-lpr.stdout")),
            &cake_lpr_output.stdout,
        )
        .with_context(|| format!("writing cake_lpr stdout for {label}"))?;
        fs::write(
            out_dir.join(format!("{label}.cake-lpr.stderr")),
            &cake_lpr_output.stderr,
        )
        .with_context(|| format!("writing cake_lpr stderr for {label}"))?;
    }

    let single_leaf_pin = if leaf_pins.len() == 1 {
        Some(leaf_pins[0])
    } else {
        None
    };

    Ok(ProofRecord {
        label,
        k: 2 * internal + 1,
        internal,
        shape_id,
        shape_count: CATALAN[internal],
        leaf_pos: single_leaf_pin.map(|(pos, _)| pos),
        leaf_choice: single_leaf_pin.map(|(_, choice)| choice),
        leaf_pins,
        encoding_variant: TRUSTED_ENCODING_VARIANT,
        n_vars,
        n_clauses,
        cnf_sha256: cnf_sha256.to_owned(),
        proof_bytes,
        proof_sha256,
        solve_us,
        proof_check_us,
        proof_check: format!("{} {:?} + drat-trim -i -L", config.command, config.args),
        solver_variant: config.name,
        proof_variant: TRUSTED_PROOF_VARIANT,
        proof_checker_variant: TRUSTED_PROOF_CHECKER_VARIANT,
        replay_checker_variant: TRUSTED_REPLAY_CHECKER_VARIANT,
        lrat_checker_variant: match (lrat_check_success, cake_lpr_success) {
            (true, true) => "lrat-check + cake_lpr",
            (true, false) => "lrat-check; cake_lpr rejected",
            (false, true) => "lrat-check rejected; cake_lpr",
            (false, false) => "lrat-check + cake_lpr rejected",
        },
        lrat_bytes,
        lrat_sha256,
        lrat_emit_us,
        lrat_check_us,
        proof_path,
        lrat_path,
    })
}

fn run_external_drat_solver_via_frat_rs(
    config: ExternalDratSolver,
    internal: usize,
    shape_id: Option<usize>,
    leaf_pins: Vec<(usize, usize)>,
    label_prefix: &str,
    n_vars: u32,
    n_clauses: usize,
    cnf_sha256: &str,
    cnf_path: &Path,
    out_dir: &Path,
) -> Result<FratRsProofRecord> {
    let label = format!("{label_prefix}_{}_frat_rs", config.name);
    let proof_path = out_dir.join(format!("{label}.{}", config.proof_suffix));
    let frat_path = out_dir.join(format!("{label}.frat"));
    let lrat_path = out_dir.join(format!("{label}.lrat"));
    for path in [&proof_path, &frat_path, &lrat_path] {
        if path.exists() {
            fs::remove_file(path)
                .with_context(|| format!("removing stale artifact {}", path.display()))?;
        }
    }

    let solve_start = Instant::now();
    let output = Command::new(config.command)
        .args(config.args)
        .arg(cnf_path)
        .arg(&proof_path)
        .output()
        .with_context(|| format!("running external solver {}", config.command))?;
    let solve_us = solve_start.elapsed().as_micros();
    let status_code = output.status.code();
    if status_code != config.success_status {
        bail!(
            "{}: expected solver status {:?}, got {:?}\nstdout:\n{}\nstderr:\n{}",
            label,
            config.success_status,
            status_code,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let proof_bytes = fs::metadata(&proof_path)
        .with_context(|| format!("reading proof metadata for {}", proof_path.display()))?
        .len();
    if proof_bytes == 0 {
        bail!("{label}: external solver wrote an empty proof file");
    }
    let proof_sha256 = sha256_file(&proof_path)?;

    let from_drat_start = Instant::now();
    let from_drat_output = Command::new("frat-rs")
        .arg("from-drat")
        .arg(cnf_path)
        .arg(&proof_path)
        .arg(&frat_path)
        .output()
        .with_context(|| "running frat-rs from-drat; is frat-rs in the devshell?")?;
    let from_drat_us = from_drat_start.elapsed().as_micros();
    if !from_drat_output.status.success() {
        bail!(
            "{label}: frat-rs from-drat failed with status {}\nstdout:\n{}\nstderr:\n{}",
            from_drat_output.status,
            String::from_utf8_lossy(&from_drat_output.stdout),
            String::from_utf8_lossy(&from_drat_output.stderr)
        );
    }
    let frat_bytes = fs::metadata(&frat_path)
        .with_context(|| format!("reading FRAT metadata for {}", frat_path.display()))?
        .len();
    if frat_bytes == 0 {
        bail!("{label}: frat-rs wrote an empty FRAT file");
    }
    let frat_sha256 = sha256_file(&frat_path)?;

    let elab_start = Instant::now();
    let elab_output = Command::new("frat-rs")
        .arg("elab")
        .arg(&frat_path)
        .arg("-m")
        .arg(cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running frat-rs elab; is frat-rs in the devshell?")?;
    let elab_us = elab_start.elapsed().as_micros();
    if !elab_output.status.success() {
        bail!(
            "{label}: frat-rs elab failed with status {}\nstdout:\n{}\nstderr:\n{}",
            elab_output.status,
            String::from_utf8_lossy(&elab_output.stdout),
            String::from_utf8_lossy(&elab_output.stderr)
        );
    }

    let lrat_bytes = fs::metadata(&lrat_path)
        .with_context(|| format!("reading LRAT metadata for {}", lrat_path.display()))?
        .len();
    if lrat_bytes == 0 {
        bail!("{label}: frat-rs wrote an empty LRAT file");
    }
    let lrat_sha256 = sha256_file(&lrat_path)?;

    let frat_lratchk_start = Instant::now();
    let frat_lratchk_output = Command::new("frat-rs")
        .arg("lratchk")
        .arg(cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running frat-rs lratchk; is frat-rs in the devshell?")?;
    let frat_lratchk_us = frat_lratchk_start.elapsed().as_micros();
    let frat_lratchk_success = frat_lratchk_output.status.success();
    if !frat_lratchk_success {
        fs::write(
            out_dir.join(format!("{label}.frat-rs-lratchk.stdout")),
            &frat_lratchk_output.stdout,
        )
        .with_context(|| format!("writing frat-rs lratchk stdout for {label}"))?;
        fs::write(
            out_dir.join(format!("{label}.frat-rs-lratchk.stderr")),
            &frat_lratchk_output.stderr,
        )
        .with_context(|| format!("writing frat-rs lratchk stderr for {label}"))?;
    }

    let lrat_check_start = Instant::now();
    let lrat_check_output = Command::new("lrat-check")
        .arg(cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running lrat-check; is pkgs.drat-trim in the devshell?")?;
    let lrat_check_us = lrat_check_start.elapsed().as_micros();
    let lrat_check_success = lrat_check_output.status.success();
    if !lrat_check_success {
        fs::write(
            out_dir.join(format!("{label}.lrat-check.stdout")),
            &lrat_check_output.stdout,
        )
        .with_context(|| format!("writing lrat-check stdout for {label}"))?;
        fs::write(
            out_dir.join(format!("{label}.lrat-check.stderr")),
            &lrat_check_output.stderr,
        )
        .with_context(|| format!("writing lrat-check stderr for {label}"))?;
    }

    let cake_lpr_output = Command::new("cake_lpr")
        .arg(cnf_path)
        .arg(&lrat_path)
        .output()
        .with_context(|| "running cake_lpr; is the local cake_lpr package in the devshell?")?;
    let cake_lpr_stdout = String::from_utf8_lossy(&cake_lpr_output.stdout);
    let cake_lpr_success =
        cake_lpr_output.status.success() && cake_lpr_stdout.contains("s VERIFIED UNSAT");
    if !cake_lpr_success {
        fs::write(
            out_dir.join(format!("{label}.cake-lpr.stdout")),
            &cake_lpr_output.stdout,
        )
        .with_context(|| format!("writing cake_lpr stdout for {label}"))?;
        fs::write(
            out_dir.join(format!("{label}.cake-lpr.stderr")),
            &cake_lpr_output.stderr,
        )
        .with_context(|| format!("writing cake_lpr stderr for {label}"))?;
    }

    let single_leaf_pin = if leaf_pins.len() == 1 {
        Some(leaf_pins[0])
    } else {
        None
    };

    let proof_check_us = from_drat_us + elab_us;
    let record = ProofRecord {
        label,
        k: 2 * internal + 1,
        internal,
        shape_id,
        shape_count: CATALAN[internal],
        leaf_pos: single_leaf_pin.map(|(pos, _)| pos),
        leaf_choice: single_leaf_pin.map(|(_, choice)| choice),
        leaf_pins,
        encoding_variant: TRUSTED_ENCODING_VARIANT,
        n_vars,
        n_clauses,
        cnf_sha256: cnf_sha256.to_owned(),
        proof_bytes,
        proof_sha256,
        solve_us,
        proof_check_us,
        proof_check: format!(
            "{} {:?} + frat-rs from-drat + elab",
            config.command, config.args
        ),
        solver_variant: config.name,
        proof_variant: FRAT_RS_PROOF_VARIANT,
        proof_checker_variant: FRAT_RS_PROOF_CHECKER_VARIANT,
        replay_checker_variant: FRAT_RS_REPLAY_CHECKER_VARIANT,
        lrat_checker_variant: combined_lrat_checker_variant(
            frat_lratchk_success,
            lrat_check_success,
            cake_lpr_success,
        ),
        lrat_bytes,
        lrat_sha256,
        lrat_emit_us: elab_us,
        lrat_check_us,
        proof_path,
        lrat_path,
    };

    Ok(FratRsProofRecord {
        record,
        frat_path,
        frat_bytes,
        frat_sha256,
        from_drat_us,
        elab_us,
        frat_lratchk_us,
        frat_lratchk_success,
        lrat_check_success,
        cake_lpr_success,
    })
}

fn run_external_drat_solver_via_grat(
    config: ExternalDratSolver,
    internal: usize,
    shape_id: Option<usize>,
    leaf_pins: Vec<(usize, usize)>,
    label_prefix: &str,
    n_vars: u32,
    n_clauses: usize,
    cnf_sha256: &str,
    cnf_path: &Path,
    out_dir: &Path,
) -> Result<GratProofRecord> {
    let label = format!("{label_prefix}_{}_grat", config.name);
    let proof_path = out_dir.join(format!("{label}.{}", config.proof_suffix));
    let grat_path = out_dir.join(format!("{label}.grat"));
    for path in [&proof_path, &grat_path] {
        if path.exists() {
            fs::remove_file(path)
                .with_context(|| format!("removing stale artifact {}", path.display()))?;
        }
    }

    let solve_start = Instant::now();
    let output = Command::new(config.command)
        .args(config.args)
        .arg(cnf_path)
        .arg(&proof_path)
        .output()
        .with_context(|| format!("running external solver {}", config.command))?;
    let solve_us = solve_start.elapsed().as_micros();
    let status_code = output.status.code();
    if status_code != config.success_status {
        bail!(
            "{}: expected solver status {:?}, got {:?}\nstdout:\n{}\nstderr:\n{}",
            label,
            config.success_status,
            status_code,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let proof_bytes = fs::metadata(&proof_path)
        .with_context(|| format!("reading proof metadata for {}", proof_path.display()))?
        .len();
    if proof_bytes == 0 {
        bail!("{label}: external solver wrote an empty proof file");
    }
    let proof_sha256 = sha256_file(&proof_path)?;

    let gratgen_start = Instant::now();
    let gratgen_output = Command::new("gratgen")
        .arg(cnf_path)
        .arg(&proof_path)
        .arg("-b")
        .arg("-o")
        .arg(&grat_path)
        .output()
        .with_context(|| "running gratgen; is GRAT in the devshell?")?;
    let gratgen_us = gratgen_start.elapsed().as_micros();
    if !gratgen_output.status.success() {
        bail!(
            "{label}: gratgen failed with status {}\nstdout:\n{}\nstderr:\n{}",
            gratgen_output.status,
            String::from_utf8_lossy(&gratgen_output.stdout),
            String::from_utf8_lossy(&gratgen_output.stderr)
        );
    }

    let grat_bytes = fs::metadata(&grat_path)
        .with_context(|| format!("reading GRAT metadata for {}", grat_path.display()))?
        .len();
    if grat_bytes == 0 {
        bail!("{label}: gratgen wrote an empty GRAT file");
    }
    let grat_sha256 = sha256_file(&grat_path)?;

    let gratchk_start = Instant::now();
    let gratchk_output = Command::new("gratchk")
        .arg("unsat")
        .arg(cnf_path)
        .arg(&grat_path)
        .output()
        .with_context(|| "running gratchk; is GRAT in the devshell?")?;
    let gratchk_us = gratchk_start.elapsed().as_micros();
    let gratchk_stdout = String::from_utf8_lossy(&gratchk_output.stdout);
    let gratchk_success =
        gratchk_output.status.success() && gratchk_stdout.contains("s VERIFIED UNSAT");
    if !gratchk_success {
        fs::write(
            out_dir.join(format!("{label}.gratchk.stdout")),
            &gratchk_output.stdout,
        )
        .with_context(|| format!("writing gratchk stdout for {label}"))?;
        fs::write(
            out_dir.join(format!("{label}.gratchk.stderr")),
            &gratchk_output.stderr,
        )
        .with_context(|| format!("writing gratchk stderr for {label}"))?;
        bail!(
            "{label}: gratchk failed with status {}\nstdout:\n{}\nstderr:\n{}",
            gratchk_output.status,
            gratchk_stdout,
            String::from_utf8_lossy(&gratchk_output.stderr)
        );
    }

    Ok(GratProofRecord {
        label,
        solver_variant: config.name,
        k: 2 * internal + 1,
        internal,
        shape_id,
        shape_count: CATALAN[internal],
        leaf_pins,
        n_vars,
        n_clauses,
        cnf_sha256: cnf_sha256.to_owned(),
        proof_path,
        proof_bytes,
        proof_sha256,
        grat_path,
        grat_bytes,
        grat_sha256,
        solve_us,
        gratgen_us,
        gratchk_us,
    })
}

fn run_checker_stack_replay(
    row: &ManifestRow,
    cnf_dir: &Path,
    out_dir: &Path,
) -> Result<CheckerStackRecord> {
    let cnf_path = cnf_dir.join(format!("{}.cnf", row.label));
    let frat_path = out_dir.join(format!("{}.frat", row.label));
    let frat_lrat_path = out_dir.join(format!("{}.frat-rs.lrat", row.label));
    let grat_path = out_dir.join(format!("{}.grat", row.label));
    for path in [&cnf_path, &frat_path, &frat_lrat_path, &grat_path] {
        if path.exists() {
            fs::remove_file(path).with_context(|| {
                format!("removing stale checker-stack artifact {}", path.display())
            })?;
        }
    }

    let pins = ExactPins {
        shape_id: row.shape_id,
        leaf_pins: row.leaf_pins.clone(),
    };
    let (mut instance, choice) = encode_exact_synthesis(row.internal, target_sub_hash());
    apply_exact_pins(&mut instance, &choice, pins)?;
    let (cnf, vm) = instance.into_cnf();
    let n_vars = vm.n_used();
    if n_vars != row.n_vars {
        bail!(
            "{}: replay n_vars mismatch: manifest={} replay={}",
            row.label,
            row.n_vars,
            n_vars
        );
    }
    if cnf.len() != row.n_clauses {
        bail!(
            "{}: replay n_clauses mismatch: manifest={} replay={}",
            row.label,
            row.n_clauses,
            cnf.len()
        );
    }
    cnf.write_dimacs_path(&cnf_path, n_vars)
        .with_context(|| format!("writing checker-stack CNF {}", cnf_path.display()))?;
    let cnf_sha256 = sha256_file(&cnf_path)?;
    if cnf_sha256 != row.cnf_sha256 {
        bail!(
            "{}: replay CNF hash mismatch: manifest={} replay={}",
            row.label,
            row.cnf_sha256,
            cnf_sha256
        );
    }
    verify_artifact_digest(
        &row.label,
        "proof",
        &row.proof_path,
        row.proof_bytes,
        &row.proof_sha256,
    )?;
    verify_artifact_digest(
        &row.label,
        "LRAT",
        &row.lrat_path,
        row.lrat_bytes,
        &row.lrat_sha256,
    )?;

    let existing_lrat_cake_lpr_start = Instant::now();
    replay_lrat_with_cake_lpr(&row.label, &cnf_path, &row.lrat_path)?;
    let existing_lrat_cake_lpr_us = existing_lrat_cake_lpr_start.elapsed().as_micros();

    let from_drat_start = Instant::now();
    let from_drat_output = Command::new("frat-rs")
        .arg("from-drat")
        .arg(&cnf_path)
        .arg(&row.proof_path)
        .arg(&frat_path)
        .output()
        .with_context(|| "running frat-rs from-drat; is frat-rs in the devshell?")?;
    let from_drat_us = from_drat_start.elapsed().as_micros();
    if !from_drat_output.status.success() {
        bail!(
            "{}: frat-rs from-drat failed with status {}\nstdout:\n{}\nstderr:\n{}",
            row.label,
            from_drat_output.status,
            String::from_utf8_lossy(&from_drat_output.stdout),
            String::from_utf8_lossy(&from_drat_output.stderr)
        );
    }
    let frat_bytes = nonempty_file_bytes(&row.label, "FRAT", &frat_path)?;
    let frat_sha256 = sha256_file(&frat_path)?;

    let elab_start = Instant::now();
    let elab_output = Command::new("frat-rs")
        .arg("elab")
        .arg(&frat_path)
        .arg("-m")
        .arg(&cnf_path)
        .arg(&frat_lrat_path)
        .output()
        .with_context(|| "running frat-rs elab; is frat-rs in the devshell?")?;
    let elab_us = elab_start.elapsed().as_micros();
    if !elab_output.status.success() {
        bail!(
            "{}: frat-rs elab failed with status {}\nstdout:\n{}\nstderr:\n{}",
            row.label,
            elab_output.status,
            String::from_utf8_lossy(&elab_output.stdout),
            String::from_utf8_lossy(&elab_output.stderr)
        );
    }
    let frat_lrat_bytes = nonempty_file_bytes(&row.label, "FRAT LRAT", &frat_lrat_path)?;
    let frat_lrat_sha256 = sha256_file(&frat_lrat_path)?;

    let frat_lratchk_start = Instant::now();
    let frat_lratchk_output = Command::new("frat-rs")
        .arg("lratchk")
        .arg(&cnf_path)
        .arg(&frat_lrat_path)
        .output()
        .with_context(|| "running frat-rs lratchk; is frat-rs in the devshell?")?;
    let frat_lratchk_us = frat_lratchk_start.elapsed().as_micros();
    if !frat_lratchk_output.status.success() {
        bail!(
            "{}: frat-rs lratchk failed with status {}\nstdout:\n{}\nstderr:\n{}",
            row.label,
            frat_lratchk_output.status,
            String::from_utf8_lossy(&frat_lratchk_output.stdout),
            String::from_utf8_lossy(&frat_lratchk_output.stderr)
        );
    }

    let frat_lrat_check_start = Instant::now();
    let frat_lrat_check_output = Command::new("lrat-check")
        .arg(&cnf_path)
        .arg(&frat_lrat_path)
        .output()
        .with_context(|| "running lrat-check; is pkgs.drat-trim in the devshell?")?;
    let frat_lrat_check_us = frat_lrat_check_start.elapsed().as_micros();
    let frat_lrat_check_success = frat_lrat_check_output.status.success();
    if !frat_lrat_check_success {
        fs::write(
            out_dir.join(format!("{}.frat-rs-lrat-check.stdout", row.label)),
            &frat_lrat_check_output.stdout,
        )
        .with_context(|| format!("writing lrat-check stdout for {}", row.label))?;
        fs::write(
            out_dir.join(format!("{}.frat-rs-lrat-check.stderr", row.label)),
            &frat_lrat_check_output.stderr,
        )
        .with_context(|| format!("writing lrat-check stderr for {}", row.label))?;
    }

    let frat_cake_lpr_start = Instant::now();
    replay_lrat_with_cake_lpr(&row.label, &cnf_path, &frat_lrat_path)?;
    let frat_cake_lpr_us = frat_cake_lpr_start.elapsed().as_micros();

    let gratgen_start = Instant::now();
    let gratgen_output = Command::new("gratgen")
        .arg(&cnf_path)
        .arg(&row.proof_path)
        .arg("-b")
        .arg("-o")
        .arg(&grat_path)
        .output()
        .with_context(|| "running gratgen; is GRAT in the devshell?")?;
    let gratgen_us = gratgen_start.elapsed().as_micros();
    if !gratgen_output.status.success() {
        bail!(
            "{}: gratgen failed with status {}\nstdout:\n{}\nstderr:\n{}",
            row.label,
            gratgen_output.status,
            String::from_utf8_lossy(&gratgen_output.stdout),
            String::from_utf8_lossy(&gratgen_output.stderr)
        );
    }
    let grat_bytes = nonempty_file_bytes(&row.label, "GRAT", &grat_path)?;
    let grat_sha256 = sha256_file(&grat_path)?;

    let gratchk_start = Instant::now();
    let gratchk_output = Command::new("gratchk")
        .arg("unsat")
        .arg(&cnf_path)
        .arg(&grat_path)
        .output()
        .with_context(|| "running gratchk; is GRAT in the devshell?")?;
    let gratchk_us = gratchk_start.elapsed().as_micros();
    let gratchk_stdout = String::from_utf8_lossy(&gratchk_output.stdout);
    if !gratchk_output.status.success() || !gratchk_stdout.contains("s VERIFIED UNSAT") {
        bail!(
            "{}: gratchk failed with status {}\nstdout:\n{}\nstderr:\n{}",
            row.label,
            gratchk_output.status,
            gratchk_stdout,
            String::from_utf8_lossy(&gratchk_output.stderr)
        );
    }

    fs::remove_file(&cnf_path)
        .with_context(|| format!("removing checker-stack CNF {}", cnf_path.display()))?;

    Ok(CheckerStackRecord {
        label: row.label.clone(),
        k: row.k,
        internal: row.internal,
        shape_id: row.shape_id,
        shape_count: row.shape_count,
        leaf_pins: row.leaf_pins.clone(),
        n_vars: row.n_vars,
        n_clauses: row.n_clauses,
        cnf_sha256,
        proof_path: row.proof_path.clone(),
        proof_bytes: row.proof_bytes,
        proof_sha256: row.proof_sha256.clone(),
        existing_lrat_path: row.lrat_path.clone(),
        existing_lrat_bytes: row.lrat_bytes,
        existing_lrat_sha256: row.lrat_sha256.clone(),
        existing_lrat_cake_lpr_us,
        frat_path,
        frat_bytes,
        frat_sha256,
        frat_lrat_path,
        frat_lrat_bytes,
        frat_lrat_sha256,
        from_drat_us,
        elab_us,
        frat_lratchk_us,
        frat_lrat_check_us,
        frat_cake_lpr_us,
        frat_lrat_check_success,
        grat_path,
        grat_bytes,
        grat_sha256,
        gratgen_us,
        gratchk_us,
    })
}

fn verify_artifact_digest(
    label: &str,
    kind: &str,
    path: &Path,
    expected_bytes: u64,
    expected_sha256: &str,
) -> Result<()> {
    let bytes = fs::metadata(path)
        .with_context(|| format!("reading {kind} metadata for {}", path.display()))?
        .len();
    if bytes != expected_bytes {
        bail!(
            "{label}: {kind} byte mismatch: manifest={} actual={}",
            expected_bytes,
            bytes
        );
    }
    let sha256 = sha256_file(path)?;
    if sha256 != expected_sha256 {
        bail!(
            "{label}: {kind} hash mismatch: manifest={} actual={}",
            expected_sha256,
            sha256
        );
    }
    Ok(())
}

fn nonempty_file_bytes(label: &str, kind: &str, path: &Path) -> Result<u64> {
    let bytes = fs::metadata(path)
        .with_context(|| format!("reading {kind} metadata for {}", path.display()))?
        .len();
    if bytes == 0 {
        bail!("{label}: {kind} artifact is empty");
    }
    Ok(bytes)
}

fn combined_lrat_checker_variant(
    frat_lratchk_success: bool,
    lrat_check_success: bool,
    cake_lpr_success: bool,
) -> &'static str {
    match (frat_lratchk_success, lrat_check_success, cake_lpr_success) {
        (true, true, true) => "frat-rs lratchk + lrat-check + cake_lpr",
        (true, true, false) => "frat-rs lratchk + lrat-check; cake_lpr rejected",
        (true, false, true) => "frat-rs lratchk + lrat-check rejected; cake_lpr",
        (true, false, false) => "frat-rs lratchk; lrat-check + cake_lpr rejected",
        (false, true, true) => "frat-rs lratchk rejected; lrat-check + cake_lpr",
        (false, true, false) => "frat-rs lratchk + cake_lpr rejected; lrat-check",
        (false, false, true) => "frat-rs lratchk + lrat-check rejected; cake_lpr",
        (false, false, false) => "frat-rs lratchk + lrat-check + cake_lpr rejected",
    }
}

fn check_binary_drat_with_drat_trim(
    label: &str,
    cnf_path: &Path,
    proof_path: &Path,
    lrat_path: &Path,
) -> Result<()> {
    let output = Command::new("drat-trim")
        .arg(cnf_path)
        .arg(proof_path)
        .arg("-i")
        .arg("-L")
        .arg(lrat_path)
        .output()
        .with_context(|| "running drat-trim; is pkgs.drat-trim in the devshell?")?;

    if output.status.success() {
        return Ok(());
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    bail!(
        "{label}: drat-trim failed with status {}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        stdout,
        stderr
    )
}

fn assert_no_exact_candidate_or_hash_collision(internal: usize, target: &Canon) -> Result<()> {
    let leaf_count = internal + 1;
    let alphabet = &LeafKind::ALL_WITH_VAR1;
    let leaf_assignments = alphabet.len().pow(leaf_count as u32);
    let mut leaves = vec![LeafKind::One; leaf_count];
    let mut leaf_indices = vec![0usize; leaf_count];
    let target_hash = target.hash();

    for shape_id in 0..CATALAN[internal] {
        for counter in 0..leaf_assignments {
            decode_leaf_assignment(counter, alphabet, &mut leaves, &mut leaf_indices);
            let (canon, rest) = build_tree_from_id(internal, shape_id, &leaves);
            assert!(rest.is_empty(), "leaves left over after exact-size build");
            if &canon == target {
                bail!(
                    "K={} shape {} leaf assignment {} exactly builds the K=11 target",
                    2 * internal + 1,
                    shape_id,
                    counter
                );
            }
            if canon.hash() == target_hash {
                bail!(
                    "K={} shape {} leaf assignment {} collides with the K=11 target hash: {:?}",
                    2 * internal + 1,
                    shape_id,
                    counter,
                    canon
                );
            }
        }
    }

    Ok(())
}

fn decode_leaf_assignment(
    mut counter: usize,
    alphabet: &[LeafKind],
    leaves: &mut [LeafKind],
    leaf_indices: &mut [usize],
) {
    for (leaf, leaf_index) in leaves.iter_mut().zip(leaf_indices.iter_mut()) {
        let idx = counter % alphabet.len();
        *leaf = alphabet[idx];
        *leaf_index = idx;
        counter /= alphabet.len();
    }
}

fn write_manifest(out_dir: &Path, records: &[ProofRecord]) -> Result<()> {
    let mut manifest = String::from(
        "label\tk\tinternal\tshape_id\tshape_count\tleaf_pos\tleaf_choice\tleaf_pins\tpath_base\tencoding_variant\tn_vars\tn_clauses\tcnf_sha256\tproof_bytes\tproof_sha256\tsolve_us\tproof_check_us\tproof_check\tlrat_bytes\tlrat_sha256\tlrat_emit_us\tlrat_check_us\tproof_path\tlrat_path\tsolver_variant\tproof_variant\tproof_checker_variant\treplay_checker_variant\tlrat_checker_variant\tcake_lpr_checker_variant\n",
    );
    for record in records {
        let shape_id = record
            .shape_id
            .map(|id| id.to_string())
            .unwrap_or_else(|| "all".to_owned());
        let leaf_pos = record
            .leaf_pos
            .map(|pos| pos.to_string())
            .unwrap_or_else(|| "all".to_owned());
        let leaf_choice = record
            .leaf_choice
            .map(|choice| choice.to_string())
            .unwrap_or_else(|| "all".to_owned());
        let leaf_pins = format_leaf_pins(&record.leaf_pins);
        let proof_path = manifest_relative_string(out_dir, &record.proof_path);
        let lrat_path = manifest_relative_string(out_dir, &record.lrat_path);
        manifest.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\tmanifest-dir\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            record.label,
            record.k,
            record.internal,
            shape_id,
            record.shape_count,
            leaf_pos,
            leaf_choice,
            leaf_pins,
            record.encoding_variant,
            record.n_vars,
            record.n_clauses,
            record.cnf_sha256,
            record.proof_bytes,
            record.proof_sha256,
            record.solve_us,
            record.proof_check_us,
            record.proof_check,
            record.lrat_bytes,
            record.lrat_sha256,
            record.lrat_emit_us,
            record.lrat_check_us,
            proof_path,
            lrat_path,
            record.solver_variant,
            record.proof_variant,
            record.proof_checker_variant,
            record.replay_checker_variant,
            record.lrat_checker_variant,
            TRUSTED_CAKE_LPR_CHECKER_VARIANT
        ));
    }

    fs::write(out_dir.join("manifest.tsv"), manifest).context("writing proof manifest")
}

fn manifest_relative_string(manifest_dir: &Path, path: &Path) -> String {
    path.strip_prefix(manifest_dir)
        .unwrap_or(path)
        .display()
        .to_string()
}

fn write_summary(
    out_dir: &Path,
    run_label: &str,
    records: &[ProofRecord],
    extra: serde_json::Value,
) -> Result<()> {
    let generated_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before UNIX_EPOCH")?
        .as_secs();
    let record_json: Vec<_> = records.iter().map(proof_record_json).collect();
    let summary = json!({
        "schema": 1,
        "run_label": run_label,
        "generated_at_unix": generated_at_unix,
        "record_count": records.len(),
        "totals": {
            "proof_bytes": records.iter().map(|record| record.proof_bytes).sum::<u64>(),
            "lrat_bytes": records.iter().map(|record| record.lrat_bytes).sum::<u64>(),
            "n_clauses": records.iter().map(|record| record.n_clauses).sum::<usize>(),
            "solve_us": records.iter().map(|record| record.solve_us).sum::<u128>(),
            "proof_check_us": records.iter().map(|record| record.proof_check_us).sum::<u128>(),
            "lrat_emit_us": records.iter().map(|record| record.lrat_emit_us).sum::<u128>(),
            "lrat_check_us": records.iter().map(|record| record.lrat_check_us).sum::<u128>(),
        },
        "checker": {
            "proof_check": TRUSTED_PROOF_CHECKER_VARIANT,
            "replay_check": TRUSTED_REPLAY_CHECKER_VARIANT,
            "lrat_check": TRUSTED_LRAT_CHECKER_VARIANT,
            "hash": "sha256sum",
            "note": "proof_check_us and lrat_emit_us measure the same drat-trim invocation because LRAT emission is coupled to proof checking here",
        },
        "variants": proof_variant_summary(records),
        "extra": extra,
        "records": record_json,
    });
    let text = serde_json::to_string_pretty(&summary).context("serializing proof summary")?;
    fs::write(out_dir.join("summary.json"), format!("{text}\n")).context("writing proof summary")
}

fn write_frat_rs_summary(
    out_dir: &Path,
    run_label: &str,
    records: &[FratRsProofRecord],
    extra: serde_json::Value,
) -> Result<()> {
    let generated_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before UNIX_EPOCH")?
        .as_secs();
    let record_json: Vec<_> = records.iter().map(frat_rs_record_json).collect();
    let summary = json!({
        "schema": 1,
        "run_label": run_label,
        "generated_at_unix": generated_at_unix,
        "record_count": records.len(),
        "totals": {
            "proof_bytes": records.iter().map(|row| row.record.proof_bytes).sum::<u64>(),
            "frat_bytes": records.iter().map(|row| row.frat_bytes).sum::<u64>(),
            "lrat_bytes": records.iter().map(|row| row.record.lrat_bytes).sum::<u64>(),
            "n_clauses": records.iter().map(|row| row.record.n_clauses).sum::<usize>(),
            "solve_us": records.iter().map(|row| row.record.solve_us).sum::<u128>(),
            "from_drat_us": records.iter().map(|row| row.from_drat_us).sum::<u128>(),
            "elab_us": records.iter().map(|row| row.elab_us).sum::<u128>(),
            "proof_check_us": records.iter().map(|row| row.record.proof_check_us).sum::<u128>(),
            "lrat_emit_us": records.iter().map(|row| row.record.lrat_emit_us).sum::<u128>(),
            "frat_lratchk_us": records.iter().map(|row| row.frat_lratchk_us).sum::<u128>(),
            "lrat_check_us": records.iter().map(|row| row.record.lrat_check_us).sum::<u128>(),
        },
        "checker": {
            "proof_check": FRAT_RS_PROOF_CHECKER_VARIANT,
            "replay_check": FRAT_RS_REPLAY_CHECKER_VARIANT,
            "diagnostic_lrat_check": TRUSTED_LRAT_CHECKER_VARIANT,
            "trusted_lrat_check": "cake_lpr",
            "hash": "sha256sum",
            "note": "proof_check_us is frat-rs from-drat plus frat-rs elab; lrat_emit_us is frat-rs elab only",
        },
        "variants": {
            "encoding": unique_frat_rs_record_values(records, |row| row.record.encoding_variant),
            "solver": unique_frat_rs_record_values(records, |row| row.record.solver_variant),
            "proof": unique_frat_rs_record_values(records, |row| row.record.proof_variant),
            "proof_checker": unique_frat_rs_record_values(records, |row| row.record.proof_checker_variant),
            "replay_checker": unique_frat_rs_record_values(records, |row| row.record.replay_checker_variant),
            "lrat_checker": unique_frat_rs_record_values(records, |row| row.record.lrat_checker_variant),
        },
        "extra": extra,
        "records": record_json,
    });
    let text =
        serde_json::to_string_pretty(&summary).context("serializing frat-rs proof summary")?;
    fs::write(out_dir.join("summary.json"), format!("{text}\n"))
        .context("writing frat-rs proof summary")
}

fn write_grat_summary(
    out_dir: &Path,
    run_label: &str,
    records: &[GratProofRecord],
    extra: serde_json::Value,
) -> Result<()> {
    let generated_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before UNIX_EPOCH")?
        .as_secs();
    let record_json: Vec<_> = records.iter().map(grat_record_json).collect();
    let summary = json!({
        "schema": 1,
        "run_label": run_label,
        "generated_at_unix": generated_at_unix,
        "record_count": records.len(),
        "totals": {
            "proof_bytes": records.iter().map(|row| row.proof_bytes).sum::<u64>(),
            "grat_bytes": records.iter().map(|row| row.grat_bytes).sum::<u64>(),
            "n_clauses": records.iter().map(|row| row.n_clauses).sum::<usize>(),
            "solve_us": records.iter().map(|row| row.solve_us).sum::<u128>(),
            "gratgen_us": records.iter().map(|row| row.gratgen_us).sum::<u128>(),
            "gratchk_us": records.iter().map(|row| row.gratchk_us).sum::<u128>(),
        },
        "checker": {
            "proof_check": "gratgen -b",
            "replay_check": "gratchk unsat",
            "hash": "sha256sum",
            "note": "gratgen converts binary DRAT to a combined GRAT certificate; gratchk is the verified UNSAT checker",
        },
        "variants": {
            "solver": unique_grat_record_values(records, |row| row.solver_variant),
            "proof": ["binary-drat -> grat"],
            "proof_checker": ["gratgen -b"],
            "replay_checker": ["gratchk unsat"],
        },
        "extra": extra,
        "records": record_json,
    });
    let text = serde_json::to_string_pretty(&summary).context("serializing GRAT proof summary")?;
    fs::write(out_dir.join("summary.json"), format!("{text}\n"))
        .context("writing GRAT proof summary")
}

fn write_checker_stack_summary(
    out_dir: &Path,
    run_label: &str,
    records: &[CheckerStackRecord],
    extra: serde_json::Value,
) -> Result<()> {
    let generated_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before UNIX_EPOCH")?
        .as_secs();
    let record_json: Vec<_> = records.iter().map(checker_stack_record_json).collect();
    let summary = json!({
        "schema": 1,
        "run_label": run_label,
        "generated_at_unix": generated_at_unix,
        "record_count": records.len(),
        "totals": {
            "proof_bytes": records.iter().map(|row| row.proof_bytes).sum::<u64>(),
            "existing_lrat_bytes": records.iter().map(|row| row.existing_lrat_bytes).sum::<u64>(),
            "frat_bytes": records.iter().map(|row| row.frat_bytes).sum::<u64>(),
            "frat_lrat_bytes": records.iter().map(|row| row.frat_lrat_bytes).sum::<u64>(),
            "grat_bytes": records.iter().map(|row| row.grat_bytes).sum::<u64>(),
            "n_clauses": records.iter().map(|row| row.n_clauses).sum::<usize>(),
            "existing_lrat_cake_lpr_us": records.iter().map(|row| row.existing_lrat_cake_lpr_us).sum::<u128>(),
            "from_drat_us": records.iter().map(|row| row.from_drat_us).sum::<u128>(),
            "elab_us": records.iter().map(|row| row.elab_us).sum::<u128>(),
            "frat_lratchk_us": records.iter().map(|row| row.frat_lratchk_us).sum::<u128>(),
            "frat_lrat_check_us": records.iter().map(|row| row.frat_lrat_check_us).sum::<u128>(),
            "frat_cake_lpr_us": records.iter().map(|row| row.frat_cake_lpr_us).sum::<u128>(),
            "gratgen_us": records.iter().map(|row| row.gratgen_us).sum::<u128>(),
            "gratchk_us": records.iter().map(|row| row.gratchk_us).sum::<u128>(),
            "frat_lrat_check_success_rows": records.iter().filter(|row| row.frat_lrat_check_success).count(),
        },
        "checker": {
            "existing_lrat_check": "cake_lpr",
            "frat_proof_check": "frat-rs from-drat + elab",
            "frat_replay_check": "frat-rs lratchk",
            "frat_diagnostic_lrat_check": "lrat-check",
            "frat_trusted_lrat_check": "cake_lpr",
            "grat_proof_check": "gratgen -b",
            "grat_replay_check": "gratchk unsat",
            "hash": "sha256sum",
            "note": "All rows reuse the existing manifest binary-DRAT proofs; generated replay CNFs are removed after checks.",
        },
        "extra": extra,
        "records": record_json,
    });
    let text =
        serde_json::to_string_pretty(&summary).context("serializing checker-stack summary")?;
    fs::write(out_dir.join("summary.json"), format!("{text}\n"))
        .context("writing checker-stack summary")
}

fn proof_record_json(record: &ProofRecord) -> serde_json::Value {
    json!({
        "label": &record.label,
        "k": record.k,
        "internal": record.internal,
        "shape_id": record.shape_id,
        "shape_count": record.shape_count,
        "leaf_pos": record.leaf_pos,
        "leaf_choice": record.leaf_choice,
        "leaf_pins": &record.leaf_pins,
        "encoding_variant": record.encoding_variant,
        "n_vars": record.n_vars,
        "n_clauses": record.n_clauses,
        "cnf_sha256": &record.cnf_sha256,
        "proof_bytes": record.proof_bytes,
        "proof_sha256": &record.proof_sha256,
        "solve_us": record.solve_us,
        "proof_check_us": record.proof_check_us,
        "proof_check": &record.proof_check,
        "solver_variant": record.solver_variant,
        "proof_variant": record.proof_variant,
        "proof_checker_variant": record.proof_checker_variant,
        "replay_checker_variant": record.replay_checker_variant,
        "lrat_checker_variant": record.lrat_checker_variant,
        "lrat_bytes": record.lrat_bytes,
        "lrat_sha256": &record.lrat_sha256,
        "lrat_emit_us": record.lrat_emit_us,
        "lrat_check_us": record.lrat_check_us,
        "proof_path": repo_relative_string(&record.proof_path),
        "lrat_path": repo_relative_string(&record.lrat_path),
    })
}

fn checker_stack_record_json(row: &CheckerStackRecord) -> serde_json::Value {
    json!({
        "label": &row.label,
        "k": row.k,
        "internal": row.internal,
        "shape_id": row.shape_id,
        "shape_count": row.shape_count,
        "leaf_pins": &row.leaf_pins,
        "n_vars": row.n_vars,
        "n_clauses": row.n_clauses,
        "cnf_sha256": &row.cnf_sha256,
        "proof_path": repo_relative_string(&row.proof_path),
        "proof_bytes": row.proof_bytes,
        "proof_sha256": &row.proof_sha256,
        "existing_lrat_path": repo_relative_string(&row.existing_lrat_path),
        "existing_lrat_bytes": row.existing_lrat_bytes,
        "existing_lrat_sha256": &row.existing_lrat_sha256,
        "existing_lrat_cake_lpr_us": row.existing_lrat_cake_lpr_us,
        "frat_path": repo_relative_string(&row.frat_path),
        "frat_bytes": row.frat_bytes,
        "frat_sha256": &row.frat_sha256,
        "frat_lrat_path": repo_relative_string(&row.frat_lrat_path),
        "frat_lrat_bytes": row.frat_lrat_bytes,
        "frat_lrat_sha256": &row.frat_lrat_sha256,
        "from_drat_us": row.from_drat_us,
        "elab_us": row.elab_us,
        "frat_lratchk_us": row.frat_lratchk_us,
        "frat_lrat_check_us": row.frat_lrat_check_us,
        "frat_cake_lpr_us": row.frat_cake_lpr_us,
        "frat_lrat_check_success": row.frat_lrat_check_success,
        "grat_path": repo_relative_string(&row.grat_path),
        "grat_bytes": row.grat_bytes,
        "grat_sha256": &row.grat_sha256,
        "gratgen_us": row.gratgen_us,
        "gratchk_us": row.gratchk_us,
    })
}

fn frat_rs_record_json(row: &FratRsProofRecord) -> serde_json::Value {
    let mut value = proof_record_json(&row.record);
    if let serde_json::Value::Object(map) = &mut value {
        map.insert(
            "frat_path".to_owned(),
            json!(repo_relative_string(&row.frat_path)),
        );
        map.insert("frat_bytes".to_owned(), json!(row.frat_bytes));
        map.insert("frat_sha256".to_owned(), json!(row.frat_sha256));
        map.insert("from_drat_us".to_owned(), json!(row.from_drat_us));
        map.insert("elab_us".to_owned(), json!(row.elab_us));
        map.insert("frat_lratchk_us".to_owned(), json!(row.frat_lratchk_us));
        map.insert(
            "frat_lratchk_success".to_owned(),
            json!(row.frat_lratchk_success),
        );
        map.insert(
            "lrat_check_success".to_owned(),
            json!(row.lrat_check_success),
        );
        map.insert("cake_lpr_success".to_owned(), json!(row.cake_lpr_success));
    }
    value
}

fn grat_record_json(row: &GratProofRecord) -> serde_json::Value {
    json!({
        "label": &row.label,
        "solver_variant": row.solver_variant,
        "k": row.k,
        "internal": row.internal,
        "shape_id": row.shape_id,
        "shape_count": row.shape_count,
        "leaf_pins": &row.leaf_pins,
        "n_vars": row.n_vars,
        "n_clauses": row.n_clauses,
        "cnf_sha256": &row.cnf_sha256,
        "proof_path": repo_relative_string(&row.proof_path),
        "proof_bytes": row.proof_bytes,
        "proof_sha256": &row.proof_sha256,
        "grat_path": repo_relative_string(&row.grat_path),
        "grat_bytes": row.grat_bytes,
        "grat_sha256": &row.grat_sha256,
        "solve_us": row.solve_us,
        "gratgen_us": row.gratgen_us,
        "gratchk_us": row.gratchk_us,
    })
}

fn proof_variant_summary(records: &[ProofRecord]) -> serde_json::Value {
    json!({
        "encoding": unique_record_values(records, |record| record.encoding_variant),
        "solver": unique_record_values(records, |record| record.solver_variant),
        "proof": unique_record_values(records, |record| record.proof_variant),
        "proof_checker": unique_record_values(records, |record| record.proof_checker_variant),
        "replay_checker": unique_record_values(records, |record| record.replay_checker_variant),
        "lrat_checker": unique_record_values(records, |record| record.lrat_checker_variant),
    })
}

fn unique_record_values<F>(records: &[ProofRecord], mut value: F) -> Vec<&'static str>
where
    F: FnMut(&ProofRecord) -> &'static str,
{
    let mut values = records
        .iter()
        .map(|record| value(record))
        .collect::<Vec<_>>();
    values.sort_unstable();
    values.dedup();
    values
}

fn unique_frat_rs_record_values<F>(records: &[FratRsProofRecord], mut value: F) -> Vec<&'static str>
where
    F: FnMut(&FratRsProofRecord) -> &'static str,
{
    let mut values = records
        .iter()
        .map(|record| value(record))
        .collect::<Vec<_>>();
    values.sort_unstable();
    values.dedup();
    values
}

fn unique_grat_record_values<F>(records: &[GratProofRecord], mut value: F) -> Vec<&'static str>
where
    F: FnMut(&GratProofRecord) -> &'static str,
{
    let mut values = records
        .iter()
        .map(|record| value(record))
        .collect::<Vec<_>>();
    values.sort_unstable();
    values.dedup();
    values
}

fn format_leaf_pins(leaf_pins: &[(usize, usize)]) -> String {
    if leaf_pins.is_empty() {
        return "all".to_owned();
    }
    leaf_pins
        .iter()
        .map(|(pos, choice)| format!("{pos}:{choice}"))
        .collect::<Vec<_>>()
        .join(",")
}

#[derive(Clone, Copy)]
struct CubeCoverage<'a> {
    scope: &'a str,
    covers_baseline_shape_shard: bool,
    split_variables: &'a [&'a str],
    covered_leaf_assignments: usize,
    parent_leaf_assignments: usize,
}

fn cube_split_comparison(records: &[ProofRecord]) -> Result<serde_json::Value> {
    cube_split_comparison_for(
        records,
        "K=9 shape 0 split into four cubes by leaf position 0",
        0,
        CubeCoverage {
            scope: "full shape shard",
            covers_baseline_shape_shard: true,
            split_variables: &["shape_id", "leaf0"],
            covered_leaf_assignments: LeafKind::ALL_WITH_VAR1.len().pow(5),
            parent_leaf_assignments: LeafKind::ALL_WITH_VAR1.len().pow(5),
        },
    )
}

fn cube_split_comparison_for(
    records: &[ProofRecord],
    coverage: &str,
    baseline_shape_id: usize,
    cube_coverage: CubeCoverage<'_>,
) -> Result<serde_json::Value> {
    let aggregate = json!({
        "proof_bytes": records.iter().map(|record| record.proof_bytes).sum::<u64>(),
        "lrat_bytes": records.iter().map(|record| record.lrat_bytes).sum::<u64>(),
        "solve_us": records.iter().map(|record| record.solve_us).sum::<u128>(),
        "proof_check_us": records.iter().map(|record| record.proof_check_us).sum::<u128>(),
        "lrat_check_us": records.iter().map(|record| record.lrat_check_us).sum::<u128>(),
        "max_proof_check_us": records.iter().map(|record| record.proof_check_us).max().unwrap_or(0),
        "max_lrat_bytes": records.iter().map(|record| record.lrat_bytes).max().unwrap_or(0),
        "max_proof_bytes": records.iter().map(|record| record.proof_bytes).max().unwrap_or(0),
    });

    let baseline_path = repo_root().join(OUT_DIR).join("manifest.tsv");
    let baseline = if baseline_path.exists() {
        let baseline_rows = read_manifest(&baseline_path)?;
        baseline_rows
            .into_iter()
            .find(|row| {
                row.internal == 4
                    && row.shape_id == Some(baseline_shape_id)
                    && row.leaf_pins.is_empty()
            })
            .map(|row| {
                json!({
                    "label": row.label,
                    "proof_bytes": row.proof_bytes,
                    "lrat_bytes": row.lrat_bytes,
                    "solve_us": row.solve_us,
                    "proof_check_us": row.proof_check_us,
                    "solver_variant": row.solver_variant,
                    "proof_variant": row.proof_variant,
                    "proof_checker_variant": row.proof_checker_variant,
                    "replay_checker_variant": row.replay_checker_variant,
                    "lrat_checker_variant": row.lrat_checker_variant,
                    "proof_path": repo_relative_string(&row.proof_path),
                    "lrat_path": repo_relative_string(&row.lrat_path),
                })
            })
    } else {
        None
    };

    Ok(json!({
        "coverage": coverage,
        "cube_coverage": {
            "scope": cube_coverage.scope,
            "covers_baseline_shape_shard": cube_coverage.covers_baseline_shape_shard,
            "split_variables": cube_coverage.split_variables,
            "covered_leaf_assignments": cube_coverage.covered_leaf_assignments,
            "parent_leaf_assignments": cube_coverage.parent_leaf_assignments,
        },
        "baseline_shape_id": baseline_shape_id,
        "target": "Sub(Var0, Var1)",
        "target_hash": target_sub_hash(),
        "cube_aggregate": aggregate,
        "baseline_shape_shard": baseline,
        "baseline_manifest": repo_relative_string(&baseline_path),
    }))
}

fn repo_relative_string(path: &Path) -> String {
    let root = repo_root();
    path.strip_prefix(&root)
        .unwrap_or(path)
        .display()
        .to_string()
}
