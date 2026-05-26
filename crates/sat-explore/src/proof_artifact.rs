#![cfg(feature = "sat")]

//! Reusable proof-artifact replay helpers for K-minimality SAT smokes.
//!
//! The current implementation is intentionally scoped to the K=11
//! `Sub(Var0, Var1)` lower-bound artifacts. It regenerates the exact-size
//! fingerprint CNF from manifest metadata, verifies recorded SHA-256 hashes,
//! replays the binary DRAT proof with `drat-trim -i`, and independently
//! checks retained LRAT with `lrat-check` plus the CakeML `cake_lpr` checker.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use rustsat::instances::{BasicVarManager, ManageVars, SatInstance};
use rustsat::types::constraints::CardConstraint;
use rustsat::types::{Clause, Lit, Var};

use crate::k11::{CATALAN, build_tree_from_id, target_sub_hash};
use crate::{HASH_BITS, LeafKind};

pub const TRUSTED_SOLVER_VARIANT: &str = "rustsat-cadical";
pub const TRUSTED_PROOF_VARIANT: &str = "binary-drat";
pub const TRUSTED_PROOF_CHECKER_VARIANT: &str = "drat-trim -i -L";
pub const TRUSTED_REPLAY_CHECKER_VARIANT: &str = "drat-trim -i";
pub const TRUSTED_LRAT_CHECKER_VARIANT: &str = "lrat-check";
pub const TRUSTED_CAKE_LPR_CHECKER_VARIANT: &str = "cake_lpr";
pub const TRUSTED_ENCODING_VARIANT: &str = "hash-implication-v1";
pub const BLOCKING_ENCODING_VARIANT: &str = "target-hash-blocking-v1";

#[derive(Debug)]
pub struct ExactChoice {
    pub shape_choice: Vec<Var>,
    pub leaf_choice: Vec<Vec<Var>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactPins {
    pub shape_id: Option<usize>,
    pub leaf_pins: Vec<(usize, usize)>,
}

impl ExactPins {
    pub fn none() -> Self {
        Self {
            shape_id: None,
            leaf_pins: Vec::new(),
        }
    }

    pub fn shape(shape_id: usize) -> Self {
        Self {
            shape_id: Some(shape_id),
            leaf_pins: Vec::new(),
        }
    }

    pub fn shape_leaf(shape_id: usize, leaf_pos: usize, leaf_choice: usize) -> Self {
        Self {
            shape_id: Some(shape_id),
            leaf_pins: vec![(leaf_pos, leaf_choice)],
        }
    }

    pub fn shape_leaves(shape_id: usize, leaf_pins: Vec<(usize, usize)>) -> Self {
        Self {
            shape_id: Some(shape_id),
            leaf_pins,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ManifestRow {
    pub label: String,
    pub k: usize,
    pub internal: usize,
    pub shape_id: Option<usize>,
    pub shape_count: usize,
    pub leaf_pos: Option<usize>,
    pub leaf_choice: Option<usize>,
    pub leaf_pins: Vec<(usize, usize)>,
    pub encoding_variant: String,
    pub n_vars: u32,
    pub n_clauses: usize,
    pub cnf_sha256: String,
    pub proof_bytes: u64,
    pub proof_sha256: String,
    pub solve_us: u128,
    pub proof_check_us: u128,
    pub proof_check: String,
    pub solver_variant: String,
    pub proof_variant: String,
    pub proof_checker_variant: String,
    pub replay_checker_variant: String,
    pub lrat_checker_variant: String,
    pub cake_lpr_checker_variant: String,
    pub lrat_bytes: u64,
    pub lrat_sha256: String,
    pub lrat_emit_us: u128,
    pub proof_path: PathBuf,
    pub lrat_path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplaySummary {
    pub manifest_path: PathBuf,
    pub rows: usize,
    pub proof_bytes: u64,
    pub lrat_bytes: u64,
    pub proof_check_us: u128,
    pub coverage: CoverageSummary,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoverageStatus {
    CompleteKLessThan11,
    CompleteShapeShard {
        internal: usize,
        shape_id: usize,
        split_leaf_pos: Option<usize>,
    },
    PartialCubes,
    MixedOrIncomplete,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoverageSummary {
    pub status: CoverageStatus,
    pub rows: usize,
    pub covered_exact_sizes: Vec<usize>,
    pub complete_lower_bound_k_lt_11: bool,
    pub complete_shape_shards: Vec<(usize, usize)>,
    pub shape_cube_coverage: Option<ShapeCubeCoverage>,
    pub partial_cube_rows: usize,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeCubeCoverage {
    pub internal: usize,
    pub shape_id: usize,
    pub row_count: usize,
    pub covered_leaf_assignments: usize,
    pub parent_leaf_assignments: usize,
    pub uncovered_leaf_assignments: usize,
    pub overlap_leaf_assignments: usize,
    pub max_cover_count: usize,
    pub split_leaf_pos: Option<usize>,
}

impl CoverageSummary {
    pub fn status_line(&self) -> String {
        match self.status {
            CoverageStatus::CompleteKLessThan11 => "complete-k<11-lower-bound".to_owned(),
            CoverageStatus::CompleteShapeShard {
                internal,
                shape_id,
                split_leaf_pos,
            } => {
                let partition = split_leaf_pos
                    .map(|pos| format!("split_leaf_pos={pos}"))
                    .unwrap_or_else(|| "cube_cover=true".to_owned());
                format!("complete-shape-shard internal={internal} shape_id={shape_id} {partition}")
            }
            CoverageStatus::PartialCubes => "partial-cubes".to_owned(),
            CoverageStatus::MixedOrIncomplete => "mixed-or-incomplete".to_owned(),
        }
    }
}

/// Replay a K=11 `Sub(Var0, Var1)` proof artifact directory.
///
/// `artifact_dir` must contain `manifest.tsv`, binary DRAT proofs, and LRAT
/// files referenced by that manifest. Temporary regenerated CNFs are written
/// under `artifact_dir/replay-cnfs` and removed after successful replay.
pub fn replay_k11_sub_manifest_dir(artifact_dir: &Path) -> Result<ReplaySummary> {
    replay_k11_sub_manifest(&artifact_dir.join("manifest.tsv"))
}

/// Replay a K=11 `Sub(Var0, Var1)` proof artifact manifest.
pub fn replay_k11_sub_manifest(manifest_path: &Path) -> Result<ReplaySummary> {
    let rows = read_manifest(manifest_path)?;
    if rows.is_empty() {
        bail!("manifest has no proof rows: {}", manifest_path.display());
    }
    let coverage = classify_k11_sub_coverage(&rows)?;

    let artifact_dir = manifest_path.parent().with_context(|| {
        format!(
            "manifest has no parent directory: {}",
            manifest_path.display()
        )
    })?;
    let replay_dir = artifact_dir.join("replay-cnfs");
    fs::create_dir_all(&replay_dir)
        .with_context(|| format!("creating replay CNF directory {}", replay_dir.display()))?;

    rows.par_iter()
        .map(|row| replay_manifest_row(row, &replay_dir))
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<Result<Vec<_>>>()?;

    fs::remove_dir_all(&replay_dir)
        .with_context(|| format!("removing replay CNF directory {}", replay_dir.display()))?;

    Ok(ReplaySummary {
        manifest_path: manifest_path.to_path_buf(),
        rows: rows.len(),
        proof_bytes: rows.iter().map(|row| row.proof_bytes).sum(),
        lrat_bytes: rows.iter().map(|row| row.lrat_bytes).sum(),
        proof_check_us: rows.iter().map(|row| row.proof_check_us).sum(),
        coverage,
    })
}

pub fn replay_manifest_row(row: &ManifestRow, replay_dir: &Path) -> Result<()> {
    validate_k11_sub_row_metadata(row)?;
    validate_trusted_replay_variants(row)?;
    if row.proof_check != TRUSTED_PROOF_CHECKER_VARIANT {
        bail!(
            "{}: unexpected proof checker recorded in manifest: {}",
            row.label,
            row.proof_check
        );
    }
    if row.lrat_emit_us == 0 {
        bail!("{}: manifest recorded zero LRAT emission time", row.label);
    }

    let pins = ExactPins {
        shape_id: row.shape_id,
        leaf_pins: row.leaf_pins.clone(),
    };
    let (instance, _choice) = encode_exact_synthesis_with_encoding(
        row.internal,
        target_sub_hash(),
        pins,
        &row.encoding_variant,
    )?;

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

    let cnf_path = replay_dir.join(format!("{}.cnf", row.label));
    if cnf_path.exists() {
        fs::remove_file(&cnf_path)
            .with_context(|| format!("removing stale replay CNF {}", cnf_path.display()))?;
    }
    cnf.write_dimacs_path(&cnf_path, n_vars)
        .with_context(|| format!("writing replay CNF {}", cnf_path.display()))?;
    let cnf_sha256 = sha256_file(&cnf_path)?;
    if cnf_sha256 != row.cnf_sha256 {
        bail!(
            "{}: replay CNF hash mismatch: manifest={} replay={}",
            row.label,
            row.cnf_sha256,
            cnf_sha256
        );
    }

    verify_recorded_file(
        &row.label,
        "proof",
        &row.proof_path,
        row.proof_bytes,
        &row.proof_sha256,
    )?;
    verify_recorded_file(
        &row.label,
        "LRAT",
        &row.lrat_path,
        row.lrat_bytes,
        &row.lrat_sha256,
    )?;
    replay_binary_drat_with_drat_trim(&row.label, &cnf_path, &row.proof_path)?;
    replay_lrat_with_lrat_check(&row.label, &cnf_path, &row.lrat_path)?;
    replay_lrat_with_cake_lpr(&row.label, &cnf_path, &row.lrat_path)?;

    fs::remove_file(&cnf_path)
        .with_context(|| format!("removing replay CNF {}", cnf_path.display()))?;
    Ok(())
}

fn validate_trusted_replay_variants(row: &ManifestRow) -> Result<()> {
    match row.encoding_variant.as_str() {
        TRUSTED_ENCODING_VARIANT | BLOCKING_ENCODING_VARIANT => {}
        actual => bail!(
            "{}: unsupported exact CNF encoding variant: {actual:?}",
            row.label
        ),
    }

    let expected = [
        (
            "solver_variant",
            row.solver_variant.as_str(),
            TRUSTED_SOLVER_VARIANT,
        ),
        (
            "proof_variant",
            row.proof_variant.as_str(),
            TRUSTED_PROOF_VARIANT,
        ),
        (
            "proof_checker_variant",
            row.proof_checker_variant.as_str(),
            TRUSTED_PROOF_CHECKER_VARIANT,
        ),
        (
            "replay_checker_variant",
            row.replay_checker_variant.as_str(),
            TRUSTED_REPLAY_CHECKER_VARIANT,
        ),
        (
            "lrat_checker_variant",
            row.lrat_checker_variant.as_str(),
            TRUSTED_LRAT_CHECKER_VARIANT,
        ),
        (
            "cake_lpr_checker_variant",
            row.cake_lpr_checker_variant.as_str(),
            TRUSTED_CAKE_LPR_CHECKER_VARIANT,
        ),
    ];
    for (field, actual, trusted) in expected {
        if actual != trusted {
            bail!(
                "{}: unsupported proof artifact {field}: expected {trusted:?}, got {actual:?}",
                row.label
            );
        }
    }
    Ok(())
}

pub fn classify_k11_sub_coverage(rows: &[ManifestRow]) -> Result<CoverageSummary> {
    if rows.is_empty() {
        bail!("cannot classify coverage for an empty manifest");
    }
    for row in rows {
        validate_k11_sub_row_metadata(row)?;
    }

    let covered_exact_sizes = covered_exact_sizes(rows);
    let complete_lower_bound_k_lt_11 = is_complete_k_less_than_11(rows);
    let shape_cube_coverage = single_shape_cube_coverage(rows);
    let complete_shape_shards = shape_cube_coverage
        .iter()
        .filter(|coverage| coverage.is_complete())
        .map(|coverage| (coverage.internal, coverage.shape_id))
        .collect::<Vec<_>>();
    let partial_cube_rows = rows
        .iter()
        .filter(|row| row.shape_id.is_some() && !row.leaf_pins.is_empty())
        .count();

    let status = if complete_lower_bound_k_lt_11 {
        CoverageStatus::CompleteKLessThan11
    } else if let Some(coverage) = shape_cube_coverage
        .as_ref()
        .filter(|coverage| coverage.is_complete())
    {
        CoverageStatus::CompleteShapeShard {
            internal: coverage.internal,
            shape_id: coverage.shape_id,
            split_leaf_pos: coverage.split_leaf_pos,
        }
    } else if shape_cube_coverage.is_some() && partial_cube_rows == rows.len() {
        CoverageStatus::PartialCubes
    } else {
        CoverageStatus::MixedOrIncomplete
    };

    let mut notes = Vec::new();
    if !covered_exact_sizes.is_empty() {
        notes.push(format!(
            "complete exact-size coverage for K={}",
            format_usize_list(&covered_exact_sizes)
        ));
    }
    if complete_lower_bound_k_lt_11 {
        notes.push("manifest covers exact K=1,3,5,7,9 lower-bound rows".to_owned());
    }
    if !complete_shape_shards.is_empty() {
        notes.push(format!(
            "complete shape shards: {}",
            format_shape_shard_list(&complete_shape_shards)
        ));
    }
    if let Some(coverage) = &shape_cube_coverage {
        notes.push(format!(
            "finite leaf-cube coverage covers {}/{} assignments for internal={} shape_id={} rows={}",
            coverage.covered_leaf_assignments,
            coverage.parent_leaf_assignments,
            coverage.internal,
            coverage.shape_id,
            coverage.row_count
        ));
        if coverage.uncovered_leaf_assignments > 0 {
            notes.push(format!(
                "finite leaf-cube coverage leaves {} assignments uncovered",
                coverage.uncovered_leaf_assignments
            ));
        }
        if coverage.overlap_leaf_assignments > 0 {
            notes.push(format!(
                "finite leaf-cube coverage overlaps on {} assignments; max_cover_count={}",
                coverage.overlap_leaf_assignments, coverage.max_cover_count
            ));
        } else {
            notes.push("finite leaf-cube coverage is disjoint".to_owned());
        }
    } else if partial_cube_rows > 0 {
        notes.push(format!(
            "{partial_cube_rows}/{} rows have shape-scoped leaf pins",
            rows.len()
        ));
    }
    if matches!(status, CoverageStatus::PartialCubes) {
        notes.push(
            "partial cubes are checked UNSAT subproblems but do not cover a full shape shard"
                .to_owned(),
        );
    }
    if matches!(status, CoverageStatus::MixedOrIncomplete) {
        notes.push(
            "manifest is not a recognized complete lower-bound or shape-shard certificate"
                .to_owned(),
        );
    }

    Ok(CoverageSummary {
        status,
        rows: rows.len(),
        covered_exact_sizes,
        complete_lower_bound_k_lt_11,
        complete_shape_shards,
        shape_cube_coverage,
        partial_cube_rows,
        notes,
    })
}

impl ShapeCubeCoverage {
    fn is_complete(&self) -> bool {
        self.covered_leaf_assignments == self.parent_leaf_assignments
    }

    pub fn is_disjoint(&self) -> bool {
        self.overlap_leaf_assignments == 0
    }
}

fn validate_k11_sub_row_metadata(row: &ManifestRow) -> Result<()> {
    if row.internal >= CATALAN.len() || row.internal > 4 {
        bail!(
            "{}: manifest internal size {} exceeds K<11 replay scope",
            row.label,
            row.internal
        );
    }
    if row.k != 2 * row.internal + 1 {
        bail!(
            "{}: manifest K/internal mismatch: k={} internal={}",
            row.label,
            row.k,
            row.internal
        );
    }
    if row.shape_count != CATALAN[row.internal] {
        bail!(
            "{}: manifest shape_count mismatch: expected={} actual={}",
            row.label,
            CATALAN[row.internal],
            row.shape_count
        );
    }
    if let Some(shape_id) = row.shape_id
        && shape_id >= CATALAN[row.internal]
    {
        bail!(
            "{}: shape_id {} out of range for internal={} shape_count={}",
            row.label,
            shape_id,
            row.internal,
            CATALAN[row.internal]
        );
    }
    match (row.leaf_pos, row.leaf_choice) {
        (Some(leaf_pos), Some(leaf_choice)) => {
            validate_leaf_pin(row, leaf_pos, leaf_choice)?;
        }
        (None, None) => {}
        _ => bail!(
            "{}: manifest leaf_pos and leaf_choice must both be set or both be all",
            row.label
        ),
    }

    let mut seen_positions = BTreeSet::new();
    for &(leaf_pos, leaf_choice) in &row.leaf_pins {
        validate_leaf_pin(row, leaf_pos, leaf_choice)?;
        if !seen_positions.insert(leaf_pos) {
            bail!("{}: duplicate leaf pin for leaf_pos={leaf_pos}", row.label);
        }
    }

    Ok(())
}

fn validate_leaf_pin(row: &ManifestRow, leaf_pos: usize, leaf_choice: usize) -> Result<()> {
    let leaf_count = row.internal + 1;
    if leaf_pos >= leaf_count {
        bail!(
            "{}: leaf_pos {} out of range for internal={} leaf_count={}",
            row.label,
            leaf_pos,
            row.internal,
            leaf_count
        );
    }
    let alphabet_count = LeafKind::ALL_WITH_VAR1.len();
    if leaf_choice >= alphabet_count {
        bail!(
            "{}: leaf_choice {} out of range for alphabet_count={}",
            row.label,
            leaf_choice,
            alphabet_count
        );
    }
    Ok(())
}

fn covered_exact_sizes(rows: &[ManifestRow]) -> Vec<usize> {
    let mut sizes = Vec::new();
    for internal in 0..=4 {
        let internal_rows = rows
            .iter()
            .filter(|row| row.internal == internal)
            .collect::<Vec<_>>();
        if internal_rows.is_empty() || internal_rows.iter().any(|row| !row.leaf_pins.is_empty()) {
            continue;
        }

        let all_shapes_row = internal_rows.len() == 1 && internal_rows[0].shape_id.is_none();
        let split_by_shape = {
            let mut shape_ids = BTreeSet::new();
            internal_rows.iter().all(|row| {
                row.shape_id
                    .map(|shape_id| shape_ids.insert(shape_id))
                    .unwrap_or(false)
            }) && internal_rows.len() == CATALAN[internal]
                && shape_ids.len() == CATALAN[internal]
        };

        if all_shapes_row || split_by_shape {
            sizes.push(2 * internal + 1);
        }
    }
    sizes
}

fn is_complete_k_less_than_11(rows: &[ManifestRow]) -> bool {
    if rows
        .iter()
        .any(|row| row.internal > 4 || !row.leaf_pins.is_empty())
    {
        return false;
    }

    covered_exact_sizes(rows) == vec![1, 3, 5, 7, 9]
}

fn single_shape_cube_coverage(rows: &[ManifestRow]) -> Option<ShapeCubeCoverage> {
    let first = rows.first()?;
    let internal = first.internal;
    let shape_id = first.shape_id?;
    if rows
        .iter()
        .any(|row| row.internal != internal || row.shape_id != Some(shape_id))
    {
        return None;
    }

    let alphabet_count = LeafKind::ALL_WITH_VAR1.len();
    let leaf_count = internal + 1;
    let parent_leaf_assignments = alphabet_count.pow(leaf_count as u32);
    let mut covered_leaf_assignments = 0;
    let mut overlap_leaf_assignments = 0;
    let mut max_cover_count = 0;
    for assignment in 0..parent_leaf_assignments {
        let cover_count = rows
            .iter()
            .filter(|row| row_covers_assignment(row, assignment, alphabet_count))
            .count();
        max_cover_count = max_cover_count.max(cover_count);
        if cover_count > 0 {
            covered_leaf_assignments += 1;
        }
        if cover_count > 1 {
            overlap_leaf_assignments += 1;
        }
    }

    Some(ShapeCubeCoverage {
        internal,
        shape_id,
        row_count: rows.len(),
        covered_leaf_assignments,
        parent_leaf_assignments,
        uncovered_leaf_assignments: parent_leaf_assignments - covered_leaf_assignments,
        overlap_leaf_assignments,
        max_cover_count,
        split_leaf_pos: single_leaf_split_pos(rows),
    })
}

fn row_covers_assignment(row: &ManifestRow, assignment: usize, alphabet_count: usize) -> bool {
    row.leaf_pins.iter().all(|&(leaf_pos, leaf_choice)| {
        assignment_leaf_choice(assignment, leaf_pos, alphabet_count) == leaf_choice
    })
}

fn assignment_leaf_choice(mut assignment: usize, leaf_pos: usize, alphabet_count: usize) -> usize {
    for _ in 0..leaf_pos {
        assignment /= alphabet_count;
    }
    assignment % alphabet_count
}

fn single_leaf_split_pos(rows: &[ManifestRow]) -> Option<usize> {
    let mut groups: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for row in rows {
        if row.leaf_pins.len() != 1 {
            return None;
        };
        let (leaf_pos, leaf_choice) = row.leaf_pins[0];
        groups.entry(leaf_pos).or_default().insert(leaf_choice);
    }

    let alphabet_count = LeafKind::ALL_WITH_VAR1.len();
    if groups.len() != 1 {
        return None;
    }
    let (leaf_pos, choices) = groups.into_iter().next()?;
    (rows.len() == alphabet_count && choices.len() == alphabet_count).then_some(leaf_pos)
}

fn format_usize_list(values: &[usize]) -> String {
    values
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn format_shape_shard_list(shards: &[(usize, usize)]) -> String {
    shards
        .iter()
        .map(|(internal, shape_id)| format!("internal={internal}:shape_id={shape_id}"))
        .collect::<Vec<_>>()
        .join(",")
}

pub fn encode_exact_synthesis(
    internal: usize,
    target_hash: u64,
) -> (SatInstance<BasicVarManager>, ExactChoice) {
    assert!(
        internal <= 4,
        "proof smoke currently covers exact sizes K=1,3,5,7,9"
    );

    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();
    let shape_count = CATALAN[internal];
    let leaf_count = internal + 1;
    let alphabet = &LeafKind::ALL_WITH_VAR1;
    let alphabet_count = alphabet.len();

    let shape_choice: Vec<Var> = (0..shape_count).map(|_| instance.new_var()).collect();
    let leaf_choice: Vec<Vec<Var>> = (0..leaf_count)
        .map(|_| (0..alphabet_count).map(|_| instance.new_var()).collect())
        .collect();
    let tree_hash: Vec<Var> = (0..HASH_BITS).map(|_| instance.new_var()).collect();

    instance.add_card_constr(CardConstraint::new_eq(
        shape_choice.iter().map(|var| var.pos_lit()),
        1,
    ));
    for choices in &leaf_choice {
        instance.add_card_constr(CardConstraint::new_eq(
            choices.iter().map(|var| var.pos_lit()),
            1,
        ));
    }

    for (bit, var) in tree_hash.iter().enumerate() {
        let lit = if (target_hash >> bit) & 1 == 1 {
            var.pos_lit()
        } else {
            !var.pos_lit()
        };
        instance.add_unit(lit);
    }

    let leaf_assignments = alphabet_count.pow(leaf_count as u32);
    let mut leaves = vec![LeafKind::One; leaf_count];
    let mut leaf_indices = vec![0usize; leaf_count];

    for (shape_id, shape_var) in shape_choice.iter().enumerate() {
        let shape_lit = shape_var.pos_lit();
        for counter in 0..leaf_assignments {
            decode_leaf_assignment(counter, alphabet, &mut leaves, &mut leaf_indices);
            let (canon, rest) = build_tree_from_id(internal, shape_id, &leaves);
            assert!(rest.is_empty(), "leaves left over after exact-size build");
            let combo_hash = canon.hash();

            let mut antecedents = Vec::with_capacity(leaf_count + 1);
            antecedents.push(shape_lit);
            for pos in 0..leaf_count {
                antecedents.push(leaf_choice[pos][leaf_indices[pos]].pos_lit());
            }

            for (bit, &hash_var) in tree_hash.iter().enumerate() {
                let bit_lit = if (combo_hash >> bit) & 1 == 1 {
                    hash_var.pos_lit()
                } else {
                    !hash_var.pos_lit()
                };
                let mut clause: Vec<Lit> = antecedents.iter().map(|&lit| !lit).collect();
                clause.push(bit_lit);
                let clause: Clause = clause.into_iter().collect();
                instance.add_clause(clause);
            }
        }
    }

    (
        instance,
        ExactChoice {
            shape_choice,
            leaf_choice,
        },
    )
}

pub fn encode_exact_synthesis_with_encoding(
    internal: usize,
    target_hash: u64,
    pins: ExactPins,
    encoding_variant: &str,
) -> Result<(SatInstance<BasicVarManager>, ExactChoice)> {
    match encoding_variant {
        TRUSTED_ENCODING_VARIANT => {
            let (mut instance, choice) = encode_exact_synthesis(internal, target_hash);
            apply_exact_pins(&mut instance, &choice, pins)?;
            Ok((instance, choice))
        }
        BLOCKING_ENCODING_VARIANT => encode_exact_synthesis_blocking(internal, target_hash, pins),
        _ => bail!("unsupported exact CNF encoding variant: {encoding_variant}"),
    }
}

/// Build a direct target-hash encoding for exact-size synthesis.
///
/// The older `hash-implication-v1` encoding introduces target hash variables and
/// emits one implication per hash bit. After the target hash is fixed, each
/// nonmatching assignment only needs one blocking clause. This encoder emits
/// that projected formula directly, and specializes the table to any recorded
/// shape/leaf pins.
pub fn encode_exact_synthesis_blocking(
    internal: usize,
    target_hash: u64,
    pins: ExactPins,
) -> Result<(SatInstance<BasicVarManager>, ExactChoice)> {
    if internal > 4 {
        bail!("proof smoke currently covers exact sizes K=1,3,5,7,9");
    }

    let mut instance: SatInstance<BasicVarManager> = SatInstance::new();
    let shape_count = CATALAN[internal];
    let leaf_count = internal + 1;
    let alphabet = &LeafKind::ALL_WITH_VAR1;
    let alphabet_count = alphabet.len();

    let shape_pin = pins.shape_id;

    if let Some(shape_id) = shape_pin
        && shape_id >= shape_count
    {
        bail!(
            "shape shard {shape_id} out of range for internal={internal} shape_count={shape_count}"
        );
    }
    let leaf_pin_choices = normalized_leaf_pins(leaf_count, alphabet_count, &pins.leaf_pins)?;

    let shape_choice: Vec<Var> = (0..shape_count).map(|_| instance.new_var()).collect();
    let leaf_choice: Vec<Vec<Var>> = (0..leaf_count)
        .map(|_| (0..alphabet_count).map(|_| instance.new_var()).collect())
        .collect();

    if let Some(shape_id) = shape_pin {
        instance.add_unit(shape_choice[shape_id].pos_lit());
    } else {
        instance.add_card_constr(CardConstraint::new_eq(
            shape_choice.iter().map(|var| var.pos_lit()),
            1,
        ));
    }
    for choices in &leaf_choice {
        instance.add_card_constr(CardConstraint::new_eq(
            choices.iter().map(|var| var.pos_lit()),
            1,
        ));
    }
    for (leaf_pos, leaf_choice_idx) in pins.leaf_pins {
        instance.add_unit(leaf_choice[leaf_pos][leaf_choice_idx].pos_lit());
    }

    let shape_ids: Vec<usize> = shape_pin
        .map(|shape_id| vec![shape_id])
        .unwrap_or_else(|| (0..shape_count).collect());
    let leaf_assignments = alphabet_count.pow(leaf_count as u32);
    let mut leaves = vec![LeafKind::One; leaf_count];
    let mut leaf_indices = vec![0usize; leaf_count];

    for shape_id in shape_ids {
        let shape_lit = shape_choice[shape_id].pos_lit();
        for counter in 0..leaf_assignments {
            decode_leaf_assignment(counter, alphabet, &mut leaves, &mut leaf_indices);
            if !leaf_assignment_matches_pins(&leaf_indices, &leaf_pin_choices) {
                continue;
            }

            let (canon, rest) = build_tree_from_id(internal, shape_id, &leaves);
            assert!(rest.is_empty(), "leaves left over after exact-size build");
            if canon.hash() == target_hash {
                continue;
            }

            let mut clause = Vec::with_capacity(leaf_count + usize::from(shape_pin.is_none()));
            if shape_pin.is_none() {
                clause.push(!shape_lit);
            }
            for pos in 0..leaf_count {
                if leaf_pin_choices[pos].is_none() {
                    clause.push(!leaf_choice[pos][leaf_indices[pos]].pos_lit());
                }
            }
            let clause: Clause = clause.into_iter().collect();
            instance.add_clause(clause);
        }
    }

    Ok((
        instance,
        ExactChoice {
            shape_choice,
            leaf_choice,
        },
    ))
}

fn normalized_leaf_pins(
    leaf_count: usize,
    alphabet_count: usize,
    leaf_pins: &[(usize, usize)],
) -> Result<Vec<Option<usize>>> {
    let mut choices = vec![None; leaf_count];
    for &(leaf_pos, leaf_choice) in leaf_pins {
        if leaf_pos >= leaf_count {
            bail!("leaf pin leaf_pos={leaf_pos} out of range for leaf_count={leaf_count}");
        }
        if leaf_choice >= alphabet_count {
            bail!(
                "leaf pin leaf_choice={leaf_choice} out of range for alphabet_count={alphabet_count}"
            );
        }
        if let Some(previous) = choices[leaf_pos]
            && previous != leaf_choice
        {
            bail!("conflicting leaf pins for leaf_pos={leaf_pos}: {previous} versus {leaf_choice}");
        }
        choices[leaf_pos] = Some(leaf_choice);
    }
    Ok(choices)
}

fn leaf_assignment_matches_pins(leaf_indices: &[usize], leaf_pins: &[Option<usize>]) -> bool {
    leaf_indices
        .iter()
        .zip(leaf_pins)
        .all(|(&idx, &pin)| pin.map(|choice| idx == choice).unwrap_or(true))
}

pub fn apply_exact_pins(
    instance: &mut SatInstance<BasicVarManager>,
    choice: &ExactChoice,
    pins: ExactPins,
) -> Result<()> {
    if let Some(shape_id) = pins.shape_id {
        let shape_var = choice
            .shape_choice
            .get(shape_id)
            .with_context(|| format!("shape shard {shape_id} out of range"))?;
        instance.add_unit(shape_var.pos_lit());
    }
    for (leaf_pos, leaf_choice) in pins.leaf_pins {
        let leaf_var = choice
            .leaf_choice
            .get(leaf_pos)
            .and_then(|choices| choices.get(leaf_choice))
            .with_context(|| {
                format!("leaf pin leaf_pos={leaf_pos} leaf_choice={leaf_choice} out of range")
            })?;
        instance.add_unit(leaf_var.pos_lit());
    }
    Ok(())
}

pub fn read_manifest(path: &Path) -> Result<Vec<ManifestRow>> {
    let root = repo_root_from_manifest(path);
    let manifest_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let text =
        fs::read_to_string(path).with_context(|| format!("reading manifest {}", path.display()))?;
    let mut lines = text.lines();
    let header = lines
        .next()
        .with_context(|| format!("manifest is empty: {}", path.display()))?;
    let headers: Vec<_> = header.split('\t').collect();
    let mut rows = Vec::new();
    for (line_idx, line) in lines.enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let values: Vec<_> = line.split('\t').collect();
        if values.len() != headers.len() {
            bail!(
                "{}:{}: expected {} manifest fields, got {}",
                path.display(),
                line_idx + 2,
                headers.len(),
                values.len()
            );
        }
        let fields: HashMap<_, _> = headers
            .iter()
            .copied()
            .zip(values.iter().copied())
            .collect();
        let line_no = line_idx + 2;
        let proof_check = manifest_field(&fields, "proof_check", path, line_no)?.to_owned();
        rows.push(ManifestRow {
            label: manifest_field(&fields, "label", path, line_no)?.to_owned(),
            k: manifest_parse(&fields, "k", path, line_no)?,
            internal: manifest_parse(&fields, "internal", path, line_no)?,
            shape_id: manifest_parse_optional(&fields, "shape_id", path, line_no)?,
            shape_count: manifest_parse(&fields, "shape_count", path, line_no)?,
            leaf_pos: manifest_parse_optional(&fields, "leaf_pos", path, line_no)?,
            leaf_choice: manifest_parse_optional(&fields, "leaf_choice", path, line_no)?,
            leaf_pins: manifest_leaf_pins(&fields, path, line_no)?,
            encoding_variant: manifest_field_or(
                &fields,
                "encoding_variant",
                TRUSTED_ENCODING_VARIANT,
            )
            .to_owned(),
            n_vars: manifest_parse(&fields, "n_vars", path, line_no)?,
            n_clauses: manifest_parse(&fields, "n_clauses", path, line_no)?,
            cnf_sha256: manifest_field(&fields, "cnf_sha256", path, line_no)?.to_owned(),
            proof_bytes: manifest_parse(&fields, "proof_bytes", path, line_no)?,
            proof_sha256: manifest_field(&fields, "proof_sha256", path, line_no)?.to_owned(),
            solve_us: manifest_parse(&fields, "solve_us", path, line_no)?,
            proof_check_us: manifest_parse(&fields, "proof_check_us", path, line_no)?,
            solver_variant: manifest_field_or(&fields, "solver_variant", TRUSTED_SOLVER_VARIANT)
                .to_owned(),
            proof_variant: manifest_field_or(&fields, "proof_variant", TRUSTED_PROOF_VARIANT)
                .to_owned(),
            proof_checker_variant: manifest_field_or(
                &fields,
                "proof_checker_variant",
                &proof_check,
            )
            .to_owned(),
            replay_checker_variant: manifest_field_or(
                &fields,
                "replay_checker_variant",
                TRUSTED_REPLAY_CHECKER_VARIANT,
            )
            .to_owned(),
            lrat_checker_variant: manifest_field_or(
                &fields,
                "lrat_checker_variant",
                TRUSTED_LRAT_CHECKER_VARIANT,
            )
            .to_owned(),
            cake_lpr_checker_variant: manifest_field_or(
                &fields,
                "cake_lpr_checker_variant",
                TRUSTED_CAKE_LPR_CHECKER_VARIANT,
            )
            .to_owned(),
            proof_check,
            lrat_bytes: manifest_parse(&fields, "lrat_bytes", path, line_no)?,
            lrat_sha256: manifest_field(&fields, "lrat_sha256", path, line_no)?.to_owned(),
            lrat_emit_us: manifest_parse(&fields, "lrat_emit_us", path, line_no)?,
            proof_path: manifest_path(
                &root,
                manifest_dir,
                manifest_field(&fields, "proof_path", path, line_no)?,
            ),
            lrat_path: manifest_path(
                &root,
                manifest_dir,
                manifest_field(&fields, "lrat_path", path, line_no)?,
            ),
        });
    }
    Ok(rows)
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let output = Command::new("sha256sum")
        .arg(path)
        .output()
        .with_context(|| "running sha256sum; is coreutils in the devshell?")?;
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "sha256sum failed for {} with status {}\nstdout:\n{}\nstderr:\n{}",
            path.display(),
            output.status,
            stdout,
            stderr
        );
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout
        .split_whitespace()
        .next()
        .map(str::to_owned)
        .with_context(|| format!("sha256sum produced no digest for {}", path.display()))
}

pub fn replay_binary_drat_with_drat_trim(
    label: &str,
    cnf_path: &Path,
    proof_path: &Path,
) -> Result<()> {
    let output = Command::new("drat-trim")
        .arg(cnf_path)
        .arg(proof_path)
        .arg("-i")
        .output()
        .with_context(|| "running replay drat-trim; is pkgs.drat-trim in the devshell?")?;

    if output.status.success() {
        return Ok(());
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    bail!(
        "{label}: replay drat-trim failed with status {}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        stdout,
        stderr
    )
}

pub fn replay_lrat_with_lrat_check(label: &str, cnf_path: &Path, lrat_path: &Path) -> Result<()> {
    let output = Command::new("lrat-check")
        .arg(cnf_path)
        .arg(lrat_path)
        .output()
        .with_context(|| "running lrat-check; is pkgs.drat-trim in the devshell?")?;

    if output.status.success() {
        return Ok(());
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    bail!(
        "{label}: lrat-check failed with status {}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        stdout,
        stderr
    )
}

pub fn replay_lrat_with_cake_lpr(label: &str, cnf_path: &Path, lrat_path: &Path) -> Result<()> {
    let output = Command::new("cake_lpr")
        .arg(cnf_path)
        .arg(lrat_path)
        .output()
        .with_context(|| "running cake_lpr; is the local cake_lpr package in the devshell?")?;
    let stdout = String::from_utf8_lossy(&output.stdout);

    if output.status.success() && stdout.contains("s VERIFIED UNSAT") {
        return Ok(());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    bail!(
        "{label}: cake_lpr failed with status {}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        stdout,
        stderr
    )
}

fn verify_recorded_file(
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
            "{label}: {kind} byte mismatch: manifest={} replay={}",
            expected_bytes,
            bytes
        );
    }
    let sha256 = sha256_file(path)?;
    if sha256 != expected_sha256 {
        bail!(
            "{label}: {kind} hash mismatch: manifest={} replay={}",
            expected_sha256,
            sha256
        );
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

fn manifest_field<'a>(
    fields: &'a HashMap<&str, &str>,
    name: &str,
    path: &Path,
    line_no: usize,
) -> Result<&'a str> {
    fields.get(name).copied().with_context(|| {
        format!(
            "{}:{line_no}: missing manifest field {name}",
            path.display()
        )
    })
}

fn manifest_field_or<'a>(fields: &'a HashMap<&str, &str>, name: &str, default: &'a str) -> &'a str {
    fields.get(name).copied().unwrap_or(default)
}

fn manifest_parse<T>(
    fields: &HashMap<&str, &str>,
    name: &str,
    path: &Path,
    line_no: usize,
) -> Result<T>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    let value = manifest_field(fields, name, path, line_no)?;
    value.parse::<T>().map_err(|err| {
        anyhow::anyhow!(
            "{}:{line_no}: invalid {name} value {value:?}: {err}",
            path.display()
        )
    })
}

fn manifest_parse_optional(
    fields: &HashMap<&str, &str>,
    name: &str,
    path: &Path,
    line_no: usize,
) -> Result<Option<usize>> {
    let value = manifest_field(fields, name, path, line_no)?;
    if value == "all" {
        return Ok(None);
    }
    value.parse::<usize>().map(Some).map_err(|err| {
        anyhow::anyhow!(
            "{}:{line_no}: invalid optional {name} value {value:?}: {err}",
            path.display()
        )
    })
}

fn manifest_leaf_pins(
    fields: &HashMap<&str, &str>,
    path: &Path,
    line_no: usize,
) -> Result<Vec<(usize, usize)>> {
    if let Some(value) = fields.get("leaf_pins").copied() {
        return parse_leaf_pins_value(value, path, line_no);
    }
    Ok(manifest_parse_optional(fields, "leaf_pos", path, line_no)?
        .zip(manifest_parse_optional(
            fields,
            "leaf_choice",
            path,
            line_no,
        )?)
        .into_iter()
        .collect())
}

fn parse_leaf_pins_value(value: &str, path: &Path, line_no: usize) -> Result<Vec<(usize, usize)>> {
    if value == "all" || value.is_empty() {
        return Ok(Vec::new());
    }
    value
        .split(',')
        .map(|pin| {
            let (pos, choice) = pin.split_once(':').with_context(|| {
                format!(
                    "{}:{line_no}: invalid leaf_pins item {pin:?}; expected pos:choice",
                    path.display()
                )
            })?;
            let pos = pos.parse::<usize>().map_err(|err| {
                anyhow::anyhow!(
                    "{}:{line_no}: invalid leaf pin position {pos:?}: {err}",
                    path.display()
                )
            })?;
            let choice = choice.parse::<usize>().map_err(|err| {
                anyhow::anyhow!(
                    "{}:{line_no}: invalid leaf pin choice {choice:?}: {err}",
                    path.display()
                )
            })?;
            Ok((pos, choice))
        })
        .collect()
}

fn manifest_path(root: &Path, manifest_dir: &Path, value: &str) -> PathBuf {
    let path = PathBuf::from(value);
    if path.is_absolute() {
        path
    } else {
        let manifest_relative = manifest_dir.join(&path);
        let repo_relative = root.join(&path);
        if manifest_relative.exists() || !repo_relative.exists() {
            manifest_relative
        } else {
            repo_relative
        }
    }
}

fn repo_root_from_manifest(manifest_path: &Path) -> PathBuf {
    let mut current = manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    loop {
        if current.join("Cargo.toml").exists() && current.join("crates").exists() {
            return current;
        }
        if !current.pop() {
            return std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustsat::solvers::{Solve, SolverResult};
    use rustsat_cadical::CaDiCaL;

    fn manifest_row(
        label: &str,
        internal: usize,
        shape_id: Option<usize>,
        leaf_pins: Vec<(usize, usize)>,
    ) -> ManifestRow {
        let single_leaf_pin = (leaf_pins.len() == 1).then(|| leaf_pins[0]);
        ManifestRow {
            label: label.to_owned(),
            k: 2 * internal + 1,
            internal,
            shape_id,
            shape_count: CATALAN[internal],
            leaf_pos: single_leaf_pin.map(|(leaf_pos, _)| leaf_pos),
            leaf_choice: single_leaf_pin.map(|(_, leaf_choice)| leaf_choice),
            leaf_pins,
            encoding_variant: TRUSTED_ENCODING_VARIANT.to_owned(),
            n_vars: 0,
            n_clauses: 0,
            cnf_sha256: "sha".to_owned(),
            proof_bytes: 0,
            proof_sha256: "sha".to_owned(),
            solve_us: 0,
            proof_check_us: 0,
            proof_check: TRUSTED_PROOF_CHECKER_VARIANT.to_owned(),
            solver_variant: TRUSTED_SOLVER_VARIANT.to_owned(),
            proof_variant: TRUSTED_PROOF_VARIANT.to_owned(),
            proof_checker_variant: TRUSTED_PROOF_CHECKER_VARIANT.to_owned(),
            replay_checker_variant: TRUSTED_REPLAY_CHECKER_VARIANT.to_owned(),
            lrat_checker_variant: TRUSTED_LRAT_CHECKER_VARIANT.to_owned(),
            cake_lpr_checker_variant: TRUSTED_CAKE_LPR_CHECKER_VARIANT.to_owned(),
            lrat_bytes: 0,
            lrat_sha256: "sha".to_owned(),
            lrat_emit_us: 1,
            proof_path: PathBuf::from("proof.drat"),
            lrat_path: PathBuf::from("proof.lrat"),
        }
    }

    #[test]
    fn classifies_complete_k_less_than_11_manifest() {
        let mut rows = Vec::new();
        for internal in 0..=3 {
            rows.push(manifest_row(
                &format!("k{}_all", 2 * internal + 1),
                internal,
                None,
                Vec::new(),
            ));
        }
        for shape_id in 0..CATALAN[4] {
            rows.push(manifest_row(
                &format!("k9_shape{shape_id}"),
                4,
                Some(shape_id),
                Vec::new(),
            ));
        }

        let summary = classify_k11_sub_coverage(&rows).unwrap();

        assert_eq!(summary.status, CoverageStatus::CompleteKLessThan11);
        assert_eq!(summary.covered_exact_sizes, vec![1, 3, 5, 7, 9]);
        assert!(summary.complete_lower_bound_k_lt_11);
        assert_eq!(summary.complete_shape_shards, Vec::new());
        assert_eq!(summary.shape_cube_coverage, None);
        assert_eq!(summary.partial_cube_rows, 0);
    }

    #[test]
    fn classifies_complete_shape_shard_leaf_split() {
        let rows = (0..LeafKind::ALL_WITH_VAR1.len())
            .map(|leaf_choice| {
                manifest_row(
                    &format!("k9_shape0_leaf0_{leaf_choice}"),
                    4,
                    Some(0),
                    vec![(0, leaf_choice)],
                )
            })
            .collect::<Vec<_>>();

        let summary = classify_k11_sub_coverage(&rows).unwrap();

        assert_eq!(
            summary.status,
            CoverageStatus::CompleteShapeShard {
                internal: 4,
                shape_id: 0,
                split_leaf_pos: Some(0),
            }
        );
        assert_eq!(summary.covered_exact_sizes, Vec::new());
        assert_eq!(summary.complete_shape_shards, vec![(4, 0)]);
        assert_eq!(
            summary.shape_cube_coverage,
            Some(ShapeCubeCoverage {
                internal: 4,
                shape_id: 0,
                row_count: 4,
                covered_leaf_assignments: 1024,
                parent_leaf_assignments: 1024,
                uncovered_leaf_assignments: 0,
                overlap_leaf_assignments: 0,
                max_cover_count: 1,
                split_leaf_pos: Some(0),
            })
        );
        assert_eq!(summary.partial_cube_rows, LeafKind::ALL_WITH_VAR1.len());
    }

    #[test]
    fn classifies_standalone_unsplit_shape_shard() {
        let rows = vec![manifest_row("k9_shape5", 4, Some(5), Vec::new())];

        let summary = classify_k11_sub_coverage(&rows).unwrap();

        assert_eq!(
            summary.status,
            CoverageStatus::CompleteShapeShard {
                internal: 4,
                shape_id: 5,
                split_leaf_pos: None,
            }
        );
        assert_eq!(summary.complete_shape_shards, vec![(4, 5)]);
        assert_eq!(
            summary.shape_cube_coverage,
            Some(ShapeCubeCoverage {
                internal: 4,
                shape_id: 5,
                row_count: 1,
                covered_leaf_assignments: 1024,
                parent_leaf_assignments: 1024,
                uncovered_leaf_assignments: 0,
                overlap_leaf_assignments: 0,
                max_cover_count: 1,
                split_leaf_pos: None,
            })
        );
        assert_eq!(summary.partial_cube_rows, 0);
    }

    #[test]
    fn classifies_complete_shape_shard_arbitrary_cube_cover() {
        let mut rows = Vec::new();
        for leaf0 in 0..3 {
            rows.push(manifest_row(
                &format!("k9_shape3_leaf0_{leaf0}"),
                4,
                Some(3),
                vec![(0, leaf0)],
            ));
        }
        for leaf1 in 0..LeafKind::ALL_WITH_VAR1.len() {
            rows.push(manifest_row(
                &format!("k9_shape3_leaf0_3_leaf1_{leaf1}"),
                4,
                Some(3),
                vec![(0, 3), (1, leaf1)],
            ));
        }

        let summary = classify_k11_sub_coverage(&rows).unwrap();

        assert_eq!(
            summary.status,
            CoverageStatus::CompleteShapeShard {
                internal: 4,
                shape_id: 3,
                split_leaf_pos: None,
            }
        );
        assert_eq!(summary.complete_shape_shards, vec![(4, 3)]);
        assert_eq!(
            summary.shape_cube_coverage,
            Some(ShapeCubeCoverage {
                internal: 4,
                shape_id: 3,
                row_count: 7,
                covered_leaf_assignments: 1024,
                parent_leaf_assignments: 1024,
                uncovered_leaf_assignments: 0,
                overlap_leaf_assignments: 0,
                max_cover_count: 1,
                split_leaf_pos: None,
            })
        );
        assert_eq!(summary.partial_cube_rows, 7);
    }

    #[test]
    fn reports_overlapping_cube_cover() {
        let rows = vec![
            manifest_row("k9_shape3_all", 4, Some(3), Vec::new()),
            manifest_row("k9_shape3_leaf0_0", 4, Some(3), vec![(0, 0)]),
        ];

        let summary = classify_k11_sub_coverage(&rows).unwrap();

        assert_eq!(
            summary.status,
            CoverageStatus::CompleteShapeShard {
                internal: 4,
                shape_id: 3,
                split_leaf_pos: None,
            }
        );
        let coverage = summary.shape_cube_coverage.unwrap();
        assert_eq!(coverage.row_count, 2);
        assert_eq!(coverage.covered_leaf_assignments, 1024);
        assert_eq!(coverage.uncovered_leaf_assignments, 0);
        assert_eq!(coverage.overlap_leaf_assignments, 256);
        assert_eq!(coverage.max_cover_count, 2);
        assert!(!coverage.is_disjoint());
    }

    #[test]
    fn classifies_full_leaf_pins_as_partial_cubes() {
        let rows = (0..LeafKind::ALL_WITH_VAR1.len())
            .map(|leaf4| {
                manifest_row(
                    &format!("k9_shape10_leaf4_{leaf4}"),
                    4,
                    Some(10),
                    vec![(0, 0), (1, 0), (2, 1), (3, 0), (4, leaf4)],
                )
            })
            .collect::<Vec<_>>();

        let summary = classify_k11_sub_coverage(&rows).unwrap();

        assert_eq!(summary.status, CoverageStatus::PartialCubes);
        assert_eq!(summary.partial_cube_rows, LeafKind::ALL_WITH_VAR1.len());
        assert_eq!(summary.complete_shape_shards, Vec::new());
        assert_eq!(
            summary.shape_cube_coverage,
            Some(ShapeCubeCoverage {
                internal: 4,
                shape_id: 10,
                row_count: 4,
                covered_leaf_assignments: 4,
                parent_leaf_assignments: 1024,
                uncovered_leaf_assignments: 1020,
                overlap_leaf_assignments: 0,
                max_cover_count: 1,
                split_leaf_pos: None,
            })
        );
        assert!(
            summary
                .notes
                .iter()
                .any(|note| note.contains("covers 4/1024 assignments")),
            "notes should make the partial coverage explicit: {:?}",
            summary.notes
        );
    }

    #[test]
    fn rejects_out_of_range_leaf_pin() {
        let rows = vec![manifest_row("bad_leaf_pin", 4, Some(0), vec![(5, 0)])];

        let err = classify_k11_sub_coverage(&rows).unwrap_err();
        assert!(
            err.to_string().contains("leaf_pos 5 out of range"),
            "{err:#}"
        );
    }

    #[test]
    fn blocking_encoding_reduces_shape_shard_clause_count() -> Result<()> {
        let (mut full_instance, full_choice) = encode_exact_synthesis(4, target_sub_hash());
        apply_exact_pins(&mut full_instance, &full_choice, ExactPins::shape(10))?;
        let (full_cnf, _) = full_instance.into_cnf();

        let (blocking_instance, _) = encode_exact_synthesis_with_encoding(
            4,
            target_sub_hash(),
            ExactPins::shape(10),
            BLOCKING_ENCODING_VARIANT,
        )?;
        let (blocking_cnf, _) = blocking_instance.into_cnf();

        assert!(
            blocking_cnf.len() * 10 < full_cnf.len(),
            "blocking encoding should remove the redundant hash-bit table: full={} blocking={}",
            full_cnf.len(),
            blocking_cnf.len()
        );
        Ok(())
    }

    #[test]
    fn blocking_encoding_matches_legacy_and_direct_semantics_for_representatives() -> Result<()> {
        let cases = [
            (0, ExactPins::none()),
            (1, ExactPins::none()),
            (4, ExactPins::shape(10)),
            (
                4,
                ExactPins::shape_leaves(10, vec![(0, 0), (1, 0), (2, 1), (3, 0)]),
            ),
            (4, ExactPins::shape_leaf(0, 0, 0)),
        ];

        for (internal, pins) in cases {
            let first_hash = first_compatible_hash(internal, &pins)?;
            for target_hash in [
                target_sub_hash(),
                first_hash,
                first_hash.wrapping_add(1) & ((1 << HASH_BITS) - 1),
            ] {
                let expected = direct_exact_hash_has_candidate(internal, target_hash, &pins)?;
                for variant in [TRUSTED_ENCODING_VARIANT, BLOCKING_ENCODING_VARIANT] {
                    let sat = encoding_is_sat(internal, target_hash, pins.clone(), variant)?;
                    assert_eq!(
                        sat, expected,
                        "variant={variant} internal={internal} target_hash={target_hash} pins={pins:?}"
                    );
                }
            }
        }

        Ok(())
    }

    #[test]
    fn reads_legacy_manifest_with_trusted_variant_defaults() -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "sat-explore-legacy-proof-manifest-{}.tsv",
            std::process::id()
        ));
        let manifest = concat!(
            "label\tk\tinternal\tshape_id\tshape_count\tleaf_pos\tleaf_choice\tleaf_pins\t",
            "n_vars\tn_clauses\tcnf_sha256\tproof_bytes\tproof_sha256\tsolve_us\t",
            "proof_check_us\tproof_check\tlrat_bytes\tlrat_sha256\tlrat_emit_us\t",
            "lrat_check_us\tproof_path\tlrat_path\n",
            "k01_all\t1\t0\tall\t1\tall\tall\tall\t0\t0\tsha\t1\tsha\t0\t0\t",
            "drat-trim -i -L\t1\tsha\t1\t1\tproof.bdrat\tproof.lrat\n",
        );
        fs::write(&path, manifest)?;

        let rows = read_manifest(&path)?;
        fs::remove_file(&path)?;

        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].solver_variant, TRUSTED_SOLVER_VARIANT);
        assert_eq!(rows[0].proof_variant, TRUSTED_PROOF_VARIANT);
        assert_eq!(rows[0].proof_checker_variant, TRUSTED_PROOF_CHECKER_VARIANT);
        assert_eq!(rows[0].encoding_variant, TRUSTED_ENCODING_VARIANT);
        assert_eq!(
            rows[0].replay_checker_variant,
            TRUSTED_REPLAY_CHECKER_VARIANT
        );
        assert_eq!(rows[0].lrat_checker_variant, TRUSTED_LRAT_CHECKER_VARIANT);
        assert_eq!(
            rows[0].cake_lpr_checker_variant,
            TRUSTED_CAKE_LPR_CHECKER_VARIANT
        );
        assert_eq!(
            rows[0].proof_path,
            path.parent()
                .unwrap_or_else(|| Path::new("."))
                .join("proof.bdrat")
        );
        assert_eq!(
            rows[0].lrat_path,
            path.parent()
                .unwrap_or_else(|| Path::new("."))
                .join("proof.lrat")
        );
        Ok(())
    }

    fn encoding_is_sat(
        internal: usize,
        target_hash: u64,
        pins: ExactPins,
        encoding_variant: &str,
    ) -> Result<bool> {
        let (instance, _) =
            encode_exact_synthesis_with_encoding(internal, target_hash, pins, encoding_variant)?;
        let (cnf, _) = instance.into_cnf();
        let mut solver = CaDiCaL::default();
        solver.add_cnf(cnf)?;
        Ok(match solver.solve()? {
            SolverResult::Sat => true,
            SolverResult::Unsat => false,
            SolverResult::Interrupted => bail!("CaDiCaL was interrupted"),
        })
    }

    fn direct_exact_hash_has_candidate(
        internal: usize,
        target_hash: u64,
        pins: &ExactPins,
    ) -> Result<bool> {
        Ok(first_compatible_hash_matching(internal, pins, |hash| hash == target_hash)?.is_some())
    }

    fn first_compatible_hash(internal: usize, pins: &ExactPins) -> Result<u64> {
        first_compatible_hash_matching(internal, pins, |_| true)?
            .with_context(|| format!("no compatible assignments for internal={internal} {pins:?}"))
    }

    fn first_compatible_hash_matching(
        internal: usize,
        pins: &ExactPins,
        mut keep: impl FnMut(u64) -> bool,
    ) -> Result<Option<u64>> {
        let shape_count = CATALAN[internal];
        let leaf_count = internal + 1;
        let alphabet = &LeafKind::ALL_WITH_VAR1;
        let alphabet_count = alphabet.len();
        let leaf_pins = normalized_leaf_pins(leaf_count, alphabet_count, &pins.leaf_pins)?;

        let shape_ids: Vec<usize> = pins
            .shape_id
            .map(|shape_id| {
                if shape_id >= shape_count {
                    bail!(
                        "shape shard {shape_id} out of range for internal={internal} shape_count={shape_count}"
                    );
                }
                Ok(vec![shape_id])
            })
            .transpose()?
            .unwrap_or_else(|| (0..shape_count).collect());

        let leaf_assignments = alphabet_count.pow(leaf_count as u32);
        let mut leaves = vec![LeafKind::One; leaf_count];
        let mut leaf_indices = vec![0usize; leaf_count];
        for shape_id in shape_ids {
            for counter in 0..leaf_assignments {
                decode_leaf_assignment(counter, alphabet, &mut leaves, &mut leaf_indices);
                if !leaf_assignment_matches_pins(&leaf_indices, &leaf_pins) {
                    continue;
                }
                let (canon, rest) = build_tree_from_id(internal, shape_id, &leaves);
                assert!(rest.is_empty(), "leaves left over after exact-size build");
                let hash = canon.hash();
                if keep(hash) {
                    return Ok(Some(hash));
                }
            }
        }
        Ok(None)
    }
}
