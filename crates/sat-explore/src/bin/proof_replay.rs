#![cfg(feature = "sat")]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use sat_explore::k11::target_sub_hash;
use sat_explore::proof_artifact::{
    CoverageStatus, CoverageSummary, ManifestRow, ShapeCubeCoverage,
    TRUSTED_CAKE_LPR_CHECKER_VARIANT, classify_k11_sub_coverage, read_manifest,
    replay_k11_sub_manifest, replay_k11_sub_manifest_dir,
};
use serde_json::json;

fn main() -> Result<()> {
    let mut args = std::env::args_os();
    let program = args
        .next()
        .map(PathBuf::from)
        .and_then(|path| path.file_name().map(|name| name.to_owned()))
        .and_then(|name| name.into_string().ok())
        .unwrap_or_else(|| "proof_replay".to_owned());

    let Some(command) = args.next() else {
        print_usage_and_fail(&program)?;
        unreachable!();
    };
    let command = command.to_string_lossy();

    let Some(path) = args.next() else {
        print_usage_and_fail(&program)?;
        unreachable!();
    };
    if args.next().is_some() {
        print_usage_and_fail(&program)?;
    }

    let path = PathBuf::from(path);
    match command.as_ref() {
        "replay" => {
            let summary = if path.is_dir() {
                replay_k11_sub_manifest_dir(&path)
            } else {
                replay_k11_sub_manifest(&path)
            }
            .with_context(|| format!("replaying proof artifacts from {}", path.display()))?;

            println!("replayed {}", summary.manifest_path.display());
            println!("rows={}", summary.rows);
            println!("proof_bytes={}", summary.proof_bytes);
            println!("lrat_bytes={}", summary.lrat_bytes);
            println!(
                "manifest_recorded_proof_check_us={}",
                summary.proof_check_us
            );
            print_coverage(&summary.coverage);
        }
        "replay-json" => {
            let manifest_path = manifest_path_from_arg(&path);
            let summary = replay_k11_sub_manifest(&manifest_path)
                .with_context(|| format!("replaying proof artifacts from {}", path.display()))?;
            let rows = read_manifest(&manifest_path)
                .with_context(|| format!("reading proof manifest {}", manifest_path.display()))?;
            let value = replay_json(&summary, &rows);
            let text =
                serde_json::to_string_pretty(&value).context("serializing replay JSON report")?;
            println!("{text}");
        }
        "coverage" | "coverage-json" => {
            let manifest_path = manifest_path_from_arg(&path);
            let rows = read_manifest(&manifest_path)
                .with_context(|| format!("reading proof manifest {}", manifest_path.display()))?;
            let coverage = classify_k11_sub_coverage(&rows).with_context(|| {
                format!("classifying proof coverage for {}", manifest_path.display())
            })?;

            if command == "coverage-json" {
                let value = coverage_json(&coverage, rows.len(), &manifest_path);
                let text = serde_json::to_string_pretty(&value)
                    .context("serializing coverage metadata JSON")?;
                println!("{text}");
            } else {
                println!("classified {}", manifest_path.display());
                println!("rows={}", rows.len());
                print_coverage(&coverage);
            }
        }
        _ => print_usage_and_fail(&program)?,
    }
    Ok(())
}

fn print_usage_and_fail(program: &str) -> Result<()> {
    eprintln!(
        "usage: {program} <replay|replay-json|coverage|coverage-json> <artifact-dir|manifest.tsv>"
    );
    bail!("invalid arguments")
}

fn manifest_path_from_arg(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("manifest.tsv")
    } else {
        path.to_path_buf()
    }
}

fn replay_json(
    summary: &sat_explore::proof_artifact::ReplaySummary,
    rows: &[ManifestRow],
) -> serde_json::Value {
    json!({
        "schema": 1,
        "scope": "proof-replay",
        "manifest_path": summary.manifest_path.display().to_string(),
        "rows": summary.rows,
        "target": "Sub(Var0, Var1)",
        "target_hash": target_sub_hash(),
        "proof_replayed": true,
        "semantic_replayed": false,
        "proof_validation": {
            "status": "passed",
            "binary_drat_replay": unique_strings(rows, |row| row.replay_checker_variant.as_str()),
            "lrat_check": unique_strings(rows, |row| row.lrat_checker_variant.as_str()),
            "cake_lpr": unique_strings(rows, |row| row.cake_lpr_checker_variant.as_str()),
            "note": format!(
                "All rows regenerated their CNF, matched recorded hashes and sizes, replayed binary DRAT, checked LRAT, and checked LRAT with {TRUSTED_CAKE_LPR_CHECKER_VARIANT}."
            ),
        },
        "semantic_validation": {
            "status": "not-run-by-proof-replay",
            "proof_alphabet": "LeafKind::ALL_WITH_VAR1 through K<11",
            "required_command": "cargo test -p sat-explore --test canon_kernel_crosscheck k_less_than_11_canon_representatives_match_kernel_oracle_exhaustive -- --ignored --nocapture",
            "parallel_command": "for shard in 0 1 2 3 4 5 6 7; do CANON_KERNEL_SHARD_COUNT=8 CANON_KERNEL_SHARD_INDEX=$shard cargo test -p sat-explore --test canon_kernel_crosscheck k_less_than_11_canon_representatives_match_kernel_oracle_exhaustive -- --ignored --nocapture & done; wait",
            "note": "Proof replay validates regenerated fingerprint CNFs and proof files. A standalone EML lower-bound certificate also needs Canon-vs-kernel/egglog and hash-collision side evidence recorded with the bundle.",
        },
        "totals": {
            "proof_bytes": summary.proof_bytes,
            "lrat_bytes": summary.lrat_bytes,
            "manifest_recorded_proof_check_us": summary.proof_check_us,
        },
        "variants": {
            "encoding": unique_strings(rows, |row| row.encoding_variant.as_str()),
            "solver": unique_strings(rows, |row| row.solver_variant.as_str()),
            "proof": unique_strings(rows, |row| row.proof_variant.as_str()),
            "proof_checker": unique_strings(rows, |row| row.proof_checker_variant.as_str()),
            "replay_checker": unique_strings(rows, |row| row.replay_checker_variant.as_str()),
            "lrat_checker": unique_strings(rows, |row| row.lrat_checker_variant.as_str()),
            "cake_lpr_checker": unique_strings(rows, |row| row.cake_lpr_checker_variant.as_str()),
        },
        "coverage": summary.coverage.status_line(),
        "coverage_status": coverage_status_json(&summary.coverage.status),
        "covered_exact_sizes": &summary.coverage.covered_exact_sizes,
        "complete_lower_bound_k_lt_11": summary.coverage.complete_lower_bound_k_lt_11,
        "complete_shape_shards": summary.coverage.complete_shape_shards.iter().map(|(internal, shape_id)| {
            json!({
                "internal": *internal,
                "shape_id": *shape_id,
            })
        }).collect::<Vec<_>>(),
        "shape_cube_coverage": summary.coverage.shape_cube_coverage.as_ref().map(shape_cube_coverage_json),
        "partial_cube_rows": summary.coverage.partial_cube_rows,
        "notes": &summary.coverage.notes,
        "rows_replayed": rows.iter().map(|row| {
            json!({
                "label": &row.label,
                "k": row.k,
                "internal": row.internal,
                "shape_id": row.shape_id,
                "leaf_pins": &row.leaf_pins,
                "encoding_variant": &row.encoding_variant,
                "n_vars": row.n_vars,
                "n_clauses": row.n_clauses,
                "cnf_sha256": &row.cnf_sha256,
                "proof_bytes": row.proof_bytes,
                "proof_sha256": &row.proof_sha256,
                "lrat_bytes": row.lrat_bytes,
                "lrat_sha256": &row.lrat_sha256,
                "proof_path": row.proof_path.display().to_string(),
                "lrat_path": row.lrat_path.display().to_string(),
            })
        }).collect::<Vec<_>>(),
    })
}

fn unique_strings(rows: &[ManifestRow], f: impl Fn(&ManifestRow) -> &str) -> Vec<String> {
    rows.iter()
        .map(|row| f(row).to_owned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn coverage_json(
    coverage: &CoverageSummary,
    row_count: usize,
    manifest_path: &std::path::Path,
) -> serde_json::Value {
    json!({
        "schema": 1,
        "scope": "coverage-metadata-only",
        "manifest_path": manifest_path.display().to_string(),
        "rows": row_count,
        "proof_replayed": false,
        "proof_validation": {
            "status": "not-run",
            "required_command": format!(
                "proof_replay replay {}",
                manifest_path.display()
            ),
            "note": "coverage-json classifies manifest row coverage only; it does not hash, replay, or independently check DRAT/LRAT proof files.",
        },
        "coverage": coverage.status_line(),
        "coverage_status": coverage_status_json(&coverage.status),
        "covered_exact_sizes": &coverage.covered_exact_sizes,
        "complete_lower_bound_k_lt_11": coverage.complete_lower_bound_k_lt_11,
        "complete_shape_shards": coverage.complete_shape_shards.iter().map(|(internal, shape_id)| {
            json!({
                "internal": *internal,
                "shape_id": *shape_id,
            })
        }).collect::<Vec<_>>(),
        "shape_cube_coverage": coverage.shape_cube_coverage.as_ref().map(shape_cube_coverage_json),
        "partial_cube_rows": coverage.partial_cube_rows,
        "notes": &coverage.notes,
    })
}

fn coverage_status_json(status: &CoverageStatus) -> serde_json::Value {
    match status {
        CoverageStatus::CompleteKLessThan11 => json!({
            "kind": "complete-k<11-lower-bound",
        }),
        CoverageStatus::CompleteShapeShard {
            internal,
            shape_id,
            split_leaf_pos,
        } => json!({
            "kind": "complete-shape-shard",
            "internal": internal,
            "shape_id": shape_id,
            "split_leaf_pos": split_leaf_pos,
        }),
        CoverageStatus::PartialCubes => json!({
            "kind": "partial-cubes",
        }),
        CoverageStatus::MixedOrIncomplete => json!({
            "kind": "mixed-or-incomplete",
        }),
    }
}

fn shape_cube_coverage_json(coverage: &ShapeCubeCoverage) -> serde_json::Value {
    json!({
        "internal": coverage.internal,
        "shape_id": coverage.shape_id,
        "row_count": coverage.row_count,
        "covered_leaf_assignments": coverage.covered_leaf_assignments,
        "parent_leaf_assignments": coverage.parent_leaf_assignments,
        "uncovered_leaf_assignments": coverage.uncovered_leaf_assignments,
        "overlap_leaf_assignments": coverage.overlap_leaf_assignments,
        "max_cover_count": coverage.max_cover_count,
        "split_leaf_pos": coverage.split_leaf_pos,
        "disjoint": coverage.is_disjoint(),
    })
}

fn print_coverage(coverage: &CoverageSummary) {
    println!("coverage={}", coverage.status_line());
    println!(
        "covered_exact_sizes={}",
        format_usize_list(&coverage.covered_exact_sizes)
    );
    println!(
        "complete_lower_bound_k_lt_11={}",
        coverage.complete_lower_bound_k_lt_11
    );
    println!(
        "complete_shape_shards={}",
        format_shape_shards(&coverage.complete_shape_shards)
    );
    if let Some(shape_cube_coverage) = &coverage.shape_cube_coverage {
        println!(
            "shape_cube_coverage=internal={}:shape_id={}:rows={}:covered={}/{}:uncovered={}:overlap={}:max_cover_count={}:disjoint={}",
            shape_cube_coverage.internal,
            shape_cube_coverage.shape_id,
            shape_cube_coverage.row_count,
            shape_cube_coverage.covered_leaf_assignments,
            shape_cube_coverage.parent_leaf_assignments,
            shape_cube_coverage.uncovered_leaf_assignments,
            shape_cube_coverage.overlap_leaf_assignments,
            shape_cube_coverage.max_cover_count,
            shape_cube_coverage.is_disjoint()
        );
    } else {
        println!("shape_cube_coverage=none");
    }
    println!("partial_cube_rows={}", coverage.partial_cube_rows);
    for note in &coverage.notes {
        println!("coverage_note={note}");
    }
}

fn format_usize_list(values: &[usize]) -> String {
    if values.is_empty() {
        return "none".to_owned();
    }
    values
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn format_shape_shards(shards: &[(usize, usize)]) -> String {
    if shards.is_empty() {
        return "none".to_owned();
    }
    shards
        .iter()
        .map(|(internal, shape_id)| format!("internal={internal}:shape_id={shape_id}"))
        .collect::<Vec<_>>()
        .join(",")
}
