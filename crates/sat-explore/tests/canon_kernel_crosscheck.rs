//! Cross-check `sat_explore::k5::Canon` representatives against the generated
//! kernel egglog reducer for bounded proof alphabets.

use std::collections::BTreeMap;

use expr_dag::egglog_runner::{kernel_equivalence_mismatches, reduce_kernel};
use expr_dag::kernel_syntax::{KernelBasis, expand_basis_op, kernel_rat, kernel_var};
use expr_dag::sexp::{Sexp, atom, list};
use sat_explore::LeafKind;
use sat_explore::k5::{Canon, canonical_eml, leaf_canon};
use sat_explore::k11::{CATALAN, build_tree_from_id};

#[test]
fn representative_canon_terms_match_kernel_oracle() -> Result<(), String> {
    let cases = [
        (0, 0, vec![LeafKind::Var0]),
        (1, 0, vec![LeafKind::Var0, LeafKind::One]),
        (1, 0, vec![LeafKind::One, LeafKind::NegInf]),
        (2, 0, vec![LeafKind::NegInf, LeafKind::Var0, LeafKind::One]),
        (2, 1, vec![LeafKind::NegInf, LeafKind::Var0, LeafKind::One]),
        (2, 0, vec![LeafKind::Var0, LeafKind::NegInf, LeafKind::One]),
        (2, 1, vec![LeafKind::Var0, LeafKind::NegInf, LeafKind::One]),
    ];
    let preamble = KernelBasis::Eml.render_kernel_rules();
    for (internal, shape_id, leaves) in cases {
        let case = build_case(internal, shape_id, &leaves)?;
        eprintln!(
            "checking representative internal={internal} shape_id={shape_id} leaves={leaves:?} canon={:?}",
            case.canon
        );
        assert_case_matches_kernel(&preamble, &case, true)?;
    }
    Ok(())
}

#[test]
#[ignore = "exhaustive egglog audit over K=1,3,5,7,9; run explicitly for proof-bundle validation"]
fn k_less_than_11_canon_representatives_match_kernel_oracle_exhaustive() -> Result<(), String> {
    let max_internal = std::env::var("CANON_KERNEL_MAX_INTERNAL")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value < CATALAN.len())
        .unwrap_or(4);
    crosscheck_canon_against_kernel(max_internal, true)
}

fn crosscheck_canon_against_kernel(
    max_internal: usize,
    include_approximate: bool,
) -> Result<(), String> {
    let preamble = KernelBasis::Eml.render_kernel_rules();
    let alphabet = &LeafKind::ALL_WITH_VAR1;
    let mut transitions = BTreeMap::new();
    let mut raw_tree_count = 0usize;

    for &leaf in alphabet {
        let raw = leaf_to_kernel_sexp(leaf)?.to_string();
        let canon = canon_to_kernel_sexp(&leaf_canon(leaf))?.to_string();
        if raw != canon {
            return Err(format!(
                "leaf kernel syntax diverges from Canon leaf syntax: leaf={leaf:?} raw={raw} canon={canon}"
            ));
        }
    }

    for internal in 0..=max_internal {
        let shape_count = CATALAN[internal];
        let leaf_count = internal + 1;
        let combos = alphabet.len().pow(leaf_count as u32);
        let mut leaves = vec![LeafKind::One; leaf_count];

        for shape_id in 0..shape_count {
            for mut combo in 0..combos {
                for leaf in &mut leaves {
                    *leaf = alphabet[combo % alphabet.len()];
                    combo /= alphabet.len();
                }

                let (canon, rest) = record_canon_transitions(
                    internal,
                    shape_id,
                    &leaves,
                    internal,
                    shape_id,
                    &leaves,
                    &mut transitions,
                )?;
                assert!(
                    rest.is_empty(),
                    "Canon transition tree left unconsumed leaves"
                );

                let (reference, rest) = build_tree_from_id(internal, shape_id, &leaves);
                assert!(rest.is_empty(), "Canon tree left unconsumed leaves");
                assert_eq!(
                    canon, reference,
                    "transition recorder drifted from build_tree_from_id"
                );
                raw_tree_count += 1;
            }
        }
    }

    let all_cases = transitions.into_values().collect::<Vec<_>>();
    let total_transition_count = all_cases.len();
    let shard_count = std::env::var("CANON_KERNEL_SHARD_COUNT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(1);
    let shard_index = std::env::var("CANON_KERNEL_SHARD_INDEX")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value < shard_count)
        .unwrap_or(0);
    let cases = all_cases
        .into_iter()
        .enumerate()
        .filter_map(|(idx, case)| (idx % shard_count == shard_index).then_some(case))
        .collect::<Vec<_>>();
    let chunk_size = std::env::var("CANON_KERNEL_CHUNK")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(1);
    let progress_every = std::env::var("CANON_KERNEL_PROGRESS_EVERY")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&value| value > 0)
        .unwrap_or(if chunk_size == 1 { 100 } else { 1 });
    eprintln!(
        "checking {} of {} unique Canon/kernel transitions from {} raw proof-alphabet trees through internal={max_internal} include_approximate={include_approximate} chunk_size={chunk_size} progress_every={progress_every} shard={}/{}",
        cases.len(),
        total_transition_count,
        raw_tree_count,
        shard_index,
        shard_count
    );
    for (chunk_idx, chunk) in cases.chunks(chunk_size).enumerate() {
        if chunk_idx % progress_every == 0 {
            eprintln!(
                "checking transition chunk {chunk_idx} ({} pairs)",
                chunk.len()
            );
        }
        let pairs = chunk
            .iter()
            .map(|case| (case.lhs_sexp.clone(), case.result_sexp.clone()))
            .collect::<Vec<_>>();
        let mismatches = kernel_equivalence_mismatches(&preamble, &pairs, include_approximate)?;
        if let Some(&mismatch_idx) = mismatches.first() {
            let case = &chunk[mismatch_idx];
            let raw_reduced = reduce_kernel(&preamble, &case.lhs_sexp, include_approximate)
                .unwrap_or_else(|err| format!("<reduce raw failed: {err}>"));
            let canon_reduced = reduce_kernel(&preamble, &case.result_sexp, include_approximate)
                .unwrap_or_else(|err| format!("<reduce canon failed: {err}>"));
            return Err(format!(
                "kernel/Canon transition mismatch at outer_internal={} outer_shape_id={} outer_leaves={:?} chunk={chunk_idx}\nleft={:?}\nright={:?}\nresult={:?}\nlhs_sexp={}\nresult_sexp={}\nlhs_reduced={raw_reduced}\nresult_reduced={canon_reduced}",
                case.outer_internal,
                case.outer_shape_id,
                case.outer_leaves,
                case.left,
                case.right,
                case.result,
                case.lhs_sexp,
                case.result_sexp
            ));
        }
    }

    eprintln!(
        "checked {} unique Canon/kernel transitions from {} raw proof-alphabet trees through internal={max_internal} include_approximate={include_approximate}",
        cases.len(),
        raw_tree_count
    );
    Ok(())
}

fn build_case(internal: usize, shape_id: usize, leaves: &[LeafKind]) -> Result<Case, String> {
    let (raw, rest) = raw_kernel_tree_from_id(internal, shape_id, leaves)?;
    assert!(rest.is_empty(), "raw tree left unconsumed leaves");
    let (canon, rest) = build_tree_from_id(internal, shape_id, leaves);
    assert!(rest.is_empty(), "Canon tree left unconsumed leaves");
    let canon_sexp = canon_to_kernel_sexp(&canon)?;
    Ok(Case {
        internal,
        shape_id,
        leaves: leaves.to_vec(),
        raw: raw.to_string(),
        canon,
        canon_sexp: canon_sexp.to_string(),
    })
}

fn assert_case_matches_kernel(
    preamble: &str,
    case: &Case,
    include_approximate: bool,
) -> Result<(), String> {
    let pairs = [(case.raw.clone(), case.canon_sexp.clone())];
    let mismatches = kernel_equivalence_mismatches(preamble, &pairs, include_approximate)?;
    if mismatches.is_empty() {
        return Ok(());
    }
    let raw_reduced = reduce_kernel(preamble, &case.raw, include_approximate)
        .unwrap_or_else(|err| format!("<reduce raw failed: {err}>"));
    let canon_reduced = reduce_kernel(preamble, &case.canon_sexp, include_approximate)
        .unwrap_or_else(|err| format!("<reduce canon failed: {err}>"));
    Err(format!(
        "kernel/Canon mismatch at internal={} shape_id={} leaves={:?}\nraw={}\ncanon={:?}\ncanon_sexp={}\nraw_reduced={raw_reduced}\ncanon_reduced={canon_reduced}",
        case.internal, case.shape_id, case.leaves, case.raw, case.canon, case.canon_sexp
    ))
}

#[derive(Debug)]
struct Case {
    internal: usize,
    shape_id: usize,
    leaves: Vec<LeafKind>,
    raw: String,
    canon: Canon,
    canon_sexp: String,
}

#[derive(Debug)]
struct TransitionCase {
    outer_internal: usize,
    outer_shape_id: usize,
    outer_leaves: Vec<LeafKind>,
    left: Canon,
    right: Canon,
    result: Canon,
    lhs_sexp: String,
    result_sexp: String,
}

fn record_canon_transitions<'a>(
    internal: usize,
    shape_id: usize,
    leaves: &'a [LeafKind],
    outer_internal: usize,
    outer_shape_id: usize,
    outer_leaves: &[LeafKind],
    transitions: &mut BTreeMap<(String, String), TransitionCase>,
) -> Result<(Canon, &'a [LeafKind]), String> {
    if internal == 0 {
        let Some((&leaf, rest)) = leaves.split_first() else {
            return Err("ran out of leaves while building Canon transition tree".to_owned());
        };
        return Ok((leaf_canon(leaf), rest));
    }

    let mut id = shape_id;
    for left_internal in 0..internal {
        let right_internal = internal - 1 - left_internal;
        let left_count = CATALAN[left_internal];
        let right_count = CATALAN[right_internal];
        let block = left_count * right_count;
        if id < block {
            let left_sub_id = id / right_count;
            let right_sub_id = id % right_count;
            let (left, rest) = record_canon_transitions(
                left_internal,
                left_sub_id,
                leaves,
                outer_internal,
                outer_shape_id,
                outer_leaves,
                transitions,
            )?;
            let (right, rest) = record_canon_transitions(
                right_internal,
                right_sub_id,
                rest,
                outer_internal,
                outer_shape_id,
                outer_leaves,
                transitions,
            )?;
            let result = canonical_eml(left.clone(), right.clone());
            let lhs = expand_basis_op(
                KernelBasis::Eml,
                &[canon_to_kernel_sexp(&left)?, canon_to_kernel_sexp(&right)?],
            )?
            .to_string();
            let result_sexp = canon_to_kernel_sexp(&result)?.to_string();
            let key = (lhs.clone(), result_sexp.clone());
            transitions.entry(key).or_insert_with(|| TransitionCase {
                outer_internal,
                outer_shape_id,
                outer_leaves: outer_leaves.to_vec(),
                left: left.clone(),
                right: right.clone(),
                result: result.clone(),
                lhs_sexp: lhs,
                result_sexp,
            });
            return Ok((result, rest));
        }
        id -= block;
    }

    Err(format!(
        "shape_id {shape_id} out of range for internal={internal}"
    ))
}

fn raw_kernel_tree_from_id<'a>(
    internal: usize,
    shape_id: usize,
    leaves: &'a [LeafKind],
) -> Result<(Sexp, &'a [LeafKind]), String> {
    if internal == 0 {
        let Some((&leaf, rest)) = leaves.split_first() else {
            return Err("ran out of leaves while building raw kernel tree".to_owned());
        };
        return Ok((leaf_to_kernel_sexp(leaf)?, rest));
    }

    let mut id = shape_id;
    for left_internal in 0..internal {
        let right_internal = internal - 1 - left_internal;
        let left_count = CATALAN[left_internal];
        let right_count = CATALAN[right_internal];
        let block = left_count * right_count;
        if id < block {
            let left_sub_id = id / right_count;
            let right_sub_id = id % right_count;
            let (left, rest) = raw_kernel_tree_from_id(left_internal, left_sub_id, leaves)?;
            let (right, rest) = raw_kernel_tree_from_id(right_internal, right_sub_id, rest)?;
            return Ok((expand_basis_op(KernelBasis::Eml, &[left, right])?, rest));
        }
        id -= block;
    }

    Err(format!(
        "shape_id {shape_id} out of range for internal={internal}"
    ))
}

fn leaf_to_kernel_sexp(leaf: LeafKind) -> Result<Sexp, String> {
    match leaf {
        LeafKind::One => Ok(kernel_rat(1, 1)),
        LeafKind::Var0 => kernel_var(0, KernelBasis::Eml),
        LeafKind::Var1 => kernel_var(1, KernelBasis::Eml),
        LeafKind::NegInf => Ok(list([atom("NegInf")])),
    }
}

fn canon_to_kernel_sexp(canon: &Canon) -> Result<Sexp, String> {
    match canon {
        Canon::One => Ok(kernel_rat(1, 1)),
        Canon::Var0 => kernel_var(0, KernelBasis::Eml),
        Canon::Var1 => kernel_var(1, KernelBasis::Eml),
        Canon::NegInf => Ok(list([atom("NegInf")])),
        Canon::PosInf => Ok(list([atom("PosInf")])),
        Canon::Zero => Ok(kernel_rat(0, 1)),
        Canon::Undef => Ok(list([atom("Undef")])),
        Canon::Exp(x) => Ok(list([atom("Exp"), canon_to_kernel_sexp(x)?])),
        Canon::Ln(x) => Ok(list([atom("Ln"), canon_to_kernel_sexp(x)?])),
        Canon::Recip(x) => Ok(list([atom("Recip"), canon_to_kernel_sexp(x)?])),
        Canon::Sub(a, b) => Ok(list([
            atom("Sub"),
            canon_to_kernel_sexp(a)?,
            canon_to_kernel_sexp(b)?,
        ])),
        Canon::Mul(a, b) => Ok(list([
            atom("Mul"),
            canon_to_kernel_sexp(a)?,
            canon_to_kernel_sexp(b)?,
        ])),
        Canon::Add(a, b) => Ok(list([
            atom("Add"),
            canon_to_kernel_sexp(a)?,
            canon_to_kernel_sexp(b)?,
        ])),
    }
}
