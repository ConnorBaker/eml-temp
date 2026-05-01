//! Audit negative-test harness.
//!
//! Each fragment in `tests/audit_negatives/fragments.cuh` is gated by a
//! `#if AUDIT_NEG_<TAG>` sentinel and constructs a broken theory /
//! property declaration. The runner below shells out to `nvcc` per
//! fragment with `-DAUDIT_NEG_<TAG>=1` and asserts (a) the compile fails
//! and (b) stderr names the expected error template — the audit
//! contract is the pairing of "this fragment" with "this named error
//! fires."
//!
//! The runner is gated on `nvcc` availability; on hosts without CUDA
//! the test returns cleanly (same behavior as the non-CUDA cargo
//! checks). Inside `nix develop .#cuda` nvcc is in PATH and the tests
//! exercise the audits end-to-end.
//!
//! Fragment inventory (update when adding audits):
//!
//!   - right_identity_on_unary_primitive
//!       Triggers the `property_well_formed` static_assert reached via
//!       `ComputePrimitiveConsistent_v`.
//!
//!   - missing_program_for
//!       Triggers `errors::MissingProgramFor<Op>` via
//!       `TheoryExhaustiveFor`.
//!
//!   - identity_absorber_collision
//!       Fragment is a placeholder (uses an unconditional
//!       `static_assert(false)`) until a proper broken-theory
//!       construction is added.

use std::path::{Path, PathBuf};
use std::process::Command;

fn src_include_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn generated_include_dir() -> &'static str {
    env!("GPU_SEARCH_GENERATED_INCLUDE_DIR")
}

#[test]
fn negative_fragments_manifest_present() {
    let expected = &[
        "right_identity_on_unary_primitive",
        "missing_program_for",
        "identity_absorber_collision",
        "terminal_not_last",
        "invalid_build_arity",
        "conflicting_rules",
        "unsupported_plan_shape",
        "unwrap_rule_mismatch",
        "circular_homomorphism",
        "measure_mismatch",
        "missing_identity",
        "missing_inverse_cancel",
        "backend_does_not_support_shape",
        "duplicate_supported_shape",
        "negation_encoding_inverse_op_missing_program",
        "negation_encoding_inverse_law_missing",
        "negation_encoding_double_negation_missing",
        "plan_saved_ref_out_of_bounds",
        "rule_missing_name",
        "unclassified_rule",
        "duplicate_rule_name",
        "allow_list_entry_unused",
        "missing_expected_measure_class",
        "plan_build_arity_mismatch",
        "canonical_in_plan_saved",
        "unsafe_unwrap_buildop_in_plan",
        "unsupported_plan_shape_at_lower",
        "has_unwrap_rule_plan_safety",
    ];
    let src = std::fs::read_to_string("tests/audit_negatives/fragments.cuh")
        .or_else(|_| {
            std::fs::read_to_string("crates/gpu-search/tests/audit_negatives/fragments.cuh")
        })
        .expect("tests/audit_negatives/fragments.cuh missing");
    for frag in expected {
        let sentinel = format!("#if AUDIT_NEG_{}", frag.to_uppercase());
        assert!(
            src.contains(&sentinel),
            "fragment `{frag}` missing from tests/audit_negatives/fragments.cuh — \
             expected `{sentinel}` gate"
        );
    }
}

// ---------- Runner ----------
//
// Each entry is (fragment tag, substring that MUST appear in nvcc's
// stderr). The fragment-tag-to-macro transformation is uppercasing;
// `missing_program_for` → `AUDIT_NEG_MISSING_PROGRAM_FOR`.
//
// The expected-stderr pattern is the load-bearing part of the
// audit-negative contract: a fragment can fail for many reasons, and
// we want to ensure it fails for the INTENDED reason (the named
// error template appears in the instantiation trace).

struct NegFragment {
    tag: &'static str,
    expected_stderr: &'static str,
}

const FRAGMENTS: &[NegFragment] = &[
    NegFragment {
        tag: "right_identity_on_unary_primitive",
        expected_stderr: "ComputePrimitiveMalformed",
    },
    NegFragment {
        tag: "missing_program_for",
        expected_stderr: "MissingProgramFor",
    },
    NegFragment {
        tag: "identity_absorber_collision",
        expected_stderr: "IdentityAbsorberCollision",
    },
    NegFragment {
        tag: "terminal_not_last",
        expected_stderr: "TerminalNotLast",
    },
    NegFragment {
        tag: "invalid_build_arity",
        expected_stderr: "InvalidBuildArity",
    },
    NegFragment {
        tag: "conflicting_rules",
        expected_stderr: "ConflictingRules",
    },
    NegFragment {
        tag: "unsupported_plan_shape",
        expected_stderr: "UnsupportedPlanShape",
    },
    NegFragment {
        tag: "unwrap_rule_mismatch",
        expected_stderr: "UnwrapRuleMismatch",
    },
    NegFragment {
        tag: "circular_homomorphism",
        expected_stderr: "CircularHomomorphism",
    },
    NegFragment {
        tag: "measure_mismatch",
        expected_stderr: "MeasureMismatch",
    },
    NegFragment {
        tag: "missing_identity",
        expected_stderr: "MissingIdentity",
    },
    NegFragment {
        tag: "missing_inverse_cancel",
        expected_stderr: "MissingInverseCancel",
    },
    NegFragment {
        tag: "backend_does_not_support_shape",
        expected_stderr: "BackendDoesNotSupportShape",
    },
    NegFragment {
        tag: "duplicate_supported_shape",
        expected_stderr: "DuplicateSupportedShape",
    },
    NegFragment {
        tag: "negation_encoding_inverse_op_missing_program",
        expected_stderr: "NegationEncodingInverseOpMissingProgram",
    },
    NegFragment {
        tag: "negation_encoding_inverse_law_missing",
        expected_stderr: "NegationEncodingInverseLawMissing",
    },
    NegFragment {
        tag: "negation_encoding_double_negation_missing",
        expected_stderr: "NegationEncodingDoubleNegationMissing",
    },
    NegFragment {
        tag: "plan_saved_ref_out_of_bounds",
        expected_stderr: "PlanSavedRefOutOfBounds",
    },
    NegFragment {
        tag: "rule_missing_name",
        expected_stderr: "RuleMissingName",
    },
    NegFragment {
        tag: "unclassified_rule",
        expected_stderr: "UnclassifiedRule",
    },
    NegFragment {
        tag: "duplicate_rule_name",
        expected_stderr: "DuplicateRuleName",
    },
    NegFragment {
        tag: "allow_list_entry_unused",
        expected_stderr: "AllowListEntryUnused",
    },
    NegFragment {
        tag: "missing_expected_measure_class",
        expected_stderr: "MissingExpectedMeasureClass",
    },
    NegFragment {
        tag: "plan_build_arity_mismatch",
        expected_stderr: "PlanBuildArityMismatch",
    },
    NegFragment {
        tag: "canonical_in_plan_saved",
        expected_stderr: "CanonicalInPlanSaved",
    },
    NegFragment {
        tag: "unsafe_unwrap_buildop_in_plan",
        expected_stderr: "UnsafeUnwrapBuildOpInPlan",
    },
    NegFragment {
        tag: "unsupported_plan_shape_at_lower",
        expected_stderr: "UnsupportedPlanShape",
    },
    NegFragment {
        tag: "has_unwrap_rule_plan_safety",
        // nvcc suppresses the library's inner static_assert when the
        // fragment's outer one fires first (the ill-formed `_plan`
        // propagates as an error before the inner body's static_asserts
        // are reported). Instead, match on a unique phrase inside the
        // fragment's own static_assert message — it's the one nvcc
        // reports, and the phrase is specific enough that it can't
        // appear in the bare struct name or any EML-side diagnostic.
        expected_stderr: "trips the has_unwrap_rule gate",
    },
];

fn nvcc_available() -> bool {
    Command::new("nvcc")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn fragments_dir() -> PathBuf {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidate_a = crate_dir.join("tests/audit_negatives");
    if candidate_a.exists() {
        return candidate_a;
    }
    let candidate_b = PathBuf::from("crates/gpu-search/tests/audit_negatives");
    candidate_b
}

fn run_nvcc(frag_dir: &Path, tag: &str) -> std::process::Output {
    // Wrapper lives next to fragments.cuh so each fragment can be selected
    // by a per-run define without races between parallel test threads.
    let wrapper_name = format!("__audit_neg_wrapper_{}.cu", tag);
    let wrapper_path = frag_dir.join(&wrapper_name);
    let upper = tag.to_uppercase();
    let wrapper_body = format!("#define AUDIT_NEG_{upper} 1\n#include \"fragments.cuh\"\n");
    std::fs::write(&wrapper_path, wrapper_body).expect("failed to write wrapper .cu");

    // `-ptx` emits PTX only — no host-side linking. We redirect the
    // emitted PTX to a temp path per tag (also parallel-safe). The
    // tests only look at the exit code + stderr.
    let ptx_out = std::env::temp_dir().join(format!("audit_neg_{tag}.ptx"));

    let output = Command::new("nvcc")
        .arg("-ptx")
        .arg("-arch=sm_89")
        .arg("-std=c++20")
        .arg("--expt-relaxed-constexpr")
        .arg("--ftemplate-backtrace-limit")
        .arg("50")
        .arg("--ftemplate-depth")
        .arg("4096")
        .arg("-I")
        .arg(src_include_dir())
        .arg("-I")
        .arg(generated_include_dir())
        .arg("-o")
        .arg(&ptx_out)
        .arg(&wrapper_path)
        .output()
        .expect("failed to invoke nvcc");

    // Best-effort cleanup; leave artifacts alone on failure so a
    // developer can re-run manually.
    std::fs::remove_file(&wrapper_path).ok();
    std::fs::remove_file(&ptx_out).ok();

    output
}

#[test]
fn each_fragment_fails_as_expected() {
    if !nvcc_available() {
        eprintln!(
            "audit_negatives: nvcc not in PATH, skipping compile-negative \
             tests. Run under `nix develop .#cuda` to exercise them."
        );
        return;
    }

    let frag_dir = fragments_dir();
    assert!(
        frag_dir.join("fragments.cuh").exists(),
        "fragments.cuh missing from {}",
        frag_dir.display()
    );

    let mut failures: Vec<String> = Vec::new();

    for frag in FRAGMENTS {
        let output = run_nvcc(&frag_dir, frag.tag);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let combined = format!("{stderr}{stdout}");

        if output.status.success() {
            failures.push(format!(
                "fragment `{}` compiled cleanly — expected a static_assert to fire",
                frag.tag
            ));
            continue;
        }

        if !combined.contains(frag.expected_stderr) {
            failures.push(format!(
                "fragment `{}` failed as expected, but stderr/stdout did not \
                 contain `{}`. Full output follows:\n{combined}",
                frag.tag, frag.expected_stderr
            ));
        }
    }

    if !failures.is_empty() {
        panic!(
            "{} audit-negative fragment(s) did not behave as expected:\n\n{}",
            failures.len(),
            failures.join("\n\n---\n\n")
        );
    }
}
