//! Runtime regression for the `MeasureReport` and `CostReport`
//! renderers defined in `src/rewrite/renderers.cuh`.
//!
//! The production audits in `theory/common/standard_audits.cuh` already
//! `static_assert` that these renderers' `InterpretForStatic::run()`
//! return type is `std::string`, but that check never executes the
//! returned function — it only verifies the scaffold instantiates.
//! This harness closes that gap: it shells out to `nvcc` to compile
//! `tests/renderer_witness/driver.cu` into a host executable, runs
//! it, and asserts the captured stdout contains the expected rule
//! names, classifications, shape tags, and costs.
//!
//! The expected substrings are chosen to be stable across refactors:
//! rule names from `theory/eml/theory.cuh` (e.g. `mul_identity`),
//! classification tags from `rewrite/audits.cuh` (e.g.
//! `StrictDecrease`), and shape tags from `rewrite/shape.cuh` (e.g.
//! `PureReturn`). Any reordering / renaming of those shows up here
//! as a localized failure.
//!
//! The test is gated on `nvcc` availability — on hosts without CUDA
//! it returns cleanly, matching `audit_negatives.rs`. Inside
//! `nix develop .#cuda` it exercises the full pipeline.

use std::path::PathBuf;
use std::process::Command;

fn nvcc_available() -> bool {
    Command::new("nvcc")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn driver_dir() -> PathBuf {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidate_a = crate_dir.join("tests/renderer_witness");
    if candidate_a.exists() {
        return candidate_a;
    }
    PathBuf::from("crates/gpu-search/tests/renderer_witness")
}

fn src_include_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn generated_include_dir() -> &'static str {
    env!("GPU_SEARCH_GENERATED_INCLUDE_DIR")
}

#[test]
fn renderer_output_contains_expected_substrings() {
    if !nvcc_available() {
        eprintln!(
            "renderer_witness: nvcc not in PATH, skipping renderer \
             regression. Run under `nix develop .#cuda` to exercise it."
        );
        return;
    }

    let driver_dir = driver_dir();
    let driver_path = driver_dir.join("driver.cu");
    assert!(
        driver_path.exists(),
        "driver.cu missing at {}",
        driver_path.display()
    );

    // Host executable, unique per test invocation so parallel test
    // threads (and concurrent cargo runs) don't race.
    let pid = std::process::id();
    let exe_path = std::env::temp_dir().join(format!("renderer_witness_{pid}.exe"));

    // Flags mirror audit_negatives.rs: -std=c++20, --expt-relaxed-constexpr.
    // `-arch=sm_89` matches the rest of the crate; since the driver is
    // all host code, the arch only affects whether __device__ annotations
    // in included headers compile cleanly.
    //
    // No `-ptx` here — we want a linked host binary. `nvcc` picks up
    // `int main` as host code automatically, compiles the TU with the
    // host compiler for the non-device parts, and skips device codegen
    // for the renderers (which have no __device__ annotations).
    let compile = Command::new("nvcc")
        .arg("-std=c++20")
        .arg("-arch=sm_89")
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
        .arg(&exe_path)
        .arg(&driver_path)
        .output()
        .expect("failed to invoke nvcc");

    if !compile.status.success() {
        let stderr = String::from_utf8_lossy(&compile.stderr);
        let stdout = String::from_utf8_lossy(&compile.stdout);
        panic!(
            "nvcc failed to compile renderer driver:\n--- stderr ---\n{stderr}\n\
             --- stdout ---\n{stdout}"
        );
    }

    let run = Command::new(&exe_path)
        .output()
        .expect("failed to run compiled renderer driver");

    // Clean up the binary before asserting so a failure doesn't leave
    // artifacts lying around. (The compile step is already idempotent.)
    std::fs::remove_file(&exe_path).ok();

    if !run.status.success() {
        let stderr = String::from_utf8_lossy(&run.stderr);
        let stdout = String::from_utf8_lossy(&run.stdout);
        panic!(
            "renderer driver exited non-zero:\n--- stderr ---\n{stderr}\n\
             --- stdout ---\n{stdout}"
        );
    }

    let stdout = String::from_utf8_lossy(&run.stdout).into_owned();

    // ---- Assertions ----
    //
    // Each expected substring ties to a specific contract:
    //   (source of truth, what regressing it would mean)
    //
    //  * `mul_identity` / `mul_inverse_cancel` — rule names in
    //    theory.cuh. A rename without grep would break these.
    //  * `add_ln_ln` / `sub_ln_ln` — rule names whose classifications
    //    exercise the PreserveWithSecondary branch of
    //    `ExpectedMeasureClass`.
    //  * `class=StrictDecrease` — MeasureReport output; proves the
    //    classifier + ExpectedMeasureClass specializations landed.
    //  * `class=PreserveWithSecondary` — proves the Homomorphism
    //    branch of ExpectedMeasureClass is reachable.
    //  * `shape=PureReturn` / `shape=CallTree` — proves ShapeOf_t
    //    handles both simple `Return<Ref/Canonical>` and nested
    //    `Normalize<Build<..., Build<...>>>`.
    //  * `cost=0` — the PureReturn cost. `cost=` followed by any
    //    digit proves cost emission lives.
    //  * `delta=` — MeasureReport emits node-count delta. Any output
    //    at all proves the `signed_to_str` path fires.
    //  * `match=` / `action=` — MeasureReport uses both counts.

    let expected_substrings = &[
        // Section headers — prove both renderers ran.
        "=== MeasureReport<Mul> ===",
        "=== MeasureReport<Add> ===",
        "=== CostReport<Mul> ===",
        "=== CostReport<Sub> ===",
        // Rule names from theory.cuh.
        "mul_identity",
        "mul_inverse_cancel",
        "add_ln_ln",
        "sub_ln_ln",
        // MeasureReport per-field tokens.
        "class=StrictDecrease",
        "class=PreserveWithSecondary",
        "match=",
        "action=",
        "delta=",
        // CostReport per-field tokens.
        "shape=PureReturn",
        "shape=CallTree",
        "cost=0",
    ];

    let mut missing: Vec<&str> = Vec::new();
    for needle in expected_substrings {
        if !stdout.contains(needle) {
            missing.push(needle);
        }
    }

    if !missing.is_empty() {
        panic!(
            "renderer output missing expected substring(s): {:?}\n\
             --- full stdout ---\n{stdout}",
            missing
        );
    }

    // Additional contract: EVERY `cost=` token must be followed by
    // an ASCII digit. Previously this loop broke on the first match,
    // which would silently pass when one cost token emitted garbage
    // and another (later) emitted a valid digit.
    let cost_offenders: Vec<String> = stdout
        .match_indices("cost=")
        .filter_map(|(idx, _)| {
            let after = &stdout[idx + "cost=".len()..];
            let first = after.chars().next();
            match first {
                Some(c) if c.is_ascii_digit() => None,
                Some(c) => Some(format!(
                    "at byte {idx}: `cost=` followed by non-digit `{c}`"
                )),
                None => Some(format!("at byte {idx}: `cost=` at end-of-output")),
            }
        })
        .collect();
    assert!(
        cost_offenders.is_empty(),
        "{} `cost=` token(s) not followed by an ASCII digit:\n{}\n\
         --- full stdout ---\n{stdout}",
        cost_offenders.len(),
        cost_offenders.join("\n")
    );

    // Coverage holes flagged in review pass — assert presence of the
    // remaining shape-tag costs (TailInto / ReturnCompute) so a
    // shape-classifier regression that drops them silently is caught.
    // Note: `mul_rat_rat` classifies to ReturnCompute<RatMul> and
    // emits `cost=1`; the "cost=1" check below is anchored to that.
    let extra_substrings = &["shape=ReturnCompute", "shape=TailInto", "cost=1", "cost=2"];
    let mut extra_missing: Vec<&str> = Vec::new();
    for needle in extra_substrings {
        if !stdout.contains(needle) {
            extra_missing.push(needle);
        }
    }
    assert!(
        extra_missing.is_empty(),
        "renderer output missing shape/cost coverage substring(s): {:?}\n\
         --- full stdout ---\n{stdout}",
        extra_missing
    );
}
