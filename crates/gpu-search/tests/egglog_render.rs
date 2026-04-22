//! Runtime regression for the `EgglogRuleRenderer` /
//! `EgglogFidelityRenderer` in `src/rewrite/renderers_egglog.cuh`
//! (Implementation 1).
//!
//! The production audits in `theory/eml/audits.cuh` already
//! `static_assert` both renderers' `InterpretForStatic::run()`
//! returns `std::string`; that check proves the scaffold instantiates
//! but never invokes the returned function. This harness closes the
//! gap: it shells out to `nvcc` to compile
//! `tests/egglog_render/driver.cu` into a host executable, runs
//! it, and asserts the captured stdout contains:
//!
//!   * The theory preamble's datatype declaration and ruleset decls
//!   * Per-op rule emissions whose egg patterns match known rule
//!     structures (e.g. `mul_identity` rewriting `(Mul (BigRat 1 1) ?v0) → ?v0`)
//!   * Fidelity JSON records bucketed into Faithful / Approximate,
//!     with the right reason codes (`OverflowSensitiveCompute` for
//!     rules using unbounded BigRat primitives,
//!     `NonLinearVar` for rules like `mul_inverse_cancel`).
//!
//! Gated on `nvcc` availability, same pattern as
//! `renderer_witness.rs` — CUDA-less CI skips cleanly.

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
    let candidate_a = crate_dir.join("tests/egglog_render");
    if candidate_a.exists() {
        return candidate_a;
    }
    PathBuf::from("crates/gpu-search/tests/egglog_render")
}

#[test]
fn egglog_renderer_emits_valid_structure() {
    if !nvcc_available() {
        eprintln!(
            "egglog_render: nvcc not in PATH, skipping. Run under \
             `nix develop .#cuda` to exercise."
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

    let pid = std::process::id();
    let exe_path = std::env::temp_dir().join(format!("egglog_render_{pid}.exe"));

    let compile = Command::new("nvcc")
        .arg("-std=c++20")
        .arg("-arch=sm_89")
        .arg("--expt-relaxed-constexpr")
        .arg("--ftemplate-backtrace-limit")
        .arg("50")
        .arg("--ftemplate-depth")
        .arg("4096")
        .arg("-o")
        .arg(&exe_path)
        .arg(&driver_path)
        .output()
        .expect("failed to invoke nvcc");

    if !compile.status.success() {
        let stderr = String::from_utf8_lossy(&compile.stderr);
        let stdout = String::from_utf8_lossy(&compile.stdout);
        panic!(
            "nvcc failed to compile egglog renderer driver:\n--- stderr ---\n{stderr}\n\
             --- stdout ---\n{stdout}"
        );
    }

    let run = Command::new(&exe_path)
        .output()
        .expect("failed to run compiled driver");

    std::fs::remove_file(&exe_path).ok();

    if !run.status.success() {
        let stderr = String::from_utf8_lossy(&run.stderr);
        let stdout = String::from_utf8_lossy(&run.stdout);
        panic!(
            "egglog renderer driver exited non-zero:\n--- stderr ---\n{stderr}\n\
             --- stdout ---\n{stdout}"
        );
    }

    let stdout = String::from_utf8_lossy(&run.stdout).into_owned();

    // ---- Preamble assertions ----
    //
    // Prove the preamble emitter ran AND produced the expected shape:
    //   * `(datatype Expr` — constructor declaration open
    //   * Per-kind constructor names (Mul, Sub, Add, Ln, Exp, Recip,
    //     Rat, Undef, NegInf, PosInf, Var0, Var1)
    //   * `(ruleset kernel-faithful)` / `(ruleset kernel-approximate)`
    //   * Analysis relations used by the rule renderer
    let preamble_subs = &[
        "(datatype Expr",
        "(Mul Expr Expr)",
        "(Sub Expr Expr)",
        "(Add Expr Expr)",
        "(Ln Expr)",
        "(Exp Expr)",
        "(Recip Expr)",
        "(Rat BigRat)",
        "(Undef)",
        "(NegInf)",
        "(PosInf)",
        "(Var0)",
        "(Var1)",
        "(ruleset kernel-faithful)",
        "(ruleset kernel-approximate)",
        "(relation finite-kind (Expr))",
    ];

    // ---- Rule assertions ----
    //
    // Per-op substrings that prove the rule renderer emitted
    // structurally correct patterns. We check tokens (not full
    // strings) so trivial formatting drift doesn't break the test.
    let rule_subs = &[
        // mul_identity: Mul(1, x) → x. Pattern with egglog's
        // `(bigrat (bigint N) (bigint D))` BigRat literal syntax.
        "(Mul (Rat (bigrat (bigint 1) (bigint 1))) ?v0)",
        // mul_absorber (under FiniteDomain):
        "(Mul (Rat (bigrat (bigint 0) (bigint 1))) ?v0)",
        // mul_inverse_cancel: non-linear Var<0> → lands in approximate.
        "mul_inverse_cancel",
        // sub_ln_ln: homomorphism with inv. Output nests Ln/Mul/Recip.
        "(Ln (Mul ?v0 (Recip ?v1)))",
        // add_ln_ln: (Add (Ln ?v0) (Ln ?v1)) → (Ln (Mul ?v0 ?v1)).
        "(Ln (Mul ?v0 ?v1))",
        // sub_self: Sub(x, x) — non-linear, lands in approximate.
        "sub_self",
        // ln_exp / exp_ln: inverse-pair rules.
        "ln_exp",
        "exp_ln",
        // Ruleset annotations appear on every rule line.
        ":ruleset kernel-faithful",
        ":ruleset kernel-approximate",
        // :name tags propagate Meta::name verbatim.
        ":name \"mul_identity\"",
        ":name \"add_ln_ln\"",
    ];

    // ---- Fidelity assertions ----
    //
    // mul_inverse_cancel / sub_self classify Approximate with reason
    // NonLinearVar. The Compute-using rat rules classify Approximate
    // with reason OverflowSensitiveCompute (since the library's
    // egglog_respects_overflow is conservatively false). mul_identity
    // and add_identity are Faithful.
    let fidelity_subs = &[
        "\"tag\":\"mul_identity\"",
        "\"fidelity\":\"Faithful\"",
        "\"fidelity\":\"Approximate\"",
        "\"reason\":\"NonLinearVar\"",
        "\"reason\":\"OverflowSensitiveCompute\"",
    ];

    let mut missing: Vec<&str> = Vec::new();
    for needle in preamble_subs.iter().chain(rule_subs).chain(fidelity_subs) {
        if !stdout.contains(needle) {
            missing.push(needle);
        }
    }

    if !missing.is_empty() {
        panic!(
            "egglog renderer output missing expected substring(s): {:#?}\n\
             --- full stdout ---\n{stdout}",
            missing
        );
    }

    // Round-trip: extract the Combined section (preamble + all
    // rules) and feed it to egglog's parser. The preamble declares
    // datatypes + analysis relations + analysis rules that populate
    // them; the per-op rules reference those relations in their
    // `:when` clauses. A syntax error in either ideally blows up at
    // parse time here rather than at audit time later.
    let start_tag = "=== Combined<EmlTheory> ===\n";
    let end_tag = "=== End Combined ===\n";
    let start = stdout
        .find(start_tag)
        .expect("Combined section start marker missing")
        + start_tag.len();
    let end = stdout
        .find(end_tag)
        .expect("Combined section end marker missing");
    let combined = &stdout[start..end];

    // Feed into egglog. Any parse error (unknown head, bad sort,
    // undefined relation) surfaces here.
    use egglog::EGraph;
    let mut egraph = EGraph::default();
    egraph.seminaive = true;
    let parsed = egraph.parse_program(None, combined).unwrap_or_else(|e| {
        panic!(
            "egglog failed to parse rendered preamble+rules:\n{e}\n\
             --- combined section (first 1000 chars) ---\n{}\n\
             --- (truncated) ---",
            &combined[..combined.len().min(1000)]
        )
    });
    egraph
        .run_program(parsed)
        .unwrap_or_else(|e| panic!("egglog failed to load parsed preamble+rules:\n{e}"));
}
