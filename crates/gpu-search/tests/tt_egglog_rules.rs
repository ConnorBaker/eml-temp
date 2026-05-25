//! Regression tests for generated kernel egglog oracles.
//!
//! These tests keep the Rust kernel-rule renderer tied to the C++ template
//! theories that the CUDA backend actually consumes. They also exercise the
//! Rust-side witness expansion and kernel-ruleset schedule used by
//! `equiv-audit`.

use std::process::Command;

use expr_dag::kernel_syntax::KernelBasis;
use gpu_search::witness::{LEAF_ONE, LEAF_VAR0, LEAF_VAR1};

mod support;

fn emit_rules(basis: &str) -> Option<String> {
    if !support::nvcc_available() {
        eprintln!(
            "kernel_egglog_rules: nvcc not in PATH, skipping. Run under \
             `nix develop .#cuda` to exercise."
        );
        return None;
    }

    let driver_path = support::crate_dir().join("tests/egglog_emit/driver.cu");
    assert!(
        driver_path.exists(),
        "driver.cu missing at {}",
        driver_path.display()
    );

    let exe_path = support::compile_cuda_driver(&driver_path, &format!("egglog_emit_{basis}"));
    let run = Command::new(&exe_path)
        .arg(basis)
        .output()
        .expect("failed to run egglog_emit driver");
    std::fs::remove_file(&exe_path).ok();

    if !run.status.success() {
        let stderr = String::from_utf8_lossy(&run.stderr);
        let stdout = String::from_utf8_lossy(&run.stdout);
        panic!(
            "egglog_emit driver exited non-zero:\n--- stderr ---\n{stderr}\n\
             --- stdout ---\n{stdout}"
        );
    }

    Some(String::from_utf8(run.stdout).expect("egglog_emit stdout is utf-8"))
}

#[test]
fn rust_eml_kernel_rules_match_cpp_renderer() {
    let Some(generated) = emit_rules("eml") else {
        return;
    };

    let rust_rendered = KernelBasis::Eml.render_kernel_rules();
    assert_eq!(
        generated, rust_rendered,
        "Rust EML kernel-rule renderer drifted from the C++ template renderer"
    );
}

// The C++ egglog dispatch only registers bases whose theory headers
// were generated this build. Default builds emit just EML (see
// `docs/research/build_speedup.md` Tier 2 #5), so `emit_rules("tt")`
// cannot compile (theory/tt/theory.cuh is absent) — gate the C++↔Rust
// renderer drift check on `gpu-bases-full`. Pure-Rust TT tests
// elsewhere in this file stay unconditional.
#[cfg(feature = "gpu-bases-full")]
#[test]
fn rust_tt_rules_match_cpp_renderer() {
    let Some(generated) = emit_rules("tt") else {
        return;
    };

    let rust_rendered = KernelBasis::Tt.render_kernel_rules();
    assert_eq!(
        generated, rust_rendered,
        "Rust TT kernel-rule renderer drifted from the C++ template renderer"
    );
}

#[test]
fn eml_kernel_rules_parse_and_load_in_egglog() {
    let rules = KernelBasis::Eml.render_kernel_rules();

    for needle in [
        "(Var0)",
        "(Var1)",
        "(Rat BigRat)",
        "(Ln Expr)",
        "(Recip Expr)",
        "(ruleset kernel-faithful)",
        "(ruleset kernel-approximate)",
        ":name \"sub_ln_ln\"",
        ":name \"mul_neg_one_bridge\"",
    ] {
        assert!(
            rules.contains(needle),
            "EML renderer missing expected token {needle:?}"
        );
    }
    assert!(
        !rules.contains("(EML"),
        "generated EML kernel oracle should not declare an EML constructor"
    );

    let mut egraph = egglog::EGraph::default();
    egraph.seminaive = true;
    let parsed = egraph
        .parse_program(None, &rules)
        .unwrap_or_else(|e| panic!("EML kernel rules failed to parse: {e}"));
    egraph
        .run_program(parsed)
        .unwrap_or_else(|e| panic!("EML kernel rules failed to load: {e}"));
}

#[test]
fn tt_rules_parse_and_load_in_egglog() {
    let rules = KernelBasis::Tt.render_kernel_rules();

    for needle in [
        "(Var2)",
        "(Rat BigRat)",
        "(Ln Expr)",
        "(Recip Expr)",
        "(ruleset kernel-faithful)",
        "(ruleset kernel-approximate)",
        ":name \"recip_mul\"",
        ":name \"add_ln_ln\"",
    ] {
        assert!(
            rules.contains(needle),
            "TT renderer missing expected token {needle:?}"
        );
    }

    let mut egraph = egglog::EGraph::default();
    egraph.seminaive = true;
    let parsed = egraph
        .parse_program(None, &rules)
        .unwrap_or_else(|e| panic!("TT rules failed to parse: {e}"));
    egraph
        .run_program(parsed)
        .unwrap_or_else(|e| panic!("TT rules failed to load: {e}"));
}

#[test]
fn eml_witness_expands_to_kernel_vocabulary() {
    let w = vec![
        LEAF_VAR0,
        LEAF_VAR1,
        gpu_search::launch_frontier::OP_BASIS_WITNESS,
    ];
    let sexp = gpu_search::witness_to_kernel_sexp_for_basis(
        &w,
        KernelBasis::Eml,
        gpu_search::witness::WitnessSyntax::for_basis(KernelBasis::Eml),
    );
    assert_eq!(sexp, "(Sub (Exp (Var0)) (Ln (Var1)))");
    assert!(!sexp.contains("(EML "));
    assert!(!sexp.contains("(One)"));
    assert!(!sexp.contains("(Var 0)"));
}

#[test]
fn tt_witness_expands_to_kernel_vocabulary() {
    let w = vec![
        LEAF_VAR0,
        LEAF_VAR1,
        gpu_search::witness::WitnessSyntax::for_basis(KernelBasis::Tt)
            .var_to_leaf(2)
            .unwrap(),
        gpu_search::launch_frontier::OP_BASIS_WITNESS,
    ];
    let sexp = gpu_search::witness_to_kernel_sexp_for_basis(
        &w,
        KernelBasis::Tt,
        gpu_search::witness::WitnessSyntax::for_basis(KernelBasis::Tt),
    );
    assert_eq!(
        sexp,
        "(Mul (Mul (Exp (Var0)) (Recip (Exp (Var1)))) \
         (Mul (Ln (Var2)) (Recip (Ln (Var0)))))"
    );
    assert!(!sexp.contains("(T "));
    assert!(!sexp.contains("(One)"));
    assert!(!sexp.contains("(Var 0)"));
}

#[test]
fn eml_kernel_reducer_simplifies_small_expansions() {
    let preamble =
        gpu_search::build_kernel_preamble(KernelBasis::Eml).expect("EML kernel preamble");

    let eml_x_one = vec![
        LEAF_VAR0,
        LEAF_ONE,
        gpu_search::launch_frontier::OP_BASIS_WITNESS,
    ];
    let sexp = gpu_search::witness_to_kernel_sexp_for_basis(
        &eml_x_one,
        KernelBasis::Eml,
        gpu_search::witness::WitnessSyntax::for_basis(KernelBasis::Eml),
    );
    let reduced =
        expr_dag::egglog_runner::reduce_kernel(&preamble, &sexp, true).expect("reduce EML(x,1)");
    assert_eq!(reduced, "(Exp (Var0))");

    let exp = expr_dag::egglog_runner::reduce_kernel(&preamble, "(Exp (Var0))", true)
        .expect("reduce exp");
    let ln =
        expr_dag::egglog_runner::reduce_kernel(&preamble, "(Ln (Var0))", true).expect("reduce ln");
    assert_ne!(exp, ln, "Exp(x) and Ln(x) should not false-merge");
}

#[test]
fn tt_kernel_reducer_simplifies_small_expansions() {
    let preamble = gpu_search::build_kernel_preamble(KernelBasis::Tt).expect("TT preamble");

    let t_xxx = vec![
        LEAF_VAR0,
        LEAF_VAR0,
        LEAF_VAR0,
        gpu_search::launch_frontier::OP_BASIS_WITNESS,
    ];
    let sexp = gpu_search::witness_to_kernel_sexp_for_basis(
        &t_xxx,
        KernelBasis::Tt,
        gpu_search::witness::WitnessSyntax::for_basis(KernelBasis::Tt),
    );
    let reduced =
        expr_dag::egglog_runner::reduce_kernel(&preamble, &sexp, true).expect("reduce T(x,x,x)");
    assert_eq!(
        reduced,
        "(Rat (bigrat (from-string \"1\") (from-string \"1\")))"
    );

    let exp = expr_dag::egglog_runner::reduce_kernel(&preamble, "(Exp (Var0))", true)
        .expect("reduce exp");
    let ln =
        expr_dag::egglog_runner::reduce_kernel(&preamble, "(Ln (Var0))", true).expect("reduce ln");
    assert_ne!(exp, ln, "Exp(x) and Ln(x) should not false-merge");
}
