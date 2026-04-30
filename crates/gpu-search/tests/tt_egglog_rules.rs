//! Regression tests for generated kernel egglog oracles.
//!
//! These tests keep the checked-in EML and TT kernel rule files tied to the
//! C++ template theories that the CUDA backend actually consumes. They also
//! exercise the Rust-side witness expansion and kernel-ruleset schedule used
//! by `equiv-audit`.

use std::process::Command;

use expr_dag::kernel_syntax::KernelBasis;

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

fn kernel_rules_path(basis: KernelBasis) -> std::path::PathBuf {
    basis
        .kernel_rule_path()
        .unwrap_or_else(|e| panic!("failed to resolve {} rules path: {e}", basis.as_str()))
}

#[test]
fn checked_in_eml_kernel_rules_match_cpp_renderer() {
    let Some(generated) = emit_rules("eml") else {
        return;
    };

    let rules_path = kernel_rules_path(KernelBasis::Eml);
    let checked_in = std::fs::read_to_string(&rules_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", rules_path.display()));
    assert_eq!(
        generated,
        checked_in,
        "{} is stale; regenerate with the egglog_emit driver",
        rules_path.display()
    );
}

#[test]
fn checked_in_tt_rules_match_cpp_renderer() {
    let Some(generated) = emit_rules("tt") else {
        return;
    };

    let rules_path = kernel_rules_path(KernelBasis::Tt);
    let checked_in = std::fs::read_to_string(&rules_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", rules_path.display()));
    assert_eq!(
        generated,
        checked_in,
        "{} is stale; regenerate with the egglog_emit driver",
        rules_path.display()
    );
}

#[test]
fn eml_kernel_rules_parse_and_load_in_egglog() {
    let rules_path = kernel_rules_path(KernelBasis::Eml);
    let rules = std::fs::read_to_string(&rules_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", rules_path.display()));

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
            "{} missing expected EML renderer token {needle:?}",
            rules_path.display()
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
    let rules_path = kernel_rules_path(KernelBasis::Tt);
    let rules = std::fs::read_to_string(&rules_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", rules_path.display()));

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
            "{} missing expected TT renderer token {needle:?}",
            rules_path.display()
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
    let w = vec![1, 2, gpu_search::launch_frontier::OP_BASIS_WITNESS];
    let sexp = gpu_search::eml_witness_to_kernel_sexp(&w);
    assert_eq!(sexp, "(Sub (Exp (Var0)) (Ln (Var1)))");
    assert!(!sexp.contains("(EML "));
    assert!(!sexp.contains("(One)"));
    assert!(!sexp.contains("(Var 0)"));
}

#[test]
fn tt_witness_expands_to_kernel_vocabulary() {
    let w = vec![1, 2, 3, gpu_search::launch_frontier::OP_BASIS_WITNESS];
    let sexp = gpu_search::tt_witness_to_kernel_sexp(&w);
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
    let preamble = gpu_search::build_eml_kernel_preamble().expect("EML kernel preamble");

    let eml_x_one = vec![1, 0, gpu_search::launch_frontier::OP_BASIS_WITNESS];
    let sexp = gpu_search::eml_witness_to_kernel_sexp(&eml_x_one);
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
    let preamble = gpu_search::build_tt_preamble().expect("TT preamble");

    let t_xxx = vec![1, 1, 1, gpu_search::launch_frontier::OP_BASIS_WITNESS];
    let sexp = gpu_search::tt_witness_to_kernel_sexp(&t_xxx);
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
