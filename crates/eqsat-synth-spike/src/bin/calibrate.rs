//! K*(B) calibration driver.
//!
//! Runs reverse equality saturation on a hardcoded set of EML
//! targets (K=3 exp, K=5 neg, K=7 ln) at multiple node budgets and
//! prints a table.

use eqsat_synth_spike::{
    CalibrationConfig, REVERSE_EQSAT_PREAMBLE, REVERSE_RULES, count_eml_constructors,
    run_reverse_eqsat,
};
use std::time::Instant;

const ZERO: &str = "(Rat (bigrat (bigint 0) (bigint 1)))";

struct Target {
    name: &'static str,
    /// Target in canonical kernel vocabulary (no `One`, no `Log` —
    /// only `Var0`, `Var1`, `Rat (bigrat ...)`, `Exp`, `Ln`, `Sub`,
    /// `Add`, `Mul`, `Recip`, `NegInf`, `PosInf`, `Undef`).
    kernel_sexp: String,
    /// K-minimum from `bases/eml/reductions.csv` (reference).
    expected_k: u32,
    /// Expected EML tree shape (informational only).
    expected_eml: &'static str,
}

fn targets() -> Vec<Target> {
    vec![
        // K=3 exp: (Exp (Var0))   →   (EML (Var0) (One))
        Target {
            name: "exp",
            kernel_sexp: "(Exp (Var0))".to_string(),
            expected_k: 3,
            expected_eml: "(EML (Var 0) (One))",
        },
        // K=5 neg: (Sub 0 (Var0))   →   (EML (NegInf) (EML (Var0) (One)))
        //   Why: the search-basis form is (Sub (Log (One)) (Var 0))
        //   which kernel-expands as Sub(Ln(1), Var0) = Sub(0, Var0).
        Target {
            name: "neg",
            kernel_sexp: format!("(Sub {ZERO} (Var0))"),
            expected_k: 5,
            expected_eml: "(EML (NegInf) (EML (Var 0) (One)))",
        },
        // K=7 ln: (Ln (Var0))   →   (EML (One) (EML (EML (One) (Var 0)) (One)))
        //   Search-basis form (Log (Var 0)) is just (Ln (Var0)).
        Target {
            name: "ln",
            kernel_sexp: "(Ln (Var0))".to_string(),
            expected_k: 7,
            expected_eml: "(EML (One) (EML (EML (One) (Var 0)) (One)))",
        },
        // K=11 sub: (Sub (Var0) (Var1)) → 5-EML tree.
        //   Reference reductions.csv entry:
        //   (EML (EML (One) (EML (EML (One) (Var 0)) (One)))
        //        (EML (Var 1) (One)))
        // Honestly expected NOT to be reachable with the current
        // rule set — the calibration row documents the failure.
        Target {
            name: "sub",
            kernel_sexp: "(Sub (Var0) (Var1))".to_string(),
            expected_k: 11,
            expected_eml: "(EML (EML (One) (EML (EML (One) (Var 0)) (One))) (EML (Var 1) (One)))",
        },
    ]
}

fn budgets() -> Vec<(usize, usize, usize)> {
    // (matches_per_rule, node_budget, max_iterations) tuples.
    // Each tuple defines one row in the calibration table.
    vec![
        (32, 1_000, 2),
        (64, 5_000, 4),
        (128, 25_000, 8),
        (256, 100_000, 16),
        (512, 500_000, 32),
        (1024, 1_000_000, 64),
    ]
}

fn main() {
    if std::env::args().any(|a| a == "--dump-preamble") {
        println!("{REVERSE_EQSAT_PREAMBLE}");
        println!("{REVERSE_RULES}");
        return;
    }

    println!("# Reverse-eqsat K*(B) calibration");
    println!();
    println!("(Run with --dump-preamble to dump the full egglog preamble.)");
    println!();
    println!("Target | Budget B | iters | tuples | wall(ms) | extracted | K |");
    println!("-------|----------|-------|--------|----------|-----------|---|");
    for target in targets() {
        for (mpr, budget, iters) in budgets() {
            let cfg = CalibrationConfig::new(mpr, budget, iters);
            let started = Instant::now();
            let result = run_reverse_eqsat(&target.kernel_sexp, cfg);
            let elapsed_ms = started.elapsed().as_millis();
            match result {
                Ok(r) => {
                    let extracted_short = r
                        .extracted
                        .as_deref()
                        .unwrap_or("<none>")
                        .lines()
                        .next()
                        .unwrap_or("<none>")
                        .chars()
                        .take(200)
                        .collect::<String>();
                    let n_eml = r
                        .extracted
                        .as_deref()
                        .map(count_eml_constructors)
                        .unwrap_or(0);
                    let k_synth = if n_eml == 0 {
                        "—".to_string()
                    } else {
                        format!("{}", 2 * n_eml + 1)
                    };
                    println!(
                        "{name} (K*={k}) | B={budget} | {iters} | {tuples} | {ms} | `{ext}` | {k_synth} |",
                        name = target.name,
                        k = target.expected_k,
                        budget = budget,
                        iters = r.iterations_done,
                        tuples = r.final_tuples,
                        ms = elapsed_ms,
                        ext = extracted_short.replace('|', "\\|"),
                        k_synth = k_synth,
                    );
                }
                Err(err) => {
                    println!(
                        "{name} (K*={k}) | B={budget} | -- | -- | {ms} | ERROR: {err} | — |",
                        name = target.name,
                        k = target.expected_k,
                        budget = budget,
                        ms = elapsed_ms,
                    );
                }
            }
        }
        println!(
            "Reference EML form for {}: {}",
            target.name, target.expected_eml
        );
        println!();
    }
}
