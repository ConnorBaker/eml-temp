#![cfg(feature = "sat")]
//! Round-13 item 1: measure CaDiCaL `Config::Sat` (SLS preprocessing
//! preset) wall-clock delta on the K=11 sub instance.
//!
//! Round 11 Stream D #7 promoted this as the "cheapest possible win"
//! in the entire round. Round 12 §12.11 flagged the measurement as
//! pending. This is the execution.
//!
//! Method: encode K=11 sub once, then solve under each of
//! `Config::{Default, Plain, Sat, Unsat}` (3 runs each, median
//! reported). The encoder doesn't depend on the config; only the
//! solver setup differs.

use std::time::Instant;

use rustsat::solvers::{Solve, SolverResult};
use rustsat::types::TernaryVal;
use rustsat_cadical::{CaDiCaL, Config};
use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k11::{K11_LEAVES, build_k11_canon};
use sat_explore::k11::{
    K11_SHAPES, encode_k11_synthesis, reference_sub_leaves, reference_sub_shape_id, target_sub_hash,
};

fn solve_with_config(
    cnf: &rustsat::instances::Cnf,
    shape_choice: &[rustsat::types::Var; K11_SHAPES],
    leaf_choice: &[[rustsat::types::Var; 4]; K11_LEAVES],
    config: Config,
) -> (std::time::Duration, Option<(u8, [LeafKind; K11_LEAVES])>) {
    let mut solver = CaDiCaL::default();
    solver
        .set_configuration(config)
        .expect("set_configuration must succeed in Configuring state");
    solver.add_cnf(cnf.clone()).unwrap();

    let start = Instant::now();
    let result = solver.solve().expect("solve");
    let elapsed = start.elapsed();

    let decoded = match result {
        SolverResult::Sat => {
            let model = solver.full_solution().unwrap();
            let mut shape_id = None;
            for i in 0..K11_SHAPES {
                if model[shape_choice[i]] == TernaryVal::True {
                    shape_id = Some(i as u8);
                    break;
                }
            }
            let shape_id = shape_id.unwrap();
            let mut leaves = [LeafKind::One; K11_LEAVES];
            for pos in 0..K11_LEAVES {
                for (i, &kind) in LeafKind::ALL_WITH_VAR1.iter().enumerate() {
                    if model[leaf_choice[pos][i]] == TernaryVal::True {
                        leaves[pos] = kind;
                        break;
                    }
                }
            }
            Some((shape_id, leaves))
        }
        _ => None,
    };
    (elapsed, decoded)
}

#[test]
#[ignore = "long-running comparison: run with --ignored to execute"]
fn k13_sls_config_comparison() {
    use sat_explore::LeafKind as LK;
    use sat_explore::k13::{K13_LEAVES, K13_SHAPES, canonical_k13_hash, encode_k13_synthesis};

    eprintln!("=== Round-13 item 1 extension: K=13 Config comparison ===\n");

    let seed_shape_id: u16 = 60;
    let seed_leaves: [LK; K13_LEAVES] = [
        LK::Var0,
        LK::One,
        LK::Var1,
        LK::One,
        LK::Var0,
        LK::One,
        LK::Var1,
    ];
    let target = canonical_k13_hash(seed_shape_id, seed_leaves);
    eprintln!("Building K=13 round-trip CNF (target seed = shape {seed_shape_id})...");
    let build_start = Instant::now();
    let (instance, choice) = encode_k13_synthesis(target);
    let cnf_obj = instance.into_cnf().0;
    let build_elapsed = build_start.elapsed();
    eprintln!("  CNF build: {:?}", build_elapsed);
    eprintln!("  Clauses: {}", cnf_obj.len());
    eprintln!();

    let configs = [
        ("Default", Config::Default),
        ("Plain", Config::Plain),
        ("Sat", Config::Sat),
        ("Unsat", Config::Unsat),
    ];

    eprintln!("Solving each config (single run, K=13 is too long for 3-run median):\n");
    eprintln!("  config    | wall-clock (s) | result");
    eprintln!("  ----------|----------------|--------");

    let mut results: Vec<(String, std::time::Duration)> = Vec::new();
    for (name, config) in &configs {
        let mut solver = CaDiCaL::default();
        solver.set_configuration(*config).unwrap();
        solver.add_cnf(cnf_obj.clone()).unwrap();
        let start = Instant::now();
        let result = solver.solve().expect("solve");
        let elapsed = start.elapsed();
        let outcome = matches!(result, SolverResult::Sat);
        eprintln!(
            "  {:<10}| {:>14.3} | {}",
            name,
            elapsed.as_secs_f64(),
            if outcome { "SAT" } else { "UNSAT" }
        );
        results.push((name.to_string(), elapsed));
    }

    eprintln!();
    let default = results.iter().find(|(n, _)| n == "Default").unwrap().1;
    eprintln!("Speedup vs Default:");
    for (name, t) in &results {
        eprintln!(
            "  {:<10} {:.2}x",
            name,
            default.as_secs_f64() / t.as_secs_f64()
        );
    }
    eprintln!();

    let _ = K13_SHAPES;
    let _ = choice;
}

#[test]
#[ignore = "long-running comparison: run with --ignored to execute"]
fn k11_sls_config_comparison() {
    eprintln!("=== Round-13 item 1: CaDiCaL Config::Sat SLS measurement ===\n");

    let target = target_sub_hash();
    eprintln!("Building K=11 sub CNF (target = Sub(Var0, Var1))...");
    let build_start = Instant::now();
    let (instance, choice) = encode_k11_synthesis(target);
    let cnf_obj = instance.into_cnf().0;
    let build_elapsed = build_start.elapsed();
    eprintln!("  CNF build: {:?}", build_elapsed);
    eprintln!("  Clauses: {}", cnf_obj.len());
    eprintln!();

    let configs = [
        ("Default", Config::Default),
        ("Plain", Config::Plain),
        ("Sat", Config::Sat),
        ("Unsat", Config::Unsat),
    ];

    let n_runs = 3;
    eprintln!("Solving with each config, median of {} runs:\n", n_runs);
    eprintln!("  config    | run1 (s) | run2 (s) | run3 (s) | median (s) | result");
    eprintln!("  ----------|----------|----------|----------|------------|--------");

    let mut results: Vec<(String, std::time::Duration)> = Vec::new();
    let reference_canon = Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1));

    for (name, config) in &configs {
        let mut times = Vec::with_capacity(n_runs);
        let mut last_solution = None;
        for _ in 0..n_runs {
            let (elapsed, decoded) =
                solve_with_config(&cnf_obj, &choice.shape_choice, &choice.leaf_choice, *config);
            times.push(elapsed);
            last_solution = decoded;
        }
        times.sort();
        let median = times[n_runs / 2];

        // Sanity check: result must canonicalize to Sub(Var0, Var1).
        if let Some((shape_id, leaves)) = last_solution {
            let canon = build_k11_canon(shape_id, leaves);
            assert_eq!(
                canon, reference_canon,
                "{name}: returned tree canonicalizes wrong"
            );
        } else {
            panic!("{name}: expected SAT, got UNSAT");
        }

        eprintln!(
            "  {:<10}| {:>8.3} | {:>8.3} | {:>8.3} | {:>10.3} | SAT (Sub Var0 Var1)",
            name,
            times[0].as_secs_f64(),
            times[1].as_secs_f64(),
            times[2].as_secs_f64(),
            median.as_secs_f64()
        );
        results.push((name.to_string(), median));
    }

    eprintln!();
    let default_median = results
        .iter()
        .find(|(n, _)| n == "Default")
        .map(|(_, t)| *t)
        .unwrap();
    eprintln!(
        "Config::Default median wall-clock: {:.3} s\n",
        default_median.as_secs_f64()
    );
    eprintln!("Speedup vs Default:");
    for (name, t) in &results {
        let speedup = default_median.as_secs_f64() / t.as_secs_f64();
        eprintln!("  {:<10} {:.2}x", name, speedup);
    }
    eprintln!();

    // Round-11 promotion criterion: Config::Sat should beat Default.
    let sat_median = results
        .iter()
        .find(|(n, _)| n == "Sat")
        .map(|(_, t)| *t)
        .unwrap();
    let speedup = default_median.as_secs_f64() / sat_median.as_secs_f64();
    eprintln!(
        "*** Round-13 item 1 outcome: Config::Sat speedup = {:.2}x ***",
        speedup
    );
    if speedup >= 1.10 {
        eprintln!("    PROMOTE confirmed: ≥10% faster, retain Config::Sat as default");
    } else if speedup >= 0.90 {
        eprintln!("    PARITY: within ±10%, Config::Sat is not a win at K=11");
    } else {
        eprintln!("    REGRESSION: Config::Sat is slower — drop the promotion");
    }

    // Reference: sanity-check the reference shape decoding still works.
    let _ = (reference_sub_shape_id(), reference_sub_leaves());
}
