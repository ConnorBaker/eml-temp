//! Round-13 item 3: Pumpkin K=11 sub re-bench.
//!
//! Comparison baseline: `crates/sat-explore` K=11 sub via CaDiCaL is
//! MEASURED at 5.7 s (round 9 §9.1) / 4.4 s `Config::Default` /
//! 1.4 s `Config::Unsat` (round-13 item 1, 2026-05-23). Pumpkin at
//! K=5 was 1.5–3× faster than CaDiCaL (round-9 §9.3).
//!
//! Question: does Pumpkin's CP propagation amortize favorably when
//! the table is 172,032 rows (vs 54 at K=5)?

#![cfg(feature = "k11-rebench")]

use std::time::Instant;

use pumpkin_spike::k11::{
    build_k11_table, check_k11_sub_solution, solve_k11_synthesis, sub_target,
};

#[test]
#[ignore = "K=11 Pumpkin re-bench: run with --ignored"]
fn k11_pumpkin_sub_wallclock() {
    eprintln!("=== Round-13 item 3: Pumpkin K=11 sub re-bench ===\n");

    eprintln!("Building K=11 table (172,032 rows × 8 cols)...");
    let build_start = Instant::now();
    let table = build_k11_table();
    let build_elapsed = build_start.elapsed();
    eprintln!("  table build: {:?}", build_elapsed);
    eprintln!("  rows: {}", table.len());
    eprintln!("  cols: {}", table[0].len());
    eprintln!();

    let target = sub_target();
    eprintln!("Solving K=11 sub (target hash = {target})...");

    let n_runs = 3;
    let mut times = Vec::with_capacity(n_runs);
    let mut last_solution = None;

    for run_idx in 0..n_runs {
        let start = Instant::now();
        let solution = solve_k11_synthesis(target)
            .expect("solver call failed")
            .expect("K=11 sub must be SAT in Pumpkin");
        let elapsed = start.elapsed();
        times.push(elapsed);
        eprintln!("  run {}: {:?}", run_idx + 1, elapsed);
        last_solution = Some(solution);
    }
    times.sort();
    let median = times[n_runs / 2];

    eprintln!();
    let solution = last_solution.unwrap();
    eprintln!(
        "Pumpkin K=11 sub: median {:.3} s, shape_id={}, leaves={:?}",
        median.as_secs_f64(),
        solution.shape_id,
        solution.leaves
    );

    assert!(
        check_k11_sub_solution(&solution),
        "Pumpkin K=11 sub solution must canonicalize to Sub(Var0, Var1)"
    );
    eprintln!("  verification: PASS (canonicalizes to Sub(Var0, Var1))");
    eprintln!();

    // Reference: CaDiCaL baselines from round-9 and round-13 item 1.
    let cadical_default = 4.428;
    let cadical_unsat = 1.389;
    let pumpkin_secs = median.as_secs_f64();

    eprintln!("Comparison vs CaDiCaL (release, aarch64-linux):");
    eprintln!("  CaDiCaL Config::Default median: {:.3} s", cadical_default);
    eprintln!("  CaDiCaL Config::Unsat median:   {:.3} s", cadical_unsat);
    eprintln!("  Pumpkin median:                  {:.3} s", pumpkin_secs);
    eprintln!();
    eprintln!(
        "  Pumpkin vs CaDiCaL::Default:  {:.2}x",
        cadical_default / pumpkin_secs
    );
    eprintln!(
        "  Pumpkin vs CaDiCaL::Unsat:    {:.2}x",
        cadical_unsat / pumpkin_secs
    );
    eprintln!();

    if pumpkin_secs < cadical_unsat * 0.5 {
        eprintln!("*** PROMOTE: Pumpkin >= 2x faster than best CaDiCaL config ***");
    } else if pumpkin_secs < cadical_default * 0.5 {
        eprintln!("*** TRACK: Pumpkin > 2x CaDiCaL::Default but < 2x CaDiCaL::Unsat ***");
    } else if pumpkin_secs < cadical_default {
        eprintln!("*** TRACK: Pumpkin beats CaDiCaL::Default but not by 2x ***");
    } else {
        eprintln!("*** DROP: Pumpkin no faster than CaDiCaL at K=11 ***");
    }
}
