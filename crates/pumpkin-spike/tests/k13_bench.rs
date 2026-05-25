//! Round-13 follow-on: does Pumpkin's K=11 4.93× advantage hold at K=13?
//!
//! K=13 table: 132 × 4^7 = 2,162,688 rows × 9 cols.
//! CaDiCaL K=13 baseline (round-9 §9.1): 64.9 s.

#![cfg(feature = "k11-rebench")]

use std::time::Instant;

use pumpkin_spike::k11::{build_k13_table, check_k13_solution, solve_k13_synthesis};
use sat_explore::LeafKind;
use sat_explore::k5::Canon;
use sat_explore::k13::{K13_LEAVES, canonical_k13_hash};

#[test]
#[ignore = "K=13 Pumpkin: run with --ignored"]
fn k13_pumpkin_wallclock() {
    eprintln!("=== Pumpkin K=13 re-bench (round-13 follow-on) ===\n");

    eprintln!("Building K=13 table (2,162,688 rows × 9 cols)...");
    let build_start = Instant::now();
    let table = build_k13_table();
    let build_elapsed = build_start.elapsed();
    eprintln!("  table build: {:?}", build_elapsed);
    eprintln!("  rows: {}", table.len());

    let seed_shape_id: u16 = 60;
    let seed_leaves: [LeafKind; K13_LEAVES] = [
        LeafKind::Var0,
        LeafKind::One,
        LeafKind::Var1,
        LeafKind::One,
        LeafKind::Var0,
        LeafKind::One,
        LeafKind::Var1,
    ];
    let target = canonical_k13_hash(seed_shape_id, seed_leaves);

    eprintln!("\nSolving K=13 round-trip (target seed shape_id={seed_shape_id})...");
    let start = Instant::now();
    let solution = solve_k13_synthesis(target)
        .expect("solver call failed")
        .expect("K=13 round-trip must be SAT");
    let elapsed = start.elapsed();
    eprintln!("  Pumpkin K=13: {:?}", elapsed);

    use sat_explore::k13::build_k13_canon;
    let expected = build_k13_canon(seed_shape_id, seed_leaves);
    assert!(
        check_k13_solution(&solution, &expected),
        "K=13 solution must canonicalize to seed canon"
    );
    eprintln!("  verification: PASS");

    // Round-13 §13.6 per-shape parallel K=13 = 6.7 s
    // Round-9 monolithic K=13 = 64.9 s
    let cadical_monolithic = 64.9;
    let cadical_per_shape_parallel = 6.7;
    let pumpkin_secs = elapsed.as_secs_f64();
    eprintln!("\nComparison:");
    eprintln!(
        "  CaDiCaL monolithic (round-9):              {:.1} s",
        cadical_monolithic
    );
    eprintln!(
        "  CaDiCaL per-shape parallel (round-13 §6):  {:.1} s",
        cadical_per_shape_parallel
    );
    eprintln!(
        "  Pumpkin (this run):                         {:.3} s",
        pumpkin_secs
    );
    eprintln!();
    eprintln!(
        "  Pumpkin vs CaDiCaL monolithic:              {:.2}x",
        cadical_monolithic / pumpkin_secs
    );
    eprintln!(
        "  Pumpkin vs CaDiCaL per-shape parallel:      {:.2}x",
        cadical_per_shape_parallel / pumpkin_secs
    );
}
