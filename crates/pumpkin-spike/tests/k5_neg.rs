//! K=5 EML synthesis through Pumpkin: head-to-head with the CaDiCaL
//! spike in `crates/sat-explore/tests/k5_neg.rs`.
//!
//! Reference CaDiCaL wall-clocks (release build, this host):
//!
//! * K=5 neg:   364 µs
//! * K=5 recip: 1.08 ms
//!
//! The acceptance bar for Pumpkin to "win" is order-of-magnitude
//! (≥10×) speedup. Matching within ~5× means CP's ergonomic
//! advantages (one table constraint vs 1674 implication clauses)
//! aren't worth the extra crate.

use std::time::Instant;

use pumpkin_spike::{
    K5Shape, LeafKind, PumpkinK5Stats, canonical_k5_hash, solve_k5_synthesis, target_neg_hash,
    target_recip_hash,
};

#[test]
fn k5_synthesis_finds_neg() {
    let stats = PumpkinK5Stats::k5_stats();
    eprintln!(
        "Pumpkin K=5 model: {} int vars, {} table constraint ({} rows × {} cols)",
        stats.n_int_vars, stats.n_constraints, stats.table_rows, stats.table_cols
    );

    let target = target_neg_hash();

    let start = Instant::now();
    let solution = solve_k5_synthesis(target)
        .expect("Pumpkin solver call failed")
        .expect("K=5 neg synthesis must be SAT");
    let elapsed = start.elapsed();

    eprintln!(
        "Pumpkin solved K=5 neg in {} µs ({:?}): shape={:?}, leaves={:?}",
        elapsed.as_micros(),
        elapsed,
        solution.shape,
        solution.leaves
    );

    // CaDiCaL baseline: 364 µs. Same 5-second budget as the SAT spike.
    assert!(
        elapsed.as_secs_f64() < 5.0,
        "Pumpkin solve took {elapsed:?}, exceeds 5 s budget"
    );

    // Pumpkin's table propagator might return any (shape, leaves) tuple
    // that hashes to the target. Verify the structural answer.
    let achieved = canonical_k5_hash(
        solution.shape,
        solution.leaves[0],
        solution.leaves[1],
        solution.leaves[2],
    );
    assert_eq!(
        achieved, target,
        "Pumpkin returned (shape={:?}, leaves={:?}) but its canonical \
         hash {achieved} does not match the target {target}",
        solution.shape, solution.leaves
    );
}

#[test]
fn k5_synthesis_finds_recip() {
    let target = target_recip_hash();

    let start = Instant::now();
    let solution = solve_k5_synthesis(target)
        .expect("Pumpkin solver call failed")
        .expect("K=5 recip synthesis must be SAT");
    let elapsed = start.elapsed();

    eprintln!(
        "Pumpkin solved K=5 recip in {} µs ({:?}): shape={:?}, leaves={:?}",
        elapsed.as_micros(),
        elapsed,
        solution.shape,
        solution.leaves
    );

    assert!(elapsed.as_secs_f64() < 5.0);

    let achieved = canonical_k5_hash(
        solution.shape,
        solution.leaves[0],
        solution.leaves[1],
        solution.leaves[2],
    );
    assert_eq!(achieved, target);
}

#[test]
fn k5_synthesis_unsat_for_impossible_target() {
    // Same trick as the SAT spike: find a small integer that isn't a K=5
    // canonical hash and confirm Pumpkin returns UNSAT.
    use std::collections::HashSet;
    let mut hashes = HashSet::new();
    for &shape in &K5Shape::ALL {
        for &l0 in &LeafKind::ALL {
            for &l1 in &LeafKind::ALL {
                for &l2 in &LeafKind::ALL {
                    hashes.insert(canonical_k5_hash(shape, l0, l1, l2));
                }
            }
        }
    }
    let mut probe: u64 = 1;
    while hashes.contains(&probe) {
        probe += 1;
    }
    let solution = solve_k5_synthesis(probe).expect("solver call failed");
    assert!(
        solution.is_none(),
        "expected UNSAT for target {probe} not in K=5 canonical-hash set"
    );
}

/// Wall-clock measurement helper: run the K=5 neg solve `runs` times,
/// report median + minimum. We don't gate on a particular value because
/// CI hardware varies; the eprintln output is the deliverable.
#[test]
fn k5_neg_wallclock_benchmark() {
    let target = target_neg_hash();
    let runs = 10;
    let mut times = Vec::with_capacity(runs);

    // Warmup — first run includes some lazy initialization.
    let _ = solve_k5_synthesis(target).expect("solver call failed");

    for _ in 0..runs {
        let start = Instant::now();
        let _ = solve_k5_synthesis(target).expect("solver call failed");
        times.push(start.elapsed());
    }

    times.sort();
    let min = times.first().copied().unwrap();
    let median = times[runs / 2];
    let max = times.last().copied().unwrap();

    eprintln!(
        "K=5 neg wall-clock over {runs} runs: min={} µs, median={} µs, max={} µs",
        min.as_micros(),
        median.as_micros(),
        max.as_micros()
    );

    let cadical_us: u128 = 364;
    eprintln!("CaDiCaL baseline (K=5 neg, release): {cadical_us} µs");
    let median_us = median.as_micros();
    if median_us == 0 {
        eprintln!("VERDICT: Pumpkin too fast to measure (median rounded to 0 µs) → escalate");
    } else if median_us <= cadical_us / 10 {
        eprintln!("VERDICT: Pumpkin ≥ 10× faster than CaDiCaL → escalate to round 10");
    } else if median_us < cadical_us {
        let ratio = cadical_us as f64 / median_us as f64;
        eprintln!(
            "VERDICT: Pumpkin {ratio:.2}× faster than CaDiCaL but < 10× — \
             interesting but doesn't justify the extra dep on K=5 alone. \
             Worth re-running at K=7+ where the at-most-one + implication \
             CNF blowup is more severe."
        );
    } else if median_us <= cadical_us * 5 {
        let ratio = median_us as f64 / cadical_us as f64;
        eprintln!(
            "VERDICT: Pumpkin {ratio:.2}× slower than CaDiCaL — \
             ergonomics not worth the extra dep at K=5."
        );
    } else {
        eprintln!("VERDICT: Pumpkin > 5× slower than CaDiCaL → drop");
    }
}
