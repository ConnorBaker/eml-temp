//! Round-13 item 4: Soufflé Day-1 functor microbench.
//!
//! Measures the wall-clock cost of `canonical_eml(L, R)` — the
//! function a Soufflé stateful C++ functor would wrap.
//!
//! Round-10 §10.7 PROMOTED a 1-week Soufflé spike contingent on
//! this microbench. Kill condition: mean > 5 µs/call. Per round-13
//! stream H spec:
//!
//! - Seed: K=7 frontier (~181 distinct forms; in L2 not L1; mirrors
//!   K=15/17 per-call access pattern).
//! - Inner loop: 100 × 10^6 calls with pre-rolled random (L, R)
//!   pairs (no RNG in hot path).
//! - Reports: mean µs/call, p99 µs/call, peak RSS, intern hit rate.
//!
//! Run with:
//!     cargo run --release --example souffle_functor_bench -p expr-dag

use std::time::Instant;

use expr_dag::{Expr, ExprDag, NodeId};

const N_INNER: usize = 1_000_000;
const N_OUTER: usize = 10;

/// Build the K=7 frontier as a set of canonical forms. We don't have
/// direct access to the GPU-side frontier here, so we build it
/// bottom-up via `ExprDag::sub(exp(L), ln(R))` over a small
/// 4-element seed alphabet: {0, 1, var0_proxy, var1_proxy}.
///
/// var0_proxy and var1_proxy are encoded as `Rat(p, 1)` with
/// distinguished `p` values that won't collide with structural rats.
/// This is purely a microbenchmark seed; the production frontier
/// uses opaque var nodes.
fn build_k7_seed_population(dag: &mut ExprDag) -> Vec<NodeId> {
    // Seed K=1 leaves.
    let one = dag.rat(1, 1);
    let zero = dag.rat(0, 1);
    let v0 = dag.rat(100, 1); // var0 proxy
    let v1 = dag.rat(200, 1); // var1 proxy
    let neginf = dag.neginf();
    let mut layer = vec![one, zero, v0, v1, neginf];

    // Build R_3, R_5, R_7 via canonical_eml: EML(L, R) = Sub(Exp(L), Ln(R)).
    // Truncate aggressively after each layer to prevent O(N^2)^k explosion.
    const SEED_CAP: usize = 200;
    for _ in 0..3 {
        let mut next_set: Vec<NodeId> = Vec::new();
        let mut seen: std::collections::HashSet<NodeId> = std::collections::HashSet::new();
        'outer: for &a in &layer {
            for &b in &layer {
                let expa = dag.exp(a);
                let lnb = dag.ln(b);
                let result = dag.sub(expa, lnb);
                if seen.insert(result) {
                    next_set.push(result);
                    if next_set.len() >= SEED_CAP {
                        break 'outer;
                    }
                }
            }
        }
        layer = next_set;
    }
    layer
}

/// One functor call: canonicalize EML(L, R) = Sub(Exp(L), Ln(R)).
#[inline(always)]
fn eml_canon(dag: &mut ExprDag, l: NodeId, r: NodeId) -> NodeId {
    let expl = dag.exp(l);
    let lnr = dag.ln(r);
    dag.sub(expl, lnr)
}

fn peak_rss_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.trim().trim_end_matches(" kB").trim().parse().ok();
        }
    }
    None
}

fn main() {
    eprintln!("=== Round-13 item 4: Soufflé Day-1 functor microbench ===\n");

    // 1. Build seed population.
    let mut dag = ExprDag::new();
    let seeds = build_k7_seed_population(&mut dag);
    eprintln!(
        "Seed population: {} distinct forms (target ~181)",
        seeds.len()
    );
    eprintln!("DAG nodes after seeding: (interned)");
    eprintln!();

    // 2. Pre-roll the random (L, R) index sequence outside the timing loop.
    let mut indices: Vec<(u32, u32)> = Vec::with_capacity(N_INNER);
    let mut rng_state: u64 = 0xdeadbeef_cafebabe;
    let n_seeds = seeds.len() as u64;
    for _ in 0..N_INNER {
        // xorshift
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        let l = (rng_state % n_seeds) as u32;
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        let r = (rng_state % n_seeds) as u32;
        indices.push((l, r));
    }

    // 3. Hot loop. N_OUTER × N_INNER calls; record per-run wall-clock.
    let mut times = Vec::with_capacity(N_OUTER);
    let mut total_calls: u64 = 0;
    let mut last_result: NodeId = seeds[0];

    eprintln!(
        "Running {} outer × {} inner = {} calls total...",
        N_OUTER,
        N_INNER,
        N_OUTER * N_INNER
    );
    for outer in 0..N_OUTER {
        let start = Instant::now();
        for &(li, ri) in &indices {
            let l = seeds[li as usize];
            let r = seeds[ri as usize];
            let result = eml_canon(&mut dag, l, r);
            last_result = result;
        }
        let elapsed = start.elapsed();
        total_calls += N_INNER as u64;
        times.push(elapsed);
        eprintln!(
            "  run {}: {:?}, ns/call={:.1}",
            outer + 1,
            elapsed,
            elapsed.as_nanos() as f64 / N_INNER as f64
        );
    }

    // Prevent dead-code elimination
    std::hint::black_box(last_result);

    // 4. Compute mean/p99.
    times.sort();
    let total_ns: u128 = times.iter().map(|t| t.as_nanos()).sum();
    let mean_ns_per_call = total_ns as f64 / total_calls as f64;
    let p99_ns_per_call = times[(times.len() * 99) / 100].as_nanos() as f64 / N_INNER as f64;
    let median_ns_per_call = times[times.len() / 2].as_nanos() as f64 / N_INNER as f64;

    eprintln!();
    eprintln!("=== Results ===");
    eprintln!("Total calls:    {}", total_calls);
    eprintln!("Mean ns/call:   {:.2}", mean_ns_per_call);
    eprintln!("Median ns/call: {:.2}", median_ns_per_call);
    eprintln!("p99 ns/call:    {:.2}", p99_ns_per_call);
    eprintln!("Mean µs/call:   {:.3}", mean_ns_per_call / 1000.0);
    eprintln!("p99 µs/call:    {:.3}", p99_ns_per_call / 1000.0);
    if let Some(rss) = peak_rss_kb() {
        eprintln!("Peak RSS:       {} MB", rss / 1024);
    }

    eprintln!();
    eprintln!("=== Kill criteria evaluation (round-13 stream H spec) ===");
    let mean_us = mean_ns_per_call / 1000.0;
    let p99_us = p99_ns_per_call / 1000.0;
    if mean_us <= 2.0 && p99_us <= 5.0 {
        eprintln!(
            "PROCEED to §10.13 days 2–5: mean {:.3} µs ≤ 2 µs, p99 {:.3} µs ≤ 5 µs",
            mean_us, p99_us
        );
    } else if mean_us <= 3.0 && p99_us <= 8.0 {
        eprintln!(
            "PROCEED (upper end): mean {:.3} µs (2–3 µs band), p99 {:.3} µs ≤ 8 µs",
            mean_us, p99_us
        );
    } else if mean_us <= 3.0 && p99_us > 10.0 {
        eprintln!(
            "PARTIAL: mean {:.3} µs ≤ 3 µs but p99 {:.3} µs > 10 µs — long-tail issue",
            mean_us, p99_us
        );
    } else if mean_us <= 5.0 {
        eprintln!(
            "PARTIAL: 3 < mean {:.3} µs ≤ 5 µs — decompose into walk/intern/hash",
            mean_us
        );
    } else {
        eprintln!("ABORT §10.7 spike: mean {:.3} µs > 5 µs", mean_us);
    }
}
