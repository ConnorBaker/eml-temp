//! Measurement for `streaming_frontier.md` §6.C — rayon par_sort_unstable
//! throughput on u128 (128-bit fp) and u64 (64-bit fp / Scheme A).
//!
//! Runs against a 625 MB random buffer (matches per-partition size at
//! K=21, P=256 under Scheme A/B). Records wall-clock + effective GB/s.
//!
//! Gated behind `#[ignore]` — run with:
//!     cargo test --release -p gpu-search --test bench_rayon_sort -- --ignored --nocapture

use rayon::slice::ParallelSliceMut;

/// xorshift64 — tiny deterministic RNG so we can fill the buffer
/// reproducibly without adding a `rand` dep to the workspace.
#[inline(always)]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn fill_u64(buf: &mut [u64], seed: u64) {
    let mut s = seed | 1;
    for x in buf.iter_mut() {
        *x = xorshift64(&mut s);
    }
}

fn fill_u128(buf: &mut [u128], seed: u64) {
    let mut s = seed | 1;
    for x in buf.iter_mut() {
        let hi = xorshift64(&mut s) as u128;
        let lo = xorshift64(&mut s) as u128;
        *x = (hi << 64) | lo;
    }
}

fn report(label: &str, bytes: usize, elapsed: std::time::Duration) {
    let secs = elapsed.as_secs_f64();
    let gb = bytes as f64 / 1e9;
    let gbs = gb / secs;
    eprintln!("{label:30} {gb:6.2} GB in {secs:6.3} s → {gbs:6.2} GB/s");
}

fn median_gbs(times: &[std::time::Duration], bytes: usize) -> f64 {
    let mut secs: Vec<f64> = times.iter().map(|t| t.as_secs_f64()).collect();
    secs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = secs[secs.len() / 2];
    let gb = bytes as f64 / 1e9;
    gb / mid
}

#[test]
#[ignore = "allocates 1.25 GB of random data; run via --ignored"]
fn rayon_sort_throughput() {
    // Per-partition size at K=21, P=256, Scheme B (u128): 160 GB / 256 ≈ 625 MB.
    // Scheme A (u64) is 80 GB / 256 ≈ 312 MB. We sort BOTH at 625 MB so u64
    // vs u128 can be compared on the same BYTE budget (u64 gets 2× elements).

    const BYTES: usize = 625 * 1024 * 1024; // 625 MB
    let n128 = BYTES / 16;
    let n64 = BYTES / 8;

    eprintln!("\n== rayon par_sort_unstable throughput (streaming §6.C) ==");
    eprintln!(
        "rayon threads: {}   host RAM budget target: 94 GB",
        rayon::current_num_threads()
    );

    let mut buf128: Vec<u128> = vec![0u128; n128];
    let mut buf64: Vec<u64> = vec![0u64; n64];

    let fill_start = std::time::Instant::now();
    fill_u128(&mut buf128, 0xE100_2026_1234_5678);
    fill_u64(&mut buf64, 0xE100_2026_dead_beef);
    eprintln!(
        "filled: u128 {} entries / u64 {} entries in {:.2} s",
        n128,
        n64,
        fill_start.elapsed().as_secs_f64()
    );

    let runs = 5;

    // u128 runs. We XOR-shuffle between runs so each sort sees new-ish input.
    let mut shuffle_state: u64 = 0xd00d_cafe_1234_5678;
    let mut t128 = Vec::with_capacity(runs);
    for i in 0..runs {
        let mask_lo = xorshift64(&mut shuffle_state) as u128;
        let mask_hi = xorshift64(&mut shuffle_state) as u128;
        let mask = (mask_hi << 64) | mask_lo;
        for x in buf128.iter_mut() {
            *x ^= mask;
        }
        let start = std::time::Instant::now();
        buf128.par_sort_unstable();
        let elapsed = start.elapsed();
        t128.push(elapsed);
        report(&format!("u128 run {i}"), BYTES, elapsed);
    }

    // u64 runs.
    let mut t64 = Vec::with_capacity(runs);
    for i in 0..runs {
        let mask = xorshift64(&mut shuffle_state);
        for x in buf64.iter_mut() {
            *x ^= mask;
        }
        let start = std::time::Instant::now();
        buf64.par_sort_unstable();
        let elapsed = start.elapsed();
        t64.push(elapsed);
        report(&format!("u64  run {i}"), BYTES, elapsed);
    }

    let gbs128 = median_gbs(&t128, BYTES);
    let gbs64 = median_gbs(&t64, BYTES);
    eprintln!(
        "\nMEDIAN u128: {:6.2} GB/s   MEDIAN u64: {:6.2} GB/s   u64/u128 ratio: {:.2}×",
        gbs128,
        gbs64,
        gbs64 / gbs128
    );
    eprintln!("(Acceptance: u128 ≥ 1.2 GB/s pins K=21 sort wall-clock under §3.B)");
}
