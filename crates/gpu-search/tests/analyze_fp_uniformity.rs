//! Analysis for streaming 6.B/6.F/6.G and radix E1 — histogram the
//! top 8 bits of fp_hi and fp_lo over the K=17 mul frontier dump,
//! compute max/min ratio, chi-squared statistic. Feeds partition-
//! uniformity decisions.
//!
//! Requires /tmp/eml_k17_dump/ to exist (from dump_k17_frontier test).
//!
//! Run with:
//!     cargo test --release -p gpu-search --test analyze_fp_uniformity -- --ignored --nocapture

use std::fs::File;
use std::io::Read;
use std::path::Path;

fn read_u64_stream(path: &Path) -> Vec<u64> {
    let mut f = File::open(path).expect("fp dump missing; run dump_k17_frontier first");
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes).unwrap();
    assert!(bytes.len() % 8 == 0);
    let n = bytes.len() / 8;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let chunk: [u8; 8] = bytes[i * 8..(i + 1) * 8].try_into().unwrap();
        out.push(u64::from_le_bytes(chunk));
    }
    out
}

fn histogram_top8(stream: &[u64]) -> [u64; 256] {
    let mut hist = [0u64; 256];
    for &v in stream {
        let top = ((v >> 56) & 0xff) as usize;
        hist[top] += 1;
    }
    hist
}

fn analyze(label: &str, hist: &[u64; 256]) {
    let n: u64 = hist.iter().sum();
    let expected = n as f64 / 256.0;

    let (min, max) = (*hist.iter().min().unwrap(), *hist.iter().max().unwrap());
    let ratio = max as f64 / (min.max(1)) as f64;

    let chi2: f64 = hist
        .iter()
        .map(|&o| {
            let d = o as f64 - expected;
            d * d / expected
        })
        .sum();

    // Compute 5σ bound for pass criterion: under Binomial, σ ≈ √(N × p × (1-p))
    // ≈ √(N/256 × 255/256) ≈ √(N/256). Pass criterion: no bin deviates by more
    // than 5σ from the expected.
    let sigma = (expected * (255.0 / 256.0)).sqrt();
    let worst_sigma: f64 = hist
        .iter()
        .map(|&o| ((o as f64 - expected) / sigma).abs())
        .fold(0.0, f64::max);

    eprintln!("\n-- {label} --");
    eprintln!("  N = {n:>10}  expected/bin = {expected:>10.1}  σ ≈ {sigma:.1}");
    eprintln!("  min = {min:>6}  max = {max:>6}  max/min = {ratio:.3}");
    eprintln!("  χ² (255 dof) = {chi2:.2}  worst deviation = {worst_sigma:.2}σ");

    // Decision thresholds from streaming §6.B/§6.G.
    if ratio < 1.10 {
        eprintln!("  VERDICT: PASS (max/min < 1.10 → Chernoff assumption holds)");
    } else if ratio < 1.25 {
        eprintln!("  VERDICT: TOLERABLE (max/min ∈ [1.10, 1.25] → document 10-20% imbalance)");
    } else {
        eprintln!("  VERDICT: FAIL (max/min > 1.25 → switch to XOR-fold or quantile splits)");
    }
}

#[test]
#[ignore = "requires /tmp/eml_k17_dump/ from dump_k17_frontier test"]
fn analyze_k17_fp_uniformity() {
    let dir = Path::new("/tmp/eml_k17_dump");
    if !dir.exists() {
        eprintln!(
            "no K=17 dump at {}; run dump_k17_frontier first",
            dir.display()
        );
        return;
    }

    // Aggregate K=15 + K=17 for §6.B (cross-layer uniformity).
    // Also dump individual K's for §6.F (stationarity check).
    eprintln!("\n== streaming §6.B + 6.G + radix E1 — fp top-8-bits uniformity ==\n");

    for k in [11u32, 13, 15, 17] {
        let hi_path = dir.join(format!("fp_hi_k{k:02}.u64"));
        let lo_path = dir.join(format!("fp_lo_k{k:02}.u64"));
        if !hi_path.exists() {
            eprintln!("skip K={k}: dump missing");
            continue;
        }
        let hi_stream = read_u64_stream(&hi_path);
        let lo_stream = read_u64_stream(&lo_path);
        let hi_hist = histogram_top8(&hi_stream);
        let lo_hist = histogram_top8(&lo_stream);
        analyze(&format!("K={k} fp_hi >> 56 (§6.B, radix E1)"), &hi_hist);
        analyze(
            &format!("K={k} fp_lo >> 56 (§6.G, Scheme A partition key)"),
            &lo_hist,
        );
    }

    // §6.F — stationarity: compare K=15 vs K=17 hi histograms via KL-divergence.
    eprintln!("\n== streaming §6.F — distribution stationarity (K=15 vs K=17) ==");
    let hi15 = histogram_top8(&read_u64_stream(&dir.join("fp_hi_k15.u64")));
    let hi17 = histogram_top8(&read_u64_stream(&dir.join("fp_hi_k17.u64")));
    let n15: f64 = hi15.iter().sum::<u64>() as f64;
    let n17: f64 = hi17.iter().sum::<u64>() as f64;

    let mut kl_15_to_17 = 0.0f64;
    let mut kl_17_to_15 = 0.0f64;
    for i in 0..256 {
        let p = hi15[i] as f64 / n15;
        let q = hi17[i] as f64 / n17;
        if p > 0.0 && q > 0.0 {
            kl_15_to_17 += p * (p / q).ln();
            kl_17_to_15 += q * (q / p).ln();
        }
    }
    eprintln!("  KL(K=15 || K=17) = {:.6} nats", kl_15_to_17);
    eprintln!("  KL(K=17 || K=15) = {:.6} nats", kl_17_to_15);
    let kl_max = kl_15_to_17.max(kl_17_to_15);
    if kl_max < 0.01 {
        eprintln!("  VERDICT: PASS (KL < 0.01 → distribution stationary)");
    } else if kl_max < 0.05 {
        eprintln!("  VERDICT: BORDERLINE (KL ∈ [0.01, 0.05])");
    } else {
        eprintln!("  VERDICT: FAIL (KL > 0.05 → resample at each layer or XOR-fold)");
    }
}
