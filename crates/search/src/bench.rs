//! GPU kernel benchmarking and profiling via ncu.
//!
//! Automates: wall-clock timing (N runs), ncu profiling, CSV metric
//! extraction, formatted output, and optional baseline comparison.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

/// Metrics we extract from the ncu details CSV.
const METRICS: &[(&str, &str)] = &[
    ("GPU Speed Of Light Throughput", "Duration"),
    ("Compute Workload Analysis", "Executed Ipc Active"),
    ("Memory Workload Analysis", "Memory Throughput"),
    ("Memory Workload Analysis", "Mem Busy"),
    ("Memory Workload Analysis", "Max Bandwidth"),
    ("Memory Workload Analysis", "L1/TEX Hit Rate"),
    ("Memory Workload Analysis", "L2 Hit Rate"),
    (
        "Warp State Statistics",
        "Warp Cycles Per Issued Instruction",
    ),
    ("Warp State Statistics", "Avg. Active Threads Per Warp"),
    (
        "Warp State Statistics",
        "Avg. Not Predicated Off Threads Per Warp",
    ),
    ("Launch Statistics", "Registers Per Thread"),
    ("Occupancy", "Theoretical Occupancy"),
    ("Occupancy", "Achieved Occupancy"),
];

/// A parsed set of ncu metrics.
#[derive(Default)]
pub struct NcuMetrics {
    pub values: HashMap<String, (String, String)>, // metric_name -> (value, unit)
}

impl NcuMetrics {
    /// Parse ncu --csv --page details output.
    fn parse(csv_output: &str) -> Self {
        let mut values = HashMap::new();
        let mut rdr = csv::ReaderBuilder::new()
            .flexible(true)
            .from_reader(csv_output.as_bytes());
        let headers = match rdr.headers() {
            Ok(h) => h.clone(),
            Err(_) => return Self::default(),
        };

        let section_col = headers.iter().position(|h| h == "Section Name");
        let name_col = headers.iter().position(|h| h == "Metric Name");
        let unit_col = headers.iter().position(|h| h == "Metric Unit");
        let value_col = headers.iter().position(|h| h == "Metric Value");

        let (section_col, name_col, unit_col, value_col) =
            match (section_col, name_col, unit_col, value_col) {
                (Some(s), Some(n), Some(u), Some(v)) => (s, n, u, v),
                _ => return Self::default(),
            };

        for result in rdr.records() {
            let record = match result {
                Ok(r) => r,
                Err(_) => continue,
            };
            let section = record.get(section_col).unwrap_or("");
            let name = record.get(name_col).unwrap_or("");
            let unit = record.get(unit_col).unwrap_or("");
            let value = record.get(value_col).unwrap_or("");

            if name.is_empty() || value.is_empty() {
                continue;
            }

            for &(want_section, want_name) in METRICS {
                if section == want_section && name == want_name {
                    values.insert(want_name.to_string(), (value.to_string(), unit.to_string()));
                }
            }
        }
        Self { values }
    }

    fn get(&self, name: &str) -> Option<&(String, String)> {
        self.values.get(name)
    }

    fn format_value(&self, name: &str) -> String {
        match self.get(name) {
            Some((val, unit)) if unit.is_empty() => val.clone(),
            Some((val, unit)) => format!("{val} {unit}"),
            None => "—".to_string(),
        }
    }
}

/// Result of a full benchmark run.
pub struct BenchResult {
    pub wall_times_ms: Vec<f64>,
    pub hits: u32,
    pub ncu_report_path: Option<PathBuf>,
    pub metrics: Option<NcuMetrics>,
}

impl BenchResult {
    pub fn best_wall_ms(&self) -> f64 {
        self.wall_times_ms
            .iter()
            .copied()
            .reduce(f64::min)
            .unwrap_or(0.0)
    }

    pub fn median_wall_ms(&self) -> f64 {
        let mut sorted = self.wall_times_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if sorted.is_empty() {
            return 0.0;
        }
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 0 {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        } else {
            sorted[mid]
        }
    }
}

fn find_self() -> PathBuf {
    std::env::current_exe().expect("cannot determine own executable path")
}

fn find_ncu() -> Option<PathBuf> {
    // Try `ncu` on PATH first.
    if Command::new("ncu").arg("--version").output().is_ok() {
        return Some(PathBuf::from("ncu"));
    }
    // Try nsight-compute-specific names.
    for name in &["nsight-compute", "nsight_compute"] {
        if Command::new(name).arg("--version").output().is_ok() {
            return Some(PathBuf::from(name));
        }
    }
    None
}

/// Run the benchmark: N wall-clock runs + one ncu profile.
pub fn run_bench(
    target: &str,
    max_k: u32,
    runs: u32,
    profile: bool,
    ncu_report: Option<&Path>,
    baseline_report: Option<&Path>,
) -> BenchResult {
    let exe = find_self();
    let k_str = max_k.to_string();

    // --- Wall-clock runs ---
    eprintln!("Running {runs} wall-clock iterations...");
    let mut wall_times_ms = Vec::with_capacity(runs as usize);
    let mut last_hits = 0u32;

    for i in 1..=runs {
        let start = Instant::now();
        let output = Command::new(&exe)
            .args(["search", &k_str, target, "--base", "eml", "--gpu"])
            .output()
            .expect("failed to run search");
        let elapsed = start.elapsed();
        wall_times_ms.push(elapsed.as_secs_f64() * 1000.0);

        // Parse hits from stderr (format: "Time: ..., Hits: N")
        let stderr = String::from_utf8_lossy(&output.stderr);
        if let Some(hits_str) = stderr
            .lines()
            .rev()
            .find_map(|l| l.strip_prefix("Time: "))
            .and_then(|l| l.split("Hits: ").nth(1))
        {
            last_hits = hits_str.trim().parse().unwrap_or(0);
        }

        eprintln!(
            "  run {i}/{runs}: {:.0}ms, {last_hits} hits",
            elapsed.as_secs_f64() * 1000.0
        );
    }

    // --- ncu profile ---
    let (ncu_path, metrics) = if profile {
        match find_ncu() {
            Some(ncu_exe) => {
                let report_path = ncu_report.map(|p| p.to_path_buf()).unwrap_or_else(|| {
                    let dir = std::env::temp_dir();
                    dir.join(format!("eml_bench_{target}_k{max_k}"))
                });

                // Determine kernel name and launch skip.
                let kernel_name = "search_kernel_rewrite_binary_batched";
                let launch_skip = (max_k + 1) / 2 - 1; // K=1,3,5,...,max_k → skip (n-1)

                eprintln!("Profiling with ncu (this takes ~40s)...");
                let ncu_status = Command::new(&ncu_exe)
                    .args([
                        "--target-processes",
                        "application-only",
                        "--kernel-name-base",
                        "function",
                        "--kernel-name",
                        kernel_name,
                        "--launch-skip",
                        &launch_skip.to_string(),
                        "--launch-count",
                        "1",
                        "--set",
                        "full",
                        "-f",
                        "-o",
                    ])
                    .arg(&report_path)
                    .arg(&exe)
                    .args(["search", &k_str, target, "--base", "eml", "--gpu"])
                    .status()
                    .expect("failed to run ncu");

                if !ncu_status.success() {
                    eprintln!("  ncu failed (exit {}), skipping profile", ncu_status);
                    (None, None)
                } else {
                    let rep_file = if report_path.extension().is_some() {
                        report_path.clone()
                    } else {
                        report_path.with_extension("ncu-rep")
                    };

                    // Extract CSV
                    let csv_output = Command::new(&ncu_exe)
                        .args(["--import"])
                        .arg(&rep_file)
                        .args(["--csv", "--page", "details"])
                        .output()
                        .expect("failed to run ncu --csv");

                    let csv_str = String::from_utf8_lossy(&csv_output.stdout);
                    let metrics = NcuMetrics::parse(&csv_str);
                    (Some(rep_file), Some(metrics))
                }
            }
            None => {
                eprintln!("  ncu not found on PATH, skipping profile");
                (None, None)
            }
        }
    } else {
        (None, None)
    };

    // --- Print results ---
    eprintln!();
    eprintln!("=== Results: {target} K≤{max_k} ===");
    eprintln!();

    let best = wall_times_ms
        .iter()
        .copied()
        .reduce(f64::min)
        .unwrap_or(0.0);
    let median = {
        let mut s = wall_times_ms.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if s.len() % 2 == 0 && s.len() >= 2 {
            (s[s.len() / 2 - 1] + s[s.len() / 2]) / 2.0
        } else if !s.is_empty() {
            s[s.len() / 2]
        } else {
            0.0
        }
    };
    eprintln!("Wall clock ({runs} runs):");
    eprintln!("  best:   {best:.0}ms");
    eprintln!("  median: {median:.0}ms");
    eprintln!("  hits:   {last_hits}");
    eprintln!();

    // --- Load baseline for comparison ---
    let baseline_metrics = baseline_report.and_then(|bp| {
        let ncu_exe = find_ncu()?;
        let csv_output = Command::new(&ncu_exe)
            .args(["--import"])
            .arg(bp)
            .args(["--csv", "--page", "details"])
            .output()
            .ok()?;
        let csv_str = String::from_utf8_lossy(&csv_output.stdout);
        Some(NcuMetrics::parse(&csv_str))
    });

    if let Some(ref m) = metrics {
        eprintln!("ncu kernel profile:");

        if let Some(ref base_m) = baseline_metrics {
            // Comparison table.
            eprintln!("  {:<42} {:>18} {:>18}", "Metric", "Baseline", "Current");
            eprintln!("  {}", "-".repeat(80));
            for &(_, name) in METRICS {
                let base_val = base_m.format_value(name);
                let curr_val = m.format_value(name);
                eprintln!("  {:<42} {:>18} {:>18}", name, base_val, curr_val);
            }
        } else {
            // Single-column table.
            eprintln!("  {:<42} {:>18} {:>8}", "Metric", "Value", "Unit");
            eprintln!("  {}", "-".repeat(70));
            for &(_, name) in METRICS {
                match m.get(name) {
                    Some((val, unit)) => {
                        eprintln!("  {:<42} {:>18} {:>8}", name, val, unit);
                    }
                    None => {
                        eprintln!("  {:<42} {:>18}", name, "—");
                    }
                }
            }
        }
        eprintln!();

        if let Some(ref path) = ncu_path {
            eprintln!("Report saved: {}", path.display());
        }
    }

    BenchResult {
        wall_times_ms,
        hits: last_hits,
        ncu_report_path: ncu_path,
        metrics,
    }
}
