//! GPU kernel benchmarking and profiling via ncu.
//!
//! Automates: wall-clock timing (N runs), ncu profiling (one kernel
//! launch per run), CSV metric extraction, formatted output, and
//! optional baseline comparison.
//!
//! Covers all three kernels — `search`, `pilot`, `frontier` — via
//! the [`KernelKind`] selector. Kernel entry-point names come from
//! [`gpu_search::kernels`] (the single source of truth).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

/// Metrics we extract from the ncu details CSV. Section / metric
/// pairs shared across every kernel — if a kernel's profile omits
/// a metric the table prints `—` rather than failing.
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

/// Which kernel to profile. Each variant maps to a tree-search
/// subcommand, an ncu `--kernel-name`, and a launch-selection rule
/// (skip + count) that picks a single representative launch.
#[derive(Copy, Clone, Debug)]
pub enum KernelKind {
    Search,
    Pilot,
    Frontier,
}

impl KernelKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "search" => Ok(Self::Search),
            "pilot" => Ok(Self::Pilot),
            "frontier" => Ok(Self::Frontier),
            other => Err(format!(
                "unknown kernel '{other}'; expected search | pilot | frontier"
            )),
        }
    }

    fn as_str(&self) -> &'static str {
        match self {
            Self::Search => "search",
            Self::Pilot => "pilot",
            Self::Frontier => "frontier",
        }
    }

    /// ncu `--kernel-name` argument. Always the *binary* arity —
    /// every path in this bench uses binary leaves.
    fn ncu_kernel_name(&self) -> &'static str {
        match self {
            Self::Search => gpu_search::kernels::SEARCH_BINARY,
            Self::Pilot => gpu_search::kernels::PILOT_BINARY,
            Self::Frontier => gpu_search::kernels::FRONTIER_BINARY,
        }
    }

    /// Build the subcommand + args tree-search invokes for this kernel.
    ///
    /// `target` is used by search and frontier; pilot ignores it.
    /// `max_k` controls depth everywhere.
    fn subcommand_args(&self, target: &str, max_k: u32) -> Vec<String> {
        match self {
            Self::Search => vec![
                "search".into(),
                max_k.to_string(),
                target.into(),
                "--base".into(),
                "eml".into(),
                "--gpu".into(),
            ],
            Self::Pilot => vec!["pilot".into(), "--k-list".into(), max_k.to_string()],
            Self::Frontier => vec![
                "frontier".into(),
                target.into(),
                "--max-k".into(),
                max_k.to_string(),
            ],
        }
    }

    /// How many kernel launches occur before the one we want to
    /// profile, so `ncu --launch-skip N --launch-count 1` points at
    /// the "representative" launch.
    ///
    /// * Search — batched kernel, one launch per odd K, so at
    ///   `--max-k K` the K-th launch is index (K-1)/2, skip that-1.
    /// * Pilot — one launch per K value in `--k-list`. We pass a
    ///   single K so skip 0.
    /// * Frontier — one launch per decomposition per k. At `--max-k K`
    ///   total launches = Σ_{k=3,5,…,K} (decomps at k, doubled when
    ///   asymmetric). The last launch (the final decomp at max_k) is
    ///   the one with the most pair-work; that's the interesting one
    ///   to profile.
    fn launch_skip(&self, max_k: u32) -> u32 {
        match self {
            Self::Search => (max_k + 1) / 2 - 1,
            Self::Pilot => 0,
            Self::Frontier => frontier_total_launches(max_k).saturating_sub(1),
        }
    }
}

/// Matches the decomposition enumeration in
/// `launch_frontier.rs::run_frontier_search_with`. Used to derive
/// the `--launch-skip` that lands on the final, largest-pair-count
/// kernel invocation at K = max_k.
fn frontier_total_launches(max_k: u32) -> u32 {
    let mut total = 0u32;
    let mut k = 3u32;
    while k <= max_k {
        let mut a = 1u32;
        while 2 * a + 1 <= k {
            let b = k - a - 1;
            total += 1;
            if a != b {
                total += 1;
            }
            a += 2;
        }
        k += 2;
    }
    total
}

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
#[allow(dead_code)]
pub struct BenchResult {
    pub wall_times_ms: Vec<f64>,
    pub hits: u32,
    pub ncu_report_path: Option<PathBuf>,
    pub metrics: Option<NcuMetrics>,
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

/// Full bench configuration. Stays a plain struct so the CLI
/// can set fields individually without constructing defaults first.
pub struct BenchConfig<'a> {
    pub kernel: KernelKind,
    pub target: &'a str,
    pub max_k: u32,
    pub runs: u32,
    pub profile: bool,
    pub ncu_report: Option<&'a Path>,
    pub baseline_report: Option<&'a Path>,
}

/// Run the benchmark: N wall-clock runs + one ncu profile (if
/// `profile` is set and ncu is on PATH).
pub fn run_bench(cfg: BenchConfig<'_>) -> BenchResult {
    let exe = find_self();
    let kernel_str = cfg.kernel.as_str();
    let base_args = cfg.kernel.subcommand_args(cfg.target, cfg.max_k);

    // --- Wall-clock runs ---
    eprintln!(
        "Running {} wall-clock iteration(s) for {kernel_str} kernel (target={}, max_k={})...",
        cfg.runs, cfg.target, cfg.max_k
    );
    let mut wall_times_ms = Vec::with_capacity(cfg.runs as usize);
    let mut last_hits = 0u32;

    for i in 1..=cfg.runs {
        let start = Instant::now();
        let output = Command::new(&exe)
            .args(&base_args)
            .output()
            .expect("failed to run tree-search subcommand");
        let elapsed = start.elapsed();
        wall_times_ms.push(elapsed.as_secs_f64() * 1000.0);

        // Search reports "Time: ..., Hits: N" on stderr. Pilot and
        // frontier don't have a hits notion; leave last_hits at 0.
        if matches!(cfg.kernel, KernelKind::Search) {
            let stderr = String::from_utf8_lossy(&output.stderr);
            if let Some(hits_str) = stderr
                .lines()
                .rev()
                .find_map(|l| l.strip_prefix("Time: "))
                .and_then(|l| l.split("Hits: ").nth(1))
            {
                last_hits = hits_str.trim().parse().unwrap_or(0);
            }
        }

        let hit_suffix = if matches!(cfg.kernel, KernelKind::Search) {
            format!(", {last_hits} hits")
        } else {
            String::new()
        };
        eprintln!(
            "  run {i}/{}: {:.0}ms{hit_suffix}",
            cfg.runs,
            elapsed.as_secs_f64() * 1000.0
        );
    }

    // --- ncu profile ---
    let (ncu_path, metrics) = if cfg.profile {
        match find_ncu() {
            Some(ncu_exe) => {
                let report_path = cfg.ncu_report.map(|p| p.to_path_buf()).unwrap_or_else(|| {
                    let dir = std::env::temp_dir();
                    dir.join(format!(
                        "eml_bench_{kernel_str}_{}_k{}",
                        cfg.target, cfg.max_k
                    ))
                });

                let kernel_name = cfg.kernel.ncu_kernel_name();
                let launch_skip = cfg.kernel.launch_skip(cfg.max_k);

                eprintln!(
                    "Profiling {kernel_str} kernel '{kernel_name}' \
                     (launch-skip {launch_skip}, ~40s per launch)..."
                );
                let mut ncu_cmd = Command::new(&ncu_exe);
                ncu_cmd.args([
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
                ]);
                ncu_cmd.arg(&report_path);
                ncu_cmd.arg(&exe).args(&base_args);
                let ncu_status = ncu_cmd.status().expect("failed to run ncu");

                if !ncu_status.success() {
                    eprintln!("  ncu failed (exit {}), skipping profile", ncu_status);
                    (None, None)
                } else {
                    let rep_file = if report_path.extension().is_some() {
                        report_path.clone()
                    } else {
                        report_path.with_extension("ncu-rep")
                    };

                    let csv_output = Command::new(&ncu_exe)
                        .args(["--import"])
                        .arg(&rep_file)
                        .args(["--csv", "--page", "details"])
                        .output()
                        .expect("failed to run ncu --csv");
                    let csv_str = String::from_utf8_lossy(&csv_output.stdout);
                    (Some(rep_file), Some(NcuMetrics::parse(&csv_str)))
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
    eprintln!(
        "=== Results: {kernel_str} kernel, target={} K≤{} ===",
        cfg.target, cfg.max_k
    );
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
    eprintln!("Wall clock ({} runs):", cfg.runs);
    eprintln!("  best:   {best:.0}ms");
    eprintln!("  median: {median:.0}ms");
    if matches!(cfg.kernel, KernelKind::Search) {
        eprintln!("  hits:   {last_hits}");
    }
    eprintln!();

    // --- Load baseline for comparison ---
    let baseline_metrics = cfg.baseline_report.and_then(|bp| {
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
            eprintln!("  {:<42} {:>18} {:>18}", "Metric", "Baseline", "Current");
            eprintln!("  {}", "-".repeat(80));
            for &(_, name) in METRICS {
                let base_val = base_m.format_value(name);
                let curr_val = m.format_value(name);
                eprintln!("  {:<42} {:>18} {:>18}", name, base_val, curr_val);
            }
        } else {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Frontier launch-count counter must match the decomposition
    /// logic in launch_frontier.rs. Catches drift between the bench
    /// utility and the production launcher.
    #[test]
    fn frontier_launch_count_matches_enumeration() {
        // Hand-enumerated counts for small K — see commentary on the
        // function itself for the derivation.
        assert_eq!(frontier_total_launches(3), 1);
        assert_eq!(frontier_total_launches(5), 1 + 2);
        assert_eq!(frontier_total_launches(7), 1 + 2 + 3);
        assert_eq!(frontier_total_launches(11), 1 + 2 + 3 + 4 + 5);
        assert_eq!(frontier_total_launches(17), 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8);
    }

    #[test]
    fn kernel_kind_parse_and_name() {
        assert!(matches!(
            KernelKind::parse("search").unwrap(),
            KernelKind::Search
        ));
        assert!(matches!(
            KernelKind::parse("pilot").unwrap(),
            KernelKind::Pilot
        ));
        assert!(matches!(
            KernelKind::parse("frontier").unwrap(),
            KernelKind::Frontier
        ));
        assert!(KernelKind::parse("bogus").is_err());

        // Sanity-check that the ncu kernel names track the gpu_search
        // constants — if the kernels module renames, the bench's name
        // resolution rename in lockstep (and vice versa).
        assert_eq!(
            KernelKind::Search.ncu_kernel_name(),
            gpu_search::kernels::SEARCH_BINARY
        );
        assert_eq!(
            KernelKind::Pilot.ncu_kernel_name(),
            gpu_search::kernels::PILOT_BINARY
        );
        assert_eq!(
            KernelKind::Frontier.ncu_kernel_name(),
            gpu_search::kernels::FRONTIER_BINARY
        );
    }
}
