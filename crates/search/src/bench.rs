//! GPU kernel benchmarking and profiling via ncu.
//!
//! Automates: wall-clock timing (N runs), ncu profiling (one kernel
//! launch per run), CSV metric extraction, formatted output, and
//! optional baseline comparison.
//!
//! Covers three kernels by default — `search`, `pilot`, `frontier`
//! — via the [`KernelKind`] selector, and both GPU-backed bases via
//! [`BenchBase`]. Kernel entry-point names come from
//! [`gpu_search::kernels`] (the single source of truth).
//!
//! With `--features scheme-a` a fourth kernel — `frontier-scheme-a`
//! — becomes available; it's the 64-bit single-channel fingerprint
//! frontier kernel (see `docs/research/smaller_fingerprints.md` §2A).
//! The bench subcommand can profile that kernel and — when passed
//! a 128-bit baseline `.ncu-rep` via `--baseline` — emit the
//! §7 Exp 3 diff table (registers, local memory, output bandwidth,
//! tensor/issue activity) and a mechanistic classification of the
//! outcome.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use crate::basis::SearchBasis;
use crate::targets;
use expr_dag::LeafPolicy;

fn leaf_policy_arg(policy: LeafPolicy) -> &'static str {
    match policy {
        LeafPolicy::Minimal => "minimal",
        LeafPolicy::FullExtendedReal => "full",
    }
}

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

/// Raw ncu metric names needed for the §7 Experiment 3 diagnostic
/// (`docs/research/smaller_fingerprints.md` lines 1959-1971). These
/// are "raw" counters that don't appear in the per-section CSV
/// export — they're pulled via a second `ncu --import --metrics`
/// invocation. Names may drift between CUDA toolkit versions; when
/// a name is stale ncu silently omits it, so the downstream
/// diff table prints `—` for any missing entry rather than panic.
///
/// Keep this list aligned with the brief's Steps §3. When adding
/// or renaming a metric here, update `classify_scheme_a_outcome`
/// as well (some classification rules index specific names).
const SCHEME_A_RAW_METRICS: &[&str] = &[
    "launch__registers_per_thread",
    "launch__local_memory_per_thread_bytes",
    "smsp__inst_executed_op_ldl.sum",
    "smsp__inst_executed_op_stl.sum",
    "smsp__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "smsp__issue_active.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_access_type_st_global.sum.pct_of_peak_sustained_elapsed",
    "lts__t_bytes_op_write.sum.per_second",
];

/// Which function basis to route through the profiled tree-search
/// subcommand. Kept independent of [`KernelKind`] so adding a new
/// theory requires one arity/name entry plus kernel mappings, not a
/// separate copy of the whole bench harness.
pub type BenchBase = SearchBasis;

/// Which kernel to profile. Each variant maps to a tree-search
/// subcommand, an ncu `--kernel-name`, and a launch-selection rule
/// (skip + count) that picks a single representative launch.
///
/// `FrontierSchemeA` is gated on `--features scheme-a` because the
/// Scheme A kernel's `extern "C"` entry-point name is only compiled
/// into the PTX when that feature is active (see `build.rs`). With
/// the feature off, referring to the Scheme A name at all would
/// leave the `bench` subcommand advertising a kernel the binary
/// cannot invoke; feature-gating the variant avoids that UX pitfall.
///
/// NOTE: there is no `PilotSchemeA` variant because Scheme A changes only
/// the frontier fingerprint width. Pilot profiling uses the normal
/// basis-specific pilot kernel.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum KernelKind {
    Search,
    Pilot,
    Frontier,
    /// Scheme A 64-bit-fingerprint frontier kernel. Only available
    /// when `gpu-search` is built with `--features scheme-a`.
    #[cfg(feature = "scheme-a")]
    FrontierSchemeA,
}

impl KernelKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "search" => Ok(Self::Search),
            "pilot" => Ok(Self::Pilot),
            "frontier" => Ok(Self::Frontier),
            #[cfg(feature = "scheme-a")]
            "frontier-scheme-a" => Ok(Self::FrontierSchemeA),
            other => {
                #[cfg(feature = "scheme-a")]
                let expected = "search | pilot | frontier | frontier-scheme-a";
                #[cfg(not(feature = "scheme-a"))]
                let expected = "search | pilot | frontier";
                Err(format!("unknown kernel '{other}'; expected {expected}"))
            }
        }
    }

    fn as_str(&self) -> &'static str {
        match self {
            Self::Search => "search",
            Self::Pilot => "pilot",
            Self::Frontier => "frontier",
            #[cfg(feature = "scheme-a")]
            Self::FrontierSchemeA => "frontier-scheme-a",
        }
    }

    fn requires_target_vars(self) -> bool {
        matches!(self, Self::Search | Self::Pilot)
    }

    /// ncu `--kernel-name` argument. For search and pilot this must track
    /// the target-variable specialization the subcommand launches.
    fn ncu_kernel_name(
        &self,
        base: BenchBase,
        target_vars: Option<usize>,
        leaf_policy: LeafPolicy,
    ) -> Result<&'static str, String> {
        if self.requires_target_vars() && target_vars.is_none() {
            return Err(format!(
                "{} bench requires resolved target_vars",
                self.as_str()
            ));
        }

        let name = match self {
            Self::Search => gpu_search::kernel_manifest::kernel_name(
                gpu_search::kernel_manifest::AotKernelWorkload::Search,
                base.as_str(),
                target_vars.expect("checked above"),
                leaf_policy,
            ),
            Self::Pilot => gpu_search::kernel_manifest::kernel_name(
                gpu_search::kernel_manifest::AotKernelWorkload::Pilot,
                base.as_str(),
                target_vars.expect("checked above"),
                leaf_policy,
            ),
            Self::Frontier => gpu_search::kernel_manifest::frontier_kernel_name(base.as_str()),
            #[cfg(feature = "scheme-a")]
            Self::FrontierSchemeA => {
                gpu_search::kernel_manifest::frontier_fp64_kernel_name(base.as_str())
            }
        };

        name.ok_or_else(|| {
            if let Some(vars) = target_vars {
                format!(
                    "{} bench has no GPU kernel for base '{}' with target_vars={vars}",
                    self.as_str(),
                    base.as_str()
                )
            } else {
                format!(
                    "{} bench has no GPU kernel for base '{}'",
                    self.as_str(),
                    base.as_str()
                )
            }
        })
    }

    /// Build the subcommand + args tree-search invokes for this kernel.
    ///
    /// `target` is used by search and frontier; pilot ignores it.
    /// `max_k` controls depth everywhere.
    ///
    /// The `FrontierSchemeA` variant shares the `frontier` subcommand
    /// but passes `--driver scheme-a` explicitly. The two paths produce
    /// identical launch-count structure so `launch_skip` can stay shared
    /// with [`Self::Frontier`].
    fn subcommand_args(
        &self,
        base: BenchBase,
        target: &str,
        max_k: u32,
        target_vars: Option<usize>,
        leaf_policy: LeafPolicy,
    ) -> Result<Vec<String>, String> {
        self.launch_skip(base, max_k, target_vars, leaf_policy)?;
        let base_name = base.as_str();
        Ok(match self {
            Self::Search => vec![
                "search".into(),
                max_k.to_string(),
                target.into(),
                "--base".into(),
                base_name.into(),
                "--gpu".into(),
                "--leaf-policy".into(),
                leaf_policy_arg(leaf_policy).into(),
            ],
            Self::Pilot => vec![
                "pilot".into(),
                "--base".into(),
                base_name.into(),
                "--k-list".into(),
                max_k.to_string(),
                "--target-vars".into(),
                target_vars
                    .ok_or_else(|| "pilot bench requires resolved target_vars".to_string())?
                    .to_string(),
                "--leaf-policy".into(),
                leaf_policy_arg(leaf_policy).into(),
            ],
            Self::Frontier => vec![
                "frontier".into(),
                target.into(),
                "--max-k".into(),
                max_k.to_string(),
                "--base".into(),
                base_name.into(),
            ],
            #[cfg(feature = "scheme-a")]
            Self::FrontierSchemeA => vec![
                "frontier".into(),
                target.into(),
                "--max-k".into(),
                max_k.to_string(),
                "--base".into(),
                base_name.into(),
                "--driver".into(),
                "scheme-a".into(),
            ],
        })
    }

    /// How many kernel launches occur before the one we want to
    /// profile, so `ncu --launch-skip N --launch-count 1` points at
    /// the "representative" launch.
    ///
    /// * Search — batched kernel, one launch per valid K, so at
    ///   `--max-k K` the representative launch is the last valid K
    ///   not exceeding max_k.
    /// * Pilot — one launch per K value in `--k-list`. We pass a
    ///   single K so skip 0.
    /// * Frontier — one launch per ordered decomposition per valid K.
    ///   The last launch is the one with the deepest layer and is the
    ///   representative launch to profile.
    /// * FrontierSchemeA — identical decomposition structure to
    ///   `Frontier`; the only difference is fingerprint width.
    fn launch_skip(
        &self,
        base: BenchBase,
        max_k: u32,
        target_vars: Option<usize>,
        leaf_policy: LeafPolicy,
    ) -> Result<u32, String> {
        self.ncu_kernel_name(base, target_vars, leaf_policy)?;
        match self {
            Self::Search => {
                if max_k == 0 {
                    Err("search bench requires --max-k >= 1".into())
                } else {
                    Ok((max_k - 1) / base.arity())
                }
            }
            Self::Pilot => {
                if base.valid_k(max_k) {
                    Ok(0)
                } else {
                    Err(format!(
                        "pilot bench K={max_k} is invalid for base '{}' (arity {}); \
                         valid K satisfy K = {}*n + 1",
                        base.as_str(),
                        base.arity(),
                        base.arity(),
                    ))
                }
            }
            Self::Frontier => frontier_total_launches(max_k, base.arity())
                .and_then(|n| frontier_launch_skip_from_total(base, max_k, n)),
            #[cfg(feature = "scheme-a")]
            Self::FrontierSchemeA => frontier_total_launches(max_k, base.arity())
                .and_then(|n| frontier_launch_skip_from_total(base, max_k, n)),
        }
    }

    /// True for kernels that want the §7 Exp 3 diagnostic output —
    /// currently just the Scheme A frontier variant. Separated from
    /// `as_str` so callers don't have to match on the enum twice.
    #[cfg(feature = "scheme-a")]
    fn wants_scheme_a_diagnostics(&self) -> bool {
        matches!(self, Self::FrontierSchemeA)
    }
    #[cfg(not(feature = "scheme-a"))]
    #[allow(dead_code)]
    fn wants_scheme_a_diagnostics(&self) -> bool {
        false
    }
}

/// Matches the ordered decomposition enumeration in
/// `launch_frontier.rs::frontier_decompositions_for_arity`. Used to
/// derive the `--launch-skip` that lands on the final frontier kernel
/// invocation not exceeding `max_k`.
fn frontier_total_launches(max_k: u32, arity: u32) -> Result<u32, String> {
    if arity < 2 {
        return Err(format!(
            "bench frontier launch counter requires arity >= 2, got {arity}"
        ));
    }

    let mut total = 0u32;
    let mut k = arity + 1;
    while k <= max_k {
        total += frontier_decomposition_count(k, arity);
        k += arity;
    }
    Ok(total)
}

fn frontier_decomposition_count(k: u32, arity: u32) -> u32 {
    fn count(slot: u32, arity: u32, remaining: u32, acc: &mut u32) {
        if slot == arity {
            if remaining >= 1 && (remaining - 1) % arity == 0 {
                *acc += 1;
            }
            return;
        }

        let slots_left_after_this = arity - slot;
        let min_rest = slots_left_after_this.saturating_sub(1);
        let mut size = 1u32;
        while size + min_rest <= remaining {
            count(slot + 1, arity, remaining - size, acc);
            size += arity;
        }
    }

    if k <= arity || (k - 1) % arity != 0 {
        return 0;
    }
    let mut total = 0;
    count(1, arity, k - 1, &mut total);
    total
}

fn frontier_launch_skip_from_total(base: BenchBase, max_k: u32, total: u32) -> Result<u32, String> {
    let first_join_k = base.arity() + 1;
    if max_k < first_join_k || !base.valid_k(max_k) {
        return Err(format!(
            "frontier bench K={max_k} is invalid for base '{}' (arity {}); \
             valid frontier K values are >= {first_join_k} and satisfy K = {}*n + 1",
            base.as_str(),
            base.arity(),
            base.arity(),
        ));
    }
    if total == 0 {
        Err(format!(
            "frontier bench needs at least one join launch for base '{}' (arity {}); \
             use --max-k >= {}",
            base.as_str(),
            base.arity(),
            base.arity() + 1,
        ))
    } else {
        Ok(total - 1)
    }
}

fn resolve_bench_target_vars(
    kernel: KernelKind,
    target: &str,
    requested: Option<usize>,
) -> Result<Option<usize>, String> {
    match kernel {
        KernelKind::Search => {
            let expected = targets::get_target(target)
                .map_err(|e| format!("search bench target resolution failed: {e}"))?
                .target_vars;
            if let Some(vars) = requested {
                if vars != expected {
                    return Err(format!(
                        "search target '{target}' expects target_vars={expected}, got {vars}"
                    ));
                }
            }
            Ok(Some(expected))
        }
        KernelKind::Pilot => Ok(Some(requested.unwrap_or(2))),
        KernelKind::Frontier => Ok(None),
        #[cfg(feature = "scheme-a")]
        KernelKind::FrontierSchemeA => Ok(None),
    }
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

/// Raw-metrics payload: flat metric-name → (value_str, unit_str)
/// map produced by `ncu --import <rep> --metrics <csv-list> --csv`.
/// Unlike [`NcuMetrics`] (which filters a section×name allowlist) this
/// preserves every value ncu emitted, so the diff table can probe
/// the §7 Exp 3 counters individually without forcing them through
/// the section parser's schema.
#[derive(Default, Debug, Clone)]
pub struct RawNcuMetrics {
    /// metric_name -> (value_string, unit_string). Value is kept as a
    /// string because some counters ship as percentages ("12.3%"),
    /// some as unit-suffixed numbers ("640 byte"), and some as bare
    /// floats. Parsing to f64 happens on-demand via
    /// [`parse_numeric_value`].
    pub values: HashMap<String, (String, String)>,
}

impl RawNcuMetrics {
    /// Parse the raw-metrics CSV produced by
    /// `ncu --import ... --metrics <list> --csv`. The header row names
    /// the column containing each metric by its raw name (e.g.
    /// `"launch__registers_per_thread"`). A second "unit" row follows
    /// header in some ncu versions — tolerant parsing ignores it.
    ///
    /// Missing metrics are omitted silently; callers are expected to
    /// treat "not present" as "ncu couldn't collect this counter on
    /// this toolkit version" and print `—` rather than fail.
    fn parse(csv_output: &str, wanted: &[&str]) -> Self {
        let mut values: HashMap<String, (String, String)> = HashMap::new();
        let mut rdr = csv::ReaderBuilder::new()
            .flexible(true)
            .from_reader(csv_output.as_bytes());
        let headers = match rdr.headers() {
            Ok(h) => h.clone(),
            Err(_) => return Self::default(),
        };

        // Column resolution: ncu's raw-metrics CSV has per-metric
        // columns whose headers are the metric names themselves. We
        // record the column index of every wanted metric, falling
        // back to a substring match on the header to tolerate minor
        // name drift (e.g. trailing unit suffixes).
        let mut wanted_cols: Vec<(String, usize)> = Vec::new();
        for name in wanted {
            if let Some(idx) = headers.iter().position(|h| h == *name) {
                wanted_cols.push(((*name).to_string(), idx));
                continue;
            }
            if let Some(idx) = headers
                .iter()
                .position(|h| h.starts_with(name) || h.contains(name))
            {
                wanted_cols.push(((*name).to_string(), idx));
            }
        }

        // Some ncu versions emit a "unit row" immediately after the
        // header (holding the unit string for each metric). Track the
        // first emitted row so we can capture units; subsequent rows
        // carry values.
        let mut units: HashMap<String, String> = HashMap::new();
        let mut captured_units = false;
        for result in rdr.records() {
            let record = match result {
                Ok(r) => r,
                Err(_) => continue,
            };
            if !captured_units {
                // Heuristic: if none of the wanted columns parse as a
                // number on this row, treat it as the unit row.
                let mut any_numeric = false;
                for (_, idx) in &wanted_cols {
                    let v = record.get(*idx).unwrap_or("");
                    if parse_numeric_value(v).is_some() {
                        any_numeric = true;
                        break;
                    }
                }
                if !any_numeric {
                    for (name, idx) in &wanted_cols {
                        let u = record.get(*idx).unwrap_or("").trim();
                        if !u.is_empty() {
                            units.insert(name.clone(), u.to_string());
                        }
                    }
                    captured_units = true;
                    continue;
                }
                captured_units = true; // first row is a value row; no unit row emitted
            }
            for (name, idx) in &wanted_cols {
                if values.contains_key(name) {
                    continue;
                }
                let v = record.get(*idx).unwrap_or("").trim();
                if v.is_empty() || v == "n/a" {
                    continue;
                }
                let unit = units.get(name).cloned().unwrap_or_default();
                values.insert(name.clone(), (v.to_string(), unit));
            }
        }
        Self { values }
    }

    pub fn get(&self, name: &str) -> Option<&(String, String)> {
        self.values.get(name)
    }

    /// Format a metric value in "N unit" form (or just "N" when the
    /// unit is empty). Missing metrics render as an em-dash so the
    /// diff table lines up.
    pub fn format(&self, name: &str) -> String {
        match self.get(name) {
            Some((val, unit)) if unit.is_empty() => val.clone(),
            Some((val, unit)) => format!("{val} {unit}"),
            None => "—".to_string(),
        }
    }

    /// Extract the numeric value of a metric as f64, applying the
    /// same unit-stripping heuristics as [`parse_numeric_value`].
    /// Returns `None` when the metric is missing or unparseable.
    pub fn numeric(&self, name: &str) -> Option<f64> {
        self.get(name)
            .and_then(|(v, _)| parse_numeric_value(v.as_str()))
    }
}

/// Pull a flat list of raw metrics from an ncu report by post-hoc
/// import. Avoids a second collection pass (`ncu --metrics` at
/// profile time would double kernel launch time) at the cost of one
/// extra `--csv` call per report. Tolerant of missing metrics.
///
/// Caveat: raw metric names change between CUDA toolkit versions.
/// Verify with `ncu --query-metrics | grep <name>` before adding new
/// entries to [`SCHEME_A_RAW_METRICS`]. Metrics this call can't find
/// are omitted from the returned map rather than raised as errors.
pub fn extract_raw_metrics(ncu_exe: &Path, report: &Path, names: &[&str]) -> Option<RawNcuMetrics> {
    if names.is_empty() {
        return Some(RawNcuMetrics::default());
    }
    let metrics_arg = names.join(",");
    let out = Command::new(ncu_exe)
        .args(["--import"])
        .arg(report)
        .args(["--metrics", metrics_arg.as_str(), "--csv", "--page", "raw"])
        .output()
        .ok()?;
    let csv_str = String::from_utf8_lossy(&out.stdout);
    Some(RawNcuMetrics::parse(&csv_str, names))
}

/// Strip trailing unit/percentage suffixes and parse the leading
/// numeric portion of an ncu CSV cell. Tolerates thousands-separator
/// commas ("1,234,567"), percentage signs ("12.3%"), and trailing
/// unit tokens ("640 byte", "38 register/thread").
///
/// Scans left-to-right taking the longest valid numeric prefix;
/// "192 byte" → 192.0 because scanning stops at the first whitespace.
/// "7.2e8" → 7.2e8 because 'e' between two digits is accepted as
/// scientific notation. A trailing '%' is stripped before scanning
/// so "12.3%" → 12.3.
fn parse_numeric_value(s: &str) -> Option<f64> {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed == "n/a" {
        return None;
    }
    let without_pct = trimmed.trim_end_matches('%').trim();

    // Walk the bytes left-to-right; keep chars that can legally
    // appear in a floating-point literal after prior context. 'e'
    // and '-' / '+' are only valid in the respective positions
    // (after the mantissa, or as the very first char). This greedy
    // scan stops at the first byte that is neither a digit, nor a
    // single '.', nor a valid exponent continuation, nor a thousands
    // separator ','. Anything after that (including " byte",
    // " register/thread", etc.) is dropped.
    let bytes = without_pct.as_bytes();
    let mut seen_dot = false;
    let mut seen_e = false;
    let mut end = 0usize;
    for (i, &c) in bytes.iter().enumerate() {
        let keep = if c.is_ascii_digit() {
            true
        } else if c == b',' {
            // Thousands separator — allowed anywhere mid-mantissa.
            !seen_e
        } else if c == b'.' {
            if seen_dot || seen_e {
                false
            } else {
                seen_dot = true;
                true
            }
        } else if c == b'-' || c == b'+' {
            // Sign only at the start, or directly after an 'e'/'E'.
            i == 0 || matches!(bytes.get(i - 1), Some(b'e') | Some(b'E'))
        } else if c == b'e' || c == b'E' {
            // 'e' is only a scientific-notation marker when preceded
            // by a digit. Otherwise it's the start of a unit token
            // like "byte"; stop scanning.
            if seen_e {
                false
            } else if i > 0 && bytes[i - 1].is_ascii_digit() {
                seen_e = true;
                true
            } else {
                false
            }
        } else {
            false
        };
        if !keep {
            break;
        }
        end = i + 1;
    }
    if end == 0 {
        return None;
    }
    let numeric_part = &without_pct[..end];
    let cleaned: String = numeric_part.chars().filter(|c| *c != ',').collect();
    cleaned.parse::<f64>().ok()
}

/// Outcome classification per §7 Exp 3 lines 1983-2007. The
/// classifier is purely advisory — it names the dominant mechanism
/// observed in the metric diff; it is not a correctness gate. When
/// metrics are missing the classifier falls back to the weakest
/// verdict it can substantiate.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SchemeAOutcome {
    /// (A) Register-pressure-dominated: regs drop ≥ 20%, occupancy
    /// rises toward peak, duration recovers ≥ 50%.
    RegisterPressureDominated,
    /// (B) Local-memory-dominated: local-mem-per-thread drops
    /// ≥ 1 KiB, local-load count drops comparably, duration recovers.
    LocalMemoryDominated,
    /// (C) Both (A) and (B) fire together.
    Both,
    /// (D) Output-bandwidth-dominated: L2 write bandwidth drops
    /// ≥ 20% and duration tracks it.
    OutputBandwidthDominated,
    /// (E) None of the above substantiated; Scheme A still lands on
    /// dedup-throughput grounds per §7 Exp 3 note on outcome (E).
    NoRecovery,
    /// Insufficient metric data to classify. Not one of §7 Exp 3's
    /// advertised outcomes; emitted when a critical metric (e.g.
    /// duration) is missing from either the baseline or the current
    /// profile. Separated from `NoRecovery` so the caller can
    /// distinguish "measured no effect" from "couldn't measure".
    Unclassifiable,
}

impl SchemeAOutcome {
    pub fn label(&self) -> &'static str {
        match self {
            Self::RegisterPressureDominated => "(A) register-pressure-dominated",
            Self::LocalMemoryDominated => "(B) local-memory-dominated",
            Self::Both => "(C) register+local-memory both contribute",
            Self::OutputBandwidthDominated => "(D) output-bandwidth-dominated",
            Self::NoRecovery => "(E) no recovery — Scheme A lands on dedup-throughput alone",
            Self::Unclassifiable => "(unclassifiable — missing baseline or profile metrics)",
        }
    }
}

/// Compute the §7 Exp 3 mechanism classification given baseline and
/// current metric payloads (both are the merged details+raw views).
///
/// Inputs:
/// - `dur_base_ns`, `dur_cur_ns` — kernel duration, same units.
/// - `regs_base`, `regs_cur` — registers per thread.
/// - `lmem_base_bytes`, `lmem_cur_bytes` — per-thread local memory
///   bytes (`launch__local_memory_per_thread_bytes`).
/// - `ldl_base`, `ldl_cur` — `smsp__inst_executed_op_ldl.sum`.
/// - `occ_base_pct`, `occ_cur_pct` — achieved occupancy (0-100).
/// - `write_bw_base`, `write_bw_cur` — `lts__t_bytes_op_write.sum.per_second`.
///
/// Missing metrics are treated as "neutral" — they neither confirm
/// nor deny the corresponding rule. The classifier is deliberately
/// simple; the brief's classification is coarse (A/B/C/D/E) and
/// finer-grained analysis is meant for the commit message, not the
/// automated verdict.
#[allow(clippy::too_many_arguments)]
pub fn classify_scheme_a_outcome(
    dur_base_ns: Option<f64>,
    dur_cur_ns: Option<f64>,
    regs_base: Option<f64>,
    regs_cur: Option<f64>,
    lmem_base_bytes: Option<f64>,
    lmem_cur_bytes: Option<f64>,
    ldl_base: Option<f64>,
    ldl_cur: Option<f64>,
    occ_base_pct: Option<f64>,
    occ_cur_pct: Option<f64>,
    write_bw_base: Option<f64>,
    write_bw_cur: Option<f64>,
) -> SchemeAOutcome {
    let dur_delta_pct = match (dur_base_ns, dur_cur_ns) {
        (Some(b), Some(c)) if b > 0.0 => Some((c - b) / b * 100.0),
        _ => None,
    };
    // Duration "recovery" in the brief is measured against the
    // baseline slowdown. We model §7 Exp 3's "recovers ≥ 50%" as
    // "duration is at most 50% above the 128-bit baseline" — a proxy
    // that avoids needing a pre-128-bit reference. The brief itself
    // names the 91 ms / 28% recovery thresholds per kernel, but
    // those are kernel-specific; at this layer we stick to a
    // tolerant proxy that flags "the kernel got faster / recovered".
    let dur_recovered = dur_delta_pct.map(|d| d <= 0.0).unwrap_or(false);

    let regs_drop_pct = match (regs_base, regs_cur) {
        (Some(b), Some(c)) if b > 0.0 => Some((b - c) / b * 100.0),
        _ => None,
    };
    let occ_rose = match (occ_base_pct, occ_cur_pct) {
        (Some(b), Some(c)) => c > b,
        _ => false,
    };
    let a_fires = regs_drop_pct.map(|p| p >= 20.0).unwrap_or(false)
        && dur_recovered
        && (occ_rose || occ_cur_pct.is_none());

    let lmem_drop_bytes = match (lmem_base_bytes, lmem_cur_bytes) {
        (Some(b), Some(c)) => Some(b - c),
        _ => None,
    };
    let ldl_drop_pct = match (ldl_base, ldl_cur) {
        (Some(b), Some(c)) if b > 0.0 => Some((b - c) / b * 100.0),
        _ => None,
    };
    // 1 KiB = 1024. Exp 3 says "drops by ~1 KiB", so treat ≥ 512 B
    // as the lower bound for "B fires" — enough to distinguish
    // from compiler noise while tolerating kernels that don't
    // recover the full 1 KiB.
    let b_fires = lmem_drop_bytes.map(|d| d >= 512.0).unwrap_or(false)
        && ldl_drop_pct.map(|p| p >= 10.0).unwrap_or(false)
        && dur_recovered;

    let write_bw_drop_pct = match (write_bw_base, write_bw_cur) {
        (Some(b), Some(c)) if b > 0.0 => Some((b - c) / b * 100.0),
        _ => None,
    };
    let d_fires = write_bw_drop_pct.map(|p| p >= 20.0).unwrap_or(false) && dur_recovered;

    // Classification precedence matches the brief: C > A / B > D > E.
    // If we can't compute a duration delta at all, we emit
    // Unclassifiable so the operator knows this isn't a measured
    // "no effect".
    if dur_base_ns.is_none() || dur_cur_ns.is_none() {
        return SchemeAOutcome::Unclassifiable;
    }
    if a_fires && b_fires {
        return SchemeAOutcome::Both;
    }
    if a_fires {
        return SchemeAOutcome::RegisterPressureDominated;
    }
    if b_fires {
        return SchemeAOutcome::LocalMemoryDominated;
    }
    if d_fires {
        return SchemeAOutcome::OutputBandwidthDominated;
    }
    SchemeAOutcome::NoRecovery
}

/// Result of a full benchmark run.
#[allow(dead_code)]
pub struct BenchResult {
    pub wall_times_ms: Vec<f64>,
    pub hits: u32,
    pub ncu_report_path: Option<PathBuf>,
    pub metrics: Option<NcuMetrics>,
    /// Raw-metric payload for the §7 Exp 3 diagnostic, populated
    /// only when `cfg.kernel.wants_scheme_a_diagnostics()` is true.
    pub raw_metrics: Option<RawNcuMetrics>,
    /// §7 Exp 3 mechanistic classification, set only when a baseline
    /// was supplied and both profiles produced parseable metrics.
    pub scheme_a_outcome: Option<SchemeAOutcome>,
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
    pub base: BenchBase,
    pub kernel: KernelKind,
    pub target: &'a str,
    pub target_vars: Option<usize>,
    pub leaf_policy: LeafPolicy,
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
    let base_str = cfg.base.as_str();
    let target_vars = resolve_bench_target_vars(cfg.kernel, cfg.target, cfg.target_vars)
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        });
    let base_args = cfg
        .kernel
        .subcommand_args(
            cfg.base,
            cfg.target,
            cfg.max_k,
            target_vars,
            cfg.leaf_policy,
        )
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2);
        });

    // --- Wall-clock runs ---
    eprintln!(
        "Running {} wall-clock iteration(s) for {base_str} {kernel_str} kernel \
         (target={}, leaf_policy={}, max_k={})...",
        cfg.runs,
        cfg.target,
        leaf_policy_arg(cfg.leaf_policy),
        cfg.max_k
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
        if !output.status.success() {
            eprintln!(
                "tree-search subcommand failed during bench run {i}/{} (status {})",
                cfg.runs, output.status
            );
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            if !stdout.trim().is_empty() {
                eprintln!("stdout:\n{stdout}");
            }
            if !stderr.trim().is_empty() {
                eprintln!("stderr:\n{stderr}");
            }
            std::process::exit(output.status.code().unwrap_or(1));
        }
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
                        "{base_str}_bench_{kernel_str}_{}_{}_k{}",
                        leaf_policy_arg(cfg.leaf_policy),
                        cfg.target,
                        cfg.max_k
                    ))
                });

                let kernel_name = cfg
                    .kernel
                    .ncu_kernel_name(cfg.base, target_vars, cfg.leaf_policy)
                    .unwrap_or_else(|e| {
                        eprintln!("{e}");
                        std::process::exit(2);
                    });
                let launch_skip = cfg
                    .kernel
                    .launch_skip(cfg.base, cfg.max_k, target_vars, cfg.leaf_policy)
                    .unwrap_or_else(|e| {
                        eprintln!("{e}");
                        std::process::exit(2);
                    });

                eprintln!(
                    "Profiling {base_str} {kernel_str} kernel '{kernel_name}' \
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
        "=== Results: {base_str} {kernel_str} kernel, target={} K≤{} ===",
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

    // --- Scheme A diagnostic (§7 Exp 3) ---
    // Pull the raw counter set from the current profile, and if a
    // baseline was supplied, do the same for it and emit the diff
    // + mechanistic classification.
    let (raw_metrics, scheme_a_outcome) =
        emit_scheme_a_diagnostics(&cfg, ncu_path.as_deref(), cfg.baseline_report);

    BenchResult {
        wall_times_ms,
        hits: last_hits,
        ncu_report_path: ncu_path,
        metrics,
        raw_metrics,
        scheme_a_outcome,
    }
}

/// Emit the §7 Exp 3 diagnostic block (raw-metric table + mechanism
/// classification) when the configured kernel is a Scheme A variant.
/// No-op for non-Scheme-A kernels.
///
/// Kept as a free function so the main `run_bench` body stays
/// linear; returns the populated diagnostic fields so the caller
/// can plumb them into the [`BenchResult`].
fn emit_scheme_a_diagnostics(
    cfg: &BenchConfig<'_>,
    current_report: Option<&Path>,
    baseline_report: Option<&Path>,
) -> (Option<RawNcuMetrics>, Option<SchemeAOutcome>) {
    if !cfg.kernel.wants_scheme_a_diagnostics() {
        return (None, None);
    }
    let Some(ncu_exe) = find_ncu() else {
        eprintln!("(ncu not found; skipping §7 Exp 3 raw-metric extraction)");
        return (None, None);
    };
    let current_raw =
        current_report.and_then(|p| extract_raw_metrics(&ncu_exe, p, SCHEME_A_RAW_METRICS));
    let baseline_raw =
        baseline_report.and_then(|p| extract_raw_metrics(&ncu_exe, p, SCHEME_A_RAW_METRICS));

    eprintln!("== §7 Exp 3 metrics (Scheme A vs baseline) ==");
    if current_raw.is_none() {
        eprintln!("(ncu raw-metric extraction failed; ensure report exists)");
    }
    // Column widths: metric (62) + baseline (14) + current (14) +
    // delta (14). Total ~104, aligned with the above table's width.
    eprintln!(
        "  {:<62} {:>14} {:>14} {:>16}",
        "Metric", "Baseline", "Scheme A", "Delta"
    );
    eprintln!("  {}", "-".repeat(110));
    for name in SCHEME_A_RAW_METRICS {
        let base_str = baseline_raw
            .as_ref()
            .map(|r| r.format(name))
            .unwrap_or_else(|| "—".to_string());
        let curr_str = current_raw
            .as_ref()
            .map(|r| r.format(name))
            .unwrap_or_else(|| "—".to_string());
        let delta_str = match (
            baseline_raw.as_ref().and_then(|r| r.numeric(name)),
            current_raw.as_ref().and_then(|r| r.numeric(name)),
        ) {
            (Some(b), Some(c)) if b.abs() > 0.0 => {
                let delta = c - b;
                let pct = delta / b * 100.0;
                format!("{delta:+.3e} ({pct:+.1}%)")
            }
            (Some(b), Some(c)) => {
                let delta = c - b;
                format!("{delta:+.3e}")
            }
            _ => "—".to_string(),
        };
        eprintln!(
            "  {:<62} {:>14} {:>14} {:>16}",
            name, base_str, curr_str, delta_str
        );
    }
    eprintln!();

    // Mechanism classification — only meaningful when we have both
    // baseline and current raw-metric payloads plus duration from
    // the standard details parse.
    let outcome = if let (Some(cur), Some(base)) = (&current_raw, &baseline_raw) {
        // Duration and achieved occupancy come from the details
        // page (NcuMetrics) rather than the raw page; re-import
        // each report here rather than threading the earlier parses
        // through so emit_scheme_a_diagnostics stays self-contained.
        let cur_details = current_report.and_then(|p| reparse_details(&ncu_exe, p));
        let base_details = baseline_report.and_then(|p| reparse_details(&ncu_exe, p));
        let dur_cur = cur_details
            .as_ref()
            .and_then(|m| parse_numeric_value(&m.format_value("Duration")));
        let dur_base = base_details
            .as_ref()
            .and_then(|m| parse_numeric_value(&m.format_value("Duration")));
        let occ_cur = cur_details
            .as_ref()
            .and_then(|m| parse_numeric_value(&m.format_value("Achieved Occupancy")));
        let occ_base = base_details
            .as_ref()
            .and_then(|m| parse_numeric_value(&m.format_value("Achieved Occupancy")));

        let verdict = classify_scheme_a_outcome(
            dur_base,
            dur_cur,
            base.numeric("launch__registers_per_thread"),
            cur.numeric("launch__registers_per_thread"),
            base.numeric("launch__local_memory_per_thread_bytes"),
            cur.numeric("launch__local_memory_per_thread_bytes"),
            base.numeric("smsp__inst_executed_op_ldl.sum"),
            cur.numeric("smsp__inst_executed_op_ldl.sum"),
            occ_base,
            occ_cur,
            base.numeric("lts__t_bytes_op_write.sum.per_second"),
            cur.numeric("lts__t_bytes_op_write.sum.per_second"),
        );
        eprintln!("Outcome classification: {}", verdict.label());
        Some(verdict)
    } else {
        eprintln!(
            "Outcome classification: (unavailable — run with --baseline \
             <128-bit frontier .ncu-rep> to enable the §7 Exp 3 diff)"
        );
        None
    };
    eprintln!();

    (current_raw, outcome)
}

/// Re-parse the details page of an ncu report. Helper for
/// [`emit_scheme_a_diagnostics`] — kept as a standalone function so
/// the single-responsibility factoring survives future changes to
/// the CLI arg ordering in `ncu --import`.
fn reparse_details(ncu_exe: &Path, report: &Path) -> Option<NcuMetrics> {
    let csv_output = Command::new(ncu_exe)
        .args(["--import"])
        .arg(report)
        .args(["--csv", "--page", "details"])
        .output()
        .ok()?;
    let csv_str = String::from_utf8_lossy(&csv_output.stdout);
    Some(NcuMetrics::parse(&csv_str))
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
        assert_eq!(frontier_total_launches(3, 2).unwrap(), 1);
        assert_eq!(frontier_total_launches(5, 2).unwrap(), 1 + 2);
        assert_eq!(frontier_total_launches(7, 2).unwrap(), 1 + 2 + 3);
        assert_eq!(frontier_total_launches(11, 2).unwrap(), 1 + 2 + 3 + 4 + 5);
        assert_eq!(
            frontier_total_launches(17, 2).unwrap(),
            1 + 2 + 3 + 4 + 5 + 6 + 7 + 8
        );

        // TT uses ordered ternary decompositions with K = 3*n + 1.
        assert_eq!(frontier_total_launches(4, 3).unwrap(), 1);
        assert_eq!(frontier_total_launches(7, 3).unwrap(), 1 + 3);
        assert_eq!(frontier_total_launches(10, 3).unwrap(), 1 + 3 + 6);
        assert_eq!(frontier_total_launches(13, 3).unwrap(), 1 + 3 + 6 + 10);

        // Generic arity support counts every valid frontier K <= max_k.
        assert_eq!(frontier_total_launches(5, 4).unwrap(), 1);
        assert_eq!(frontier_total_launches(7, 4).unwrap(), 1);
        assert!(frontier_total_launches(7, 1).is_err());
    }

    #[test]
    fn bench_base_parse_and_k_shape() {
        assert_eq!(BenchBase::parse("eml").unwrap(), BenchBase::Eml);
        assert_eq!(BenchBase::parse("tt").unwrap(), BenchBase::Tt);
        assert!(BenchBase::parse("bogus").is_err());
        assert!(BenchBase::Eml.valid_k(17));
        assert!(BenchBase::Tt.valid_k(13));
        assert!(!BenchBase::Tt.valid_k(17));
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
            KernelKind::Search
                .ncu_kernel_name(BenchBase::Eml, Some(1), LeafPolicy::Minimal)
                .unwrap(),
            gpu_search::kernels::EML_SEARCH_MINIMAL_VARS1
        );
        assert_eq!(
            KernelKind::Search
                .ncu_kernel_name(BenchBase::Eml, Some(2), LeafPolicy::Minimal)
                .unwrap(),
            gpu_search::kernels::EML_SEARCH_MINIMAL_VARS2
        );
        assert_eq!(
            KernelKind::Pilot
                .ncu_kernel_name(BenchBase::Eml, Some(2), LeafPolicy::Minimal)
                .unwrap(),
            gpu_search::kernels::EML_PILOT_MINIMAL_VARS2
        );
        assert_eq!(
            KernelKind::Search
                .ncu_kernel_name(BenchBase::Eml, Some(2), LeafPolicy::FullExtendedReal)
                .unwrap(),
            gpu_search::kernels::EML_SEARCH_FULL_VARS2
        );
        assert_eq!(
            KernelKind::Frontier
                .ncu_kernel_name(BenchBase::Eml, None, LeafPolicy::Minimal)
                .unwrap(),
            gpu_search::kernels::EML_FRONTIER_ARITY2
        );
        assert_eq!(
            KernelKind::Search
                .ncu_kernel_name(BenchBase::Tt, Some(2), LeafPolicy::Minimal)
                .unwrap(),
            gpu_search::kernels::TT_SEARCH_MINIMAL_VARS2
        );
        assert_eq!(
            KernelKind::Pilot
                .ncu_kernel_name(BenchBase::Tt, Some(3), LeafPolicy::Minimal)
                .unwrap(),
            gpu_search::kernels::TT_PILOT_MINIMAL_VARS3
        );
        assert_eq!(
            KernelKind::Frontier
                .ncu_kernel_name(BenchBase::Tt, None, LeafPolicy::Minimal)
                .unwrap(),
            gpu_search::kernels::TT_FRONTIER_ARITY3
        );
        assert_eq!(
            KernelKind::Search
                .launch_skip(BenchBase::Eml, 17, Some(2), LeafPolicy::Minimal)
                .unwrap(),
            8
        );
        assert_eq!(
            KernelKind::Search
                .launch_skip(BenchBase::Tt, 13, Some(2), LeafPolicy::Minimal)
                .unwrap(),
            4
        );
        assert_eq!(
            KernelKind::Search
                .launch_skip(BenchBase::Tt, 14, Some(2), LeafPolicy::Minimal)
                .unwrap(),
            4
        );
        assert!(
            KernelKind::Pilot
                .launch_skip(BenchBase::Tt, 14, Some(2), LeafPolicy::Minimal)
                .is_err()
        );
        assert_eq!(
            KernelKind::Search
                .subcommand_args(BenchBase::Tt, "mul", 13, Some(2), LeafPolicy::Minimal)
                .unwrap(),
            vec![
                "search",
                "13",
                "mul",
                "--base",
                "tt",
                "--gpu",
                "--leaf-policy",
                "minimal"
            ]
        );
        assert_eq!(
            KernelKind::Pilot
                .subcommand_args(
                    BenchBase::Tt,
                    "mul",
                    13,
                    Some(3),
                    LeafPolicy::FullExtendedReal
                )
                .unwrap(),
            vec![
                "pilot",
                "--base",
                "tt",
                "--k-list",
                "13",
                "--target-vars",
                "3",
                "--leaf-policy",
                "full"
            ]
        );
        assert_eq!(
            KernelKind::Frontier
                .subcommand_args(BenchBase::Tt, "mul", 13, None, LeafPolicy::Minimal)
                .unwrap(),
            vec!["frontier", "mul", "--max-k", "13", "--base", "tt"]
        );
        assert!(
            KernelKind::Frontier
                .launch_skip(BenchBase::Tt, 14, None, LeafPolicy::Minimal)
                .is_err()
        );
        assert_eq!(
            resolve_bench_target_vars(KernelKind::Search, "exp", None).unwrap(),
            Some(1)
        );
        assert_eq!(
            resolve_bench_target_vars(KernelKind::Search, "mul", Some(2)).unwrap(),
            Some(2)
        );
        assert!(resolve_bench_target_vars(KernelKind::Search, "exp", Some(2)).is_err());
        assert_eq!(
            resolve_bench_target_vars(KernelKind::Pilot, "mul", None).unwrap(),
            Some(2)
        );
    }

    #[test]
    fn generated_aot_kernel_manifest_routes_search_and_pilot() {
        for spec in gpu_search::kernel_manifest::all_kernel_specializations() {
            let base = BenchBase::parse(spec.base_name).unwrap();
            let kind = match spec.workload {
                gpu_search::kernel_manifest::AotKernelWorkload::Search => KernelKind::Search,
                gpu_search::kernel_manifest::AotKernelWorkload::Pilot => KernelKind::Pilot,
            };
            assert_eq!(
                kind.ncu_kernel_name(base, Some(spec.target_vars), spec.leaf_policy)
                    .unwrap(),
                spec.kernel_name
            );
        }
    }

    #[cfg(feature = "scheme-a")]
    #[test]
    fn kernel_kind_frontier_scheme_a_parse_and_name() {
        // Feature-gated: verify the Scheme A frontier variant parses,
        // maps to the right gpu_search constant, and produces the same
        // launch-skip as the default frontier kernel, while adding the
        // explicit scheme-a driver flag for the frontier subcommand.
        let k = KernelKind::parse("frontier-scheme-a").unwrap();
        assert!(matches!(k, KernelKind::FrontierSchemeA));
        assert_eq!(
            k.ncu_kernel_name(BenchBase::Eml, None, LeafPolicy::Minimal)
                .unwrap(),
            gpu_search::kernels::EML_FRONTIER_ARITY2_FP64
        );
        assert_eq!(
            k.ncu_kernel_name(BenchBase::Tt, None, LeafPolicy::Minimal)
                .unwrap(),
            gpu_search::kernels::TT_FRONTIER_ARITY3_FP64
        );
        assert_eq!(k.as_str(), "frontier-scheme-a");
        // launch_skip mirrors the 128-bit frontier.
        assert_eq!(
            k.launch_skip(BenchBase::Eml, 17, None, LeafPolicy::Minimal),
            KernelKind::Frontier.launch_skip(BenchBase::Eml, 17, None, LeafPolicy::Minimal),
            "Scheme A frontier must track the default frontier's \
             launch-enumeration so a single --launch-skip derivation \
             hits the final decomposition"
        );
        let args = k
            .subcommand_args(BenchBase::Eml, "mul", 17, None, LeafPolicy::Minimal)
            .unwrap();
        assert_eq!(
            args,
            [
                "frontier", "mul", "--max-k", "17", "--base", "eml", "--driver", "scheme-a"
            ]
        );
        assert!(k.wants_scheme_a_diagnostics());
        assert!(!KernelKind::Frontier.wants_scheme_a_diagnostics());
    }

    #[test]
    fn parse_numeric_value_tolerates_units_and_commas() {
        // Every value format ncu emits that our diff table needs to
        // parse. Drift in ncu's CSV formatting should fail here first.
        assert_eq!(parse_numeric_value("38"), Some(38.0));
        assert_eq!(parse_numeric_value("192 byte"), Some(192.0));
        assert_eq!(parse_numeric_value("1,234,567"), Some(1_234_567.0));
        assert_eq!(parse_numeric_value("12.3%"), Some(12.3));
        assert_eq!(parse_numeric_value("7.2e8"), Some(7.2e8));
        assert_eq!(parse_numeric_value(" 2.5 ms "), Some(2.5));
        assert_eq!(parse_numeric_value("n/a"), None);
        assert_eq!(parse_numeric_value(""), None);
    }

    #[test]
    fn classify_scheme_a_register_pressure_dominated() {
        // Mimic the §7 Exp 3 outcome (A) signature: registers 38 → 28
        // (~26% drop), occupancy 82 → 95, duration recovers.
        let v = classify_scheme_a_outcome(
            Some(100.0),  // dur_base_ns
            Some(60.0),   // dur_cur_ns (40% faster)
            Some(38.0),   // regs_base
            Some(28.0),   // regs_cur (~26% drop)
            Some(640.0),  // lmem_base
            Some(640.0),  // lmem_cur — unchanged
            Some(1.0e9),  // ldl_base
            Some(1.0e9),  // ldl_cur — unchanged
            Some(82.0),   // occ_base
            Some(95.0),   // occ_cur (rose)
            Some(5.0e11), // bw_base
            Some(5.0e11), // bw_cur — unchanged
        );
        assert_eq!(v, SchemeAOutcome::RegisterPressureDominated);
    }

    #[test]
    fn classify_scheme_a_local_memory_dominated() {
        // Outcome (B): lmem drops ≥ 1 KiB, ldl drops comparably,
        // registers stay flat, duration recovers.
        let v = classify_scheme_a_outcome(
            Some(100.0), // dur_base
            Some(55.0),  // dur_cur
            Some(38.0),
            Some(37.0), // regs: only 2.6% drop — A does NOT fire
            Some(2048.0),
            Some(1024.0), // lmem: -1024 B (1 KiB)
            Some(1.0e9),
            Some(4.0e8), // ldl: -60%
            Some(82.0),
            Some(82.0),
            Some(5.0e11),
            Some(5.0e11),
        );
        assert_eq!(v, SchemeAOutcome::LocalMemoryDominated);
    }

    #[test]
    fn classify_scheme_a_output_bandwidth_dominated() {
        // Outcome (D): write bandwidth drops ≥ 20%, nothing else
        // moves meaningfully, duration recovers.
        let v = classify_scheme_a_outcome(
            Some(100.0),
            Some(70.0),
            Some(38.0),
            Some(38.0),
            Some(640.0),
            Some(640.0),
            Some(1.0e9),
            Some(1.0e9),
            Some(82.0),
            Some(82.0),
            Some(5.0e11),
            Some(3.0e11), // 40% drop
        );
        assert_eq!(v, SchemeAOutcome::OutputBandwidthDominated);
    }

    #[test]
    fn classify_scheme_a_no_recovery() {
        // Outcome (E): none of the rules fire; duration didn't recover.
        let v = classify_scheme_a_outcome(
            Some(100.0),
            Some(115.0), // slower
            Some(38.0),
            Some(37.0),
            Some(640.0),
            Some(632.0),
            Some(1.0e9),
            Some(9.9e8),
            Some(82.0),
            Some(80.0),
            Some(5.0e11),
            Some(4.9e11),
        );
        assert_eq!(v, SchemeAOutcome::NoRecovery);
    }

    #[test]
    fn classify_scheme_a_unclassifiable_without_duration() {
        let v = classify_scheme_a_outcome(
            None,
            None,
            Some(38.0),
            Some(28.0),
            Some(640.0),
            Some(640.0),
            Some(1.0e9),
            Some(1.0e9),
            Some(82.0),
            Some(95.0),
            Some(5.0e11),
            Some(5.0e11),
        );
        assert_eq!(v, SchemeAOutcome::Unclassifiable);
    }
}
