//! K-minimal tree search and benchmark generation.

use clap::{Parser, Subcommand};
use expr_dag::kernel_syntax::KernelBasis;
use expr_dag::{Base, LeafPolicy};
#[cfg(feature = "gpu")]
use tree_search::basis::SearchBasis;
use tree_search::{generate, targets};

#[cfg(feature = "gpu")]
use tree_search::bench;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn resolve_base(name: &str) -> Box<dyn Base> {
    tree_search::basis::resolve_base(name).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    })
}

#[cfg(feature = "gpu")]
fn resolve_basis(name: &str) -> SearchBasis {
    SearchBasis::parse(name).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    })
}

fn parse_leaf_policy(name: &str) -> LeafPolicy {
    match name {
        "minimal" => LeafPolicy::Minimal,
        "full" | "full-extended-real" => LeafPolicy::FullExtendedReal,
        _ => {
            eprintln!("Unknown leaf policy: {name}. Available: minimal, full");
            std::process::exit(1);
        }
    }
}

#[cfg(feature = "gpu")]
fn supported_gpu_targets() -> String {
    gpu_search::gpu_search_rewrite_supported_targets().join(", ")
}

#[cfg(feature = "gpu")]
fn gpu_target_vars_or_exit(target: &str) -> usize {
    gpu_search::gpu_search_rewrite_target_vars(target).unwrap_or_else(|| {
        eprintln!(
            "unknown target '{target}'; supported: {}",
            supported_gpu_targets()
        );
        std::process::exit(1);
    })
}

fn selected_kernel_bases_or_exit(name: &str) -> Vec<KernelBasis> {
    if name == "all" {
        return KernelBasis::ALL.to_vec();
    }
    match KernelBasis::parse_name(name) {
        Ok(basis) => vec![basis],
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}

fn join_usize(values: &[usize]) -> String {
    values
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("|")
}

fn join_str(values: &[&str]) -> String {
    values.join("|")
}

fn csv_cell(value: &str) -> String {
    if value.contains([',', '"', '\n']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

fn recommended_profile_k(basis: KernelBasis) -> u32 {
    match basis {
        KernelBasis::Eml => 17,
        KernelBasis::Tt => 13,
    }
}

fn print_basis_registry(bases: &[KernelBasis]) {
    println!(
        "name,sexp_tag,arity,max_vars,search_target_vars,pilot_target_vars,default_ops,default_leaves,kernel_rules,c_template"
    );
    for &basis in bases {
        println!(
            "{},{},{},{},{},{},{},{},{},{}",
            csv_cell(basis.as_str()),
            csv_cell(basis.sexp_tag()),
            basis.arity(),
            basis.max_vars(),
            csv_cell(&join_usize(basis.search_kernel_target_vars())),
            csv_cell(&join_usize(basis.pilot_kernel_target_vars())),
            csv_cell(&join_str(basis.default_basis_ops())),
            csv_cell(&join_str(basis.default_basis_leaves())),
            csv_cell(basis.kernel_rule_rel()),
            csv_cell(basis.c_template()),
        );
    }
}

fn print_basis_benchmark_commands(bases: &[KernelBasis]) {
    println!("# Build exact-arch AOT CUDA images and the benchmark CLI");
    println!("nix develop .#cuda --command cargo build --release -p tree-search --features gpu");
    println!();
    println!("# Then run wall-clock + NCU profiles. Add --baseline <old.ncu-rep> to compare.");
    for &basis in bases {
        let k = recommended_profile_k(basis);
        println!();
        println!(
            "# basis={} arity={} max_vars={}",
            basis.as_str(),
            basis.arity(),
            basis.max_vars()
        );
        println!(
            "target/release/tree-search bench mul --base {} --kernel search --max-k {k} --runs 3",
            basis.as_str()
        );
        for &target_vars in basis.pilot_kernel_target_vars() {
            println!(
                "target/release/tree-search bench mul --base {} --kernel pilot --target-vars {target_vars} --max-k {k} --runs 3",
                basis.as_str()
            );
        }
        println!(
            "target/release/tree-search bench mul --base {} --kernel frontier --max-k {k} --runs 3",
            basis.as_str()
        );
    }
    println!();
    println!("# CPU hot-path instruction counts");
    println!(
        "nix develop --command bash -lc 'PATH=\"$HOME/.cargo/bin:$PATH\" cargo bench -p tree-search'"
    );
}

#[cfg(feature = "gpu")]
fn print_frontier_levels(per_level_sizes: &[(u32, u64)]) {
    println!("k,new_forms");
    let mut cumulative = 0u64;
    for (k, size) in per_level_sizes {
        cumulative += *size;
        println!("{k},{size}");
        eprintln!("  R_{k} = {size}   cumulative = {cumulative}");
    }
}

#[cfg(feature = "gpu")]
fn print_frontier_totals(total_pairs: u64, total_overflow: u64) {
    eprintln!("Total pairs: {total_pairs}");
    eprintln!("Total overflow: {total_overflow}");
}

#[cfg(feature = "gpu")]
fn print_frontier_target_status(
    target: &str,
    max_k: u32,
    target_k: Option<u32>,
    target_witness: Option<&[u8]>,
) {
    match target_k {
        Some(k) => {
            let witness_bytes = target_witness.map_or(0, <[u8]>::len);
            eprintln!("Target '{target}' first reached at K={k} ({witness_bytes}-byte witness)");
        }
        None => eprintln!("Target '{target}' NOT reached within K={max_k}"),
    }
}

#[cfg(feature = "gpu")]
fn print_frontier_elapsed(start: std::time::Instant) {
    eprintln!("Wall clock: {:?}", start.elapsed());
}

#[derive(Parser)]
#[command(
    name = "tree-search",
    about = "K-minimal tree search for Sheffer-complete bases"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Search for K-minimal trees.
    Search {
        /// Maximum K value to search
        #[arg(default_value = "15")]
        max_k: u32,
        /// Target function
        #[arg(default_value = "add")]
        target: String,
        /// Base function
        #[arg(long, default_value = "eml")]
        base: String,
        /// Output: csv or c
        #[arg(long, default_value = "csv")]
        output: String,
        /// Use GPU term-rewriting kernel (requires --features gpu)
        #[arg(long)]
        gpu: bool,
        /// Leaf alphabet: minimal (`One, Vars..., NegInf`) or full
        /// (`NegInf, Zero, One, PosInf, Vars...`). GPU search currently
        /// supports only `minimal`.
        #[arg(long, default_value = "minimal")]
        leaf_policy: String,
        /// Print per-rule firing counts from device stderr. Requires
        /// the gpu-search crate built with --features rule-tracing;
        /// otherwise prints a hint and runs search normally.
        #[arg(long)]
        trace_rules: bool,
    },
    /// Benchmark GPU kernel: wall-clock timing + ncu profiling.
    Bench {
        /// Which kernel to profile: search | pilot | frontier.
        /// Each routes to the matching tree-search subcommand and
        /// ncu --kernel-name. When built with `--features scheme-a`
        /// the `frontier-scheme-a` kernel becomes available; pair it
        /// with `--baseline <128-bit frontier .ncu-rep>` to get the
        /// §7 Exp 3 metric-diff table and mechanistic classification
        /// (see docs/research/smaller_fingerprints.md §7 Exp 3).
        #[arg(long, default_value = "search")]
        kernel: String,
        /// Base function to profile: eml | tt.
        #[arg(long, default_value = "eml")]
        base: String,
        /// Target function (used by search and frontier; ignored by pilot).
        #[arg(default_value = "mul")]
        target: String,
        /// Target-variable specialization to profile.
        ///
        /// Search derives this from the named target and rejects conflicts.
        /// Pilot defaults to 2; pass 1 or 3 to profile those AOT kernels.
        #[arg(long)]
        target_vars: Option<usize>,
        /// Maximum K value. For pilot, this is the single K to profile.
        #[arg(long, default_value = "17")]
        max_k: u32,
        /// Number of wall-clock runs
        #[arg(long, default_value = "3")]
        runs: u32,
        /// Skip ncu profiling (wall-clock only)
        #[arg(long)]
        no_profile: bool,
        /// Path for ncu report output
        #[arg(long)]
        report: Option<String>,
        /// Baseline ncu report for comparison
        #[arg(long)]
        baseline: Option<String>,
    },
    /// Inspect checked-in basis specs and the generated benchmark workflow.
    Basis {
        /// Basis to inspect, or `all`.
        #[arg(long, default_value = "all")]
        base: String,
        /// Print reproducible build/profile commands instead of the CSV registry.
        #[arg(long)]
        commands: bool,
    },
    /// Numerical equivalence audit: find canonical forms the kernel
    /// treats as distinct but which evaluate to the same function.
    /// Each such pair is a "missed equivalence" — a place where the
    /// current rewrite theory is incomplete. Reports per-layer
    /// compression potential and concrete structural examples.
    EquivAudit {
        /// Base function. EML and TT use generated kernel-rule oracles.
        #[arg(long, default_value = "eml")]
        base: String,
        /// Maximum K to audit.
        #[arg(long, default_value = "11")]
        max_k: u32,
        /// How many example merged classes to print per layer.
        #[arg(long, default_value = "5")]
        show_examples: usize,
        /// Maximum |R_k| per layer. Layers exceeding this are
        /// skipped (and the skip is reported). Default 10000 is
        /// conservative: larger layers pile concurrent egglog
        /// saturations into host RAM and have OOM'd this box
        /// before. Raise if you have tens of GB of RAM to spare.
        //
        // Hardcoded rather than referencing `gpu_search::DEFAULT_AUDIT_SIZE_LIMIT`
        // so this variant compiles when the `gpu` feature is off
        // (clap evaluates `default_value_t` even though the match
        // arm that consumes it is `#[cfg]`-gated). The equiv-audit
        // command still exits with "requires --features gpu" in
        // that configuration. If the library constant is ever
        // retuned, update this literal in lockstep — a debug
        // assertion in the gpu-feature path could enforce it.
        #[arg(long, default_value_t = 10_000)]
        max_audit_size: u32,
        /// Concurrent egglog saturations per layer. `0` uses the
        /// default (min of num_cpus and 4). Raise for machines with
        /// more RAM; each concurrent saturation can reach hundreds
        /// of MB on a complex K=11+ tree.
        #[arg(long, default_value = "0")]
        audit_threads: usize,
        /// Also run a faithful-only pass and report which additional
        /// merges require `kernel-approximate` rules. This is exact but
        /// roughly doubles host egglog work for audited layers.
        #[arg(long)]
        tiers: bool,
    },
    /// Reduce one S-expression using either the generated kernel-rule
    /// oracle for the selected base, or explicit custom rule files.
    Reduce {
        /// Base function.
        #[arg(long, default_value = "eml")]
        base: String,
        /// Cost model for custom --rules mode. Ignored by the
        /// generated kernel-rule oracle.
        #[arg(long, default_value = "uniform")]
        cost: String,
        /// Custom rule files to load. If omitted, reductions use the
        /// generated kernel-rule oracle for the selected base.
        #[arg(long, num_args = 1..)]
        rules: Vec<String>,
        /// S-expression to reduce. Reads stdin if omitted.
        #[arg(short, long)]
        expr: Option<String>,
    },
    /// Frontier DP search: size-layered bottom-up enumeration over
    /// canonical forms. Computes R_k for k ∈ [1, max_k] and reports
    /// the first K at which the target fingerprint appears.
    Frontier {
        /// Target function. Must have a known CPU-computable fingerprint
        /// (see `gpu_search::target_fingerprint` /
        /// `gpu_search::tt_target_fingerprint`).
        #[arg(default_value = "mul")]
        target: String,
        /// Base function.
        #[arg(long, default_value = "eml")]
        base: String,
        /// Maximum K value.
        #[arg(long, default_value = "17")]
        max_k: u32,
        /// Frontier driver: `memory` (default, in-memory sort+dedup)
        /// or `ext` (Candidate-Ext Graefe external sort, requires
        /// `--features candidate-ext`). See
        /// `docs/research/radix_partitioning.md` §10 E6 for the
        /// comparison rationale and
        /// `crates/gpu-search/src/candidate_ext/` for the driver
        /// implementation.
        #[arg(long, default_value = "memory")]
        driver: String,
    },
    /// Pilot: estimate |R(K)| — the count of distinct canonical forms
    /// reachable at total node count K. Decides whether a
    /// size-layered frontier DP is tractable vs. requires a relational
    /// GDlog-style back-end.
    Pilot {
        /// Base function.
        #[arg(long, default_value = "eml")]
        base: String,
        /// K values to run (comma-separated). For arity m, valid K satisfy K = m*n + 1.
        #[arg(long, default_value = "3,5,7,9,11,13,15")]
        k_list: String,
        /// Treat leaves as the one-variable alphabet.
        ///
        /// Deprecated alias for `--target-vars 1`.
        #[arg(long = "vars1-leaves", alias = "unary-leaves")]
        vars1_leaves: bool,
        /// Number of target variables in the leaf alphabet.
        ///
        /// Defaults to 2 for historical pilot runs; TT also supports 3.
        #[arg(long)]
        target_vars: Option<usize>,
    },
    /// Generate reductions.csv and bench_c files for a base.
    Generate {
        /// Base function
        #[arg(long, default_value = "eml")]
        base: String,
        /// Cost model: uniform, cpu, gpu_f64, gpu_f32_fast
        #[arg(long, default_value = "uniform")]
        cost: String,
        /// Custom rule files to load. If omitted, reductions use the
        /// generated kernel-rule oracle for the selected base. Passing
        /// files opts into the legacy/custom `assemble_preamble` path
        /// and the files' vocabulary.
        #[arg(long, num_args = 1..)]
        rules: Vec<String>,
        /// Output directory for bench_c files
        #[arg(long)]
        bench_dir: String,
        /// Output path for reductions.csv
        #[arg(long)]
        reductions: String,
        /// Targets to generate (comma-separated, or "all")
        #[arg(long, default_value = "all")]
        targets: String,
        /// Max K per target
        #[arg(long, default_value = "15")]
        max_k: u32,
        /// Use GPU for search (requires --features gpu)
        #[arg(long)]
        gpu: bool,
        /// Leaf alphabet: minimal (`One, Vars..., NegInf`) or full
        /// (`NegInf, Zero, One, PosInf, Vars...`). GPU search currently
        /// supports only `minimal`.
        #[arg(long, default_value = "minimal")]
        leaf_policy: String,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Search {
            max_k,
            target,
            base,
            output,
            gpu,
            leaf_policy,
            trace_rules,
        } => {
            if trace_rules {
                eprintln!(
                    "# --trace-rules: CUDA device printf routes to stdout when the\n\
                     # gpu-search crate is built with --features rule-tracing. Pipe\n\
                     # stdout through `gpu_search::rule_tracing::parse_rule_firings`\n\
                     # for aggregation.\n\
                     # Example shell pipeline:\n\
                     #   tree-search search {max_k} {target} --base {base} --gpu > trace.log\n\
                     #   grep 'rule fired:' trace.log | sort | uniq -c | sort -rn\n\
                     # Rebuild with rule-tracing:\n\
                     #   cargo build --release -p tree-search --features rule-tracing"
                );
            }
            let base_obj = resolve_base(&base);
            let target_def = targets::get_target(&target).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            generate::cmd_search(
                base_obj.as_ref(),
                &target_def,
                max_k,
                &output,
                &target,
                gpu,
                parse_leaf_policy(&leaf_policy),
            );
        }
        Commands::Bench {
            kernel,
            base,
            target,
            target_vars,
            max_k,
            runs,
            no_profile,
            report,
            baseline,
        } => {
            #[cfg(not(feature = "gpu"))]
            {
                let _ = (
                    kernel,
                    base,
                    target,
                    target_vars,
                    max_k,
                    runs,
                    no_profile,
                    report,
                    baseline,
                );
                eprintln!("bench requires --features gpu");
                std::process::exit(1);
            }
            #[cfg(feature = "gpu")]
            {
                let bench_base = match bench::BenchBase::parse(&base) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("{e}");
                        std::process::exit(1);
                    }
                };
                let kernel_kind = match bench::KernelKind::parse(&kernel) {
                    Ok(k) => k,
                    Err(e) => {
                        eprintln!("{e}");
                        std::process::exit(1);
                    }
                };
                bench::run_bench(bench::BenchConfig {
                    base: bench_base,
                    kernel: kernel_kind,
                    target: &target,
                    target_vars,
                    max_k,
                    runs,
                    profile: !no_profile,
                    ncu_report: report.as_deref().map(std::path::Path::new),
                    baseline_report: baseline.as_deref().map(std::path::Path::new),
                });
            }
        }
        Commands::Basis { base, commands } => {
            let bases = selected_kernel_bases_or_exit(&base);
            if commands {
                print_basis_benchmark_commands(&bases);
            } else {
                print_basis_registry(&bases);
            }
        }
        Commands::EquivAudit {
            base,
            max_k,
            show_examples,
            max_audit_size,
            audit_threads,
            tiers,
        } => {
            #[cfg(not(feature = "gpu"))]
            {
                let _ = (
                    base,
                    max_k,
                    show_examples,
                    max_audit_size,
                    audit_threads,
                    tiers,
                );
                eprintln!("equiv-audit requires --features gpu");
                std::process::exit(1);
            }
            #[cfg(feature = "gpu")]
            {
                use gpu_search::{
                    AuditConfig, DEFAULT_AUDIT_SIZE_LIMIT, audit_layer_with,
                    audit_layer_with_faithful, audit_layer_with_tt, audit_layer_with_tt_faithful,
                    build_eml_kernel_preamble, build_tt_preamble, tt_witness_to_sexp,
                    witness_to_sexp,
                };
                // Sanity-check the hardcoded clap default tracks the
                // library constant. Kept as a runtime check (rather
                // than `const_assert`) because the literal lives in
                // an attribute that can't reference external items
                // at const-eval time without re-introducing the
                // feature-gate regression.
                debug_assert_eq!(
                    10_000u32, DEFAULT_AUDIT_SIZE_LIMIT,
                    "clap default_value_t for --max-audit-size drifted \
                     from gpu_search::DEFAULT_AUDIT_SIZE_LIMIT"
                );
                let cfg = AuditConfig {
                    max_forms: max_audit_size,
                    threads: audit_threads,
                };
                let basis = resolve_basis(&base);

                type AuditFn = fn(
                    u32,
                    &gpu_search::launch_frontier::FrontierLevel,
                    &str,
                    &AuditConfig,
                ) -> Result<gpu_search::LayerAudit, String>;
                let render_witness: fn(&[u8]) -> String;
                let audit_one: AuditFn;
                let audit_faithful: AuditFn;
                let preamble: String;

                // No target — the audit builds R_k for every k and
                // analyzes each layer, so early-termination isn't useful.
                eprintln!("Running {base} frontier up to K={max_k} to build R_k...");
                let result = if basis == SearchBasis::Tt {
                    let seeds =
                        gpu_search::default_frontier_seeds_tt_for_vars(basis.arity() as usize);
                    render_witness = tt_witness_to_sexp;
                    audit_one = audit_layer_with_tt;
                    audit_faithful = audit_layer_with_tt_faithful;
                    preamble = match build_tt_preamble() {
                        Ok(p) => p,
                        Err(e) => {
                            eprintln!("preamble: {e}");
                            std::process::exit(1);
                        }
                    };
                    match gpu_search::run_frontier_search_tt(&seeds, None, max_k) {
                        Ok(r) => r,
                        Err(e) => {
                            eprintln!("TT frontier failed: {e}");
                            std::process::exit(1);
                        }
                    }
                } else {
                    let seeds = gpu_search::default_frontier_seeds_for_vars(basis.arity() as usize);
                    render_witness = witness_to_sexp;
                    audit_one = audit_layer_with;
                    audit_faithful = audit_layer_with_faithful;
                    preamble = match build_eml_kernel_preamble() {
                        Ok(p) => p,
                        Err(e) => {
                            eprintln!("preamble: {e}");
                            std::process::exit(1);
                        }
                    };
                    match gpu_search::run_frontier_search(&seeds, None, max_k) {
                        Ok(r) => r,
                        Err(e) => {
                            eprintln!("frontier failed: {e}");
                            std::process::exit(1);
                        }
                    }
                };

                eprintln!("\n=== Equivalence audit via egglog (base={base}) ===");
                if tiers {
                    println!(
                        "k,num_forms,faithful_classes,faithful_missed,kernel_classes,\
                         kernel_missed,approx_extra_missed,kernel_ratio,faithful_failed,kernel_failed"
                    );
                } else {
                    println!("k,num_forms,egglog_classes,missed_merges,compression_ratio,failed");
                }

                // Audit layers in order (smallest k first, since those
                // are fastest). Layers that exceed `max_audit_size`
                // are logged and skipped explicitly so the user
                // knows their K ceiling vs what the tool actually
                // processed.
                let mut ks: Vec<u32> = result.index.levels.keys().copied().collect();
                ks.sort();
                let mut skipped: Vec<(u32, u32)> = Vec::new();
                for k in ks {
                    let level = &result.index.levels[&k];
                    if level.num_forms() == 0 {
                        continue;
                    }
                    let n = level.num_forms() as u32;
                    if n > cfg.max_forms {
                        eprintln!(
                            "  k={k}: SKIP ({n} forms > --max-audit-size {}); \
                             pass --max-audit-size {} or higher to include",
                            cfg.max_forms, n
                        );
                        skipped.push((k, n));
                        continue;
                    }
                    eprintln!("  auditing k={k} ({n} forms)...");
                    let start = std::time::Instant::now();
                    let audit = if tiers {
                        let faithful = match audit_faithful(k, level, &preamble, &cfg) {
                            Ok(a) => a,
                            Err(e) => {
                                eprintln!("  faithful audit k={k} failed: {e}");
                                continue;
                            }
                        };
                        let kernel = match audit_one(k, level, &preamble, &cfg) {
                            Ok(a) => a,
                            Err(e) => {
                                eprintln!("  kernel audit k={k} failed: {e}");
                                continue;
                            }
                        };
                        let approx_extra = kernel
                            .missed_merge_count()
                            .saturating_sub(faithful.missed_merge_count());
                        println!(
                            "{},{},{},{},{},{},{},{:.4},{},{}",
                            k,
                            kernel.num_forms,
                            faithful.num_equivalence_classes,
                            faithful.missed_merge_count(),
                            kernel.num_equivalence_classes,
                            kernel.missed_merge_count(),
                            approx_extra,
                            kernel.compression_ratio(),
                            faithful.failed_reductions,
                            kernel.failed_reductions,
                        );
                        eprintln!(
                            "  k={k}: faithful {} classes ({} missed), kernel {} classes \
                             ({} missed, +{} approximate-only) in {:.1}s",
                            faithful.num_equivalence_classes,
                            faithful.missed_merge_count(),
                            kernel.num_equivalence_classes,
                            kernel.missed_merge_count(),
                            approx_extra,
                            start.elapsed().as_secs_f64(),
                        );
                        kernel
                    } else {
                        match audit_one(k, level, &preamble, &cfg) {
                            Ok(a) => a,
                            Err(e) => {
                                eprintln!("  audit k={k} failed: {e}");
                                continue;
                            }
                        }
                    };
                    let elapsed = start.elapsed();
                    if !tiers {
                        let ratio = audit.compression_ratio();
                        println!(
                            "{},{},{},{},{:.4},{}",
                            audit.k,
                            audit.num_forms,
                            audit.num_equivalence_classes,
                            audit.missed_merge_count(),
                            ratio,
                            audit.failed_reductions,
                        );
                        eprintln!(
                            "  k={k}: {} forms → {} classes ({} missed merges, {} failed) \
                             in {:.1}s",
                            audit.num_forms,
                            audit.num_equivalence_classes,
                            audit.missed_merge_count(),
                            audit.failed_reductions,
                            elapsed.as_secs_f64()
                        );
                    }

                    if audit.missed_classes.is_empty() {
                        continue;
                    }
                    let mut sorted: Vec<_> = audit.missed_classes.iter().collect();
                    sorted.sort_by(|a, b| b.member_indices.len().cmp(&a.member_indices.len()));
                    let stride = level.stride as usize;
                    for (i, cls) in sorted.iter().take(show_examples).enumerate() {
                        let n = cls.member_indices.len();
                        eprintln!("    Class #{i} ({n} forms → {}):", cls.canonical_sexp);
                        for &idx in cls.member_indices.iter().take(4) {
                            let w =
                                &level.arena[idx as usize * stride..(idx as usize + 1) * stride];
                            eprintln!("      {}", render_witness(w));
                        }
                        if n > 4 {
                            eprintln!("      ...and {} more", n - 4);
                        }
                    }
                }

                // Prominent summary of skipped layers so users who
                // hit the default --max-audit-size know exactly
                // which Ks weren't examined.
                if !skipped.is_empty() {
                    eprintln!();
                    eprintln!("=== Skipped layers (exceeded --max-audit-size) ===");
                    for (k, n) in &skipped {
                        eprintln!("  k={k}: {n} forms");
                    }
                    let largest = skipped.iter().map(|(_, n)| *n).max().unwrap();
                    eprintln!(
                        "To include these, re-run with --max-audit-size {} \
                         (and expect each egglog saturation to use up to \
                         several hundred MB host RAM).",
                        largest
                    );
                }
            }
        }
        Commands::Reduce {
            base,
            cost,
            rules,
            expr,
        } => {
            let base_obj = resolve_base(&base);
            let cost_model = expr_dag::cost::resolve_cost_model(&cost).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            let sexp = match expr {
                Some(e) => e,
                None => {
                    let mut buf = String::new();
                    std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf).unwrap_or_else(
                        |e| {
                            eprintln!("stdin: {e}");
                            std::process::exit(1);
                        },
                    );
                    buf.trim().to_string()
                }
            };
            let (preamble, mode) = tree_search::kernel_rules::build_reduction_preamble(
                base_obj.as_ref(),
                &cost_model,
                &rules,
            )
            .unwrap_or_else(|e| {
                eprintln!("reduction preamble: {e}");
                std::process::exit(1);
            });
            let input = mode.input_sexp(&sexp).unwrap_or_else(|e| {
                eprintln!("reduction input conversion failed: {e}");
                std::process::exit(1);
            });
            let result = mode.reduce(&preamble, &input).unwrap_or_else(|e| {
                eprintln!("reduce: {e}");
                std::process::exit(1);
            });
            println!("{result}");
        }
        Commands::Frontier {
            target,
            base,
            max_k,
            driver,
        } => {
            #[cfg(not(feature = "gpu"))]
            {
                let _ = (target, base, max_k, driver);
                eprintln!("frontier requires --features gpu");
                std::process::exit(1);
            }
            // Early dispatch for `--driver ext`: this branch is only
            // reachable when `--features candidate-ext` is active.
            // A user passing `--driver ext` without the feature
            // compiled in gets an informative error rather than a
            // silent fall-through to the in-memory driver.
            #[cfg(all(feature = "gpu", feature = "candidate-ext", not(feature = "scheme-a")))]
            if driver == "ext" {
                let basis = resolve_basis(&base);
                let target_vars = gpu_target_vars_or_exit(&target);
                let target_fp = (if basis == SearchBasis::Tt {
                    gpu_search::tt_target_fingerprint(&target)
                } else {
                    gpu_search::target_fingerprint(&target)
                })
                .unwrap_or_else(|| {
                    eprintln!(
                        "unknown target '{target}'; supported: {}",
                        supported_gpu_targets()
                    );
                    std::process::exit(1);
                });
                let cfg = gpu_search::candidate_ext::CandidateExtConfig {
                    verbose: true,
                    ..Default::default()
                };
                let start = std::time::Instant::now();
                let result = if basis == SearchBasis::Tt {
                    let seeds = gpu_search::default_frontier_seeds_tt_for_vars(target_vars);
                    gpu_search::candidate_ext::run_candidate_ext_search_tt(
                        &seeds,
                        Some(target_fp),
                        max_k,
                        cfg,
                    )
                } else {
                    let seeds = gpu_search::default_frontier_seeds_for_vars(target_vars);
                    gpu_search::candidate_ext::run_candidate_ext_search(
                        &seeds,
                        Some(target_fp),
                        max_k,
                        cfg,
                    )
                };
                match result {
                    Ok(r) => {
                        eprintln!(
                            "\n=== Frontier search (Candidate-Ext, base={base}, target={target}, max_k={max_k}) ==="
                        );
                        print_frontier_levels(&r.per_level_sizes);
                        print_frontier_totals(r.total_pairs, r.total_overflow);
                        eprintln!("Total spills: {}", r.total_spills);
                        eprintln!(
                            "Total spill bytes: {:.2} GB",
                            (r.total_spill_bytes as f64) / (1u64 << 30) as f64
                        );
                        // Aggregate per-layer breakdown for E6's
                        // wall-clock comparison table.
                        let (mut kernel_ms_sum, mut btree_ms_sum, mut spill_ms_sum) =
                            (0u64, 0u64, 0u64);
                        let (mut merge_ms_sum, mut reg_ms_sum, mut arena_ms_sum) =
                            (0u64, 0u64, 0u64);
                        for t in &r.per_layer_timing {
                            kernel_ms_sum += t.kernel_ms;
                            btree_ms_sum += t.btree_insert_ms;
                            spill_ms_sum += t.spill_ms;
                            merge_ms_sum += t.merge_ms;
                            reg_ms_sum += t.registry_merge_ms;
                            arena_ms_sum += t.arena_ms;
                        }
                        eprintln!(
                            "  breakdown: kernel {}ms btree {}ms spill {}ms merge {}ms reg-merge {}ms arena {}ms",
                            kernel_ms_sum,
                            btree_ms_sum,
                            spill_ms_sum,
                            merge_ms_sum,
                            reg_ms_sum,
                            arena_ms_sum,
                        );
                        print_frontier_target_status(
                            &target,
                            max_k,
                            r.target_k,
                            r.target_witness.as_deref(),
                        );
                        print_frontier_elapsed(start);
                    }
                    Err(e) => {
                        eprintln!("cand-ext frontier search failed: {e}");
                        std::process::exit(1);
                    }
                }
                return;
            }
            #[cfg(all(feature = "gpu", not(feature = "candidate-ext")))]
            if driver == "ext" {
                eprintln!(
                    "--driver ext requires --features candidate-ext; rebuild with:\n\
                     cargo build --release -p tree-search --features candidate-ext"
                );
                std::process::exit(1);
            }
            // Combining candidate-ext + scheme-a is not implemented. The
            // Candidate-Ext driver hard-codes the 128-bit `fp` registry +
            // arena format; composing it with Scheme A's 64-bit fp +
            // recheck pipeline is listed as a stretch item in the E6
            // landing report. Rather than silently route `--driver ext`
            // through the scheme-a dispatch below (which ignores the
            // user-requested driver), bail loudly.
            #[cfg(all(feature = "gpu", feature = "candidate-ext", feature = "scheme-a"))]
            if driver == "ext" {
                eprintln!(
                    "--driver ext + --features scheme-a is not yet supported. \
                     The Candidate-Ext pipeline is 128-bit fp only; rebuild without scheme-a \
                     (or use --driver memory)."
                );
                std::process::exit(1);
            }
            #[cfg(feature = "gpu")]
            if driver != "memory" && driver != "ext" {
                eprintln!("--driver must be 'memory' or 'ext', got {driver:?}");
                std::process::exit(1);
            }
            #[cfg(feature = "gpu")]
            let basis = resolve_basis(&base);
            #[cfg(feature = "gpu")]
            if basis == SearchBasis::Tt && driver != "memory" && driver != "ext" {
                eprintln!("TT frontier currently supports --driver memory or ext only");
                std::process::exit(1);
            }
            // When `--features scheme-a` is active, the frontier
            // subcommand dispatches to the 64-bit single-channel
            // path (`run_frontier_search_scheme_a`) instead of the
            // default 128-bit path. The `bench frontier-scheme-a`
            // kernel name relies on this dispatch so ncu profiles
            // the right extern "C" function. See
            // docs/research/smaller_fingerprints.md §7 Exp 3 for
            // the measurement context.
            #[cfg(all(feature = "gpu", feature = "scheme-a"))]
            {
                let target_vars = gpu_target_vars_or_exit(&target);
                if basis == SearchBasis::Tt {
                    let target_fp =
                        gpu_search::tt_target_fingerprint(&target).unwrap_or_else(|| {
                            eprintln!(
                                "unknown TT target '{target}'; supported: {}",
                                supported_gpu_targets()
                            );
                            std::process::exit(1);
                        });
                    let seeds = gpu_search::default_frontier_seeds_tt_for_vars(target_vars);
                    let start = std::time::Instant::now();
                    match gpu_search::run_frontier_search_tt(&seeds, Some(target_fp), max_k) {
                        Ok(r) => {
                            eprintln!(
                                "\n=== Frontier search summary (base=tt, target={target}, max_k={max_k}) ==="
                            );
                            print_frontier_levels(&r.per_level_sizes);
                            print_frontier_totals(r.total_pairs, r.total_overflow);
                            print_frontier_target_status(
                                &target,
                                max_k,
                                r.target_k,
                                r.target_witness.as_deref(),
                            );
                            print_frontier_elapsed(start);
                        }
                        Err(e) => {
                            eprintln!("TT frontier search failed: {e}");
                            std::process::exit(1);
                        }
                    }
                    return;
                }
                let target_fp = gpu_search::scheme_a::scheme_a_target_fingerprint(&target)
                    .unwrap_or_else(|| {
                        eprintln!(
                            "unknown target '{target}'; supported: {}",
                            supported_gpu_targets()
                        );
                        std::process::exit(1);
                    });
                let seeds =
                    gpu_search::scheme_a::default_frontier_seeds_scheme_a_for_vars(target_vars);
                let start = std::time::Instant::now();
                match gpu_search::launch_frontier::run_frontier_search_scheme_a(
                    &seeds,
                    Some(target_fp),
                    max_k,
                ) {
                    Ok(r) => {
                        eprintln!(
                            "\n=== Frontier search (Scheme A, target={target}, max_k={max_k}) ==="
                        );
                        print_frontier_levels(&r.per_level_sizes);
                        print_frontier_totals(r.total_pairs, r.total_overflow);
                        eprintln!("Total rechecks: {}", r.total_rechecks);
                        eprintln!("Kept collisions: {}", r.total_kept_collisions);
                        print_frontier_target_status(
                            &target,
                            max_k,
                            r.target_k,
                            r.target_witness.as_deref(),
                        );
                        print_frontier_elapsed(start);
                    }
                    Err(e) => {
                        eprintln!("frontier (scheme-a) search failed: {e}");
                        std::process::exit(1);
                    }
                }
            }
            #[cfg(all(feature = "gpu", not(feature = "scheme-a")))]
            {
                let target_vars = gpu_target_vars_or_exit(&target);
                let (target_fp, seeds, run_tt) = match basis {
                    SearchBasis::Eml => {
                        let target_fp =
                            gpu_search::target_fingerprint(&target).unwrap_or_else(|| {
                                eprintln!(
                                    "unknown EML target '{target}'; supported: {}",
                                    supported_gpu_targets()
                                );
                                std::process::exit(1);
                            });
                        (
                            target_fp,
                            gpu_search::default_frontier_seeds_for_vars(target_vars),
                            false,
                        )
                    }
                    SearchBasis::Tt => {
                        let target_fp =
                            gpu_search::tt_target_fingerprint(&target).unwrap_or_else(|| {
                                eprintln!(
                                    "unknown TT target '{target}'; supported: {}",
                                    supported_gpu_targets()
                                );
                                std::process::exit(1);
                            });
                        (
                            target_fp,
                            gpu_search::default_frontier_seeds_tt_for_vars(target_vars),
                            true,
                        )
                    }
                };
                let start = std::time::Instant::now();
                let result = if run_tt {
                    gpu_search::run_frontier_search_tt(&seeds, Some(target_fp), max_k)
                } else {
                    gpu_search::run_frontier_search(&seeds, Some(target_fp), max_k)
                };
                match result {
                    Ok(r) => {
                        eprintln!(
                            "\n=== Frontier search summary (base={base}, target={target}, max_k={max_k}) ==="
                        );
                        print_frontier_levels(&r.per_level_sizes);
                        print_frontier_totals(r.total_pairs, r.total_overflow);
                        print_frontier_target_status(
                            &target,
                            max_k,
                            r.target_k,
                            r.target_witness.as_deref(),
                        );
                        print_frontier_elapsed(start);
                    }
                    Err(e) => {
                        eprintln!("frontier search failed: {e}");
                        std::process::exit(1);
                    }
                }
            }
        }
        Commands::Pilot {
            base,
            k_list,
            vars1_leaves,
            target_vars,
        } => {
            #[cfg(not(feature = "gpu"))]
            {
                let _ = (base, k_list, vars1_leaves, target_vars);
                eprintln!("pilot requires --features gpu");
                std::process::exit(1);
            }
            #[cfg(feature = "gpu")]
            {
                // Collect parse failures and abort — silently skipping
                // invalid tokens risks running a completely different
                // set of Ks than the user thought they were specifying.
                let mut ks: Vec<u32> = Vec::new();
                let mut bad: Vec<String> = Vec::new();
                for raw in k_list.split(',') {
                    let t = raw.trim();
                    if t.is_empty() {
                        continue;
                    }
                    match t.parse::<u32>() {
                        Ok(k) => ks.push(k),
                        Err(_) => bad.push(t.to_string()),
                    }
                }
                if !bad.is_empty() {
                    eprintln!("pilot: --k-list contains non-integer token(s): {bad:?}");
                    std::process::exit(1);
                }
                if ks.is_empty() {
                    eprintln!("pilot: --k-list must contain at least one integer");
                    std::process::exit(1);
                }
                let base_obj = resolve_base(&base);
                let target_vars = match (target_vars, vars1_leaves) {
                    (Some(vars), true) if vars != 1 => {
                        eprintln!(
                            "pilot: --vars1-leaves is an alias for --target-vars 1; \
                             got conflicting --target-vars {vars}"
                        );
                        std::process::exit(1);
                    }
                    (Some(vars), _) => vars,
                    (None, true) => 1,
                    (None, false) => 2,
                };
                if target_vars == 0 {
                    eprintln!("pilot: --target-vars must be at least 1");
                    std::process::exit(1);
                }
                let arity = base_obj.arity();
                let arity_u32 = arity as u32;
                let max_internal = ks
                    .iter()
                    .filter_map(|&k| {
                        if k >= 1 && (k - 1) % arity_u32 == 0 {
                            Some(((k - 1) / arity_u32) as usize)
                        } else {
                            None
                        }
                    })
                    .max()
                    .unwrap_or(0);
                let shape_counts = gpu_search::bytecode::fuss_catalan_table(arity, max_internal);
                println!("k,total_trees,unique_forms,undef_count,overflow_count,elapsed_ms");
                for &k in &ks {
                    if k < 1 || (k - 1) % arity_u32 != 0 {
                        eprintln!(
                            "pilot: K={k} is invalid for base '{}' (arity {arity}); \
                             valid K satisfy K = {arity}*n + 1. Skipping.",
                            base_obj.name()
                        );
                        continue;
                    }
                    let start = std::time::Instant::now();
                    match gpu_search::gpu_pilot_at_k(
                        k,
                        base_obj.as_ref(),
                        target_vars,
                        &shape_counts,
                    ) {
                        Ok(r) => {
                            let ms = start.elapsed().as_millis();
                            println!(
                                "{},{},{},{},{},{}",
                                r.k,
                                r.total_trees,
                                r.unique_forms,
                                r.undef_count,
                                r.overflow_count,
                                ms
                            );
                            eprintln!(
                                "  K={}: {} unique forms from {} trees ({} Undef, {} overflow) in {}ms",
                                r.k,
                                r.unique_forms,
                                r.total_trees,
                                r.undef_count,
                                r.overflow_count,
                                ms
                            );
                        }
                        Err(e) => {
                            eprintln!("pilot K={k} failed: {e}");
                        }
                    }
                }
            }
        }
        Commands::Generate {
            base,
            cost,
            rules,
            bench_dir,
            reductions,
            targets: target_list,
            max_k,
            gpu,
            leaf_policy,
        } => {
            let base = resolve_base(&base);
            let cost_model = expr_dag::cost::resolve_cost_model(&cost).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                std::process::exit(1);
            });
            generate::cmd_generate(
                base.as_ref(),
                &cost_model,
                &rules,
                &bench_dir,
                &reductions,
                &target_list,
                max_k,
                gpu,
                parse_leaf_policy(&leaf_policy),
            );
        }
    }
}
