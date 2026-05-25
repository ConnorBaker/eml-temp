//! CLI for the K-EML e-graph treewidth probe.
//!
//! Usage:
//!     treewidth-probe --k 11 --mode syntactic
//!     treewidth-probe --k 7  --mode full --max-iters 30
//!
//! On success, prints a one-screen report comparing the min-degree
//! and min-fill upper bounds against `log2(num_eclasses)` and
//! `sqrt(num_eclasses)` thresholds from
//! `docs/research/k_minimal_synthesis_strategies.md` §6.7.

use anyhow::Result;
use clap::{Parser, ValueEnum};
use treewidth_probe::{
    ProbeReport, SaturationMode, build_egraph_single_form, connected_components, extract_adjacency,
    min_degree_treewidth_bound, min_fill_treewidth_bound, run_probe,
};

#[derive(Parser, Debug)]
struct Args {
    /// EML tree size to probe (must be odd).
    #[arg(long, default_value_t = 11)]
    k: u32,
    /// Saturation mode.
    #[arg(long, value_enum, default_value_t = ModeArg::Syntactic)]
    mode: ModeArg,
    /// Maximum kernel-faithful saturation iterations (Full / SingleForm).
    #[arg(long, default_value_t = 30)]
    max_iters: usize,
    /// Single-form sexp (kernel syntax, post-EML lowering) instead of
    /// enumerating R_k.
    #[arg(long)]
    single_form: Option<String>,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum ModeArg {
    /// Hash-cons seeded trees only, no rule firings. This is the
    /// undisturbed structural e-graph and is the relevant input to
    /// Goharshady/Parreaux extraction when the runtime theory is
    /// dropped or applied per-form.
    Syntactic,
    /// Run kernel-faithful rules to fixpoint. WARNING: for EML the
    /// kernel rules cause a cascade of false merges when many forms
    /// are seeded simultaneously (`Log(Exp x) = x` chains the e-graph
    /// down to a single class). The result is meaningless for the
    /// `extraction over R_k` question.
    Full,
}

impl From<ModeArg> for SaturationMode {
    fn from(m: ModeArg) -> Self {
        match m {
            ModeArg::Syntactic => SaturationMode::SyntacticOnly,
            ModeArg::Full => SaturationMode::Full,
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(form) = args.single_form.as_deref() {
        let egraph = build_egraph_single_form(form, args.max_iters)?;
        let adj = extract_adjacency(&egraph);
        let comps = connected_components(&adj.adj);
        let total_enodes: usize = adj.enodes_per_class.iter().sum();
        let report = treewidth_probe::ProbeReport {
            k: 0,
            seeded_trees: 1,
            egraph_tuples: egraph.num_tuples(),
            num_eclasses: adj.num_vertices(),
            num_edges: adj.num_edges(),
            total_enodes,
            max_enode_out_degree: adj.max_enode_out_degree,
            component_sizes: comps,
            tw_min_degree: min_degree_treewidth_bound(&adj.adj),
            tw_min_fill: min_fill_treewidth_bound(&adj.adj),
        };
        print_report(&report, args.mode);
        return Ok(());
    }
    let report = run_probe(args.k, args.max_iters, args.mode.into())?;
    print_report(&report, args.mode);
    Ok(())
}

fn print_report(r: &ProbeReport, mode: ModeArg) {
    let log2 = (r.num_eclasses as f64).log2();
    let sqrt = (r.num_eclasses as f64).sqrt();
    println!();
    println!("=========================================================");
    println!("  K-EML e-graph treewidth probe — K = {} ({:?})", r.k, mode);
    println!("=========================================================");
    println!("  Seeded EML trees             : {}", r.seeded_trees);
    println!("  Final egglog tuples          : {}", r.egraph_tuples);
    println!("  E-classes (Expr sort only)   : {}", r.num_eclasses);
    println!("  Total Expr enodes            : {}", r.total_enodes);
    println!(
        "  Max enode Expr-out-degree    : {}",
        r.max_enode_out_degree
    );
    println!("  E-class adjacency edges      : {}", r.num_edges);
    println!(
        "  Components (count={}, sizes top 5): {:?}",
        r.component_sizes.len(),
        top_n(&r.component_sizes, 5)
    );
    println!();
    println!("  Treewidth upper bounds:");
    println!("    min-degree heuristic       : {}", r.tw_min_degree);
    if r.tw_min_fill == usize::MAX {
        println!("    min-fill heuristic         : skipped (|V| > 5000, O(n^3))");
    } else {
        println!("    min-fill heuristic         : {}", r.tw_min_fill);
    }
    println!();
    println!("  Reference thresholds:");
    println!(
        "    log2(|V|) ~= {:.2}            ('plausibly poly-time' bar)",
        log2
    );
    println!(
        "    sqrt(|V|) ~= {:.2}            ('effectively unbounded' bar)",
        sqrt
    );

    let best_bound = if r.tw_min_fill == usize::MAX {
        r.tw_min_degree
    } else {
        r.tw_min_degree.min(r.tw_min_fill)
    };
    println!();
    if r.num_eclasses < 2 {
        println!("  VERDICT: e-graph is degenerate (|V| < 2); no meaningful treewidth signal.");
    } else if (best_bound as f64) <= log2 {
        println!(
            "  VERDICT: treewidth upper bound {} <= log2(|V|) {:.2} -> Goharshady/Parreaux is plausibly polynomial-time on this e-graph.",
            best_bound, log2
        );
    } else if (best_bound as f64) >= sqrt {
        println!(
            "  VERDICT: treewidth upper bound {} >= sqrt(|V|) {:.2} -> treewidth is effectively unbounded; Goharshady/Parreaux dead.",
            best_bound, sqrt
        );
    } else {
        println!(
            "  VERDICT: treewidth upper bound {} sits between log2(|V|) {:.2} and sqrt(|V|) {:.2}. Inconclusive; exact treewidth would be needed.",
            best_bound, log2, sqrt
        );
    }
}

fn top_n(v: &[usize], n: usize) -> Vec<usize> {
    let mut sorted = v.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    sorted.truncate(n);
    sorted
}
