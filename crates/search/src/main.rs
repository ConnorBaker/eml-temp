//! K-minimal tree search via exact symbolic evaluation.
//!
//! Exhaustively searches for the smallest tree (in a given base) that
//! computes a target function. Base-independent — the base operation
//! is selected via CLI flag.

mod codegen;
mod enumerate;
mod targets;

use clap::Parser;
use expr_dag::{Base, Eml, ExprDag};
use rayon::prelude::*;
use std::time::Instant;

use codegen::sexp_to_c;
use enumerate::{catalan_table, evaluate_tree, format_tree_sexp, leaf_code_to_array};
use targets::{TargetMatch, get_target};

fn search_at_k(
    k: u32,
    base: &dyn Base,
    target: &targets::TargetDef,
    catalan: &[u64],
) -> Vec<(String, u32)> {
    let num_leaves = (k + 1) / 2;
    let n = num_leaves as usize;
    let num_shapes = catalan[n - 1];
    let leaves = base.leaves();
    let num_types = leaves.len() as u64;
    let num_assignments = num_types.pow(num_leaves);
    let total = num_shapes.saturating_mul(num_assignments);

    eprintln!("  K={k}: {num_shapes} shapes x {num_assignments} assignments = {total} trees");

    (0..total)
        .into_par_iter()
        .filter_map(|idx| {
            let shape = idx / num_assignments;
            let code = idx % num_assignments;
            let leaf_arr = leaf_code_to_array(num_leaves, code, num_types);

            for (pi, (xn, xd, yn, yd)) in target.eval_points.iter().enumerate() {
                let mut dag = ExprDag::new();
                let leaf_values: Vec<_> = base
                    .leaves()
                    .iter()
                    .map(|l| match l.sexp {
                        "(One)" => dag.rat(1, 1),
                        "(Var 0)" => dag.rat(*xn, *xd),
                        "(Var 1)" => dag.rat(*yn, *yd),
                        "(NegInf)" => dag.neginf(),
                        _ => dag.rat(0, 1),
                    })
                    .collect();

                let mut off = 0;
                let result = evaluate_tree(
                    base,
                    &mut dag,
                    num_leaves,
                    shape,
                    &leaf_arr,
                    &mut off,
                    &leaf_values,
                    catalan,
                );
                let ok = match &target.targets[pi] {
                    TargetMatch::Rat(p, q) => dag.is_rat(result, *p, *q),
                    TargetMatch::Dag(f) => result == f(&mut dag, leaf_values[1], leaf_values[2]),
                };
                if !ok {
                    return None;
                }
            }

            let leaves = base.leaves();
            let mut off = 0;
            let sexp = format_tree_sexp(
                base, &leaves, num_leaves, shape, &leaf_arr, &mut off, catalan,
            );
            eprintln!("  *** HIT: K={k} {sexp}");
            Some((sexp, k))
        })
        .collect()
}

fn resolve_base(name: &str) -> Box<dyn Base> {
    match name {
        "eml" => Box::new(Eml),
        _ => {
            eprintln!("Unknown base: {name}. Available: eml");
            std::process::exit(1);
        }
    }
}

#[derive(Parser)]
#[command(
    name = "tree-search",
    about = "K-minimal tree search for Sheffer-complete bases"
)]
struct Cli {
    /// Maximum K value to search
    #[arg(default_value = "15")]
    max_k: u32,

    /// Target function
    #[arg(default_value = "add")]
    target: String,

    /// Base function to use
    #[arg(long, default_value = "eml")]
    base: String,

    /// Output mode: csv (default) or c (generate C benchmark file)
    #[arg(long, default_value = "csv")]
    output: String,
}

fn main() {
    let cli = Cli::parse();
    let base = resolve_base(&cli.base);
    let target = get_target(&cli.target).unwrap_or_else(|e| {
        eprintln!("Error: {e}");
        std::process::exit(1);
    });
    let catalan = catalan_table(20);

    eprintln!(
        "Search: base={}, target={}, max_k={}",
        base.name(),
        target.desc,
        cli.max_k
    );

    let start = Instant::now();
    let mut hits = Vec::new();
    for k in (1..=cli.max_k).step_by(2) {
        hits.extend(search_at_k(k, base.as_ref(), &target, &catalan));
    }
    eprintln!("Time: {:.2?}, Hits: {}", start.elapsed(), hits.len());

    match cli.output.as_str() {
        "csv" => {
            println!("k,sexp");
            for (sexp, k) in &hits {
                println!("{k},{sexp}");
            }
        }
        "c" => {
            let is_binary = target.eval_points[0].2 != 97;
            let args = if is_binary {
                "double x, double y"
            } else {
                "double x"
            };
            println!("// {} via {} --- AUTO-GENERATED", target.desc, base.name());
            println!("// K-minimal: K={}", hits.first().map(|h| h.1).unwrap_or(0));
            println!("#include \"{}.h\"\n", base.name());
            println!(
                "double std_{}({args}) {{ return {}; }}\n",
                cli.target, target.c_expr
            );
            if let Some((sexp, k)) = hits.first() {
                let naive = sexp_to_c(sexp, base.as_ref());
                println!("// Naive {}: K={k}", base.name());
                println!("// Tree: {sexp}");
                println!(
                    "double {}_{}({args}) {{ return {naive}; }}",
                    base.name(),
                    cli.target
                );
            }
        }
        _ => eprintln!("Unknown output mode: {}", cli.output),
    }
}
