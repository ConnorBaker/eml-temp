//! Search + reduce + emit: the full pipeline.

use crate::codegen::sexp_to_c;
use crate::enumerate::{catalan_table, evaluate_tree, format_tree_sexp, leaf_code_to_array};
use crate::targets::{self, TargetMatch};
use egglog::EGraph;
use expr_dag::{Base, ExprDag};
use rayon::prelude::*;
use std::fs;
use std::io::Write;
use std::time::Instant;

/// Run the search for a single target.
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

/// Reduce an S-expression using egglog rules.
fn reduce(rules: &str, sexp: &str) -> Result<String, String> {
    let program = format!(
        "{rules}\n(let $candidate {sexp})\n\
         (run-schedule (repeat 20 \
             (seq (saturate analysis) \
                  (repeat 1 lower) \
                  (repeat 1 collapse) \
                  (saturate simplify) \
                  (saturate analysis))))\n\
         (extract $candidate)"
    );

    let mut egraph = EGraph::default();
    egraph.seminaive = true;
    let commands = egraph
        .parse_program(None, &program)
        .map_err(|e| format!("parse error: {e}"))?;
    let outputs = egraph
        .run_program(commands)
        .map_err(|e| format!("run error: {e}"))?;
    outputs
        .last()
        .map(|o| o.to_string().trim().to_string())
        .ok_or_else(|| "no output".to_string())
}

/// The `search` subcommand.
pub fn cmd_search(
    base: &dyn Base,
    target: &targets::TargetDef,
    max_k: u32,
    output: &str,
    target_name: &str,
) {
    let catalan = catalan_table(20);
    eprintln!(
        "Search: base={}, target={}, max_k={}",
        base.name(),
        target.desc,
        max_k
    );

    let start = Instant::now();
    let mut hits = Vec::new();
    for k in (1..=max_k).step_by(2) {
        hits.extend(search_at_k(k, base, target, &catalan));
    }
    eprintln!("Time: {:.2?}, Hits: {}", start.elapsed(), hits.len());

    match output {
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
                target_name, target.c_expr
            );
            if let Some((sexp, k)) = hits.first() {
                let naive = sexp_to_c(sexp, base);
                println!("// Naive {}: K={k}", base.name());
                println!("// Tree: {sexp}");
                println!(
                    "double {}_{}({args}) {{ return {naive}; }}",
                    base.name(),
                    target_name
                );
            }
        }
        _ => eprintln!("Unknown output mode: {output}"),
    }
}

/// The `generate` subcommand: search + reduce + emit files.
pub fn cmd_generate(
    base: &dyn Base,
    rules_path: &str,
    bench_dir: &str,
    reductions_path: &str,
    target_list: &str,
    max_k: u32,
) {
    let rules = fs::read_to_string(rules_path).unwrap_or_else(|e| {
        eprintln!("Error reading {rules_path}: {e}");
        std::process::exit(1);
    });

    let all_targets = [
        "exp", "ln", "neg", "recip", "sub", "add", "mul", "div", "sqr", "half", "sqrt",
    ];
    let target_names: Vec<&str> = if target_list == "all" {
        all_targets.to_vec()
    } else {
        target_list.split(',').collect()
    };

    let catalan = catalan_table(20);
    fs::create_dir_all(bench_dir).ok();

    let mut reductions_file = fs::File::create(reductions_path).unwrap_or_else(|e| {
        eprintln!("Error creating {reductions_path}: {e}");
        std::process::exit(1);
    });
    writeln!(reductions_file, "target,k,sexp,reduction").unwrap();

    for name in &target_names {
        let target = match targets::get_target(name) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("  {name}: {e}, skipping");
                continue;
            }
        };

        eprintln!("=== {name}: searching K<={max_k} ===");
        let mut hits = Vec::new();
        for k in (1..=max_k).step_by(2) {
            hits.extend(search_at_k(k, base, &target, &catalan));
            if !hits.is_empty() {
                break; // Stop at first K with hits
            }
        }

        if hits.is_empty() {
            eprintln!("  {name}: no hits at K<={max_k}");
            continue;
        }

        let (sexp, k) = &hits[0];
        eprintln!("  {name}: K={k}");

        // Reduce via egglog
        let reduction = match reduce(&rules, sexp) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("  {name}: reduction failed: {e}");
                format!("/* reduction failed: {e} */")
            }
        };
        eprintln!("  {name}: reduced to {reduction}");

        // Write reductions.csv row
        writeln!(reductions_file, "{name},{k},{sexp},{reduction}").unwrap();

        // Determine signature
        let is_binary = target.eval_points[0].2 != 97;
        let sig = if is_binary {
            "double x, double y"
        } else {
            "double x"
        };

        // Write naive bench_c file
        let naive_c = sexp_to_c(sexp, base);
        let bn = base.name();
        let naive_path = format!("{bench_dir}/{bn}_{name}.c");
        let naive_content = format!(
            "// {bn}_{name} — naive tree, K={k}\n\
             // Tree: {sexp}\n\
             #include \"{bn}.h\"\n\n\
             double {bn}_{name}({sig}) {{\n    return {naive_c};\n}}\n"
        );
        fs::write(&naive_path, &naive_content)
            .unwrap_or_else(|e| eprintln!("  Error writing {naive_path}: {e}"));

        // Write reduced bench_c file
        let reduced_c = sexp_to_c(&reduction, base);
        let reduced_path = format!("{bench_dir}/{bn}_reduced_{name}.c");
        let reduced_content = format!(
            "// {bn}_reduced_{name} — egglog-reduced form\n\
             // Reduction: {reduction}\n\
             #include \"{bn}.h\"\n\n\
             double {bn}_reduced_{name}({sig}) {{\n    return {reduced_c};\n}}\n"
        );
        fs::write(&reduced_path, &reduced_content)
            .unwrap_or_else(|e| eprintln!("  Error writing {reduced_path}: {e}"));

        eprintln!("  {name}: wrote {naive_path} and {reduced_path}");
    }

    eprintln!("Wrote {reductions_path}");
}
