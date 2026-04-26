//! Search + reduce + emit: the full pipeline.

use crate::codegen::sexp_to_c;
use crate::enumerate::{
    catalan_table, evaluate_tree, format_tree_sexp, leaf_code_to_array, leaf_code_to_stack,
};
use crate::targets::{self, TargetMatch};
use expr_dag::cost::CostModel;
use expr_dag::egglog_runner;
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
    let leaves = if target.binary {
        base.leaves()
    } else {
        base.unary_leaves()
    };
    let num_types = leaves.len() as u64;
    let num_assignments = num_types.pow(num_leaves);
    let total = num_shapes.saturating_mul(num_assignments);

    eprintln!("  K={k}: {num_shapes} shapes x {num_assignments} assignments = {total} trees");

    // Estimated DAG capacity: 4 leaves + ~3 nodes per internal node
    let dag_capacity = 4 + (num_leaves as usize) * 3;

    // Precompute leaf-to-value mapping for each eval point.
    // leaf_kind[i] encodes what dag operation to perform:
    //   0 = One (rat(1,1)), 1 = Var0 (rat(xn,xd)), 2 = Var1 (rat(yn,yd)), 3 = NegInf
    let leaf_kinds: Vec<u8> = leaves
        .iter()
        .map(|l| match l.sexp {
            "(One)" => 0,
            "(Var 0)" => 1,
            "(Var 1)" => 2,
            "(NegInf)" => 3,
            _ => 0,
        })
        .collect();

    // Use Rayon's fold to get a thread-local DAG that persists across
    // all trees processed by the same worker. Each Rayon worker creates
    // one DAG (via the init closure), then reuses it for all its tasks.
    // The DAG is moved through the fold (no clone), so HashMap allocation
    // happens only once per worker thread (~16 times total, not 375M).
    (0..total)
        .into_par_iter()
        .fold(
            || {
                (
                    ExprDag::with_capacity(dag_capacity),
                    Vec::<(String, u32)>::new(),
                )
            },
            |(mut dag, mut hits), idx| {
                let shape = idx / num_assignments;
                let code = idx % num_assignments;
                let (leaf_arr, _) = leaf_code_to_stack(num_leaves, code, num_types);

                let mut matched = true;
                for (pi, (xn, xd, yn, yd)) in target.eval_points.iter().enumerate() {
                    dag.clear();
                    let mut leaf_values = [expr_dag::NodeId::ZERO; 4];
                    for (i, &kind) in leaf_kinds.iter().enumerate() {
                        leaf_values[i] = match kind {
                            0 => dag.rat(1, 1),
                            1 => dag.rat(*xn, *xd),
                            2 => dag.rat(*yn, *yd),
                            3 => dag.neginf(),
                            _ => dag.rat(0, 1),
                        };
                    }

                    let mut off = 0;
                    let result = evaluate_tree(
                        base,
                        &mut dag,
                        num_leaves,
                        shape,
                        &leaf_arr,
                        &mut off,
                        &leaf_values[..leaf_kinds.len()],
                        catalan,
                    );
                    let ok = match &target.targets[pi] {
                        TargetMatch::Rat(p, q) => dag.is_rat(result, *p, *q),
                        TargetMatch::Dag(f) => {
                            result == f(&mut dag, leaf_values[1], leaf_values[2])
                        }
                    };
                    if !ok {
                        matched = false;
                        break;
                    }
                }

                if matched {
                    let leaf_arr = leaf_code_to_array(num_leaves, code, num_types);
                    let mut off = 0;
                    let sexp = format_tree_sexp(
                        base, &leaves, num_leaves, shape, &leaf_arr, &mut off, catalan,
                    );
                    eprintln!("  *** HIT: K={k} {sexp}");
                    hits.push((sexp, k));
                }

                (dag, hits)
            },
        )
        .reduce(
            || (ExprDag::with_capacity(0), Vec::new()),
            |mut a, b| {
                a.1.extend(b.1);
                a
            },
        )
        .1
}

// reduce and assemble_preamble are in expr_dag::egglog_runner

/// Maximum number of leaves supported by the Catalan unranking
/// table. With `num_leaves = (K+1)/2`, `MAX_CATALAN_LEAVES = 20`
/// supports K up to 39. Raising bumps compile time and memory linearly.
const MAX_CATALAN_LEAVES: usize = 20;

/// The `search` subcommand.
pub fn cmd_search(
    base: &dyn Base,
    target: &targets::TargetDef,
    max_k: u32,
    output: &str,
    target_name: &str,
    use_gpu: bool,
) {
    let catalan = catalan_table(MAX_CATALAN_LEAVES);
    if !use_gpu && base.arity() != 2 {
        eprintln!(
            "CPU search currently supports only binary bases; base '{}' has arity {}. \
             Re-run with --gpu.",
            base.name(),
            base.arity()
        );
        std::process::exit(1);
    }
    #[cfg(feature = "gpu")]
    let gpu_shape_counts = if use_gpu {
        let max_internal = max_k.saturating_sub(1) as usize / base.arity();
        Some(gpu_search::bytecode::fuss_catalan_table(
            base.arity(),
            max_internal,
        ))
    } else {
        None
    };
    eprintln!(
        "Search: base={}, target={}, max_k={}",
        base.name(),
        target.desc,
        max_k
    );

    let start = Instant::now();
    let mut hits = Vec::new();
    let mut k = 1u32;
    while k <= max_k {
        if use_gpu {
            #[cfg(feature = "gpu")]
            {
                let gpu_hits = gpu_search::gpu_search_rewrite_at_k(
                    k,
                    base,
                    target_name,
                    target.binary,
                    gpu_shape_counts
                        .as_ref()
                        .expect("gpu shape counts initialized"),
                )
                .unwrap_or_else(|e| {
                    eprintln!("GPU search failed: {e}");
                    std::process::exit(1);
                });
                hits.extend(gpu_hits);
                k = k.saturating_add(base.arity() as u32);
                continue;
            }
            #[cfg(not(feature = "gpu"))]
            {
                eprintln!("GPU search requires --features gpu");
                std::process::exit(1);
            }
        }
        hits.extend(search_at_k(k, base, target, &catalan));
        k = k.saturating_add(base.arity() as u32);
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

/// A cached reduction entry.
struct CachedEntry {
    k: u32,
    sexp: String,
    reduction: String,
}

/// Load existing reductions.csv if it exists.
fn load_cache(path: &str) -> std::collections::HashMap<String, CachedEntry> {
    let mut cache = std::collections::HashMap::new();
    let content = match fs::read_to_string(path) {
        Ok(c) => c,
        Err(_) => return cache,
    };
    for line in content.lines().skip(1) {
        let cols: Vec<&str> = line.splitn(4, ',').collect();
        if cols.len() == 4 {
            cache.insert(
                cols[0].to_string(),
                CachedEntry {
                    k: cols[1].parse().unwrap_or(0),
                    sexp: cols[2].to_string(),
                    reduction: cols[3].to_string(),
                },
            );
        }
    }
    cache
}

// assemble_preamble is in expr_dag::egglog_runner

/// The `generate` subcommand: search + reduce + emit files.
/// Reads existing reductions.csv and skips targets that are already cached.
pub fn cmd_generate(
    base: &dyn Base,
    cost_model: &CostModel,
    rule_files: &[String],
    bench_dir: &str,
    reductions_path: &str,
    target_list: &str,
    max_k: u32,
    use_gpu: bool,
) {
    let preamble = egglog_runner::assemble_preamble(base, cost_model, rule_files);

    let all_targets = [
        "exp", "ln", "neg", "recip", "sub", "add", "mul", "div", "sqr", "half", "sqrt",
    ];
    let target_names: Vec<&str> = if target_list == "all" {
        all_targets.to_vec()
    } else {
        target_list.split(',').collect()
    };

    let mut cache = load_cache(reductions_path);
    let catalan = catalan_table(MAX_CATALAN_LEAVES);
    if !use_gpu && base.arity() != 2 {
        eprintln!(
            "CPU generation search currently supports only binary bases; base '{}' has arity {}. \
             Re-run with --gpu.",
            base.name(),
            base.arity()
        );
        std::process::exit(1);
    }
    #[cfg(feature = "gpu")]
    let gpu_shape_counts = if use_gpu {
        let max_internal = max_k.saturating_sub(1) as usize / base.arity();
        Some(gpu_search::bytecode::fuss_catalan_table(
            base.arity(),
            max_internal,
        ))
    } else {
        None
    };
    fs::create_dir_all(bench_dir).ok();

    // Write the base's header file
    let header_path = format!("{bench_dir}/{}.h", base.name());
    fs::write(&header_path, base.c_header())
        .unwrap_or_else(|e| eprintln!("Error writing {header_path}: {e}"));

    for name in &target_names {
        if cache.contains_key(*name) {
            eprintln!("=== {name}: cached (K={}) ===", cache[*name].k);
            continue;
        }

        let target = match targets::get_target(name) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("  {name}: {e}, skipping");
                continue;
            }
        };

        #[cfg(feature = "gpu")]
        if use_gpu && !gpu_search::gpu_search_rewrite_supports_target(name) {
            eprintln!(
                "  {name}: GPU rewrite kernel does not support this target yet; \
                 supported targets are {}; skipping",
                gpu_search::gpu_search_rewrite_supported_targets().join(", ")
            );
            continue;
        }

        eprintln!("=== {name}: searching K<={max_k} ===");
        let mut hits = Vec::new();
        let mut k = 1u32;
        while k <= max_k {
            if use_gpu {
                #[cfg(feature = "gpu")]
                {
                    let gpu_hits = gpu_search::gpu_search_rewrite_at_k(
                        k,
                        base,
                        name,
                        target.binary,
                        gpu_shape_counts
                            .as_ref()
                            .expect("gpu shape counts initialized"),
                    )
                    .unwrap_or_else(|e| {
                        eprintln!("GPU search failed: {e}");
                        std::process::exit(1);
                    });
                    hits.extend(gpu_hits);
                    if !hits.is_empty() {
                        break;
                    }
                    k = k.saturating_add(base.arity() as u32);
                    continue;
                }
                #[cfg(not(feature = "gpu"))]
                {
                    eprintln!("GPU search requires --features gpu");
                    std::process::exit(1);
                }
            }
            hits.extend(search_at_k(k, base, &target, &catalan));
            if !hits.is_empty() {
                break;
            }
            k = k.saturating_add(base.arity() as u32);
        }

        if hits.is_empty() {
            eprintln!("  {name}: no hits at K<={max_k}");
            continue;
        }

        let (sexp, k) = &hits[0];
        eprintln!("  {name}: K={k}");

        // Reduce via egglog
        let reduction = match egglog_runner::reduce(&preamble, sexp) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("  {name}: reduction failed: {e}");
                format!("/* reduction failed: {e} */")
            }
        };
        eprintln!("  {name}: reduced to {reduction}");

        cache.insert(
            name.to_string(),
            CachedEntry {
                k: *k,
                sexp: sexp.clone(),
                reduction,
            },
        );
    }

    // Write reductions.csv (all cached entries, preserving those not in current target list)
    let mut reductions_file = fs::File::create(reductions_path).unwrap_or_else(|e| {
        eprintln!("Error creating {reductions_path}: {e}");
        std::process::exit(1);
    });
    writeln!(reductions_file, "target,k,sexp,reduction").unwrap();
    // Write current targets first (in order), then any extras from cache
    let mut written: std::collections::HashSet<String> = std::collections::HashSet::new();
    for name in &target_names {
        if let Some(entry) = cache.get(*name) {
            writeln!(
                reductions_file,
                "{name},{},{},{}",
                entry.k, entry.sexp, entry.reduction
            )
            .unwrap();
            written.insert(name.to_string());
        }
    }
    for (name, entry) in &cache {
        if !written.contains(name) {
            writeln!(
                reductions_file,
                "{name},{},{},{}",
                entry.k, entry.sexp, entry.reduction
            )
            .unwrap();
        }
    }

    // Write bench_c files for all cached entries
    let bn = base.name();
    for name in &target_names {
        let entry = match cache.get(*name) {
            Some(e) => e,
            None => continue,
        };

        let target = match targets::get_target(name) {
            Ok(t) => t,
            Err(_) => continue,
        };

        let is_binary = target.eval_points[0].2 != 97;
        let sig = if is_binary {
            "double x, double y"
        } else {
            "double x"
        };

        let naive_c = sexp_to_c(&entry.sexp, base);
        let naive_path = format!("{bench_dir}/{bn}_{name}.c");
        fs::write(
            &naive_path,
            format!(
                "// {bn}_{name} — naive tree, K={}\n\
                 // Tree: {}\n\
                 #include \"{bn}.h\"\n\n\
                 double {bn}_{name}({sig}) {{\n    return {naive_c};\n}}\n",
                entry.k, entry.sexp
            ),
        )
        .unwrap_or_else(|e| eprintln!("  Error writing {naive_path}: {e}"));

        let reduced_c = sexp_to_c(&entry.reduction, base);
        let reduced_path = format!("{bench_dir}/{bn}_reduced_{name}.c");
        fs::write(
            &reduced_path,
            format!(
                "// {bn}_reduced_{name} — egglog-reduced form\n\
                 // Reduction: {}\n\
                 #include \"{bn}.h\"\n\n\
                 double {bn}_reduced_{name}({sig}) {{\n    return {reduced_c};\n}}\n",
                entry.reduction
            ),
        )
        .unwrap_or_else(|e| eprintln!("  Error writing {reduced_path}: {e}"));
    }

    eprintln!("Wrote {reductions_path} and bench_c files");
}
