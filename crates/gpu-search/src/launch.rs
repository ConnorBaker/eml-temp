//! CUDA kernel launch and result collection via cudarc.

use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

use crate::bytecode;
use expr_dag::{Base, ExprDag, Leaf, NodeId};

/// Maximum number of hits the GPU can report per shape launch.
const MAX_HITS: usize = 1_048_576;

/// GPU test point definition for f32 evaluation.
struct GpuTestPoints {
    /// Flat array: [num_points * num_types] — test_vals[pt * num_types + type_idx]
    test_vals: Vec<f32>,
    /// Target values: [num_points]
    targets: Vec<f32>,
    num_points: usize,
}

/// Compute GPU test points for a target.
///
/// Uses points in (0,1) for f32 safety. The plan specifies:
/// - Unary (3 types): x=1/4, x=49/100
/// - Binary (4 types): (x=3/10,y=7/10), (x=4/5,y=1/5)
fn compute_gpu_test_points(target: &crate::TargetDef, leaves: &[Leaf]) -> GpuTestPoints {
    let num_types = leaves.len();

    let leaf_f32 = |l: &Leaf, x: f32, y: f32| -> f32 {
        match l.sexp {
            "(One)" => 1.0f32,
            "(Var 0)" => x,
            "(Var 1)" => y,
            "(NegInf)" => f32::NEG_INFINITY,
            _ => 0.0f32,
        }
    };

    let compute_target_f64 = |desc: &str, x: f64, y: f64| -> f64 {
        match desc {
            "x + y" => x + y,
            "x - y" => x - y,
            "x * y" => x * y,
            "x / y" => x / y,
            "-x" => -x,
            "1/x" => 1.0 / x,
            "x^2" => x * x,
            "x/2" => x / 2.0,
            "sqrt(x)" => x.sqrt(),
            "exp(x)" => x.exp(),
            "ln(x)" => x.ln(),
            _ => f64::NAN,
        }
    };

    let (points, target_vals): (Vec<(f32, f32)>, Vec<f32>) = if target.binary {
        // 4 test points for binary targets — more points dramatically reduces
        // false positives (each point roughly squares the selectivity).
        let pts = vec![
            (0.3f32, 0.7f32),
            (0.8f32, 0.2f32),
            (0.15f32, 0.55f32),
            (0.6f32, 0.4f32),
        ];
        let tgts: Vec<f32> = pts
            .iter()
            .map(|&(x, y)| compute_target_f64(target.desc, x as f64, y as f64) as f32)
            .collect();
        (pts, tgts)
    } else {
        // 4 test points for unary targets
        let pts = vec![
            (0.25f32, 0.0f32),
            (0.49f32, 0.0f32),
            (0.73f32, 0.0f32),
            (0.11f32, 0.0f32),
        ];
        let tgts: Vec<f32> = pts
            .iter()
            .map(|&(x, _)| compute_target_f64(target.desc, x as f64, 0.0) as f32)
            .collect();
        (pts, tgts)
    };

    let num_points = points.len();
    let mut test_vals = Vec::with_capacity(num_points * num_types);
    for &(x, y) in &points {
        for leaf in leaves {
            test_vals.push(leaf_f32(leaf, x, y));
        }
    }

    GpuTestPoints {
        test_vals,
        targets: target_vals,
        num_points,
    }
}

/// Run GPU search for a single K value.
pub fn gpu_search_at_k(
    k: u32,
    base: &dyn Base,
    target: &crate::TargetDef,
    catalan: &[u64],
) -> Result<Vec<(String, u32)>, String> {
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

    eprintln!(
        "  GPU K={k}: {num_shapes} shapes x {num_assignments} assignments = {} trees",
        num_shapes.saturating_mul(num_assignments)
    );

    // Compile all shapes to bytecode
    let all_bytecodes = bytecode::compile_all_shapes(num_leaves, catalan);

    // Initialize CUDA
    let ctx = CudaContext::new(0).map_err(|e| format!("No CUDA device found: {e}"))?;
    let stream = ctx.default_stream();

    // Load PTX
    let ptx = Ptx::from_src(include_str!(concat!(env!("OUT_DIR"), "/kernel.ptx")));
    let module = ctx
        .load_module(ptx)
        .map_err(|e| format!("Failed to load kernel PTX: {e}"))?;
    let func = module
        .load_function("search_kernel")
        .map_err(|e| format!("Kernel function not found: {e}"))?;

    // Compute GPU test points
    let gpu_points = compute_gpu_test_points(target, &leaves);
    let epsilon = 1e-5f32;

    // Upload constant data
    let d_test_vals = stream
        .memcpy_stod(&gpu_points.test_vals)
        .map_err(|e| format!("Failed to upload test_vals: {e}"))?;
    let d_targets = stream
        .memcpy_stod(&gpu_points.targets)
        .map_err(|e| format!("Failed to upload targets: {e}"))?;

    // Allocate hit buffer and counter
    let mut d_hit_ids: CudaSlice<u64> = stream
        .alloc_zeros(MAX_HITS)
        .map_err(|e| format!("Failed to allocate hit buffer: {e}"))?;
    let mut d_hit_count: CudaSlice<u32> = stream
        .alloc_zeros(1)
        .map_err(|e| format!("Failed to allocate hit counter: {e}"))?;

    // Collect all GPU hits across all shapes
    let mut gpu_hits: Vec<(u64, u64)> = Vec::new(); // (shape_rank, assign_id)

    // Grid size is constant across all shapes.
    let block_size = 256u32;
    let grid_size_u64 = (num_assignments + block_size as u64 - 1) / block_size as u64;
    if grid_size_u64 > u32::MAX as u64 {
        return Err(format!(
            "Grid size {grid_size_u64} exceeds u32::MAX at K={k}. \
             Too many assignments ({num_assignments}) for a single kernel launch."
        ));
    }
    let grid_size = grid_size_u64 as u32;
    let cfg = LaunchConfig {
        grid_dim: (grid_size, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };

    for (shape_rank, bc) in all_bytecodes.iter().enumerate() {
        // Upload this shape's bytecode
        let d_bytecode = stream
            .memcpy_stod(bc.as_slice())
            .map_err(|e| format!("Failed to upload bytecode for shape {shape_rank}: {e}"))?;

        // Reset hit counter to zero
        stream
            .memset_zeros(&mut d_hit_count)
            .map_err(|e| format!("Failed to reset hit counter: {e}"))?;

        unsafe {
            stream
                .launch_builder(&func)
                .arg(&d_bytecode)
                .arg(&(bc.len() as i32))
                .arg(&(num_leaves as i32))
                .arg(&(num_types as i32))
                .arg(&num_assignments)
                .arg(&(gpu_points.num_points as i32))
                .arg(&d_test_vals)
                .arg(&d_targets)
                .arg(&epsilon)
                .arg(&mut d_hit_ids)
                .arg(&mut d_hit_count)
                .launch(cfg)
                .map_err(|e| format!("Kernel launch failed for shape {shape_rank}: {e}"))?;
        }

        // Read back hit count
        let hit_count_host = stream
            .memcpy_dtov(&d_hit_count)
            .map_err(|e| format!("Failed to read hit count: {e}"))?;
        let count = hit_count_host[0] as usize;

        if count > 0 {
            let actual_count = count.min(MAX_HITS);
            let hit_ids_host = stream
                .memcpy_dtov(&d_hit_ids)
                .map_err(|e| format!("Failed to read hit IDs: {e}"))?;
            for &assign_id in &hit_ids_host[..actual_count] {
                gpu_hits.push((shape_rank as u64, assign_id));
            }
            if count > MAX_HITS {
                eprintln!(
                    "  WARNING: hit buffer overflow at shape {shape_rank}: {count} hits, only {MAX_HITS} recorded"
                );
            }
        }
    }

    eprintln!(
        "  GPU K={k}: {} candidate hits, verifying on CPU...",
        gpu_hits.len()
    );

    // CPU verification: rebuild each hit tree with ExprDag at integer test points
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

    let mut verified_hits = Vec::new();
    let mut dag = ExprDag::new();

    for &(shape_rank, assign_id) in &gpu_hits {
        // Decode leaf assignment
        let mut leaf_arr = [0u8; 16];
        let mut tmp = assign_id;
        for i in (0..n).rev() {
            leaf_arr[i] = (tmp % num_types) as u8;
            tmp /= num_types;
        }

        let mut all_matched = true;
        for (pi, &(xn, xd, yn, yd)) in target.eval_points.iter().enumerate() {
            dag.clear();
            let mut leaf_values = [NodeId::ZERO; 4];
            for (i, &kind) in leaf_kinds.iter().enumerate() {
                leaf_values[i] = match kind {
                    0 => dag.rat(1, 1),
                    1 => dag.rat(xn, xd),
                    2 => dag.rat(yn, yd),
                    3 => dag.neginf(),
                    _ => dag.rat(0, 1),
                };
            }
            let mut off = 0;
            let result = crate::evaluate_tree_for_verify(
                base,
                &mut dag,
                num_leaves,
                shape_rank,
                &leaf_arr,
                &mut off,
                &leaf_values[..leaf_kinds.len()],
                catalan,
            );
            let ok = match &target.targets[pi] {
                crate::TargetMatch::Rat(p, q) => dag.is_rat(result, *p, *q),
                crate::TargetMatch::Dag(f) => result == f(&mut dag, leaf_values[1], leaf_values[2]),
            };
            if !ok {
                all_matched = false;
                break;
            }
        }

        if all_matched {
            let leaf_arr_vec: Vec<u8> = (0..n).map(|i| leaf_arr[i]).collect();
            let mut off = 0;
            let sexp = crate::format_tree_sexp_for_verify(
                base,
                &leaves,
                num_leaves,
                shape_rank,
                &leaf_arr_vec,
                &mut off,
                catalan,
            );
            eprintln!("  *** HIT (GPU-verified): K={k} {sexp}");
            verified_hits.push((sexp, k));
        }
    }

    Ok(verified_hits)
}
