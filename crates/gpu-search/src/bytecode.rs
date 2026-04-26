//! Shape → bytecode compiler for GPU evaluation.
//!
//! Converts N-ary tree shapes (enumerated by Fuss-Catalan numbers for
//! arbitrary arity, Catalan for binary) into flat postfix instruction
//! sequences. The bytecode encodes tree SHAPE only — leaf assignment
//! is done per-thread on GPU.
//!
//! Encoding: u8 values
//!   0..num_leaves-1 = Leaf(position_index) — push leaf at this position
//!   255             = Apply                — pop `arity` children, push
//!                                            base(children).
//!
//! Length for an `arity`-ary tree with `num_internal = n` internal
//! `Apply` ops: `num_leaves + num_internal = arity*n + 1` (since
//! `num_leaves = (arity-1)*n + 1`).
//!
//! For binary (`arity = 2`), this is ordinary Catalan enumeration;
//! `compile_shape(2, …)` reproduces the previous binary-only behavior.

/// Opcode for the base-apply operation (arity-polymorphic).
///
/// `OP_EML` is preserved as an alias so equiv_audit / launch_frontier
/// and other binary-era callers compile unchanged. Per-call arity is
/// supplied by the base; the opcode itself is agnostic.
pub const OP_APPLY: u8 = 255;
pub const OP_EML: u8 = OP_APPLY;

/// Compute the Fuss-Catalan table for `arity`-ary trees indexed by
/// internal-node count.
///
/// `fc[n]` is the number of distinct `arity`-ary tree shapes with `n`
/// internal (base-apply) nodes and therefore `(arity - 1) * n + 1`
/// leaves. For `arity = 2`, this reduces to ordinary Catalan numbers:
/// fc[0]=1, fc[1]=1, fc[2]=2, fc[3]=5, fc[4]=14, … For `arity = 3`:
/// fc[0]=1, fc[1]=1, fc[2]=3, fc[3]=12, fc[4]=55, …
///
/// The recurrence for arity `m`:
///   `fc[n] = sum_{(k_1, …, k_m) with sum = n-1} fc[k_1] * … * fc[k_m]`
///
/// `fc[0] = 1` (the single-leaf tree).
pub fn fuss_catalan_table(arity: usize, max_n: usize) -> Vec<u64> {
    assert!(arity >= 2, "arity must be ≥ 2");
    let mut fc = vec![0u64; max_n + 1];
    fc[0] = 1;
    // The recurrence sum over compositions is O(max_n^(arity-1)) naïvely.
    // We implement it iteratively via repeated convolution: after `k`
    // convolutions we have the coefficient of f^(k+1), i.e. the number
    // of trees with k+1 children chosen. For arity m we need m children,
    // so we perform m-1 convolutions starting from f itself.
    for n in 1..=max_n {
        fc[n] = compositions_product_sum(&fc, n - 1, arity);
    }
    fc
}

/// Sum over (k_1 + … + k_parts = target) of fc[k_1] * … * fc[k_parts].
/// Uses memoized recursion to avoid the combinatorial explosion.
fn compositions_product_sum(fc: &[u64], target: usize, parts: usize) -> u64 {
    if parts == 0 {
        return if target == 0 { 1 } else { 0 };
    }
    if parts == 1 {
        return *fc.get(target).unwrap_or(&0);
    }
    let mut total = 0u64;
    for k in 0..=target {
        let head = match fc.get(k) {
            Some(&v) => v,
            None => 0,
        };
        let tail = compositions_product_sum(fc, target - k, parts - 1);
        total = total.saturating_add(head.saturating_mul(tail));
    }
    total
}

/// Compile a single tree shape (identified by its rank in the arity-m
/// enumeration) into bytecode.
///
/// `arity`: base operator arity. For binary bases (EML), use 2.
/// `num_leaves`: number of leaf positions. For arity m with n internal
///               nodes, `num_leaves = (m - 1) * n + 1`.
/// `shape_rank`: index into the enumeration (0 ≤ rank < fc[num_internal]).
/// `fc`: precomputed Fuss-Catalan table matching `arity`.
///
/// Returns a Vec<u8> of length `arity * num_internal + 1`.
pub fn compile_shape(arity: usize, num_leaves: u32, shape_rank: u64, fc: &[u64]) -> Vec<u8> {
    debug_assert!(arity >= 2, "arity must be ≥ 2");
    let n_internal = num_internal(arity, num_leaves);
    let mut bytecode = Vec::with_capacity(arity * n_internal + 1);
    let mut leaf_offset = 0u8;
    compile_shape_inner(
        arity,
        num_leaves,
        shape_rank,
        fc,
        &mut bytecode,
        &mut leaf_offset,
    );
    bytecode
}

/// How many internal nodes does an m-ary tree with `num_leaves` leaves
/// have? `(num_leaves - 1) / (arity - 1)` — must be exact.
fn num_internal(arity: usize, num_leaves: u32) -> usize {
    debug_assert!(arity >= 2);
    let nl = num_leaves as usize;
    debug_assert!(nl >= 1);
    debug_assert!(
        (nl - 1) % (arity - 1) == 0,
        "num_leaves {nl} not valid for arity {arity}: (nl - 1) must be divisible by (arity - 1)"
    );
    (nl - 1) / (arity - 1)
}

fn compile_shape_inner(
    arity: usize,
    num_leaves: u32,
    shape_rank: u64,
    fc: &[u64],
    bytecode: &mut Vec<u8>,
    leaf_offset: &mut u8,
) {
    if num_leaves == 1 {
        bytecode.push(*leaf_offset);
        *leaf_offset += 1;
        return;
    }

    // After emitting the root Apply, the remaining `n_internal - 1`
    // internal nodes are partitioned across the `arity` child subtrees
    // as `(c_0, …, c_{arity-1})` with sum = n_internal - 1 and each
    // c_i ≥ 0. For each partition, the block size is
    // `product of fc[c_i]`. Partitions are enumerated lexicographically
    // with c_0 varying slowest, c_{arity-1} fastest. Within a chosen
    // partition, the rank decomposes via mixed-radix: child i's rank
    // is `(r / suffix[i+1]) % fc[c_i]`.
    let n_internal = num_internal(arity, num_leaves);
    let remaining_internal = n_internal - 1;

    let mut rank = shape_rank;
    let mut partition_buf = vec![0usize; arity];
    let emitted = iterate_partitions(
        fc,
        remaining_internal,
        arity,
        &mut partition_buf,
        0,
        &mut |partition, block| {
            if rank < block {
                // Found the partition. Split rank mixed-radix across
                // the child ranks.
                let mut suffix = vec![1u64; arity + 1];
                for i in (0..arity).rev() {
                    suffix[i] = suffix[i + 1].saturating_mul(fc_saturating(fc, partition[i]));
                }
                let mut r = rank;
                for i in 0..arity {
                    let block_size = suffix[i + 1];
                    let this_rank = if block_size > 0 { r / block_size } else { 0 };
                    r = if block_size > 0 { r % block_size } else { 0 };
                    let c_i = partition[i];
                    let child_leaves = (arity as u32 - 1) * (c_i as u32) + 1;
                    compile_shape_inner(arity, child_leaves, this_rank, fc, bytecode, leaf_offset);
                }
                bytecode.push(OP_APPLY);
                false
            } else {
                rank -= block;
                true
            }
        },
    );
    debug_assert!(
        emitted,
        "shape_rank {shape_rank} out of range for arity={arity}, num_leaves={num_leaves}"
    );
}

fn fc_saturating(fc: &[u64], i: usize) -> u64 {
    fc.get(i).copied().unwrap_or(0)
}

/// Iterate partitions of `remaining` into `parts_left` non-negative
/// integers in lex order (first entry varies slowest). For each
/// complete partition, invoke `callback(partition, block_size)` where
/// `block_size = product of fc[partition[i]]`. Returns `true` when the
/// callback never returned false (iteration exhausted); `false` when
/// the callback requested early termination.
fn iterate_partitions<F>(
    fc: &[u64],
    remaining: usize,
    parts_left: usize,
    partition: &mut [usize],
    depth: usize,
    callback: &mut F,
) -> bool
where
    F: FnMut(&[usize], u64) -> bool,
{
    if parts_left == 1 {
        partition[depth] = remaining;
        // Block size for the FULL partition — every child subtree's
        // fc factor, not just the last one.
        let mut block: u64 = 1;
        for i in 0..=depth {
            block = block.saturating_mul(fc_saturating(fc, partition[i]));
        }
        let emitted = !callback(partition, block);
        return emitted;
    }
    for k in 0..=remaining {
        partition[depth] = k;
        let terminated = iterate_partitions(
            fc,
            remaining - k,
            parts_left - 1,
            partition,
            depth + 1,
            callback,
        );
        if terminated {
            return true;
        }
    }
    false
}

/// Compile every shape for a given number of leaves.
pub fn compile_all_shapes(arity: usize, num_leaves: u32, fc: &[u64]) -> Vec<Vec<u8>> {
    let n = num_internal(arity, num_leaves);
    let num_shapes = fc_saturating(fc, n);
    (0..num_shapes)
        .map(|rank| compile_shape(arity, num_leaves, rank, fc))
        .collect()
}

/// Compile every shape and pack the fixed-width bytecodes
/// contiguously for direct GPU upload.
///
/// Returns `(num_instrs, packed)`, where shape `rank` starts at
/// `rank * num_instrs`. This avoids building a `Vec<Vec<u8>>` in
/// callers that never need to inspect individual shape programs.
pub fn compile_all_shapes_packed(arity: usize, num_leaves: u32, fc: &[u64]) -> (u32, Vec<u8>) {
    let n = num_internal(arity, num_leaves);
    let num_shapes = fc_saturating(fc, n);
    let num_instrs = (arity * n + 1) as u32;
    let mut packed = Vec::with_capacity(num_shapes as usize * num_instrs as usize);
    for rank in 0..num_shapes {
        packed.extend(compile_shape(arity, num_leaves, rank, fc));
    }
    (num_instrs, packed)
}

/// Legacy binary-only shape compile (kept for callers that pass
/// ordinary Catalan tables directly). Equivalent to
/// `compile_shape(2, num_leaves, shape_rank, catalan)`.
pub fn compile_shape_binary(num_leaves: u32, shape_rank: u64, catalan: &[u64]) -> Vec<u8> {
    compile_shape(2, num_leaves, shape_rank, catalan)
}

/// Legacy binary-only all-shapes compile.
pub fn compile_all_shapes_binary(num_leaves: u32, catalan: &[u64]) -> Vec<Vec<u8>> {
    compile_all_shapes(2, num_leaves, catalan)
}

/// CPU stack-machine interpreter for bytecode verification.
/// Evaluates a bytecode program with concrete f64 leaf values.
///
/// `arity`: base operator arity. Pop semantics: `arity` children.
/// `bytecode`: the compiled shape bytecode.
/// `leaf_values`: f64 value for each leaf position (indexed by position).
/// `apply`: closure invoking the base on `arity` child f64s in order.
///
/// Returns the f64 result.
pub fn eval_bytecode_f64_nary<F>(
    arity: usize,
    bytecode: &[u8],
    leaf_values: &[f64],
    mut apply: F,
) -> f64
where
    F: FnMut(&[f64]) -> f64,
{
    let mut stack = [0.0f64; 32];
    let mut sp = 0usize;

    for &op in bytecode {
        if op != OP_APPLY {
            stack[sp] = leaf_values[op as usize];
            sp += 1;
        } else {
            // Pop `arity` children in reverse order of push.
            debug_assert!(sp >= arity);
            let children_start = sp - arity;
            let children = &stack[children_start..sp];
            let result = apply(children);
            sp = children_start;
            stack[sp] = result;
            sp += 1;
        }
    }

    debug_assert_eq!(sp, 1);
    stack[0]
}

/// Legacy binary-EML specialization of `eval_bytecode_f64_nary`.
/// Preserved so existing tests keep working unchanged.
pub fn eval_bytecode_f64(bytecode: &[u8], leaf_values: &[f64]) -> f64 {
    eval_bytecode_f64_nary(2, bytecode, leaf_values, |cs| cs[0].exp() - cs[1].ln())
}

/// Evaluate a tree through the ExprDag using the Catalan unranking.
/// This is a copy of the logic from `crates/search/src/enumerate.rs`
/// used only for test verification.
#[cfg(test)]
fn evaluate_tree_for_test(
    dag: &mut expr_dag::ExprDag,
    num_leaves: u32,
    shape_rank: u64,
    leaf_code: &[u8],
    leaf_offset: &mut usize,
    leaf_values: &[expr_dag::NodeId],
    catalan: &[u64],
) -> expr_dag::NodeId {
    use expr_dag::{Base, Eml};
    let eml = Eml;

    if num_leaves == 1 {
        let t = leaf_code[*leaf_offset] as usize;
        *leaf_offset += 1;
        return leaf_values[t];
    }
    let n = num_leaves as usize;
    let mut remaining = shape_rank;
    let mut left_leaves = 1usize;
    loop {
        let block = catalan[left_leaves - 1].saturating_mul(catalan[n - 1 - left_leaves]);
        if remaining < block {
            let left_rank = remaining / catalan[n - 1 - left_leaves];
            let right_rank = remaining % catalan[n - 1 - left_leaves];
            let left = evaluate_tree_for_test(
                dag,
                left_leaves as u32,
                left_rank,
                leaf_code,
                leaf_offset,
                leaf_values,
                catalan,
            );
            let right = evaluate_tree_for_test(
                dag,
                (n - left_leaves) as u32,
                right_rank,
                leaf_code,
                leaf_offset,
                leaf_values,
                catalan,
            );
            return eml.apply(dag, left, right);
        }
        remaining -= block;
        left_leaves += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn catalan_table(max_n: usize) -> Vec<u64> {
        let mut c = vec![0u64; max_n + 1];
        c[0] = 1;
        for n in 1..=max_n {
            let mut s = 0u64;
            for i in 0..n {
                s = s.saturating_add(c[i].saturating_mul(c[n - 1 - i]));
            }
            c[n] = s;
        }
        c
    }

    #[test]
    fn bytecode_length() {
        let catalan = catalan_table(16);
        // K=3 → 2 leaves, 1 shape, bytecode length 3
        let bc = compile_shape_binary(2, 0, &catalan);
        assert_eq!(bc.len(), 3);

        // K=5 → 3 leaves, 2 shapes, bytecode length 5
        for rank in 0..2 {
            let bc = compile_shape_binary(3, rank, &catalan);
            assert_eq!(bc.len(), 5);
        }

        // K=7 → 4 leaves, 5 shapes, bytecode length 7
        for rank in 0..5 {
            let bc = compile_shape_binary(4, rank, &catalan);
            assert_eq!(bc.len(), 7);
        }
    }

    #[test]
    fn bytecode_leaf_positions_monotonic() {
        let catalan = catalan_table(16);
        for num_leaves in 2..=8u32 {
            let n = num_leaves as usize;
            for rank in 0..catalan[n - 1] {
                let bc = compile_shape_binary(num_leaves, rank, &catalan);
                let mut last_leaf = None;
                for &op in &bc {
                    if op != OP_APPLY {
                        if let Some(prev) = last_leaf {
                            assert!(
                                op > prev,
                                "Non-monotonic leaf at num_leaves={num_leaves}, rank={rank}"
                            );
                        }
                        last_leaf = Some(op);
                    }
                }
            }
        }
    }

    /// Fuss-Catalan table for arity=2 matches ordinary Catalan.
    #[test]
    fn fuss_catalan_matches_catalan_for_arity_2() {
        let catalan = catalan_table(12);
        let fc = fuss_catalan_table(2, 12);
        assert_eq!(catalan, fc);
    }

    /// Arity=3 Fuss-Catalan: 1, 1, 3, 12, 55, 273, 1428, …
    /// (OEIS A001764 with offset 0.)
    #[test]
    fn fuss_catalan_arity_3_known_values() {
        let fc = fuss_catalan_table(3, 8);
        assert_eq!(fc[0], 1);
        assert_eq!(fc[1], 1);
        assert_eq!(fc[2], 3);
        assert_eq!(fc[3], 12);
        assert_eq!(fc[4], 55);
        assert_eq!(fc[5], 273);
        assert_eq!(fc[6], 1428);
        assert_eq!(fc[7], 7752);
    }

    /// Every ternary-tree shape at n=2 internals decodes to bytecode
    /// of length `3n + 1 = 7` with `2n + 1 = 5` leaves.
    #[test]
    fn ternary_bytecode_lengths() {
        let fc = fuss_catalan_table(3, 6);
        for n_internal in 1..=3 {
            let num_leaves = 2 * n_internal + 1;
            for rank in 0..fc[n_internal as usize] {
                let bc = compile_shape(3, num_leaves as u32, rank, &fc);
                assert_eq!(
                    bc.len(),
                    3 * n_internal as usize + 1,
                    "wrong length at n_internal={n_internal} rank={rank}"
                );
                // Exactly `n_internal` Apply ops.
                let ops = bc.iter().filter(|&&b| b == OP_APPLY).count();
                assert_eq!(ops, n_internal as usize);
                // Exactly `2 * n_internal + 1` leaves.
                let leaves = bc.iter().filter(|&&b| b != OP_APPLY).count();
                assert_eq!(leaves, 2 * n_internal as usize + 1);
            }
        }
    }

    /// Every ternary shape emits monotonically-increasing leaf indices.
    #[test]
    fn ternary_leaf_positions_monotonic() {
        let fc = fuss_catalan_table(3, 6);
        for n_internal in 1..=3usize {
            let num_leaves = (2 * n_internal + 1) as u32;
            for rank in 0..fc[n_internal] {
                let bc = compile_shape(3, num_leaves, rank, &fc);
                let mut last_leaf = None;
                for &op in &bc {
                    if op != OP_APPLY {
                        if let Some(prev) = last_leaf {
                            assert!(op > prev, "ternary non-monotonic leaf");
                        }
                        last_leaf = Some(op);
                    }
                }
            }
        }
    }

    #[test]
    fn packed_shape_bytecodes_match_flattened_shape_list() {
        let fc = fuss_catalan_table(3, 3);
        let num_leaves = 5;
        let all = compile_all_shapes(3, num_leaves, &fc);
        let (num_instrs, packed) = compile_all_shapes_packed(3, num_leaves, &fc);
        assert_eq!(num_instrs, all[0].len() as u32);
        let flattened: Vec<u8> = all.into_iter().flatten().collect();
        assert_eq!(packed, flattened);
    }

    /// Exhaustive comparison: bytecode f64 eval matches ExprDag eval for all
    /// (shape, assignment) pairs at K=7 and K=9.
    #[test]
    fn bytecode_matches_exprdag_k7_k9() {
        use expr_dag::{Base, Eml, ExprDag};

        let catalan = catalan_table(16);
        let eml_leaves = Eml.leaves(); // 4 types: One, Var0, Var1, NegInf

        let test_points: Vec<(i64, u64, i64, u64)> = vec![(2, 1, 3, 1), (3, 1, 5, 1), (5, 1, 7, 1)];

        let leaf_kinds: Vec<u8> = eml_leaves
            .iter()
            .map(|l| match l.sexp {
                "(One)" => 0,
                "(Var 0)" => 1,
                "(Var 1)" => 2,
                "(NegInf)" => 3,
                _ => 0,
            })
            .collect();
        let num_types = eml_leaves.len() as u64;

        for k in [7, 9] {
            let num_leaves = (k + 1) / 2;
            let n = num_leaves as usize;
            let num_shapes = catalan[n - 1];
            let num_assignments = num_types.pow(num_leaves);

            let mut dag = ExprDag::new();
            let mut mismatches = 0u64;
            let mut total = 0u64;

            for shape in 0..num_shapes {
                let bc = compile_shape_binary(num_leaves, shape, &catalan);

                for assign in 0..num_assignments {
                    // Decode leaf types
                    let mut leaf_arr = [0u8; 16];
                    let mut tmp = assign;
                    for i in (0..n).rev() {
                        leaf_arr[i] = (tmp % num_types) as u8;
                        tmp /= num_types;
                    }

                    for &(xn, xd, yn, yd) in &test_points {
                        // ExprDag evaluation
                        dag.clear();
                        let mut leaf_values = [expr_dag::NodeId::ZERO; 4];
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
                        let dag_result = evaluate_tree_for_test(
                            &mut dag,
                            num_leaves,
                            shape,
                            &leaf_arr,
                            &mut off,
                            &leaf_values[..leaf_kinds.len()],
                            &catalan,
                        );

                        // Bytecode evaluation with f64
                        let f64_leaf_vals: Vec<f64> = (0..n)
                            .map(|i| {
                                let kind = leaf_kinds[leaf_arr[i] as usize];
                                match kind {
                                    0 => 1.0,
                                    1 => xn as f64 / xd as f64,
                                    2 => yn as f64 / yd as f64,
                                    3 => f64::NEG_INFINITY,
                                    _ => 0.0,
                                }
                            })
                            .collect();
                        let bc_result = eval_bytecode_f64(&bc, &f64_leaf_vals);

                        // Compare: if DAG gives a finite rational, bytecode should
                        // be close. DAG normalization (exp(ln(x))=x, a-a=0, etc.)
                        // can simplify through infinities that f64 can't handle,
                        // so skip cases where bytecode produces NaN/Inf — those
                        // are false negatives the GPU filter handles by rejecting.
                        // The bytecode uses f64 arithmetic which can lose precision
                        // through intermediate overflow/underflow. The ExprDag uses
                        // exact symbolic normalization (exp(ln(x))=x, a-a=0, etc.)
                        // that avoids these issues. We verify that when both produce
                        // a finite nonzero result, they agree. Disagreements where
                        // bytecode gives 0/NaN/Inf are acceptable false negatives
                        // for the GPU filter — CPU verification catches everything.
                        if let expr_dag::Expr::Rat(p, q) = dag.get(dag_result) {
                            let expected = *p as f64 / *q as f64;
                            if bc_result.is_finite()
                                && expected.is_finite()
                                && bc_result != 0.0
                                && expected != 0.0
                            {
                                let rel_err = ((bc_result - expected) / expected).abs();
                                if rel_err > 1e-10 {
                                    mismatches += 1;
                                }
                            }
                        }

                        total += 1;
                    }
                }
            }

            assert_eq!(
                mismatches, 0,
                "K={k}: {mismatches}/{total} mismatches between bytecode and ExprDag"
            );
        }
    }
}
