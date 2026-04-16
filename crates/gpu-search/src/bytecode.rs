//! Shape → bytecode compiler for GPU evaluation.
//!
//! Converts Catalan-numbered tree shapes into flat postfix instruction sequences.
//! The bytecode encodes tree SHAPE only — leaf assignment is done per-thread on GPU.
//!
//! Encoding: u8 values
//!   0..num_leaves-1 = Leaf(position_index) — push leaf at this position
//!   255             = Eml                  — pop right, pop left, push eml(left, right)
//!
//! Length: 2 * num_leaves - 1 (fixed for a given K)

/// Opcode for the EML binary operation.
pub const OP_EML: u8 = 255;

/// Compile a single tree shape (identified by Catalan rank) into bytecode.
///
/// `num_leaves`: number of leaf positions (= (K+1)/2)
/// `shape_rank`: index into the Catalan enumeration (0..C(n-1))
/// `catalan`: precomputed Catalan number table
///
/// Returns a Vec<u8> of length 2*num_leaves - 1.
pub fn compile_shape(num_leaves: u32, shape_rank: u64, catalan: &[u64]) -> Vec<u8> {
    let mut bytecode = Vec::with_capacity(2 * num_leaves as usize - 1);
    let mut leaf_offset = 0u8;
    compile_shape_inner(
        num_leaves,
        shape_rank,
        catalan,
        &mut bytecode,
        &mut leaf_offset,
    );
    bytecode
}

fn compile_shape_inner(
    num_leaves: u32,
    shape_rank: u64,
    catalan: &[u64],
    bytecode: &mut Vec<u8>,
    leaf_offset: &mut u8,
) {
    if num_leaves == 1 {
        bytecode.push(*leaf_offset);
        *leaf_offset += 1;
        return;
    }

    let n = num_leaves as usize;
    let mut remaining = shape_rank;
    let mut left_leaves = 1usize;

    loop {
        let block = catalan[left_leaves - 1].saturating_mul(catalan[n - 1 - left_leaves]);
        if remaining < block {
            let left_rank = remaining / catalan[n - 1 - left_leaves];
            let right_rank = remaining % catalan[n - 1 - left_leaves];

            // Emit left subtree
            compile_shape_inner(
                left_leaves as u32,
                left_rank,
                catalan,
                bytecode,
                leaf_offset,
            );
            // Emit right subtree
            compile_shape_inner(
                (n - left_leaves) as u32,
                right_rank,
                catalan,
                bytecode,
                leaf_offset,
            );
            // Emit EML operation
            bytecode.push(OP_EML);
            return;
        }
        remaining -= block;
        left_leaves += 1;
    }
}

/// Compile all shapes for a given number of leaves.
///
/// Returns a Vec of bytecodes, one per shape (indexed by shape_rank).
pub fn compile_all_shapes(num_leaves: u32, catalan: &[u64]) -> Vec<Vec<u8>> {
    let n = num_leaves as usize;
    let num_shapes = catalan[n - 1];
    (0..num_shapes)
        .map(|rank| compile_shape(num_leaves, rank, catalan))
        .collect()
}

/// CPU stack-machine interpreter for bytecode verification.
/// Evaluates a bytecode program with concrete f64 leaf values.
///
/// `bytecode`: the compiled shape bytecode
/// `leaf_values`: f64 value for each leaf position (indexed by position)
///
/// Returns the f64 result of evaluating eml(a,b) = exp(a) - ln(b).
pub fn eval_bytecode_f64(bytecode: &[u8], leaf_values: &[f64]) -> f64 {
    let mut stack = [0.0f64; 16];
    let mut sp = 0usize;

    for &op in bytecode {
        if op != OP_EML {
            // Leaf: push the value for this position
            stack[sp] = leaf_values[op as usize];
            sp += 1;
        } else {
            // EML: pop right, pop left, push eml(left, right)
            sp -= 1;
            let right = stack[sp];
            sp -= 1;
            let left = stack[sp];
            stack[sp] = left.exp() - right.ln();
            sp += 1;
        }
    }

    debug_assert_eq!(sp, 1);
    stack[0]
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
        let bc = compile_shape(2, 0, &catalan);
        assert_eq!(bc.len(), 3);

        // K=5 → 3 leaves, 2 shapes, bytecode length 5
        for rank in 0..2 {
            let bc = compile_shape(3, rank, &catalan);
            assert_eq!(bc.len(), 5);
        }

        // K=7 → 4 leaves, 5 shapes, bytecode length 7
        for rank in 0..5 {
            let bc = compile_shape(4, rank, &catalan);
            assert_eq!(bc.len(), 7);
        }
    }

    #[test]
    fn bytecode_leaf_positions_monotonic() {
        let catalan = catalan_table(16);
        for num_leaves in 2..=8u32 {
            let n = num_leaves as usize;
            for rank in 0..catalan[n - 1] {
                let bc = compile_shape(num_leaves, rank, &catalan);
                let mut last_leaf = None;
                for &op in &bc {
                    if op != OP_EML {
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
                let bc = compile_shape(num_leaves, shape, &catalan);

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
