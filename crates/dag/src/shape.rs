//! Shared full N-ary tree shape enumeration.
//!
//! The CPU search evaluator and GPU bytecode compiler both unrank the same
//! Fuss-Catalan shape space. Keeping the table and child-plan logic here makes
//! the enumeration contract a single implementation instead of two copies that
//! can drift.

/// Maximum arity handled without heap allocation in child-plan construction.
///
/// EML and TT use arities 2 and 3. The fallback path below remains generic for
/// larger experimental bases, but common production paths stay stack-only.
pub const MAX_STACK_ARITY: usize = 8;

/// Child subtree plan for one full N-ary internal node.
///
/// Each entry is `(num_child_leaves, child_shape_rank)`.
#[derive(Clone, Debug)]
pub struct ChildPlan {
    len: usize,
    stack: [(u32, u64); MAX_STACK_ARITY],
    heap: Option<Vec<(u32, u64)>>,
}

impl ChildPlan {
    fn from_stack(len: usize, stack: [(u32, u64); MAX_STACK_ARITY]) -> Self {
        Self {
            len,
            stack,
            heap: None,
        }
    }

    fn from_heap(heap: Vec<(u32, u64)>) -> Self {
        Self {
            len: heap.len(),
            stack: [(0, 0); MAX_STACK_ARITY],
            heap: Some(heap),
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn get(&self, idx: usize) -> Option<(u32, u64)> {
        if idx >= self.len {
            return None;
        }
        Some(match &self.heap {
            Some(heap) => heap[idx],
            None => self.stack[idx],
        })
    }

    pub fn iter(&self) -> ChildPlanIter<'_> {
        ChildPlanIter { plan: self, idx: 0 }
    }
}

pub struct ChildPlanIter<'a> {
    plan: &'a ChildPlan,
    idx: usize,
}

impl Iterator for ChildPlanIter<'_> {
    type Item = (u32, u64);

    fn next(&mut self) -> Option<Self::Item> {
        let item = self.plan.get(self.idx)?;
        self.idx += 1;
        Some(item)
    }
}

/// Compute the Fuss-Catalan shape-count table for full `arity`-ary trees.
///
/// Entry `fc[n]` is the number of distinct shapes with `n` internal base nodes.
/// For arity 2 this is the ordinary Catalan sequence; for arity 3 it starts
/// `1, 1, 3, 12, 55, ...`.
pub fn fuss_catalan_table(arity: usize, max_n: usize) -> Vec<u64> {
    assert!(arity >= 2, "arity must be at least 2");
    let mut fc = vec![0u64; max_n + 1];
    fc[0] = 1;
    for n in 1..=max_n {
        fc[n] = compositions_product_sum(&fc, n - 1, arity);
    }
    fc
}

fn compositions_product_sum(fc: &[u64], target: usize, parts: usize) -> u64 {
    if parts == 0 {
        return u64::from(target == 0);
    }
    if parts == 1 {
        return shape_count(fc, target);
    }
    let mut total = 0u64;
    for head in 0..=target {
        total = total.saturating_add(
            shape_count(fc, head).saturating_mul(compositions_product_sum(
                fc,
                target - head,
                parts - 1,
            )),
        );
    }
    total
}

/// How many internal nodes does a full `arity`-ary tree with `num_leaves`
/// leaves have?
pub fn num_internal(arity: usize, num_leaves: u32) -> usize {
    assert!(arity >= 2, "arity must be at least 2");
    let leaves = num_leaves as usize;
    assert!(leaves >= 1, "num_leaves must be at least 1");
    assert_eq!(
        (leaves - 1) % (arity - 1),
        0,
        "num_leaves {leaves} is invalid for arity {arity}"
    );
    (leaves - 1) / (arity - 1)
}

#[inline(always)]
pub fn child_leaves_for_internal(arity: usize, child_internal: usize) -> u32 {
    ((arity - 1) * child_internal + 1) as u32
}

#[inline(always)]
pub fn shape_count(shape_counts: &[u64], internal: usize) -> u64 {
    shape_counts.get(internal).copied().unwrap_or(0)
}

/// Unrank one internal node into its ordered child subtree shapes.
pub fn child_plan(
    arity: usize,
    num_leaves: u32,
    shape_rank: u64,
    shape_counts: &[u64],
) -> ChildPlan {
    assert!(arity >= 2, "arity must be at least 2");
    if arity <= MAX_STACK_ARITY {
        child_plan_stack(arity, num_leaves, shape_rank, shape_counts)
    } else {
        child_plan_heap(arity, num_leaves, shape_rank, shape_counts)
    }
}

/// Const-generic child-plan unranking for compile-time-known arity.
///
/// This is the allocation-free path used by hot CPU enumeration for supported
/// bases. The dynamic [`child_plan`] API remains available for formatting,
/// tests, and genuinely runtime-selected experimental arities.
#[inline(always)]
pub fn child_plan_fixed<const ARITY: usize>(
    num_leaves: u32,
    shape_rank: u64,
    shape_counts: &[u64],
) -> [(u32, u64); ARITY] {
    assert!(ARITY >= 2, "arity must be at least 2");
    let internal = num_internal(ARITY, num_leaves);
    assert!(internal > 0, "child_plan requires an internal node");

    let mut rank = shape_rank;
    let mut partition = [0usize; ARITY];
    assert!(
        find_partition_fixed::<ARITY>(shape_counts, internal - 1, 0, &mut partition, &mut rank),
        "shape_rank {shape_rank} out of range for arity={ARITY}, leaves={num_leaves}"
    );

    let mut suffix = [1u64; ARITY];
    if ARITY > 1 {
        for i in (0..(ARITY - 1)).rev() {
            suffix[i] = suffix[i + 1].saturating_mul(shape_count(shape_counts, partition[i + 1]));
        }
    }

    let mut out = [(0u32, 0u64); ARITY];
    let mut child_rank = rank;
    for i in 0..ARITY {
        let divisor = suffix[i];
        let rank_i = if divisor == 0 {
            0
        } else {
            child_rank / divisor
        };
        child_rank = if divisor == 0 {
            0
        } else {
            child_rank % divisor
        };
        out[i] = (child_leaves_for_internal(ARITY, partition[i]), rank_i);
    }
    out
}

#[inline(always)]
pub fn child_plan_fixed_ternary(
    num_leaves: u32,
    shape_rank: u64,
    shape_counts: &[u64],
) -> [(u32, u64); 3] {
    let internal = num_internal(3, num_leaves);
    assert!(internal > 0, "child_plan requires an internal node");
    let mut rank = shape_rank;
    let mut out = [(0u32, 0u64); 3];
    let remaining = internal - 1;
    for a_internal in 0..=remaining {
        for b_internal in 0..=(remaining - a_internal) {
            let c_internal = remaining - a_internal - b_internal;
            let b_count = shape_count(shape_counts, b_internal);
            let c_count = shape_count(shape_counts, c_internal);
            let suffix_bc = b_count.saturating_mul(c_count);
            let block = shape_count(shape_counts, a_internal).saturating_mul(suffix_bc);
            if rank < block {
                let rank_a = if suffix_bc == 0 { 0 } else { rank / suffix_bc };
                let rem = if suffix_bc == 0 { 0 } else { rank % suffix_bc };
                let rank_b = if c_count == 0 { 0 } else { rem / c_count };
                let rank_c = if c_count == 0 { 0 } else { rem % c_count };
                out[0] = (child_leaves_for_internal(3, a_internal), rank_a);
                out[1] = (child_leaves_for_internal(3, b_internal), rank_b);
                out[2] = (child_leaves_for_internal(3, c_internal), rank_c);
                return out;
            }
            rank -= block;
        }
    }
    panic!("shape_rank {shape_rank} out of range for ternary internal={internal}");
}

fn find_partition_fixed<const ARITY: usize>(
    shape_counts: &[u64],
    remaining: usize,
    depth: usize,
    partition: &mut [usize; ARITY],
    rank: &mut u64,
) -> bool {
    if depth == ARITY - 1 {
        partition[depth] = remaining;
        let mut block = 1u64;
        for &internal in partition.iter() {
            block = block.saturating_mul(shape_count(shape_counts, internal));
        }
        if *rank < block {
            return true;
        }
        *rank -= block;
        return false;
    }

    for internal in 0..=remaining {
        partition[depth] = internal;
        if find_partition_fixed::<ARITY>(
            shape_counts,
            remaining - internal,
            depth + 1,
            partition,
            rank,
        ) {
            return true;
        }
    }
    false
}

fn child_plan_stack(
    arity: usize,
    num_leaves: u32,
    shape_rank: u64,
    shape_counts: &[u64],
) -> ChildPlan {
    let internal = num_internal(arity, num_leaves);
    assert!(internal > 0, "child_plan requires an internal node");

    let mut rank = shape_rank;
    let mut partition = [0usize; MAX_STACK_ARITY];
    assert!(
        find_partition_stack(
            shape_counts,
            internal - 1,
            arity,
            0,
            &mut partition,
            &mut rank,
        ),
        "shape_rank {shape_rank} out of range for arity={arity}, leaves={num_leaves}"
    );

    let mut suffix = [1u64; MAX_STACK_ARITY + 1];
    for i in (0..arity).rev() {
        suffix[i] = suffix[i + 1].saturating_mul(shape_count(shape_counts, partition[i]));
    }

    let mut out = [(0u32, 0u64); MAX_STACK_ARITY];
    let mut child_rank = rank;
    for i in 0..arity {
        let divisor = suffix[i + 1];
        let rank_i = if divisor == 0 {
            0
        } else {
            child_rank / divisor
        };
        child_rank = if divisor == 0 {
            0
        } else {
            child_rank % divisor
        };
        out[i] = (child_leaves_for_internal(arity, partition[i]), rank_i);
    }
    ChildPlan::from_stack(arity, out)
}

fn find_partition_stack(
    shape_counts: &[u64],
    remaining: usize,
    arity: usize,
    depth: usize,
    partition: &mut [usize; MAX_STACK_ARITY],
    rank: &mut u64,
) -> bool {
    if depth == arity - 1 {
        partition[depth] = remaining;
        let mut block = 1u64;
        for &internal in partition.iter().take(arity) {
            block = block.saturating_mul(shape_count(shape_counts, internal));
        }
        if *rank < block {
            return true;
        }
        *rank -= block;
        return false;
    }

    for internal in 0..=remaining {
        partition[depth] = internal;
        if find_partition_stack(
            shape_counts,
            remaining - internal,
            arity,
            depth + 1,
            partition,
            rank,
        ) {
            return true;
        }
    }
    false
}

fn child_plan_heap(
    arity: usize,
    num_leaves: u32,
    shape_rank: u64,
    shape_counts: &[u64],
) -> ChildPlan {
    let internal = num_internal(arity, num_leaves);
    assert!(internal > 0, "child_plan requires an internal node");

    let mut rank = shape_rank;
    let mut partition = vec![0usize; arity];
    assert!(
        find_partition_heap(
            shape_counts,
            internal - 1,
            arity,
            0,
            &mut partition,
            &mut rank,
        ),
        "shape_rank {shape_rank} out of range for arity={arity}, leaves={num_leaves}"
    );

    let mut suffix = vec![1u64; arity + 1];
    for i in (0..arity).rev() {
        suffix[i] = suffix[i + 1].saturating_mul(shape_count(shape_counts, partition[i]));
    }

    let mut child_rank = rank;
    let children = partition
        .iter()
        .enumerate()
        .map(|(i, &child_internal)| {
            let divisor = suffix[i + 1];
            let rank_i = if divisor == 0 {
                0
            } else {
                child_rank / divisor
            };
            child_rank = if divisor == 0 {
                0
            } else {
                child_rank % divisor
            };
            (child_leaves_for_internal(arity, child_internal), rank_i)
        })
        .collect();
    ChildPlan::from_heap(children)
}

fn find_partition_heap(
    shape_counts: &[u64],
    remaining: usize,
    arity: usize,
    depth: usize,
    partition: &mut [usize],
    rank: &mut u64,
) -> bool {
    if depth == arity - 1 {
        partition[depth] = remaining;
        let block = partition.iter().fold(1u64, |acc, &internal| {
            acc.saturating_mul(shape_count(shape_counts, internal))
        });
        if *rank < block {
            return true;
        }
        *rank -= block;
        return false;
    }

    for internal in 0..=remaining {
        partition[depth] = internal;
        if find_partition_heap(
            shape_counts,
            remaining - internal,
            arity,
            depth + 1,
            partition,
            rank,
        ) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuss_catalan_binary_and_ternary_known_values() {
        assert_eq!(&fuss_catalan_table(2, 4), &[1, 1, 2, 5, 14]);
        assert_eq!(&fuss_catalan_table(3, 4), &[1, 1, 3, 12, 55]);
    }

    #[test]
    fn child_plan_binary_matches_catalan_order() {
        let shapes = fuss_catalan_table(2, 4);
        let plan = child_plan(2, 4, 3, &shapes);
        let children: Vec<_> = plan.iter().collect();
        assert_eq!(children, vec![(3, 0), (1, 0)]);
    }

    #[test]
    fn child_plan_ternary_rank_order_is_stable() {
        let shapes = fuss_catalan_table(3, 4);
        let plans: Vec<Vec<_>> = (0..3)
            .map(|rank| child_plan(3, 5, rank, &shapes).iter().collect())
            .collect();
        assert_eq!(
            plans,
            vec![
                vec![(1, 0), (1, 0), (3, 0)],
                vec![(1, 0), (3, 0), (1, 0)],
                vec![(3, 0), (1, 0), (1, 0)],
            ]
        );
    }

    #[test]
    fn child_plan_heap_fallback_handles_large_arity() {
        let arity = MAX_STACK_ARITY + 1;
        let shapes = fuss_catalan_table(arity, 2);

        let first: Vec<_> = child_plan(arity, 17, 0, &shapes).iter().collect();
        assert_eq!(first.len(), arity);
        assert_eq!(
            first,
            vec![
                (1, 0),
                (1, 0),
                (1, 0),
                (1, 0),
                (1, 0),
                (1, 0),
                (1, 0),
                (1, 0),
                (9, 0),
            ]
        );

        let last: Vec<_> = child_plan(arity, 17, (arity - 1) as u64, &shapes)
            .iter()
            .collect();
        assert_eq!(
            last,
            vec![
                (9, 0),
                (1, 0),
                (1, 0),
                (1, 0),
                (1, 0),
                (1, 0),
                (1, 0),
                (1, 0),
                (1, 0),
            ]
        );
    }

    #[test]
    fn child_plan_fixed_matches_dynamic_for_common_and_large_arities() {
        let binary = fuss_catalan_table(2, 4);
        assert_eq!(
            child_plan_fixed::<2>(4, 3, &binary).to_vec(),
            child_plan(2, 4, 3, &binary).iter().collect::<Vec<_>>()
        );

        let ternary = fuss_catalan_table(3, 4);
        assert_eq!(
            child_plan_fixed::<3>(5, 2, &ternary).to_vec(),
            child_plan(3, 5, 2, &ternary).iter().collect::<Vec<_>>()
        );

        let arity = MAX_STACK_ARITY + 1;
        let large = fuss_catalan_table(arity, 2);
        assert_eq!(
            child_plan_fixed::<9>(17, 4, &large).to_vec(),
            child_plan(arity, 17, 4, &large).iter().collect::<Vec<_>>()
        );
    }
}
