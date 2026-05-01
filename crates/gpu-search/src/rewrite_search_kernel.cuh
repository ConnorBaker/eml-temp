#pragma once

#include "rewrite_kernel_config.cuh"

// Generic batched search loop over a Basis/Runtime pair.
// Basis is expected to provide:
//   - using runtime
//   - using Leaf
//   - static constexpr int ARITY  (operator arity: 2 for EML, 3 for TT, …)
//   - template <uint32_t TARGET_VARS, LeafPolicy POLICY> leaf_at(index)
//   - template <uint32_t TARGET_VARS, LeafPolicy POLICY> num_leaf_types()
//   - max_target_id()
//   - build_target(state*, target_id)
//   - template <LeafPolicy POLICY> leaf_expr(state*, leaf)
//   - combine(state*, const expr_type* children)  (ARITY children)
//
// Runtime is expected to provide:
//   - using state_type
//   - using expr_type
//   - init(state*)
//   - is_undef(expr)
//   - overflowed(state)
//   - undef_expr()

template <class Basis, uint32_t TARGET_VARS, LeafPolicy POLICY>
__device__ void search_kernel_batched_impl(
    const uint8_t* __restrict__ all_bytecodes,
    uint32_t       num_instrs,
    uint32_t       num_leaves,
    uint32_t       num_shapes,
    uint64_t       assignments_per_shape,
    uint32_t       target_id,
    uint64_t*      hit_global_ids,
    uint32_t*      hit_count,
    uint32_t*      overflow_count
) {
    using Runtime = typename Basis::runtime;
    using State = typename Runtime::state_type;
    using Expr  = typename Runtime::expr_type;

    constexpr uint32_t NUM_TYPES = Basis::template num_leaf_types<TARGET_VARS, POLICY>();

    uint64_t global_id = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    uint64_t shape_idx, assign_id;
    if constexpr (NUM_TYPES == 4) {
        uint32_t shift = 2 * num_leaves;
        shape_idx = global_id >> shift;
        assign_id = global_id & ((uint64_t{1} << shift) - 1);
    } else {
        shape_idx = global_id / assignments_per_shape;
        assign_id = global_id % assignments_per_shape;
    }

    if (shape_idx >= num_shapes) return;
    if (target_id > Basis::max_target_id()) [[unlikely]] return;

    const uint8_t* bytecode = &all_bytecodes[shape_idx * num_instrs];

    State state;
    Runtime::init(&state);

    Expr target_root = Basis::build_target(&state, target_id);

    uint8_t leaf_types[MAX_LEAVES];
    uint64_t tmp = assign_id;
    for (uint32_t i = num_leaves; i-- > 0; ) {
        leaf_types[i] = tmp % NUM_TYPES;
        tmp /= NUM_TYPES;
    }

    Expr type_nodes[NUM_TYPES];
    for (uint32_t t = 0; t < NUM_TYPES; t++)
        type_nodes[t] =
            Basis::template leaf_expr<POLICY>(&state, Basis::template leaf_at<TARGET_VARS, POLICY>(t));

    Expr stack[MAX_LEAVES];
    int sp = 0;

    constexpr int K_ARITY = Basis::ARITY;
    for (uint32_t i = 0; i < num_instrs; i++) {
        uint8_t op = __ldg(&bytecode[i]);
        if (op < 128) {
            stack[sp++] = type_nodes[leaf_types[op]];
        } else {
            // Pop ARITY children in reverse push order (stack top =
            // rightmost child). The #pragma unroll hint keeps this
            // loop fully inlined for compile-time-known ARITY.
            Expr children[K_ARITY];
            #pragma unroll
            for (int k = K_ARITY - 1; k >= 0; k--) children[k] = stack[--sp];
            Expr result = Basis::combine(&state, children);
            stack[sp++] = result;
            if (Runtime::is_undef(result)) [[unlikely]] { stack[0] = Runtime::undef_expr(); break; }
        }
    }

    if (Runtime::overflowed(state)) [[unlikely]] { atomicAdd(overflow_count, 1); return; }
    if (stack[0] == target_root) [[unlikely]] {
        uint32_t idx = atomicAdd(hit_count, 1);
        if (idx < MAX_HITS) hit_global_ids[idx] = global_id;
    }
}
