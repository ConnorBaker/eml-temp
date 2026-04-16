#include <cstdint>
#include <cmath>

#define MAX_HITS 1048576  // 1M hits buffer

extern "C" __global__ void search_kernel(
    const uint8_t* __restrict__ bytecode,   // this shape's bytecode
    int            num_instrs,              // bytecode length
    int            num_leaves,
    int            num_types,               // 3 or 4
    uint64_t       num_assignments,         // num_types ^ num_leaves
    int            num_points,              // 2-3 test points
    const float*   __restrict__ test_vals,  // [num_points * num_types]
    const float*   __restrict__ targets,    // [num_points]
    float          epsilon,
    // Output
    uint64_t*      hit_assign_ids,
    uint32_t*      hit_count
)
{
    uint64_t assign_id = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (assign_id >= num_assignments) return;

    // Decode leaf types from assign_id (base-N digits)
    uint8_t leaf_types[16]; // max 16 leaves for K<=31
    uint64_t tmp = assign_id;
    for (int i = num_leaves - 1; i >= 0; i--) {
        leaf_types[i] = tmp % num_types;
        tmp /= num_types;
    }

    for (int pt = 0; pt < num_points; pt++) {
        float stack[16];
        int sp = 0;

        for (int i = 0; i < num_instrs; i++) {
            uint8_t op = __ldg(&bytecode[i]);
            if (op < 128) { // Leaf(position_index)
                int type_idx = leaf_types[op];
                stack[sp++] = __ldg(&test_vals[pt * num_types + type_idx]);
            } else { // Eml
                float right = stack[--sp];
                float left  = stack[--sp];
                stack[sp++] = fminf(expf(left), 1e30f) - logf(right);
            }
        }

        float result = stack[0];
        // NaN/Inf check: NaN comparisons are always false, so
        // fabsf(NaN - target) < epsilon is false. No special handling needed.
        if (fabsf(result - __ldg(&targets[pt])) >= epsilon) return;
    }

    // All test points matched
    uint32_t idx = atomicAdd(hit_count, 1);
    if (idx < MAX_HITS) {
        hit_assign_ids[idx] = assign_id;
    }
}
