#pragma once

#include <cstddef>

#include "../src/rewrite_kernel_config.cuh"
#include "../src/search_basis_common.cuh"

namespace gpu_search_tests {

template <class Basis, uint32_t TARGET_VARS, size_t VarCount>
[[nodiscard]] __forceinline__ __device__
bool full_extended_real_leaf_roundtrip(
    typename Basis::state_type* s,
    const typename Basis::expr_type (&vars)[VarCount]) {
    using Expr = typename Basis::expr_type;
    using Leaf = typename Basis::Leaf;
    using Traits = backend::gpu::BasisTraits<typename Basis::tag>;

    constexpr uint32_t kVars = search_basis::target_var_count<TARGET_VARS>();
    static_assert(VarCount == kVars, "var expression table must match TARGET_VARS");

    if (Basis::template num_leaf_types<TARGET_VARS, LeafPolicy::FullExtendedReal>()
        != kVars + 4) {
        return false;
    }

    if (Basis::template leaf_at<TARGET_VARS, LeafPolicy::FullExtendedReal>(0)
            != Leaf::NEGINF
        || Basis::template leaf_at<TARGET_VARS, LeafPolicy::FullExtendedReal>(1)
            != Leaf::ZERO
        || Basis::template leaf_at<TARGET_VARS, LeafPolicy::FullExtendedReal>(2)
            != Leaf::ONE
        || Basis::template leaf_at<TARGET_VARS, LeafPolicy::FullExtendedReal>(3)
            != Leaf::POSINF) {
        return false;
    }

    const Expr expected_constants[] = {
        Traits::neg_inf_expr(),
        Traits::rat_zero_expr(),
        Traits::rat_one_expr(),
        Traits::pos_inf_expr(),
    };
    for (uint32_t idx = 0; idx < 4; ++idx) {
        if (Basis::template leaf_expr<LeafPolicy::FullExtendedReal>(
                s, Basis::template leaf_at<TARGET_VARS, LeafPolicy::FullExtendedReal>(idx))
            != expected_constants[idx]) {
            return false;
        }
    }
    for (uint32_t idx = 0; idx < kVars; ++idx) {
        if (Basis::template leaf_expr<LeafPolicy::FullExtendedReal>(
                s, Basis::template leaf_at<TARGET_VARS, LeafPolicy::FullExtendedReal>(idx + 4))
            != vars[idx]) {
            return false;
        }
    }
    return true;
}

}  // namespace gpu_search_tests
