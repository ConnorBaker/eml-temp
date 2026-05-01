#pragma once

#include <concepts>
#include <cstdint>
#include <tuple>

#include "backend/gpu/basis_traits.cuh"
#include "rewrite_kernel_config.cuh"
#include "syntax/core.cuh"

// Common target construction for search bases. A Basis supplies runtime,
// state_type, expr_type, and a backend::gpu::BasisTraits tag. The target
// list is generated from expr_dag::target_catalog so host target names/vars
// and device target order share one source.

namespace search_basis {

template <class Basis>
using Traits = backend::gpu::BasisTraits<typename Basis::tag>;

template <class Basis>
[[nodiscard]] __forceinline__ __device__
static typename Basis::expr_type zero() {
    return Traits<Basis>::rat_zero_expr();
}

template <class Basis>
[[nodiscard]] __forceinline__ __device__
static typename Basis::expr_type one() {
    return Traits<Basis>::rat_one_expr();
}

template <class Basis>
[[nodiscard]] __forceinline__ __device__
static typename Basis::expr_type rat(typename Basis::state_type* s, int8_t value) {
    if (value == 0) return zero<Basis>();
    if (value == 1) return one<Basis>();
    return Traits<Basis>::template intern_for<typename Traits<Basis>::rat_kind>(
        s, value, 0);
}

template <class Basis>
[[nodiscard]] __forceinline__ __device__
static typename Basis::expr_type neginf() {
    return Traits<Basis>::neg_inf_expr();
}

template <class Basis>
[[nodiscard]] __forceinline__ __device__
static typename Basis::expr_type posinf() {
    return Traits<Basis>::pos_inf_expr();
}

template <class Basis, uint8_t I>
[[nodiscard]] __forceinline__ __device__
static typename Basis::expr_type var() {
    return Traits<Basis>::template var_expr<I>();
}

#include "generated_search_targets.cuh"

template <class Basis, class T>
concept TargetC = requires(typename Basis::state_type* s) {
    { T::build(s) } -> std::same_as<typename Basis::expr_type>;
};

template <class Basis, class... Ts>
constexpr bool all_targets_valid(std::tuple<Ts...>) {
    return (TargetC<Basis, Ts> && ...);
}

template <class Basis, class Head, class... Tail>
[[nodiscard]] __forceinline__ __device__
typename Basis::expr_type build_target_impl(
    typename Basis::state_type* s,
    uint32_t id,
    std::tuple<Head, Tail...>) {
    if (id == index_of_v<Head, typename Basis::Targets>) return Head::build(s);
    if constexpr (sizeof...(Tail) > 0)
        return build_target_impl<Basis>(s, id, std::tuple<Tail...>{});
    __builtin_unreachable();
}

template <class Basis>
[[nodiscard]] __forceinline__ __device__
typename Basis::expr_type build_target(typename Basis::state_type* s, uint32_t target_id) {
    return build_target_impl<Basis>(s, target_id, typename Basis::Targets{});
}

template <class Basis>
[[nodiscard]] __forceinline__ __host__ __device__
static constexpr uint32_t max_target_id() {
    return static_cast<uint32_t>(std::tuple_size_v<typename Basis::Targets> - 1);
}

template <TargetVars VARS>
[[nodiscard]] __forceinline__ __host__ __device__
static constexpr uint32_t target_var_count() {
    return static_cast<uint32_t>(VARS);
}

template <class Basis, TargetVars VARS>
[[nodiscard]] __forceinline__ __host__ __device__
static constexpr bool target_vars_supported() {
    constexpr uint32_t vars = target_var_count<VARS>();
    return vars >= 1 && vars <= Basis::MAX_TARGET_VARS;
}

template <class Basis, TargetVars VARS, LeafPolicy POLICY>
[[nodiscard]] __forceinline__ __host__ __device__
static constexpr typename Basis::Leaf standard_leaf_at(uint32_t idx) {
    static_assert(target_vars_supported<Basis, VARS>(),
                  "search basis does not support this target-vars specialization");
    using Leaf = typename Basis::Leaf;
    constexpr uint32_t vars = target_var_count<VARS>();

    if constexpr (POLICY == LeafPolicy::Minimal) {
        if (idx == 0) return static_cast<Leaf>(0);
        if (idx >= 1 && idx <= vars) return static_cast<Leaf>(idx);
        if (idx == vars + 1) return static_cast<Leaf>(Basis::MAX_TARGET_VARS + 1);
    } else {
        switch (idx) {
            case 0: return static_cast<Leaf>(Basis::MAX_TARGET_VARS + 1);
            case 1: return static_cast<Leaf>(Basis::MAX_TARGET_VARS + 2);
            case 2: return static_cast<Leaf>(0);
            case 3: return static_cast<Leaf>(Basis::MAX_TARGET_VARS + 3);
            default:
                if (idx < vars + 4) return static_cast<Leaf>(idx - 3);
                break;
        }
    }
    return Leaf::NUM_LEAVES_;
}

template <class Basis, TargetVars VARS, LeafPolicy POLICY>
[[nodiscard]] __forceinline__ __host__ __device__
static constexpr uint32_t standard_num_leaf_types() {
    static_assert(target_vars_supported<Basis, VARS>(),
                  "search basis does not support this target-vars specialization");
    constexpr uint32_t vars = target_var_count<VARS>();
    return vars + (POLICY == LeafPolicy::Minimal ? 2 : 4);
}

template <class Basis, LeafPolicy POLICY>
[[nodiscard]] __forceinline__ __device__
static typename Basis::expr_type standard_var_leaf_expr(
    typename Basis::state_type*,
    typename Basis::Leaf leaf,
    std::integral_constant<uint32_t, Basis::MAX_TARGET_VARS>) {
    if (leaf == static_cast<typename Basis::Leaf>(Basis::MAX_TARGET_VARS + 1))
        return neginf<Basis>();

    if constexpr (POLICY == LeafPolicy::FullExtendedReal) {
        if (leaf == static_cast<typename Basis::Leaf>(Basis::MAX_TARGET_VARS + 2))
            return zero<Basis>();
        if (leaf == static_cast<typename Basis::Leaf>(Basis::MAX_TARGET_VARS + 3))
            return posinf<Basis>();
    }

    __builtin_unreachable();
}

template <class Basis, LeafPolicy POLICY, uint8_t I = 0>
[[nodiscard]] __forceinline__ __device__
static typename Basis::expr_type standard_var_leaf_expr(
    typename Basis::state_type* s,
    typename Basis::Leaf leaf) {
    if constexpr (I < Basis::MAX_TARGET_VARS) {
        if (leaf == static_cast<typename Basis::Leaf>(I + 1))
            return var<Basis, I>();
        return standard_var_leaf_expr<Basis, POLICY, static_cast<uint8_t>(I + 1)>(s, leaf);
    } else {
        return standard_var_leaf_expr<Basis, POLICY>(
            s,
            leaf,
            std::integral_constant<uint32_t, Basis::MAX_TARGET_VARS>{});
    }
}

template <class Basis, LeafPolicy POLICY>
[[nodiscard]] __forceinline__ __device__
static typename Basis::expr_type standard_leaf_expr(
    typename Basis::state_type* s,
    typename Basis::Leaf leaf) {
    if (leaf == static_cast<typename Basis::Leaf>(0)) return one<Basis>();

    return standard_var_leaf_expr<Basis, POLICY>(s, leaf);
}

template <class Basis>
struct StandardOps {
    template <class B = Basis>
    [[nodiscard]] __forceinline__ static constexpr uint32_t max_target_id() {
        return search_basis::max_target_id<B>();
    }

    template <class B = Basis>
    [[nodiscard]] __forceinline__ __device__
    static typename B::expr_type build_target(
        typename B::state_type* s,
        uint32_t target_id) {
        return search_basis::build_target<B>(s, target_id);
    }

    template <LeafPolicy POLICY = LeafPolicy::Minimal, class B = Basis>
    [[nodiscard]] __forceinline__ __device__
    static typename B::expr_type leaf_expr(
        typename B::state_type* s,
        typename B::Leaf leaf) {
        return search_basis::standard_leaf_expr<B, POLICY>(s, leaf);
    }

    template <TargetVars VARS,
              LeafPolicy POLICY = LeafPolicy::Minimal,
              class B = Basis>
    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr typename B::Leaf leaf_at(uint32_t idx) {
        return search_basis::standard_leaf_at<B, VARS, POLICY>(idx);
    }

    template <TargetVars VARS,
              LeafPolicy POLICY = LeafPolicy::Minimal,
              class B = Basis>
    [[nodiscard]] __forceinline__ static constexpr uint32_t num_leaf_types() {
        return search_basis::standard_num_leaf_types<B, VARS, POLICY>();
    }
};

}  // namespace search_basis
