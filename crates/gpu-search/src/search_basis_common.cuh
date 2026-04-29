#pragma once

#include <concepts>
#include <tuple>

#include "backend/gpu/basis_traits.cuh"
#include "rewrite_kernel_config.cuh"
#include "syntax/core.cuh"

// Common target construction for search bases. A Basis supplies runtime,
// state_type, expr_type, and a backend::gpu::BasisTraits tag. The target
// list is generated from build.rs SEARCH_TARGETS so host target names/vars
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

template <class Basis>
struct TargetExp {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::exp(s, var<Basis, 0>());
    }
};

template <class Basis>
struct TargetLn {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::ln(s, var<Basis, 0>());
    }
};

template <class Basis>
struct TargetNeg {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::sub(s, zero<Basis>(), var<Basis, 0>());
    }
};

template <class Basis>
struct TargetRecip {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::recip(s, var<Basis, 0>());
    }
};

template <class Basis>
struct TargetSub {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::sub(s, var<Basis, 0>(), var<Basis, 1>());
    }
};

template <class Basis>
struct TargetAdd {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::add(s, var<Basis, 0>(), var<Basis, 1>());
    }
};

template <class Basis>
struct TargetMul {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::mul(s, var<Basis, 0>(), var<Basis, 1>());
    }
};

template <class Basis>
struct TargetDiv {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::mul(
            s,
            var<Basis, 0>(),
            Basis::runtime::recip(s, var<Basis, 1>()));
    }
};

template <class Basis>
struct TargetSqr {
    [[nodiscard]] __forceinline__ __device__
    static typename Basis::expr_type build(typename Basis::state_type* s) {
        return Basis::runtime::mul(s, var<Basis, 0>(), var<Basis, 0>());
    }
};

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

    if constexpr (POLICY == LeafPolicy::Minimal) {
        switch (idx) {
            case 0: return Leaf::ONE;
            case 1: return Leaf::VAR0;
            case 2:
                if constexpr (VARS == TargetVars::Vars1) return Leaf::NEGINF;
                return Leaf::VAR1;
            case 3:
                if constexpr (VARS == TargetVars::Vars2) return Leaf::NEGINF;
                if constexpr (VARS == TargetVars::Vars3) return Leaf::VAR2;
                break;
            case 4:
                if constexpr (VARS == TargetVars::Vars3) return Leaf::NEGINF;
                break;
        }
    } else {
        switch (idx) {
            case 0: return Leaf::NEGINF;
            case 1: return Leaf::ZERO;
            case 2: return Leaf::ONE;
            case 3: return Leaf::POSINF;
            case 4: return Leaf::VAR0;
            case 5:
                if constexpr (VARS != TargetVars::Vars1) return Leaf::VAR1;
                break;
            case 6:
                if constexpr (VARS == TargetVars::Vars3) return Leaf::VAR2;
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
static typename Basis::expr_type standard_leaf_expr(
    typename Basis::state_type*,
    typename Basis::Leaf leaf) {
    using Leaf = typename Basis::Leaf;

    switch (leaf) {
        case Leaf::ONE:    return one<Basis>();
        case Leaf::VAR0:   return var<Basis, 0>();
        case Leaf::VAR1:   return var<Basis, 1>();
        case Leaf::NEGINF: return neginf<Basis>();
        case Leaf::NUM_LEAVES_: break;
        default: break;
    }

    if constexpr (Basis::MAX_TARGET_VARS >= 3) {
        if (leaf == Leaf::VAR2) return var<Basis, 2>();
    }

    if constexpr (POLICY == LeafPolicy::FullExtendedReal) {
        switch (leaf) {
            case Leaf::ZERO:   return zero<Basis>();
            case Leaf::POSINF: return posinf<Basis>();
            default: break;
        }
    }

    __builtin_unreachable();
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
