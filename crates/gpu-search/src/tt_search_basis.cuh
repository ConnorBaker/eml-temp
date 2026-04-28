#pragma once

#include <concepts>

#include "backend/gpu/tt/handlers.cuh"
#include "theory/tt/theory.cuh"
#include "theory/tt/audits.cuh"
#include "rewrite_kernel_config.cuh"

// Search-specific encoding for the TT basis:
//
//   T(x, y, z) = exp(x) * ln(z) * recip(ln(x)) * recip(exp(y))
//
// This mirrors EmlSearchBasis but uses TT's backend/runtime and an
// arity-3 combine function. Target-variable count is independent of
// TT's operator arity; launchers decide which finite AOT
// specializations are shipped for each workload.

struct TtSearchBasis {
    using runtime    = backend::gpu::tt::TtRuntime;
    using state_type = typename runtime::state_type;
    using expr_type  = typename runtime::expr_type;
    using tag        = backend::gpu::tt::tt_tag;

    static constexpr int ARITY = 3;

    enum class Leaf : uint8_t {
        ONE, VAR0, VAR1, VAR2, NEGINF, ZERO, POSINF, NUM_LEAVES_,
    };

    template <TargetVars VARS, LeafPolicy POLICY = LeafPolicy::Minimal>
    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr Leaf leaf_at(uint32_t idx);

    template <TargetVars VARS, LeafPolicy POLICY = LeafPolicy::Minimal>
    [[nodiscard]] __forceinline__ static constexpr uint32_t num_leaf_types();

    struct TargetExp {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return runtime::exp(s, theory::tt::EXPR_VAR0); }
    };
    struct TargetLn {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return runtime::ln(s, theory::tt::EXPR_VAR0); }
    };
    struct TargetNeg {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) {
            return runtime::sub(s, theory::tt::EXPR_RAT_ZERO, theory::tt::EXPR_VAR0);
        }
    };
    struct TargetRecip {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return runtime::recip(s, theory::tt::EXPR_VAR0); }
    };
    struct TargetSub {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) {
            return runtime::sub(s, theory::tt::EXPR_VAR0, theory::tt::EXPR_VAR1);
        }
    };
    struct TargetAdd {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) {
            return runtime::add(s, theory::tt::EXPR_VAR0, theory::tt::EXPR_VAR1);
        }
    };
    struct TargetMul {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) {
            return runtime::mul(s, theory::tt::EXPR_VAR0, theory::tt::EXPR_VAR1);
        }
    };
    struct TargetDiv {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) {
            return runtime::mul(s, theory::tt::EXPR_VAR0,
                                runtime::recip(s, theory::tt::EXPR_VAR1));
        }
    };
    struct TargetSqr {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) {
            return runtime::mul(s, theory::tt::EXPR_VAR0, theory::tt::EXPR_VAR0);
        }
    };

    using Targets = std::tuple<TargetExp, TargetLn, TargetNeg, TargetRecip,
                               TargetSub, TargetAdd, TargetMul, TargetDiv, TargetSqr>;

    [[nodiscard]] __forceinline__ static constexpr uint32_t max_target_id() {
        return static_cast<uint32_t>(std::tuple_size_v<Targets> - 1);
    }

    template <class Head, class... Tail>
    [[nodiscard]] __forceinline__ __device__
    static expr_type build_target_impl(state_type* s, uint32_t id, std::tuple<Head, Tail...>) {
        if (id == index_of_v<Head, Targets>) return Head::build(s);
        if constexpr (sizeof...(Tail) > 0)
            return build_target_impl(s, id, std::tuple<Tail...>{});
        __builtin_unreachable();
    }

    [[nodiscard]] __forceinline__ __device__
    static expr_type build_target(state_type* s, uint32_t target_id) {
        return build_target_impl(s, target_id, Targets{});
    }

    template <LeafPolicy POLICY = LeafPolicy::Minimal>
    [[nodiscard]] __forceinline__ __device__
    static expr_type leaf_expr(state_type*, Leaf leaf) {
        if constexpr (POLICY == LeafPolicy::Minimal) {
            switch (leaf) {
                case Leaf::ONE:    return theory::tt::EXPR_RAT_ONE;
                case Leaf::VAR0:   return theory::tt::EXPR_VAR0;
                case Leaf::VAR1:   return theory::tt::EXPR_VAR1;
                case Leaf::VAR2:   return theory::tt::EXPR_VAR2;
                case Leaf::NEGINF: return theory::tt::EXPR_NEGINF;
                case Leaf::NUM_LEAVES_: break;
            }
        } else {
            switch (leaf) {
                case Leaf::ONE:    return theory::tt::EXPR_RAT_ONE;
                case Leaf::VAR0:   return theory::tt::EXPR_VAR0;
                case Leaf::VAR1:   return theory::tt::EXPR_VAR1;
                case Leaf::VAR2:   return theory::tt::EXPR_VAR2;
                case Leaf::NEGINF: return theory::tt::EXPR_NEGINF;
                case Leaf::ZERO:   return theory::tt::EXPR_RAT_ZERO;
                case Leaf::POSINF: return theory::tt::EXPR_POSINF;
                case Leaf::NUM_LEAVES_: break;
            }
        }
        __builtin_unreachable();
    }

    [[nodiscard]] __forceinline__ __device__
    static expr_type combine(state_type* s, const expr_type* children) {
        expr_type exp_x       = runtime::exp(s, children[0]);
        expr_type ln_z        = runtime::ln(s, children[2]);
        expr_type recip_ln_x  = runtime::recip(s, runtime::ln(s, children[0]));
        expr_type recip_exp_y = runtime::recip(s, runtime::exp(s, children[1]));

        expr_type exp_ratio = runtime::mul(s, exp_x, recip_exp_y);
        expr_type log_ratio = runtime::mul(s, ln_z, recip_ln_x);
        return runtime::mul(s, exp_ratio, log_ratio);
    }
};

template <class T>
concept TtTargetC = requires (TtSearchBasis::state_type* s) {
    { T::build(s) } -> std::same_as<TtSearchBasis::expr_type>;
};

template <class... Ts>
constexpr bool all_tt_targets_valid(std::tuple<Ts...>) { return (TtTargetC<Ts> && ...); }
static_assert(all_tt_targets_valid(TtSearchBasis::Targets{}),
              "every TT Target must implement build(State*) -> Expr");

template <TargetVars VARS, LeafPolicy POLICY>
[[nodiscard]] __forceinline__ __host__ __device__ constexpr TtSearchBasis::Leaf
TtSearchBasis::leaf_at(uint32_t idx) {
    static_assert(
        VARS == TargetVars::Vars1 || VARS == TargetVars::Vars2 || VARS == TargetVars::Vars3,
                  "TT search basis supports target_vars in [1, 3]");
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

template <TargetVars VARS, LeafPolicy POLICY>
[[nodiscard]] __forceinline__ constexpr uint32_t
TtSearchBasis::num_leaf_types() {
    static_assert(
        VARS == TargetVars::Vars1 || VARS == TargetVars::Vars2 || VARS == TargetVars::Vars3,
                  "TT search basis supports target_vars in [1, 3]");
    if constexpr (POLICY == LeafPolicy::Minimal) {
        if constexpr (VARS == TargetVars::Vars1) return 3;
        if constexpr (VARS == TargetVars::Vars2) return 4;
        return 5;
    }
    if constexpr (VARS == TargetVars::Vars1) return 5;
    if constexpr (VARS == TargetVars::Vars2) return 6;
    return 7;
}
