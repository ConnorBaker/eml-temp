#pragma once

#include "eml_rewrite_theory.cuh"

// Search-specific encoding for the current EML basis: target selection,
// leaf alphabets, and internal-node expansion.

struct EmlSearchBasis {
    using theory = EmlRewriteTheory;
    using state_type = typename theory::state_type;
    using expr_type = typename theory::expr_type;

    enum class Leaf : uint8_t {
        ONE, VAR0, VAR1, NEGINF, NUM_LEAVES_,
    };

    template <SearchArity ARITY>
    [[nodiscard]] __forceinline__ static constexpr const Leaf* leaf_map();

    template <SearchArity ARITY>
    [[nodiscard]] __forceinline__ static constexpr uint32_t num_leaf_types();

    // --- Target type list ---
    // Each target is a struct with a static build(State*) -> Expr. The order
    // in Targets defines the runtime target_id; the Rust-side
    // target_name_to_id mapping must agree with this order.

    struct TargetExp {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return theory::exp(s, EXPR_VAR0); }
    };
    struct TargetLn {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return theory::ln(s, EXPR_VAR0); }
    };
    struct TargetNeg {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return theory::sub(s, EXPR_RAT_ZERO, EXPR_VAR0); }
    };
    struct TargetRecip {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return theory::recip(s, EXPR_VAR0); }
    };
    struct TargetSub {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return theory::sub(s, EXPR_VAR0, EXPR_VAR1); }
    };
    struct TargetAdd {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return theory::add(s, EXPR_VAR0, EXPR_VAR1); }
    };
    struct TargetMul {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return theory::mul(s, EXPR_VAR0, EXPR_VAR1); }
    };
    struct TargetDiv {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) {
            return theory::mul(s, EXPR_VAR0, theory::recip(s, EXPR_VAR1));
        }
    };
    struct TargetSqr {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return theory::mul(s, EXPR_VAR0, EXPR_VAR0); }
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

    [[nodiscard]] __forceinline__ __device__
    static expr_type leaf_expr(state_type*, Leaf leaf) {
        switch (leaf) {
            case Leaf::ONE:    return EXPR_RAT_ONE;
            case Leaf::VAR0:   return EXPR_VAR0;
            case Leaf::VAR1:   return EXPR_VAR1;
            case Leaf::NEGINF: return EXPR_NEGINF;
            case Leaf::NUM_LEAVES_: break;
        }
        __builtin_unreachable();
    }

    [[nodiscard]] __forceinline__ __device__
    static expr_type combine(state_type* s, expr_type left, expr_type right) {
        return theory::sub(s, theory::exp(s, left), theory::ln(s, right));
    }
};

template <class T>
concept EmlTargetC = requires (State* s) {
    { T::build(s) } -> std::same_as<Expr>;
};

template <class... Ts>
constexpr bool all_targets_valid(std::tuple<Ts...>) { return (EmlTargetC<Ts> && ...); }
static_assert(all_targets_valid(EmlSearchBasis::Targets{}),
              "every Target must implement build(State*) -> Expr");

__device__ static constexpr EmlSearchBasis::Leaf EML_UNARY_LEAVES[] = {
    EmlSearchBasis::Leaf::ONE,
    EmlSearchBasis::Leaf::VAR0,
    EmlSearchBasis::Leaf::NEGINF,
};

__device__ static constexpr EmlSearchBasis::Leaf EML_BINARY_LEAVES[] = {
    EmlSearchBasis::Leaf::ONE,
    EmlSearchBasis::Leaf::VAR0,
    EmlSearchBasis::Leaf::VAR1,
    EmlSearchBasis::Leaf::NEGINF,
};

template <SearchArity ARITY>
[[nodiscard]] __forceinline__ constexpr const EmlSearchBasis::Leaf*
EmlSearchBasis::leaf_map() {
    if constexpr (ARITY == SearchArity::UNARY)  return EML_UNARY_LEAVES;
    if constexpr (ARITY == SearchArity::BINARY) return EML_BINARY_LEAVES;
}

template <SearchArity ARITY>
[[nodiscard]] __forceinline__ constexpr uint32_t
EmlSearchBasis::num_leaf_types() {
    if constexpr (ARITY == SearchArity::UNARY)
        return static_cast<uint32_t>(sizeof(EML_UNARY_LEAVES) / sizeof(Leaf));
    if constexpr (ARITY == SearchArity::BINARY)
        return static_cast<uint32_t>(sizeof(EML_BINARY_LEAVES) / sizeof(Leaf));
}
