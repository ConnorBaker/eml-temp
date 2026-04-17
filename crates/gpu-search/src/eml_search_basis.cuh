#pragma once

#include "eml_rewrite_theory.cuh"

// Search-specific encoding for the current EML basis: target selection,
// leaf alphabets, and internal-node expansion.

struct EmlSearchBasis {
    using theory = EmlRewriteTheory;
    using state_type = typename theory::state_type;
    using expr_type = typename theory::expr_type;

    enum class Target : uint32_t {
        EXP, LN, NEG, RECIP, SUB, ADD, MUL, DIV, SQR,
    };

    enum class Leaf : uint8_t {
        ONE, VAR0, VAR1, NEGINF, NUM_LEAVES_,
    };

    template <SearchArity ARITY>
    [[nodiscard]] __forceinline__ static constexpr const Leaf* leaf_map();

    template <SearchArity ARITY>
    [[nodiscard]] __forceinline__ static constexpr uint32_t num_leaf_types();

    [[nodiscard]] __forceinline__ static constexpr uint32_t max_target_id() {
        return static_cast<uint32_t>(Target::SQR);
    }

    [[nodiscard]] __forceinline__ __device__
    static expr_type build_target(state_type* s, uint32_t target_id) {
        Target target = static_cast<Target>(target_id);
        switch (target) {
            case Target::EXP:   return theory::exp(s, EXPR_VAR0);
            case Target::LN:    return theory::ln(s, EXPR_VAR0);
            case Target::NEG:   return theory::sub(s, EXPR_RAT_ZERO, EXPR_VAR0);
            case Target::RECIP: return theory::recip(s, EXPR_VAR0);
            case Target::SUB:   return theory::sub(s, EXPR_VAR0, EXPR_VAR1);
            case Target::ADD:   return theory::add(s, EXPR_VAR0, EXPR_VAR1);
            case Target::MUL:   return theory::mul(s, EXPR_VAR0, EXPR_VAR1);
            case Target::DIV:   return theory::mul(s, EXPR_VAR0, theory::recip(s, EXPR_VAR1));
            case Target::SQR:   return theory::mul(s, EXPR_VAR0, EXPR_VAR0);
        }
        __builtin_unreachable();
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
