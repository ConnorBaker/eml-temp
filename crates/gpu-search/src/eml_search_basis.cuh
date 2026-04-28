#pragma once

#include "backend/gpu/eml/handlers.cuh"
#include "theory/eml/theory.cuh"
#include "theory/eml/audits.cuh"
#include "rewrite_kernel_config.cuh"

// Search-specific encoding for the current EML basis: target selection,
// leaf alphabets, and internal-node expansion. The basis names
// `backend::gpu::eml::EmlRuntime` as its runtime; the target structs
// build their reference expressions through `EmlRuntime`.

struct EmlSearchBasis {
    using runtime    = backend::gpu::eml::EmlRuntime;
    using state_type = typename runtime::state_type;
    using expr_type  = typename runtime::expr_type;
    /// Tag the generic runtime layer (BasisTraits, classify_form)
    /// keys on. Declared here so kernels parameterized on `Basis`
    /// can reach it via `Basis::tag` rather than naming `eml_tag`
    /// directly. A TT search basis would set
    /// `using tag = backend::gpu::tt::tt_tag;`.
    using tag        = backend::gpu::eml::eml_tag;

    // Arity of the search-basis operator. EML's `eml(x, y)` is binary,
    // so children arrive in an `expr_type[2]`. Future ternary bases (TT)
    // expose ARITY = 3; the rewrite-search kernel reads this constant
    // at compile time to size its pop-and-combine helper.
    static constexpr int ARITY = 2;

    enum class Leaf : uint8_t {
        ONE, VAR0, VAR1, NEGINF, ZERO, POSINF, NUM_LEAVES_,
    };

    template <TargetVars VARS, LeafPolicy POLICY = LeafPolicy::Minimal>
    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr Leaf leaf_at(uint32_t idx);

    template <TargetVars VARS, LeafPolicy POLICY = LeafPolicy::Minimal>
    [[nodiscard]] __forceinline__ static constexpr uint32_t num_leaf_types();

    // --- Target type list ---
    // Each target is a struct with a static build(State*) -> Expr. The
    // order in Targets defines the runtime target_id; the Rust-side
    // target_name_to_id mapping must agree with this order.

    struct TargetExp {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return runtime::exp(s, theory::eml::EXPR_VAR0); }
    };
    struct TargetLn {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return runtime::ln(s, theory::eml::EXPR_VAR0); }
    };
    struct TargetNeg {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return runtime::sub(s, theory::eml::EXPR_RAT_ZERO, theory::eml::EXPR_VAR0); }
    };
    struct TargetRecip {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return runtime::recip(s, theory::eml::EXPR_VAR0); }
    };
    struct TargetSub {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return runtime::sub(s, theory::eml::EXPR_VAR0, theory::eml::EXPR_VAR1); }
    };
    struct TargetAdd {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return runtime::add(s, theory::eml::EXPR_VAR0, theory::eml::EXPR_VAR1); }
    };
    struct TargetMul {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return runtime::mul(s, theory::eml::EXPR_VAR0, theory::eml::EXPR_VAR1); }
    };
    struct TargetDiv {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) {
            return runtime::mul(s, theory::eml::EXPR_VAR0, runtime::recip(s, theory::eml::EXPR_VAR1));
        }
    };
    struct TargetSqr {
        [[nodiscard]] __forceinline__ __device__
        static expr_type build(state_type* s) { return runtime::mul(s, theory::eml::EXPR_VAR0, theory::eml::EXPR_VAR0); }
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
                case Leaf::ONE:    return theory::eml::EXPR_RAT_ONE;
                case Leaf::VAR0:   return theory::eml::EXPR_VAR0;
                case Leaf::VAR1:   return theory::eml::EXPR_VAR1;
                case Leaf::NEGINF: return theory::eml::EXPR_NEGINF;
                case Leaf::NUM_LEAVES_: break;
            }
        } else {
            switch (leaf) {
                case Leaf::ONE:    return theory::eml::EXPR_RAT_ONE;
                case Leaf::VAR0:   return theory::eml::EXPR_VAR0;
                case Leaf::VAR1:   return theory::eml::EXPR_VAR1;
                case Leaf::NEGINF: return theory::eml::EXPR_NEGINF;
                case Leaf::ZERO:   return theory::eml::EXPR_RAT_ZERO;
                case Leaf::POSINF: return theory::eml::EXPR_POSINF;
                case Leaf::NUM_LEAVES_: break;
            }
        }
        __builtin_unreachable();
    }

    [[nodiscard]] __forceinline__ __device__
    static expr_type combine(state_type* s, const expr_type* children) {
        // eml(x, y) = exp(x) - ln(y).
        return runtime::sub(s, runtime::exp(s, children[0]),
                               runtime::ln(s, children[1]));
    }
};

template <class T>
concept EmlTargetC = requires (EmlSearchBasis::state_type* s) {
    { T::build(s) } -> std::same_as<EmlSearchBasis::expr_type>;
};

template <class... Ts>
constexpr bool all_targets_valid(std::tuple<Ts...>) { return (EmlTargetC<Ts> && ...); }
static_assert(all_targets_valid(EmlSearchBasis::Targets{}),
              "every Target must implement build(State*) -> Expr");

template <TargetVars VARS, LeafPolicy POLICY>
[[nodiscard]] __forceinline__ __host__ __device__ constexpr EmlSearchBasis::Leaf
EmlSearchBasis::leaf_at(uint32_t idx) {
    static_assert(VARS == TargetVars::Vars1 || VARS == TargetVars::Vars2,
                  "EML search basis supports target_vars in [1, 2]");
    if constexpr (POLICY == LeafPolicy::Minimal) {
        if constexpr (VARS == TargetVars::Vars1) {
            switch (idx) {
                case 0: return Leaf::ONE;
                case 1: return Leaf::VAR0;
                case 2: return Leaf::NEGINF;
            }
        } else {
            switch (idx) {
                case 0: return Leaf::ONE;
                case 1: return Leaf::VAR0;
                case 2: return Leaf::VAR1;
                case 3: return Leaf::NEGINF;
            }
        }
    } else {
        switch (idx) {
            case 0: return Leaf::NEGINF;
            case 1: return Leaf::ZERO;
            case 2: return Leaf::ONE;
            case 3: return Leaf::POSINF;
            case 4: return Leaf::VAR0;
            case 5:
                if constexpr (VARS == TargetVars::Vars2) return Leaf::VAR1;
                break;
        }
    }
    return Leaf::NUM_LEAVES_;
}

template <TargetVars VARS, LeafPolicy POLICY>
[[nodiscard]] __forceinline__ constexpr uint32_t
EmlSearchBasis::num_leaf_types() {
    static_assert(VARS == TargetVars::Vars1 || VARS == TargetVars::Vars2,
                  "EML search basis supports target_vars in [1, 2]");
    if constexpr (POLICY == LeafPolicy::Minimal) {
        return VARS == TargetVars::Vars1 ? 3 : 4;
    }
    return VARS == TargetVars::Vars1 ? 5 : 6;
}
