#pragma once

// backend::gpu::eml::EmlBackend  — aggregate type bundling every handler
// the library's `InterpretForRuntime` asks for. It also carries identity
// aliases (SupportedShapes, Konts) that audits iterate over.
//
// `EmlRuntime` is the semantic-operation interface consumed by the search
// basis (sub/add/mul/ln/exp/recip/init/is_undef/overflowed/undef_expr).
// It's defined here, next to the sym_* helpers, because everything it
// needs lives in `backend::gpu::eml`.

#include "../../../rewrite/interpret_runtime.cuh"
#include "../../../flat_pool_machine.cuh"
#include "../../../theory/eml/seeds.cuh"
#include "../hylo.cuh"
#include "alg.cuh"
#include "rewrite_logic.cuh"
#include "match_eval.cuh"
#include "runtime_dispatch.cuh"
#include "supported_shapes.cuh"

namespace backend::gpu::eml {

struct EmlBackend {
    using state_t    = backend::gpu::State;
    using decision_t = Decision;
    template <class... Ks> using child_exprs_t = ChildExprs<Ks...>;
    template <size_t N>    using bindings_t    = ChildExprs<>;  // placeholder

    template <class M, class Op, class... Ks>
    using MatchAppliesAt = backend::gpu::eml::MatchAppliesAt<M, Op, Ks...>;

    template <class M>
    using MatchExtractBindings = backend::gpu::eml::MatchExtractBindings<M>;

    template <class M>
    using MatchValueCheck = backend::gpu::eml::MatchValueCheck<M>;

    template <class Op, class... Ks>
    using RuntimeDispatch = backend::gpu::eml::RuntimeDispatch<Op, Ks...>;

    using SupportedShapes = backend::gpu::eml::SupportedShapes;
    using Konts           = backend::gpu::eml::Konts;
};

// ---------- sym_* helpers (search-basis-facing) ----------

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_recip(backend::gpu::State* s, syntax::eml::Expr x) {
    return backend::gpu::hylo_run<Decision, Frame, AlgDispatch, KontDispatch>(
        s, alg_index_v<AlgRecip>, x);
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_mul(backend::gpu::State* s, syntax::eml::Expr a, syntax::eml::Expr b) {
    return backend::gpu::hylo_run<Decision, Frame, AlgDispatch, KontDispatch>(
        s, alg_index_v<AlgMul>, a, b);
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_sub(backend::gpu::State* s, syntax::eml::Expr a, syntax::eml::Expr b) {
    return backend::gpu::hylo_run<Decision, Frame, AlgDispatch, KontDispatch>(
        s, alg_index_v<AlgSub>, a, b);
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_add(backend::gpu::State* s, syntax::eml::Expr a, syntax::eml::Expr b) {
    return backend::gpu::hylo_run<Decision, Frame, AlgDispatch, KontDispatch>(
        s, alg_index_v<AlgAdd>, a, b);
}

// ---------- EmlRuntime: the struct the search basis consumes as its runtime ----------

struct EmlRuntime {
    using state_type = backend::gpu::State;
    using expr_type  = syntax::eml::Expr;

    [[nodiscard]] __forceinline__ __device__
    static expr_type undef_expr() { return theory::eml::EXPR_UNDEF; }

    [[nodiscard]] __forceinline__ __device__
    static bool is_undef(expr_type e) { return e == theory::eml::EXPR_UNDEF; }

    [[nodiscard]] __forceinline__ __device__
    static bool overflowed(const state_type& s) { return s.overflow; }

    __forceinline__ __device__
    static void init(state_type* s) { backend::gpu::init_state(s); }

    [[nodiscard]] __forceinline__ __device__
    static expr_type ln(state_type* s, expr_type x) { return sym_ln(s, x); }

    [[nodiscard]] __forceinline__ __device__
    static expr_type exp(state_type* s, expr_type x) { return sym_exp(s, x); }

    [[nodiscard]] __forceinline__ __device__
    static expr_type recip(state_type* s, expr_type x) { return sym_recip(s, x); }

    [[nodiscard]] __forceinline__ __device__
    static expr_type sub(state_type* s, expr_type a, expr_type b) { return sym_sub(s, a, b); }

    [[nodiscard]] __forceinline__ __device__
    static expr_type add(state_type* s, expr_type a, expr_type b) { return sym_add(s, a, b); }

    [[nodiscard]] __forceinline__ __device__
    static expr_type mul(state_type* s, expr_type a, expr_type b) { return sym_mul(s, a, b); }
};

}  // namespace backend::gpu::eml
