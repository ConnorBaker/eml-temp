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
#include "../../../theory/eml/theory.cuh"
#include "../../../term_rewrite_dispatch.cuh"
#include "../hylo.cuh"
#include "alg.cuh"
#include "rewrite_logic.cuh"
#include "match_eval.cuh"
#include "lower.cuh"
#include "supported_shapes.cuh"

namespace backend::gpu::eml {

// TerminalEmit<Op>: fallback used when no declarative rule fires. Per
// DESIGN step 6 (retire hand-coded Cases), the fallback is a direct
// intern_for<Op>(s, children...) — every simplification is now a
// declarative theory rule, so the only residual work at Terminal time
// is "intern the node as written." If a framework rule is missing
// for some (Op, Ks...) combination that previously had hand-coded
// special logic, this path will produce a wrong canonical form
// (intern the Build node rather than the simplified value).
template <class Op>
struct TerminalEmit {
    template <class A>
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::State* s, const ChildExprs<A>& cs) {
        return done(backend::gpu::intern_unary<Op>(s, cs[0].idx()));
    }

    template <class A, class B>
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::State* s, const ChildExprs<A, B>& cs) {
        return done(backend::gpu::intern_binary<Op>(s, cs[0], cs[1]));
    }
};

struct EmlBackend {
    using state_t    = backend::gpu::State;
    using decision_t = Decision;
    template <class... Ks> using child_exprs_t = ChildExprs<Ks...>;
    template <size_t N>    using bindings_t    = Bindings<N>;

    template <class M, class Op, class... Ks>
    using MatchAppliesAt = backend::gpu::eml::MatchAppliesAt<M, Op, Ks...>;

    template <class M>
    using MatchExtractBindings = backend::gpu::eml::MatchExtractBindings<M>;

    template <class M>
    using MatchValueCheck = backend::gpu::eml::MatchValueCheck<M>;

    template <class ShapeTag>
    using Lower = backend::gpu::eml::Lower<ShapeTag>;

    template <class Op>
    using TerminalEmit = backend::gpu::eml::TerminalEmit<Op>;

    using SupportedShapes = backend::gpu::eml::SupportedShapes;
};

// ---------- Per-(Op, ChildKinds) dispatch via InterpretForRuntime ----------

namespace detail_dispatch {

template <class Op, class A, class B>
[[nodiscard]] __forceinline__ __device__
Decision bin_dispatch(backend::gpu::State* s, syntax::eml::Expr a, syntax::eml::Expr b) {
    ChildExprs<A, B> cs{a, b};
    using Entry = rewrite::InterpretOp_t<EmlBackend, theory::eml::EmlTheory, Op, A, B>;
    Decision out{};
    if (Entry::try_fire(s, cs, out)) return out;
    return TerminalEmit<Op>::run(s, cs);
}

template <class Op, class A>
[[nodiscard]] __forceinline__ __device__
Decision un_dispatch(backend::gpu::State* s, syntax::eml::Expr a) {
    ChildExprs<A> cs{a};
    using Entry = rewrite::InterpretOp_t<EmlBackend, theory::eml::EmlTheory, Op, A>;
    Decision out{};
    if (Entry::try_fire(s, cs, out)) return out;
    return TerminalEmit<Op>::run(s, cs);
}

// Visitor that materializes A (and B) at compile time, then dispatches.
template <class Op, class A>
struct DispatchBinRight {
    backend::gpu::State* s;
    syntax::eml::Expr lhs_e;
    template <class B>
    [[nodiscard]] __forceinline__ __device__
    Decision operator()(syntax::eml::Id<B> rhs_id) const {
        return bin_dispatch<Op, A, B>(s, lhs_e, rhs_id.erase());
    }
};

template <class Op>
struct DispatchBinOp {
    backend::gpu::State* s;
    syntax::eml::Expr rhs;
    template <class A>
    [[nodiscard]] __forceinline__ __device__
    Decision operator()(syntax::eml::Id<A> lhs) const {
        DispatchBinRight<Op, A> right{s, lhs.erase()};
        return visit_expr(rhs, right);
    }
};

template <class Op>
struct DispatchUnOp {
    backend::gpu::State* s;
    template <class A>
    [[nodiscard]] __forceinline__ __device__
    Decision operator()(syntax::eml::Id<A> a) const {
        return un_dispatch<Op, A>(s, a.erase());
    }
};

template <class Op>
struct DispatchUnExpr {
    backend::gpu::State* s;
    template <class A>
    [[nodiscard]] __forceinline__ __device__
    syntax::eml::Expr operator()(syntax::eml::Id<A> a) const {
        auto d = un_dispatch<Op, A>(s, a.erase());
        return d.val;  // Ln/Exp never TAIL/CALL — always DONE
    }
};

// Decode a pre-built binary Op node into its (lhs, rhs) children.
// Caller must guarantee `a.disc() == disc_v<Op>`; CPS CALL sites set
// this via Stage::combine interning Op(lhs, rhs) into the pool.
template <class Op>
[[nodiscard]] __forceinline__ __device__
Decision dispatch_prebuilt_binary(backend::gpu::State* s, syntax::eml::Expr a) {
    static_assert(syntax::eml::is_binary_v<Op>,
                  "dispatch_prebuilt_binary requires a binary Op");
    syntax::eml::Node n = s->pool[a.idx()];
    syntax::eml::Expr lhs = pool_to_expr(*s, n.c1());
    syntax::eml::Expr rhs = pool_to_expr(*s, n.c2());
    return visit_expr(lhs, DispatchBinOp<Op>{s, rhs});
}

}  // namespace detail_dispatch

// ---------- Replacement alg handlers that drive InterpretForRuntime ----------
//
// Binary alg handlers accept two conventions (per DESIGN.md), signalled
// by the Decision's `prebuilt` bit threaded through the trampoline:
//   * prebuilt == false — (a, b) is an operand pair; dispatch on
//     (a.kind, b.kind) directly. Used by TAIL.
//   * prebuilt == true  — `a` is a pre-built binary Op expression
//     interned by a plan stage's combine. Decode `a`'s children
//     from the pool and dispatch as in the operand case. Used by
//     DESIGN's single-arg CALL model (lines 1218-1219) flowing through
//     TreeKont::handle's next-stage CALL emission.

struct AlgMulEntry {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(backend::gpu::State* s,
                          syntax::eml::Expr a, syntax::eml::Expr b,
                          bool prebuilt) {
        if (prebuilt) {
            return detail_dispatch::dispatch_prebuilt_binary<syntax::eml::Mul>(s, a);
        }
        return visit_expr(a, detail_dispatch::DispatchBinOp<syntax::eml::Mul>{s, b});
    }
};

struct AlgSubEntry {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(backend::gpu::State* s,
                          syntax::eml::Expr a, syntax::eml::Expr b,
                          bool prebuilt) {
        if (prebuilt) {
            return detail_dispatch::dispatch_prebuilt_binary<syntax::eml::Sub>(s, a);
        }
        return visit_expr(a, detail_dispatch::DispatchBinOp<syntax::eml::Sub>{s, b});
    }
};

struct AlgAddEntry {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(backend::gpu::State* s,
                          syntax::eml::Expr a, syntax::eml::Expr b,
                          bool prebuilt) {
        if (prebuilt) {
            return detail_dispatch::dispatch_prebuilt_binary<syntax::eml::Add>(s, a);
        }
        return visit_expr(a, detail_dispatch::DispatchBinOp<syntax::eml::Add>{s, b});
    }
};

struct AlgRecipEntry {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(backend::gpu::State* s,
                          syntax::eml::Expr a, syntax::eml::Expr /*b*/,
                          bool /*prebuilt*/) {
        return visit_expr(a, detail_dispatch::DispatchUnOp<syntax::eml::Recip>{s});
    }
};

struct AlgLnEntry {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(backend::gpu::State* s,
                          syntax::eml::Expr a, syntax::eml::Expr /*b*/,
                          bool prebuilt) {
        syntax::eml::Expr target = prebuilt
            ? backend::gpu::unary_child(*s, a.template as<syntax::eml::Ln>())
            : a;
        return visit_expr(target, detail_dispatch::DispatchUnOp<syntax::eml::Ln>{s});
    }
};

struct AlgExpEntry {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(backend::gpu::State* s,
                          syntax::eml::Expr a, syntax::eml::Expr /*b*/,
                          bool prebuilt) {
        syntax::eml::Expr target = prebuilt
            ? backend::gpu::unary_child(*s, a.template as<syntax::eml::Exp>())
            : a;
        return visit_expr(target, detail_dispatch::DispatchUnOp<syntax::eml::Exp>{s});
    }
};

template <class AlgTag> struct entry_handler_for;
template <> struct entry_handler_for<AlgMul>   { using type = AlgMulEntry;   };
template <> struct entry_handler_for<AlgSub>   { using type = AlgSubEntry;   };
template <> struct entry_handler_for<AlgAdd>   { using type = AlgAddEntry;   };
template <> struct entry_handler_for<AlgRecip> { using type = AlgRecipEntry; };
template <> struct entry_handler_for<AlgLn>    { using type = AlgLnEntry;    };
template <> struct entry_handler_for<AlgExp>   { using type = AlgExpEntry;   };

struct AlgDispatchEntry {
    template <class Head, class... Tail>
    [[nodiscard]] __forceinline__ __device__
    static Decision impl(backend::gpu::State* s, uint8_t a,
                         syntax::eml::Expr x, syntax::eml::Expr y, bool prebuilt,
                         std::tuple<Head, Tail...>) {
        if (a == alg_index_v<Head>)
            return entry_handler_for<Head>::type::apply(s, x, y, prebuilt);
        if constexpr (sizeof...(Tail) > 0)
            return impl(s, a, x, y, prebuilt, std::tuple<Tail...>{});
        __builtin_unreachable();
    }

    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::State* s, uint8_t a,
                        syntax::eml::Expr x, syntax::eml::Expr y,
                        bool prebuilt = false) {
        return impl(s, a, x, y, prebuilt, Algs{});
    }
};

// ---------- sym_* helpers ----------
// sym_mul/sub/add/recip go through hylo + AlgDispatchEntry; sym_ln/exp
// dispatch directly via InterpretForRuntime (no continuation stack needed).

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_recip_eval(backend::gpu::State* s, syntax::eml::Expr x) {
    return backend::gpu::hylo_run<Decision, Frame, AlgDispatchEntry, KontDispatch>(
        s, alg_index_v<AlgRecip>, x);
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_mul_eval(backend::gpu::State* s,
                               syntax::eml::Expr a, syntax::eml::Expr b) {
    return backend::gpu::hylo_run<Decision, Frame, AlgDispatchEntry, KontDispatch>(
        s, alg_index_v<AlgMul>, a, b);
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_sub_eval(backend::gpu::State* s,
                               syntax::eml::Expr a, syntax::eml::Expr b) {
    return backend::gpu::hylo_run<Decision, Frame, AlgDispatchEntry, KontDispatch>(
        s, alg_index_v<AlgSub>, a, b);
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_add_eval(backend::gpu::State* s,
                               syntax::eml::Expr a, syntax::eml::Expr b) {
    return backend::gpu::hylo_run<Decision, Frame, AlgDispatchEntry, KontDispatch>(
        s, alg_index_v<AlgAdd>, a, b);
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_ln_eval(backend::gpu::State* s, syntax::eml::Expr x) {
    return visit_expr(x, detail_dispatch::DispatchUnExpr<syntax::eml::Ln>{s});
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_exp_eval(backend::gpu::State* s, syntax::eml::Expr x) {
    return visit_expr(x, detail_dispatch::DispatchUnExpr<syntax::eml::Exp>{s});
}

// ---------- EmlRuntime ----------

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
    static expr_type ln(state_type* s, expr_type x)  { return sym_ln_eval(s, x); }
    [[nodiscard]] __forceinline__ __device__
    static expr_type exp(state_type* s, expr_type x) { return sym_exp_eval(s, x); }
    [[nodiscard]] __forceinline__ __device__
    static expr_type recip(state_type* s, expr_type x) { return sym_recip_eval(s, x); }
    [[nodiscard]] __forceinline__ __device__
    static expr_type sub(state_type* s, expr_type a, expr_type b) { return sym_sub_eval(s, a, b); }
    [[nodiscard]] __forceinline__ __device__
    static expr_type add(state_type* s, expr_type a, expr_type b) { return sym_add_eval(s, a, b); }
    [[nodiscard]] __forceinline__ __device__
    static expr_type mul(state_type* s, expr_type a, expr_type b) { return sym_mul_eval(s, a, b); }
};

}  // namespace backend::gpu::eml
