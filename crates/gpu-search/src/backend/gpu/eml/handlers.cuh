#pragma once

// backend::gpu::eml::EmlBackend  — aggregate type bundling every handler
// the library's `InterpretForRuntime` asks for. It also carries identity
// aliases (SupportedShapes, Konts) that audits iterate over.
//
// `EmlRuntime` is the semantic-operation interface consumed by the search
// basis (sub/add/mul/ln/exp/recip/init/is_undef/overflowed/undef_expr).
// It's defined here, next to the sym_* helpers, because everything it
// needs lives in `backend::gpu::eml`.

#include "../../../rewrite/errors.cuh"
#include "../../../rewrite/interpret_runtime.cuh"
#include "../../../flat_pool_machine.cuh"
#include "../../../theory/eml/seeds.cuh"
#include "../../../theory/eml/theory.cuh"
#include "../../../syntax/eml/dispatch.cuh"
#include "../alg_entry.cuh"
#include "../hylo.cuh"
#include "alg.cuh"
#include "supported_shapes.cuh"  // MUST precede rewrite_logic.cuh
#include "rewrite_logic.cuh"
#include "match_eval.cuh"
#include "lower.cuh"

namespace backend::gpu::eml {

// KontDispatch lives here (not in supported_shapes.cuh) because it
// depends on `Decision` + `SavedFrame` which are defined in
// rewrite_logic.cuh, which in turn derives `kMaxSavedSlots` from
// supported_shapes.cuh's tuple — the ordering above keeps the
// dependency chain acyclic.
struct KontDispatch {
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::eml::State* s, uint8_t idx,
                        syntax::eml::Expr result, const SavedFrame& frame) {
        return backend::gpu::detail::kont_dispatch_impl<
            eml_tag, 0, AllKonts, Algs, Decision, SavedFrame>::run(s, idx, result, frame);
    }
};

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
    static Decision run(backend::gpu::eml::State* s, const ChildExprs<A>& cs) {
        return done(backend::gpu::eml::intern_unary<Op>(s, cs[0].idx()));
    }

    template <class A, class B>
    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::eml::State* s, const ChildExprs<A, B>& cs) {
        return done(backend::gpu::eml::intern_binary<Op>(s, cs[0], cs[1]));
    }
};

struct EmlBackend {
    using state_t    = backend::gpu::eml::State;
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
Decision bin_dispatch(backend::gpu::eml::State* s, syntax::eml::Expr a, syntax::eml::Expr b) {
    ChildExprs<A, B> cs{a, b};
    using Entry = rewrite::InterpretOp_t<EmlBackend, theory::eml::EmlTheory, Op, A, B>;
    Decision out{};
    if (Entry::try_fire(s, cs, out)) return out;
    return TerminalEmit<Op>::run(s, cs);
}

template <class Op, class A>
[[nodiscard]] __forceinline__ __device__
Decision un_dispatch(backend::gpu::eml::State* s, syntax::eml::Expr a) {
    ChildExprs<A> cs{a};
    using Entry = rewrite::InterpretOp_t<EmlBackend, theory::eml::EmlTheory, Op, A>;
    Decision out{};
    if (Entry::try_fire(s, cs, out)) return out;
    return TerminalEmit<Op>::run(s, cs);
}

// Visitor that materializes A (and B) at compile time, then dispatches.
template <class Op, class A>
struct DispatchBinRight {
    backend::gpu::eml::State* s;
    syntax::eml::Expr lhs_e;
    template <class B>
    [[nodiscard]] __forceinline__ __device__
    Decision operator()(syntax::eml::Id<B> rhs_id) const {
        return bin_dispatch<Op, A, B>(s, lhs_e, rhs_id.erase());
    }
};

template <class Op>
struct DispatchBinOp {
    backend::gpu::eml::State* s;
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
    backend::gpu::eml::State* s;
    template <class A>
    [[nodiscard]] __forceinline__ __device__
    Decision operator()(syntax::eml::Id<A> a) const {
        return un_dispatch<Op, A>(s, a.erase());
    }
};

template <class Op>
struct DispatchUnExpr {
    backend::gpu::eml::State* s;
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
Decision dispatch_prebuilt_binary(backend::gpu::eml::State* s, syntax::eml::Expr a) {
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
// The generic `backend::gpu::AlgEntry<Tag, Op, DispatchPolicy>`
// (backend/gpu/alg_entry.cuh) encapsulates the prebuilt vs operand-form
// fork and the arity-based dispatch skeleton. EML supplies the
// `DispatchPolicy` struct below, which wraps `visit_expr` + the basis-
// local `detail_dispatch::DispatchBinOp<Op>` / `DispatchUnOp<Op>` /
// `dispatch_prebuilt_binary<Op>`. `AlgEntry<Op>` is then an alias for
// the generic template keyed on `eml_tag` + this policy.
//
// The generic layer knows nothing about `visit_expr` or the dispatch
// visitors; it calls through the policy, which reaches into EML's
// dispatch namespace. TT's backend layer will define its own
// `TtDispatchPolicy` + `AlgEntry<Op>` alias the same way.

struct EmlDispatchPolicy {
    using Decision = backend::gpu::eml::Decision;

    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static Decision dispatch_binary(backend::gpu::eml::State* s,
                                    syntax::eml::Expr a, syntax::eml::Expr b) {
        return visit_expr(a, detail_dispatch::DispatchBinOp<Op>{s, b});
    }

    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static Decision dispatch_prebuilt_binary(backend::gpu::eml::State* s,
                                             syntax::eml::Expr a) {
        return detail_dispatch::dispatch_prebuilt_binary<Op>(s, a);
    }

    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static Decision dispatch_unary(backend::gpu::eml::State* s,
                                   syntax::eml::Expr target) {
        return visit_expr(target, detail_dispatch::DispatchUnOp<Op>{s});
    }
};

template <class Op>
using AlgEntry = backend::gpu::AlgEntry<eml_tag, Op, EmlDispatchPolicy>;

template <class AlgTag> struct entry_handler_for;
template <> struct entry_handler_for<AlgMul>   { using type = AlgEntry<syntax::eml::Mul>;   };
template <> struct entry_handler_for<AlgSub>   { using type = AlgEntry<syntax::eml::Sub>;   };
template <> struct entry_handler_for<AlgAdd>   { using type = AlgEntry<syntax::eml::Add>;   };
template <> struct entry_handler_for<AlgRecip> { using type = AlgEntry<syntax::eml::Recip>; };
template <> struct entry_handler_for<AlgLn>    { using type = AlgEntry<syntax::eml::Ln>;    };
template <> struct entry_handler_for<AlgExp>   { using type = AlgEntry<syntax::eml::Exp>;   };

// Enforce: every AlgEntry<Op> has Op ∈ syntax::eml::Kinds. AlgEntry
// branches on `is_binary_v<Op>`, which is only defined for Kinds.
// A future Alg tag with an Op outside Kinds would silently hit the
// unary branch; the concept check surfaces it as a hard compile error.
static_assert(syntax::eml::Kind<syntax::eml::Mul>,   "AlgMul Op not a Kind");
static_assert(syntax::eml::Kind<syntax::eml::Sub>,   "AlgSub Op not a Kind");
static_assert(syntax::eml::Kind<syntax::eml::Add>,   "AlgAdd Op not a Kind");
static_assert(syntax::eml::Kind<syntax::eml::Recip>, "AlgRecip Op not a Kind");
static_assert(syntax::eml::Kind<syntax::eml::Ln>,    "AlgLn Op not a Kind");
static_assert(syntax::eml::Kind<syntax::eml::Exp>,   "AlgExp Op not a Kind");

// Enforce: every Alg in `Algs` has an `entry_handler_for` specialization.
// Missing handler should surface at the declaration boundary, not at
// the dispatch site inside AlgDispatchEntry::impl. Uses a SFINAE probe
// to detect whether entry_handler_for<Alg>::type is well-formed; on
// miss, the first offending Alg is named via
// `rewrite::errors::MissingAlgHandler<Alg>`.
namespace detail_entry_handler_audit {

template <class Alg, class = void>
struct has_entry_handler : std::false_type {};
template <class Alg>
struct has_entry_handler<Alg, std::void_t<typename entry_handler_for<Alg>::type>>
    : std::true_type {};

template <class AlgsTuple> struct all_have_handlers;
template <class... A>
struct all_have_handlers<std::tuple<A...>>
    : std::bool_constant<(has_entry_handler<A>::value && ...)> {};

// Find-first-missing walker; yields `void` if every Alg has a handler,
// otherwise names the first broken Alg inside a MissingAlgHandler.
template <class AlgsTuple> struct find_missing_handler { using type = void; };
template <class A, class... Rest>
struct find_missing_handler<std::tuple<A, Rest...>> {
    using type = std::conditional_t<has_entry_handler<A>::value,
        typename find_missing_handler<std::tuple<Rest...>>::type,
        rewrite::errors::MissingAlgHandler<A>>;
};

}  // namespace detail_entry_handler_audit

static_assert(detail_entry_handler_audit::all_have_handlers<Algs>::value,
              "Some Alg tag in the Algs tuple lacks an entry_handler_for "
              "specialization. Add one in handlers.cuh below the primary "
              "declaration, or remove the tag from Algs.");
static_assert(std::is_same_v<
                  typename detail_entry_handler_audit::find_missing_handler<Algs>::type,
                  void>,
              "See rewrite::errors::MissingAlgHandler in the compile trace");

struct AlgDispatchEntry {
    template <class Head, class... Tail>
    [[nodiscard]] __forceinline__ __device__
    static Decision impl(backend::gpu::eml::State* s, uint8_t a,
                         syntax::eml::Expr x, syntax::eml::Expr y, bool prebuilt,
                         std::tuple<Head, Tail...>) {
        if (a == alg_index_v<Head>)
            return entry_handler_for<Head>::type::apply(s, x, y, prebuilt);
        if constexpr (sizeof...(Tail) > 0)
            return impl(s, a, x, y, prebuilt, std::tuple<Tail...>{});
        __builtin_unreachable();
    }

    [[nodiscard]] __forceinline__ __device__
    static Decision run(backend::gpu::eml::State* s, uint8_t a,
                        syntax::eml::Expr x, syntax::eml::Expr y,
                        bool prebuilt = false) {
        return impl(s, a, x, y, prebuilt, Algs{});
    }
};

// ---------- sym_* helpers ----------
// sym_mul/sub/add/recip go through hylo + AlgDispatchEntry; sym_ln/exp
// dispatch directly via InterpretForRuntime (no continuation stack needed).

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_recip_eval(backend::gpu::eml::State* s, syntax::eml::Expr x) {
    return backend::gpu::hylo_run<eml_tag, Decision, Frame, AlgDispatchEntry, KontDispatch>(
        s, alg_index_v<AlgRecip>, x);
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_mul_eval(backend::gpu::eml::State* s,
                               syntax::eml::Expr a, syntax::eml::Expr b) {
    return backend::gpu::hylo_run<eml_tag, Decision, Frame, AlgDispatchEntry, KontDispatch>(
        s, alg_index_v<AlgMul>, a, b);
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_sub_eval(backend::gpu::eml::State* s,
                               syntax::eml::Expr a, syntax::eml::Expr b) {
    return backend::gpu::hylo_run<eml_tag, Decision, Frame, AlgDispatchEntry, KontDispatch>(
        s, alg_index_v<AlgSub>, a, b);
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_add_eval(backend::gpu::eml::State* s,
                               syntax::eml::Expr a, syntax::eml::Expr b) {
    return backend::gpu::hylo_run<eml_tag, Decision, Frame, AlgDispatchEntry, KontDispatch>(
        s, alg_index_v<AlgAdd>, a, b);
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_ln_eval(backend::gpu::eml::State* s, syntax::eml::Expr x) {
    return visit_expr(x, detail_dispatch::DispatchUnExpr<syntax::eml::Ln>{s});
}

[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr sym_exp_eval(backend::gpu::eml::State* s, syntax::eml::Expr x) {
    return visit_expr(x, detail_dispatch::DispatchUnExpr<syntax::eml::Exp>{s});
}

// ---------- EmlRuntime ----------

struct EmlRuntime {
    using state_type = backend::gpu::eml::State;
    using expr_type  = syntax::eml::Expr;

    [[nodiscard]] __forceinline__ __device__
    static expr_type undef_expr() { return theory::eml::EXPR_UNDEF; }

    [[nodiscard]] __forceinline__ __device__
    static bool is_undef(expr_type e) { return e == theory::eml::EXPR_UNDEF; }

    [[nodiscard]] __forceinline__ __device__
    static bool overflowed(const state_type& s) { return s.overflow; }

    __forceinline__ __device__
    static void init(state_type* s) { backend::gpu::eml::init_state(s); }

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
