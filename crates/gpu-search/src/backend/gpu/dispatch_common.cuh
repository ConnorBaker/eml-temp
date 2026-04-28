#pragma once

// backend::gpu  — generic dispatch scaffolding shared by every basis.
//
//   `bin_dispatch<Backend, Theory, Op, A, B>(s, a, b)` and
//   `un_dispatch<Backend, Theory, Op, A>(s, a)` are the InterpretOp_t
//   fire-then-fallback helpers. Per-basis layers used to hand-roll
//   these; they're basis-neutral once routed through Backend member
//   aliases + BasisTraits<Tag>.
//
//   `DispatchBinOp<Tag, Theory, Op>`, `DispatchBinRight<Tag, Theory,
//   Op, A>`, `DispatchUnOp<Tag, Theory, Op>`, `DispatchUnExpr<Tag,
//   Theory, Op>` are the visitors handed to `visit_expr`. Each
//   deduces the operand's kind from the `IdType` parameter's nested
//   `kind` alias, so nothing names `syntax::eml::Id<A>` or
//   `syntax::tt::Id<A>` directly.
//
//   `StandardDispatchPolicy<Backend, Theory>` bundles the three
//   entry points `AlgEntry` calls (dispatch_binary, dispatch_unary,
//   dispatch_prebuilt_binary). Every basis's policy becomes an alias
//   to this template.
//
//   `Runtime<Backend, Theory>` wraps the search-basis interface
//   (undef_expr / is_undef / overflowed / init + the six sym_*
//   operators). Ln/Exp go through visit_expr directly (DispatchUnExpr);
//   the binary/Recip ops route through the hylo trampoline.

#include <cstdint>
#include <utility>

#include "../../rewrite/interpret_runtime.cuh"
#include "alg_dispatch.cuh"
#include "alg_entry.cuh"
#include "basis_traits.cuh"
#include "bindings.cuh"
#include "hylo.cuh"

namespace backend::gpu {

// ---------- Fire-or-fallback helpers ----------

template <class Backend, class Theory, class Op, class A, class B>
[[nodiscard]] __forceinline__ __device__
typename Backend::decision_t
bin_dispatch(typename Backend::state_t* s,
             expr_of_t<typename Backend::tag> a,
             expr_of_t<typename Backend::tag> b) {
    using Tag = typename Backend::tag;
    ChildExprs<Tag, A, B> cs{a, b};
    using Entry = rewrite::InterpretOp_t<Backend, Theory, Op, A, B>;
    typename Backend::decision_t out{};
    if (Entry::try_fire(s, cs, out)) return out;
    return Backend::template TerminalEmit<Op>::run(s, cs);
}

template <class Backend, class Theory, class Op, class A>
[[nodiscard]] __forceinline__ __device__
typename Backend::decision_t
un_dispatch(typename Backend::state_t* s,
            expr_of_t<typename Backend::tag> a) {
    using Tag = typename Backend::tag;
    ChildExprs<Tag, A> cs{a};
    using Entry = rewrite::InterpretOp_t<Backend, Theory, Op, A>;
    typename Backend::decision_t out{};
    if (Entry::try_fire(s, cs, out)) return out;
    return Backend::template TerminalEmit<Op>::run(s, cs);
}

// ---------- Dispatch visitors ----------

template <class Backend, class Theory, class Op, class A>
struct DispatchBinRight {
    typename Backend::state_t* s;
    expr_of_t<typename Backend::tag> lhs_e;
    template <class IdType>
    [[nodiscard]] __forceinline__ __device__
    typename Backend::decision_t operator()(IdType rhs_id) const {
        using B = typename IdType::kind;
        return bin_dispatch<Backend, Theory, Op, A, B>(s, lhs_e, rhs_id.erase());
    }
};

template <class Backend, class Theory, class Op>
struct DispatchBinOp {
    typename Backend::state_t* s;
    expr_of_t<typename Backend::tag> rhs;
    template <class IdType>
    [[nodiscard]] __forceinline__ __device__
    typename Backend::decision_t operator()(IdType lhs) const {
        using A = typename IdType::kind;
        DispatchBinRight<Backend, Theory, Op, A> right{s, lhs.erase()};
        return BasisTraits<typename Backend::tag>::visit_expr(rhs, right);
    }
};

template <class Backend, class Theory, class Op>
struct DispatchUnOp {
    typename Backend::state_t* s;
    template <class IdType>
    [[nodiscard]] __forceinline__ __device__
    typename Backend::decision_t operator()(IdType a) const {
        using A = typename IdType::kind;
        return un_dispatch<Backend, Theory, Op, A>(s, a.erase());
    }
};

// Like DispatchUnOp, but unwraps the resulting Decision and returns
// just `.val`. Used for Ln/Exp in the search basis — those ops never
// emit TAIL/CALL so the trampoline is unnecessary; a direct dispatch
// + grab of DONE's value is cheaper.
template <class Backend, class Theory, class Op>
struct DispatchUnExpr {
    typename Backend::state_t* s;
    template <class IdType>
    [[nodiscard]] __forceinline__ __device__
    expr_of_t<typename Backend::tag> operator()(IdType a) const {
        using A = typename IdType::kind;
        auto d = un_dispatch<Backend, Theory, Op, A>(s, a.erase());
        return d.val;
    }
};

// ---------- StandardDispatchPolicy<Backend, Theory> ----------
//
// Plugs into the generic AlgEntry<Tag, Op, DispatchPolicy>. The three
// entry points are basis-neutral because they route through
// BasisTraits<Tag>::visit_expr + decode_prebuilt_children.

template <class Backend, class Theory>
struct StandardDispatchPolicy {
    using Decision = typename Backend::decision_t;
    using Tag      = typename Backend::tag;

    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static Decision dispatch_binary(typename Backend::state_t* s,
                                    expr_of_t<Tag> a, expr_of_t<Tag> b) {
        return BasisTraits<Tag>::visit_expr(
            a, DispatchBinOp<Backend, Theory, Op>{s, b});
    }

    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static Decision dispatch_prebuilt_binary(typename Backend::state_t* s,
                                             expr_of_t<Tag> a) {
        auto cp = BasisTraits<Tag>::decode_prebuilt_children(*s, a);
        return BasisTraits<Tag>::visit_expr(
            cp.lhs, DispatchBinOp<Backend, Theory, Op>{s, cp.rhs});
    }

    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static Decision dispatch_unary(typename Backend::state_t* s,
                                   expr_of_t<Tag> target) {
        return BasisTraits<Tag>::visit_expr(
            target, DispatchUnOp<Backend, Theory, Op>{s});
    }
};

// ---------- Runtime<Backend, Theory> ----------
//
// The basis's semantic-operation interface as consumed by the search
// basis. Backend must expose `frame_t` and the Alg tags `LnOp` /
// `ExpOp` / `MulOp` / `SubOp` / `AddOp` / `RecipOp` as member aliases.

template <class Backend, class Theory>
struct Runtime {
    using Tag      = typename Backend::tag;
    using State    = typename Backend::state_t;
    using Expr     = expr_of_t<Tag>;
    using Decision = typename Backend::decision_t;
    using Frame    = typename Backend::frame_t;

    using alg_disp_t  = backend::gpu::AlgDispatch<Backend>;
    using kont_disp_t = backend::gpu::KontDispatch<Backend>;

    // Search-basis contract: the search layer names
    // `runtime::state_type` / `runtime::expr_type` (not State/Expr).
    // Keep both spellings so existing search bases don't rebind.
    using state_type = State;
    using expr_type  = Expr;

    [[nodiscard]] __forceinline__ __device__
    static Expr undef_expr() { return BasisTraits<Tag>::undef_expr(); }

    [[nodiscard]] __forceinline__ __device__
    static bool is_undef(Expr e) { return e == BasisTraits<Tag>::undef_expr(); }

    [[nodiscard]] __forceinline__ __device__
    static bool overflowed(const State& s) { return s.overflow; }

    __forceinline__ __device__
    static void init(State* s) { BasisTraits<Tag>::init_state(s); }

private:
    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static Expr hylo_unary(State* s, Expr x) {
        return hylo_run<Tag, Decision, Frame, alg_disp_t, kont_disp_t>(
            s, BasisTraits<Tag>::template alg_index_v<Op>, x);
    }

    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static Expr hylo_binary(State* s, Expr a, Expr b) {
        if constexpr (Op::is_commutative &&
                      BasisTraits<Tag>::sort_commutative_before_hylo) {
            if (BasisTraits<Tag>::commutative_needs_swap(a.disc(), a.idx(),
                                                         b.disc(), b.idx())) {
                Expr t = a;
                a = b;
                b = t;
            }
        }
        return hylo_run<Tag, Decision, Frame, alg_disp_t, kont_disp_t>(
            s, BasisTraits<Tag>::template alg_index_v<Op>, a, b);
    }

    template <class Op>
    [[nodiscard]] __forceinline__ __device__
    static Expr elementary(State* s, Expr x) {
        return BasisTraits<Tag>::visit_expr(
            x, DispatchUnExpr<Backend, Theory, Op>{s});
    }

public:
    [[nodiscard]] __forceinline__ __device__
    static Expr ln(State* s, Expr x)  { return elementary<typename Backend::LnOp>(s, x); }
    [[nodiscard]] __forceinline__ __device__
    static Expr exp(State* s, Expr x) { return elementary<typename Backend::ExpOp>(s, x); }
    [[nodiscard]] __forceinline__ __device__
    static Expr recip(State* s, Expr x) { return hylo_unary<typename Backend::RecipOp>(s, x); }
    [[nodiscard]] __forceinline__ __device__
    static Expr sub(State* s, Expr a, Expr b) { return hylo_binary<typename Backend::SubOp>(s, a, b); }
    [[nodiscard]] __forceinline__ __device__
    static Expr add(State* s, Expr a, Expr b) { return hylo_binary<typename Backend::AddOp>(s, a, b); }
    [[nodiscard]] __forceinline__ __device__
    static Expr mul(State* s, Expr a, Expr b) { return hylo_binary<typename Backend::MulOp>(s, a, b); }
};

}  // namespace backend::gpu
