#pragma once

// rewrite::plan  — CPS-transformed plan types and structural resolvers.
//
// A `CallTree<Plan>` action lowering is represented by
// `plan::Seq<Stage..., Tail>` where each Stage names the algorithm it
// calls, the head expr to normalize, the saved bindings, and the
// post-operation that `combine` builds when the continuation fires. See
// DESIGN.md §"CPS transform: Plan and Stage" (lines ~1366-1670).
//
// Placeholder grammar separates binding-time references (Slot<N>) from
// continuation-time references (SavedRef<I>, Result). The resolver
// library checks these statically — `resolve_head` never sees SavedRef
// (HeadExpr grammar forbids it); `resolve_barg` never sees Slot (BArg
// grammar forbids it).
//
// Backend requirements:
//   * `backend::gpu::intern_for<Op>(State*, Expr...)`: arity-polymorphic
//     intern. Used by `resolve_head` / `resolve_barg` to build nested
//     Build<Op, ...> forms.
//   * Bindings-like aggregate supplying `operator[](size_t) -> Expr`.
//   * SavedFrame-like aggregate supplying `.slots[I] -> Expr`.

#include <cstddef>
#include <tuple>
#include <type_traits>

#include "expr.cuh"
#include "../syntax/eml/expr.cuh"

// `backend::gpu::State` + `backend::gpu::intern_for<Op>(State*, Expr...)`
// are declared in `flat_pool_machine.cuh`. Resolvers below reference
// them via qualified dependent-name lookup; they resolve at template
// instantiation time, which occurs after the backend layer is included.
namespace backend::gpu { struct State; }

namespace rewrite::plan {

// ---------- Placeholder grammar ----------
//
// Three placeholder types carry different meanings depending on the
// Stage field that contains them. The library's resolver rejects
// misuse statically — writing SavedRef<I> in a HeadExpr context or
// Slot<N> in a BArg context fails to compile (no resolver
// specialization matches).
//
//   Slot<N>       — read bindings[N]. Valid in HeadExpr (which is
//                   resolved against the CALL-site Bindings) and in
//                   the Saved tuple (where it names which bindings
//                   positions to stash at CALL time).
//   SavedRef<I>   — read frame.slots[I]. Valid in BArgs and
//                   CarrySaved (where the frame has been populated
//                   by the previous stage's Saved / prior CarrySaved).
//   Result        — the prior alg's DONE value (forwarded by the
//                   trampoline). Valid in BArgs, CarrySaved, and
//                   HeadExpr (only for non-first stages).
//
// Grammar:
//   HeadExpr   ::= Slot<N> | Result | Canonical<Seed> | Build<Op, HeadExpr...>
//   Saved      ::= std::tuple<Slot<N>...>
//   BArg       ::= SavedRef<I> | Result | Canonical<Seed> | Build<Op, BArg...>
//   BArgs      ::= BuildArgs<BArg...>
//   CarrySaved ::= std::tuple<(SavedRef<I> | Result | Canonical<Seed>)...>

template <size_t N> struct Slot     {};
template <size_t I> struct SavedRef {};
struct              Result           {};

template <class... Elems> struct BuildArgs {};

// Sentinel BuildOp for stages that forward a single BArg without
// interning. Required for plans where the next stage's alg would
// interact with an intermediate intern in unintended ways (e.g., a
// Stage<AlgRecip, ..., Recip, ...> would produce Recip(b), and the
// next AlgRecip on that node triggers `recip_recip` → b, yielding
// r_b = b instead of r_b = Recip(b)). With BuildOp=Identity the
// combine forwards the single BArg's resolved Expr directly.
//
// Semantic equivalence contract: for an Op whose alg has NO
// wrap-unwrap rule on pre-built Op nodes (no rule like
// `Op(Op(x)) -> x`), `Stage<Alg, H, S, Identity, BArgs<Result>, CS>`
// followed by `Tail<AlgFor<Op>, Result, ()>` is runtime-equivalent
// to `Stage<Alg, H, S, Op, BArgs<Result>, CS>` followed by the same
// Tail. Theories declare which Ops are unsafe via
// `has_unwrap_rule<Op>`; the metaprogram consults this to decide
// whether to emit Op or Identity. For EML only Recip has an unwrap
// rule (recip_recip).
struct Identity {};

// Customization point: does the theory have a wrap-unwrap rule
// (e.g., `Op(Op(x)) -> x`, `Ln(Exp(x)) -> x`) whose LHS matches a
// pre-built Op node built during a plan stage's combine? If true,
// use Identity BuildOp instead of Op to prevent the alg from
// auto-unwrapping. Defaults to false (safe for most ops).
template <class Op> struct has_unwrap_rule : std::false_type {};
template <class Op>
inline constexpr bool has_unwrap_rule_v = has_unwrap_rule<Op>::value;

// Trait: does resolving this HeadExpr produce a pre-built node (one
// interned by `intern_for<Op>`) vs. a raw binding value?
//
// Binary alg handlers read Decision::prebuilt to detect pre-built
// CALL mode; unary alg handlers use the same check. Lower::emit sets
// arg2 according to this trait for the HEAD stage (where HeadExpr is
// bindings-derived).
//
// Note: `Result` is NOT statically classifiable as pre-built — its
// pre-built-ness depends on the producing stage's `BuildOp`
// (Identity → raw, intern op → pre-built). For non-head stages,
// TreeKont::handle uses `stage_combines_to_prebuilt<Stage>` instead.
template <class E> struct is_pre_built : std::false_type {};
template <class Op, class... Cs>
struct is_pre_built<rewrite::expr::Build<Op, Cs...>> : std::true_type {};
template <class E> inline constexpr bool is_pre_built_v = is_pre_built<E>::value;

// Trait: does a Stage's combine produce a pre-built node? Identity
// combine forwards a single BArg raw; all other BuildOps intern.
template <class Stage> struct stage_combines_to_prebuilt
    : std::bool_constant<!std::is_same_v<typename Stage::build_op, Identity>> {};
template <class Stage>
inline constexpr bool stage_combines_to_prebuilt_v =
    stage_combines_to_prebuilt<Stage>::value;

// ---------- Index traits ----------

namespace detail {

template <class S> struct slot_index;
template <size_t N> struct slot_index<Slot<N>> : std::integral_constant<size_t, N> {};
template <class S> inline constexpr size_t slot_index_v = slot_index<S>::value;

template <class S> struct saved_ref_index;
template <size_t I> struct saved_ref_index<SavedRef<I>>
    : std::integral_constant<size_t, I> {};
template <class S> inline constexpr size_t saved_ref_index_v =
    saved_ref_index<S>::value;

// ---------- Resolver library ----------
//
// resolve_head<E>: HeadExpr → Expr.
// `forwarded` is only read for `E = Result`. The canonical CPS
// transform guarantees first-stage HeadExprs never use `Result`, so
// Lower::emit can pass a zero Expr placeholder.
template <class E> struct resolve_head;

template <size_t K>
struct resolve_head<Slot<K>> {
    template <class B>
    [[nodiscard]] __forceinline__ __device__ static syntax::eml::Expr
    call(backend::gpu::State*, syntax::eml::Expr, const B& b) { return b[K]; }
};

template <class Seed>
struct resolve_head<rewrite::expr::Canonical<Seed>> {
    template <class B>
    [[nodiscard]] __forceinline__ __device__ static syntax::eml::Expr
    call(backend::gpu::State*, syntax::eml::Expr, const B&) { return Seed::expr(); }
};

template <>
struct resolve_head<Result> {
    template <class B>
    [[nodiscard]] __forceinline__ __device__ static syntax::eml::Expr
    call(backend::gpu::State*, syntax::eml::Expr forwarded, const B&) {
        return forwarded;
    }
};

template <class Op, class... Cs>
struct resolve_head<rewrite::expr::Build<Op, Cs...>> {
    template <class B>
    [[nodiscard]] __forceinline__ __device__ static syntax::eml::Expr
    call(backend::gpu::State* s, syntax::eml::Expr forwarded, const B& b) {
        return backend::gpu::intern_for<Op>(s,
            resolve_head<Cs>::call(s, forwarded, b)...);
    }
};

// resolve_barg<A>: BArg → Expr.
template <class A> struct resolve_barg;

template <size_t I>
struct resolve_barg<SavedRef<I>> {
    template <class SF>
    [[nodiscard]] __forceinline__ __device__ static syntax::eml::Expr
    call(backend::gpu::State*, syntax::eml::Expr, const SF& frame) {
        return frame.slots[I];
    }
};

template <>
struct resolve_barg<Result> {
    template <class SF>
    [[nodiscard]] __forceinline__ __device__ static syntax::eml::Expr
    call(backend::gpu::State*, syntax::eml::Expr result, const SF&) {
        return result;
    }
};

template <class Seed>
struct resolve_barg<rewrite::expr::Canonical<Seed>> {
    template <class SF>
    [[nodiscard]] __forceinline__ __device__ static syntax::eml::Expr
    call(backend::gpu::State*, syntax::eml::Expr, const SF&) {
        return Seed::expr();
    }
};

template <class Op, class... Cs>
struct resolve_barg<rewrite::expr::Build<Op, Cs...>> {
    template <class SF>
    [[nodiscard]] __forceinline__ __device__ static syntax::eml::Expr
    call(backend::gpu::State* s, syntax::eml::Expr result, const SF& frame) {
        return backend::gpu::intern_for<Op>(s,
            resolve_barg<Cs>::call(s, result, frame)...);
    }
};

// fill_saved<Saved>: populate a SavedFrame from Bindings. Used at
// CALL-time from Lower::emit.
template <class Saved> struct fill_saved;

template <class... Slots>
struct fill_saved<std::tuple<Slots...>> {
    template <class SF, class B>
    __forceinline__ __device__ static void
    call(SF& frame, const B& b) {
        size_t i = 0;
        ((frame.slots[i++] = b[slot_index_v<Slots>]), ...);
    }
};

// fill_carry<CarrySaved>: populate the NEXT stage's SavedFrame at
// Kont-time from (old frame, result). Used by Stage::carry to thread
// intermediate results across stages for multi-non-flat-args plans
// (e.g., PlanRecipMul needs to carry r_a alongside evaluating
// Recip(b)). Reuses resolve_barg since CarrySaved grammar is the
// same as BArg (SavedRef<I> | Result | Canonical<Seed>).
template <class CarrySaved> struct fill_carry;

template <class... Args>
struct fill_carry<std::tuple<Args...>> {
    template <class SF>
    __forceinline__ __device__ static void
    call(SF& new_frame, syntax::eml::Expr result, const SF& old_frame) {
        size_t i = 0;
        ((new_frame.slots[i++] =
            resolve_barg<Args>::call(
                static_cast<backend::gpu::State*>(nullptr), result, old_frame)), ...);
    }
};

// resolve_barg_list<BArgs>: delegate unpacker used by Stage::combine.
// For BuildOp=Identity, forwards the single resolved BArg without
// interning (requires exactly one BArg). Otherwise, interns via
// intern_for<Op>.
template <class BA> struct resolve_barg_list;

template <class... Es>
struct resolve_barg_list<BuildArgs<Es...>> {
    template <class Op, class SF>
    [[nodiscard]] __forceinline__ __device__ static syntax::eml::Expr
    intern_into(backend::gpu::State* s, syntax::eml::Expr result, const SF& frame) {
        if constexpr (std::is_same_v<Op, Identity>) {
            static_assert(sizeof...(Es) == 1,
                "plan::Identity BuildOp requires BuildArgs with exactly one entry.");
            using OnlyArg = std::tuple_element_t<0, std::tuple<Es...>>;
            return resolve_barg<OnlyArg>::call(s, result, frame);
        } else {
            return backend::gpu::intern_for<Op>(s,
                resolve_barg<Es>::call(s, result, frame)...);
        }
    }
};

// saved_size<Saved>: number of slots in the Saved tuple.
template <class Saved> struct saved_size;
template <class... Ss>
struct saved_size<std::tuple<Ss...>>
    : std::integral_constant<size_t, sizeof...(Ss)> {};
template <class Saved> inline constexpr size_t saved_size_v = saved_size<Saved>::value;

}  // namespace detail

// ---------- Plan structure ----------

// A Stage is one non-terminal continuation level.
//   Alg         — algorithm tag the stage CALLs
//   HeadExpr    — expression to normalize (read from Bindings / forwarded)
//   Saved       — tuple of Slots saved into SavedFrame for combine
//   BuildOp     — operator combine builds when the continuation fires
//   BArgs       — BuildArgs<BArg...> describing positional arguments
//   CarrySaved  — tuple of (SavedRef<I>|Result|Canonical<Seed>) that
//                 populate the NEXT stage's SavedFrame at Kont-time.
//                 Defaults to empty (no carry). Used by multi-non-flat
//                 plans that need to thread an intermediate result
//                 across stages (e.g., PlanRecipMul carries r_a while
//                 evaluating Recip(b)).
template <class Alg_, class HeadExpr_, class Saved_, class BuildOp_, class BArgs_,
          class CarrySaved_ = std::tuple<>>
struct Stage {
    using alg          = Alg_;
    using head_expr    = HeadExpr_;
    using saved        = Saved_;
    using build_op     = BuildOp_;
    using build_args   = BArgs_;
    using carry_saved  = CarrySaved_;

    template <size_t N, class Bindings>
    [[nodiscard]] __forceinline__ __device__ static syntax::eml::Expr
    prepare_head(backend::gpu::State* s,
                 syntax::eml::Expr forwarded,
                 const Bindings& b) {
        return detail::resolve_head<HeadExpr_>::call(s, forwarded, b);
    }

    template <size_t N, class SF, class Bindings>
    [[nodiscard]] __forceinline__ __device__ static SF
    prepare_saved(backend::gpu::State*, const Bindings& b) {
        SF frame{};
        detail::fill_saved<Saved_>::call(frame, b);
        return frame;
    }

    template <class SF>
    [[nodiscard]] __forceinline__ __device__ static syntax::eml::Expr
    combine(backend::gpu::State* s, syntax::eml::Expr result, const SF& frame) {
        return detail::resolve_barg_list<BArgs_>::template intern_into<BuildOp_>(
            s, result, frame);
    }

    // Populate the next stage's SavedFrame at Kont-time. For stages
    // with `CarrySaved = std::tuple<>` (the default), this returns an
    // empty frame — matching DESIGN's baseline single-Expr-through-
    // combined threading.
    template <class SF>
    [[nodiscard]] __forceinline__ __device__ static SF
    carry(backend::gpu::State*, syntax::eml::Expr result, const SF& old_frame) {
        SF new_frame{};
        detail::fill_carry<CarrySaved_>::call(new_frame, result, old_frame);
        return new_frame;
    }
};

// A Tail is the terminal stage. Its alg's DONE is the plan's output;
// no combine runs.
template <class Alg_, class HeadExpr_, class Saved_>
struct Tail {
    using alg        = Alg_;
    using head_expr  = HeadExpr_;
    using saved      = Saved_;

    template <size_t N, class Bindings>
    [[nodiscard]] __forceinline__ __device__ static syntax::eml::Expr
    prepare_head(backend::gpu::State* s,
                 syntax::eml::Expr forwarded,
                 const Bindings& b) {
        return detail::resolve_head<HeadExpr_>::call(s, forwarded, b);
    }

    template <size_t N, class SF, class Bindings>
    [[nodiscard]] __forceinline__ __device__ static SF
    prepare_saved(backend::gpu::State*, const Bindings& b) {
        SF frame{};
        detail::fill_saved<Saved_>::call(frame, b);
        return frame;
    }
};

// A Plan is an ordered Seq: zero or more Stages followed by exactly one
// Tail (structural invariant; not type-enforced here).
template <class... Elems> struct Seq {};

// ---------- Plan traits ----------

namespace detail {

template <class P> struct plan_head;
template <class First, class... Rest>
struct plan_head<Seq<First, Rest...>> { using type = First; };
template <class P> using plan_head_t = typename plan_head<P>::type;

template <class P> struct plan_tail;
template <class First, class... Rest>
struct plan_tail<Seq<First, Rest...>> { using type = Seq<Rest...>; };
template <class P> using plan_tail_t = typename plan_tail<P>::type;

template <class P> struct plan_is_empty : std::false_type {};
template <> struct plan_is_empty<Seq<>> : std::true_type {};
template <class P> inline constexpr bool plan_is_empty_v = plan_is_empty<P>::value;

// max_saved_size<Plan>: largest frame size across every Stage (|Saved|
// OR |CarrySaved|, whichever is larger per Stage) and every Tail
// (|Saved|). Used by the backend to size SavedFrameN.
template <class P> struct max_saved_size;
template <>
struct max_saved_size<Seq<>> : std::integral_constant<size_t, 0> {};

namespace helper {
template <size_t A, size_t B>
struct max2 : std::integral_constant<size_t, (A > B ? A : B)> {};
}

template <class Alg_, class H_, class S_, class BO_, class BA_, class CS_, class... Rest>
struct max_saved_size<Seq<Stage<Alg_, H_, S_, BO_, BA_, CS_>, Rest...>>
    : std::integral_constant<size_t,
        helper::max2<
            helper::max2<saved_size_v<S_>, saved_size_v<CS_>>::value,
            max_saved_size<Seq<Rest...>>::value
        >::value> {};

template <class Alg_, class H_, class S_, class... Rest>
struct max_saved_size<Seq<Tail<Alg_, H_, S_>, Rest...>>
    : std::integral_constant<size_t,
        helper::max2<saved_size_v<S_>, max_saved_size<Seq<Rest...>>::value>::value> {};

template <class P> inline constexpr size_t max_saved_size_v = max_saved_size<P>::value;

}  // namespace detail

}  // namespace rewrite::plan
