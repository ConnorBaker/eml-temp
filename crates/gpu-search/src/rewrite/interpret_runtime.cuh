#pragma once

// rewrite::InterpretForRuntime  — Decision-emitting catamorphism over a
// normalized Program AST.
//
// The scaffold walks `Seq<Rs...>`, tries each alternative in order; each
// Rule's MatchAppliesAt gates compile-time applicability, then
// MatchExtractBindings + MatchValueCheck do runtime extraction and
// predicate evaluation. If a rule fires, Lower<Shape>::emit<Action>
// produces the Decision. Non-firing rules fall through. Terminal<Op>
// terminates the Seq with an unconditional intern.
//
// Every `try_fire` is `__forceinline__` and `applies` is a `constexpr`
// bool; non-applicable branches are pruned before code generation via
// `if constexpr`.

#include <tuple>
#include <type_traits>

#include "program.cuh"
#include "shape.cuh"
#include "normalize.cuh"
#include "signature.cuh"

#ifdef KERNEL_TRACE_RULES
#include <cstdio>
#endif

namespace rewrite {

template <class Backend, class Theory, class Program, class Op, class... ChildKinds>
struct InterpretForRuntime;

// ---- Rule ----
template <class Backend, class Theory, class M, class A, class Meta,
          class Op, class... Ks>
struct InterpretForRuntime<Backend, Theory, Rule<M, A, Meta>, Op, Ks...> {
    static constexpr bool applies =
        Backend::template MatchAppliesAt<M, Op, Ks...>::value;

    __device__ __forceinline__ static bool
    try_fire(typename Backend::state_t* s,
             const typename Backend::template child_exprs_t<Ks...>& cs,
             typename Backend::decision_t& out)
    {
        if constexpr (applies) {
            auto bindings = Backend::template MatchExtractBindings<M>::capture(s, cs);
            if (!bindings.valid) return false;
            if (!Backend::template MatchValueCheck<M>::holds(s, cs, bindings)) return false;
            using Shape = ShapeOf_t<A>;
            out = Backend::template Lower<Shape>::template emit<A>(s, bindings);
#ifdef KERNEL_TRACE_RULES
            printf("rule fired: %s\n", Meta::name);
#endif
            return true;
        } else {
            return false;
        }
    }
};

// ---- Scoped<D, Inner> ----
template <class Backend, class Theory, class D, class Inner,
          class Op, class... Ks>
struct InterpretForRuntime<Backend, Theory, Scoped<D, Inner>, Op, Ks...> {
    static constexpr bool applies =
        D::template covers<typename rewrite::ArityOf<Op>::type, std::tuple<Ks...>> &&
        InterpretForRuntime<Backend, Theory, Inner, Op, Ks...>::applies;

    __device__ __forceinline__ static bool
    try_fire(typename Backend::state_t* s,
             const typename Backend::template child_exprs_t<Ks...>& cs,
             typename Backend::decision_t& out)
    {
        if constexpr (applies) {
            return InterpretForRuntime<Backend, Theory, Inner, Op, Ks...>::try_fire(s, cs, out);
        } else {
            return false;
        }
    }
};

// ---- Guarded<G, Inner> ----
template <class Backend, class Theory, class G, class Inner,
          class Op, class... Ks>
struct InterpretForRuntime<Backend, Theory, Guarded<G, Inner>, Op, Ks...> {
    static constexpr bool applies =
        InterpretForRuntime<Backend, Theory, Inner, Op, Ks...>::applies;

    __device__ __forceinline__ static bool
    try_fire(typename Backend::state_t* s,
             const typename Backend::template child_exprs_t<Ks...>& cs,
             typename Backend::decision_t& out)
    {
        if constexpr (applies) {
            if (!G::check(s, cs)) return false;
            return InterpretForRuntime<Backend, Theory, Inner, Op, Ks...>::try_fire(s, cs, out);
        } else {
            return false;
        }
    }
};

// ---- Terminal<Op>: interns the node as-is ----
template <class Backend, class Theory, class TermOp, class Op, class... Ks>
struct InterpretForRuntime<Backend, Theory, Terminal<TermOp>, Op, Ks...> {
    static_assert(std::is_same_v<TermOp, Op>,
                  "Terminal<Op> in ProgramFor<Op'> with Op != Op'");
    static constexpr bool applies = true;

    __device__ __forceinline__ static bool
    try_fire(typename Backend::state_t* s,
             const typename Backend::template child_exprs_t<Ks...>& cs,
             typename Backend::decision_t& out)
    {
        out = Backend::template TerminalEmit<Op>::run(s, cs);
        return true;
    }
};

// ---- Seq<First, Rest...>: first-match dispatch ----
template <class Backend, class Theory, class Op, class... Ks>
struct InterpretForRuntime<Backend, Theory, Seq<>, Op, Ks...> {
    static constexpr bool applies = false;
    __device__ __forceinline__ static bool
    try_fire(typename Backend::state_t*,
             const typename Backend::template child_exprs_t<Ks...>&,
             typename Backend::decision_t&)
    { return false; }
};

template <class Backend, class Theory, class First, class... Rest,
          class Op, class... Ks>
struct InterpretForRuntime<Backend, Theory, Seq<First, Rest...>, Op, Ks...> {
    using head_entry = InterpretForRuntime<Backend, Theory, First, Op, Ks...>;
    using tail_entry = InterpretForRuntime<Backend, Theory, Seq<Rest...>, Op, Ks...>;

    static constexpr bool applies = head_entry::applies || tail_entry::applies;

    __device__ __forceinline__ static bool
    try_fire(typename Backend::state_t* s,
             const typename Backend::template child_exprs_t<Ks...>& cs,
             typename Backend::decision_t& out)
    {
        if constexpr (head_entry::applies) {
            if (head_entry::try_fire(s, cs, out)) return true;
        }
        if constexpr (tail_entry::applies) {
            return tail_entry::try_fire(s, cs, out);
        }
        return false;
    }
};

// Entry alias: run the operator's canonical program.
template <class Backend, class Theory, class Op, class... Ks>
using InterpretOp_t = InterpretForRuntime<Backend, Theory,
                                          CanonicalProgramFor_t<Theory, Op>,
                                          Op, Ks...>;

// Top-level run: try_fire the canonical program; on no-fire, fall through
// to TerminalEmit (guaranteed applicable by ProgramC: Terminal is last).
template <class Backend, class Theory, class Op, class... Ks>
__device__ __forceinline__ typename Backend::decision_t
interpret_op(typename Backend::state_t* s,
             const typename Backend::template child_exprs_t<Ks...>& cs)
{
    using Entry = InterpretOp_t<Backend, Theory, Op, Ks...>;
    typename Backend::decision_t out{};
    if (Entry::try_fire(s, cs, out)) return out;
    // Program should always have a firing rule (Terminal<Op> is last).
    return Backend::template TerminalEmit<Op>::run(s, cs);
}

}  // namespace rewrite
