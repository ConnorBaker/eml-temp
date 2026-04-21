#pragma once

// backend::gpu  — generic `TerminalEmit<Backend, Op>` and
// `AlgDispatch<Backend>` templates. Both factor out the boilerplate
// each basis used to hand-roll in its handlers file.
//
// `TerminalEmit<Backend, Op>::run(s, cs)` is the fallback when no
// declarative rule fires at Terminal: intern the Op node as written
// and return a DONE decision. The arity-specific overloads use
// BasisTraits<Tag>::intern_for<Op> so the generic layer doesn't name
// basis-specific intern helpers.
//
// `AlgDispatch<Backend>::run(s, alg_idx, x, y, prebuilt)` walks the
// Backend's Algs tuple, finds the alg whose index matches, and
// invokes its entry handler. The entry handler is constructed as
// `AlgEntry<Tag, Op, DispatchPolicy>` where DispatchPolicy comes from
// `Backend::dispatch_policy`. This is the one place that names
// AlgEntry — per-basis layers only supply the DispatchPolicy +
// the Backend alias.

#include <cstdint>
#include <tuple>

#include "alg_entry.cuh"
#include "basis_traits.cuh"
#include "bindings.cuh"
#include "decision.cuh"
#include "konts.cuh"

namespace backend::gpu {

// ---------- TerminalEmit<Backend, Op> ----------

template <class Backend, class Op>
struct TerminalEmit {
    using Tag = typename Backend::tag;
    using Dec = typename Backend::decision_t;

    template <class A>
    [[nodiscard]] __forceinline__ __device__
    static Dec run(typename Backend::state_t* s, const ChildExprs<Tag, A>& cs) {
        return Dec::done(BasisTraits<Tag>::template intern_for<Op>(s, cs[0]));
    }

    template <class A, class B>
    [[nodiscard]] __forceinline__ __device__
    static Dec run(typename Backend::state_t* s, const ChildExprs<Tag, A, B>& cs) {
        return Dec::done(BasisTraits<Tag>::template intern_for<Op>(s, cs[0], cs[1]));
    }
};

// ---------- AlgDispatch<Backend> ----------

// ---------- KontDispatch<Backend> ----------
//
// Tiny wrapper around the generic `kont_dispatch_impl` metafunction.
// Each basis's continuation table is the same shape (AllKonts tuple,
// Algs tuple, Decision, SavedFrame); passing them via Backend member
// aliases keeps per-basis handlers files from re-spelling the call.

template <class Backend>
struct KontDispatch {
    using Tag        = typename Backend::tag;
    using Dec        = typename Backend::decision_t;
    using SavedFrame = typename Backend::saved_frame_t;
    using AllKonts   = typename Backend::all_konts_tuple;
    using Algs       = typename Backend::algs_tuple;

    [[nodiscard]] __forceinline__ __device__
    static Dec run(typename Backend::state_t* s, uint8_t idx,
                   expr_of_t<Tag> result, const SavedFrame& frame) {
        return backend::gpu::detail::kont_dispatch_impl<
            Tag, 0, AllKonts, Algs, Dec, SavedFrame>::run(s, idx, result, frame);
    }
};

// ---------- AlgDispatch<Backend> ----------

template <class Backend>
struct AlgDispatch {
    using Tag       = typename Backend::tag;
    using Dec       = typename Backend::decision_t;
    using AlgsTuple = typename Backend::algs_tuple;
    using Policy    = typename Backend::dispatch_policy;

    template <class Op>
    using entry_for = AlgEntry<Tag, Op, Policy>;

    template <class Head, class... Tail>
    [[nodiscard]] __forceinline__ __device__
    static Dec impl(typename Backend::state_t* s, uint8_t alg_idx,
                    expr_of_t<Tag> x, expr_of_t<Tag> y, bool prebuilt,
                    std::tuple<Head, Tail...>) {
        if (alg_idx == BasisTraits<Tag>::template alg_index_v<Head>) {
            return entry_for<Head>::apply(s, x, y, prebuilt);
        }
        if constexpr (sizeof...(Tail) > 0) {
            return impl(s, alg_idx, x, y, prebuilt, std::tuple<Tail...>{});
        }
        __builtin_unreachable();
    }

    [[nodiscard]] __forceinline__ __device__
    static Dec run(typename Backend::state_t* s, uint8_t alg_idx,
                   expr_of_t<Tag> x, expr_of_t<Tag> y,
                   bool prebuilt = false) {
        return impl(s, alg_idx, x, y, prebuilt, AlgsTuple{});
    }
};

}  // namespace backend::gpu
