#pragma once

// backend::gpu  — generic SavedFrameN / DecisionT templates keyed on a
// per-basis Tag. Each basis instantiates with its own tag
// (backend::gpu::eml::eml_tag, …); the traits struct
// `BasisTraits<Tag>` supplies the Expr type the slots/val/arg2 hold.

#include <cstdint>

#include "basis_traits.cuh"

namespace backend::gpu {

// ---------- Decision "prebuilt" bit ----------
//
// Binary alg handlers accept two conventions per DESIGN:
//   * operands form  — (val, arg2) are the two operands.
//   * prebuilt form  — val is a pre-built Op node (Build<Op, lhs, rhs>
//     interned in the pool); the alg decodes its children.
// The `prebuilt` bit on Decision distinguishes the two; handlers read
// it directly via the hylo trampoline which threads the bit through
// AlgDispatch::run.

template <class Tag, size_t N>
struct SavedFrameN {
    expr_of_t<Tag> slots[N];
};

template <class Tag, class SavedFrame>
struct DecisionT {
    enum Kind : uint8_t { DONE, TAIL, CALL };
    Kind               kind;
    uint8_t            alg;
    uint8_t            cont;
    bool               prebuilt;  // val is a pre-built Op node, decode children
    expr_of_t<Tag>     val;
    expr_of_t<Tag>     arg2;
    SavedFrame         frame;

    // Typed factories. Construct a DONE decision carrying `v`, or a
    // TAIL carrying `x` (+ optional `y` for binary algs). The tail
    // form looks up the Alg's index via BasisTraits; call sites
    // write `Decision::template tail<Mul>(a, b)` rather than
    // spelling out `alg_index_v<Mul>` at every callsite.
    [[nodiscard]] __forceinline__ __device__
    static DecisionT done(expr_of_t<Tag> v) {
        DecisionT d{};
        d.kind = DONE;
        d.val  = v;
        return d;
    }

    template <class Alg>
    [[nodiscard]] __forceinline__ __device__
    static DecisionT tail(expr_of_t<Tag> x, expr_of_t<Tag> y = {}) {
        DecisionT d{};
        d.kind = TAIL;
        d.alg  = BasisTraits<Tag>::template alg_index_v<Alg>;
        d.val  = x;
        d.arg2 = y;
        return d;
    }
};

}  // namespace backend::gpu
