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
};

}  // namespace backend::gpu
