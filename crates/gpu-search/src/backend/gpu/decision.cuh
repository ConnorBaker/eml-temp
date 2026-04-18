#pragma once

// backend::gpu  — generic SavedFrameN / DecisionT templates and helper
// factories. The EML-specific layer pins concrete aliases (`SavedFrame`,
// `Decision`, `Frame`) by specifying `kMaxSavedSlots`.

#include <cstdint>

#include "../../syntax/eml/expr.cuh"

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

template <size_t N>
struct SavedFrameN {
    syntax::eml::Expr slots[N];
};

template <class SavedFrame>
struct DecisionT {
    enum Kind : uint8_t { DONE, TAIL, CALL };
    Kind               kind;
    uint8_t            alg;
    uint8_t            cont;
    bool               prebuilt;  // val is a pre-built Op node, decode children
    syntax::eml::Expr  val;
    syntax::eml::Expr  arg2;
    SavedFrame         frame;
};

}  // namespace backend::gpu
