#pragma once

// backend::gpu  — generic SavedFrameN / DecisionT templates and helper
// factories. The EML-specific layer pins concrete aliases (`SavedFrame`,
// `Decision`, `Frame`) by specifying `kMaxSavedSlots`.

#include <cstdint>

#include "../../syntax/eml/expr.cuh"

namespace backend::gpu {

// ---------- EXPR_EMPTY: sentinel for "no arg2" ----------
//
// Distinguishes the two CALL-shape conventions expected by binary alg
// handlers:
//   * arg2 == EXPR_EMPTY — `val` is a pre-built binary node (DESIGN's
//     single-arg CALL model, per line 1218). The alg decodes the node's
//     children and simplifies.
//   * arg2 != EXPR_EMPTY — `(val, arg2)` are operands (binary TAIL per
//     DESIGN line 1217, or legacy two-arg CALL emitted by hand-coded
//     Cases). The alg simplifies directly on the operand pair.
//
// `disc=255` is outside every valid EML kind's disc (Kinds has 12
// entries → valid discs are 0..11), so no legitimate pool entry shares
// these bits. `Expr{}` is NOT suitable as the sentinel because its bits
// are 0/0, which coincide with `EXPR_UNDEF` (CanonUndef's canonical
// slot), and binary alg handlers legitimately receive Undef as a second
// operand during Undef propagation.
static constexpr __device__ syntax::eml::Expr EXPR_EMPTY =
    syntax::eml::Expr::_from_raw(255, 255);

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
    syntax::eml::Expr  val;
    syntax::eml::Expr  arg2;
    SavedFrame         frame;
};

}  // namespace backend::gpu
