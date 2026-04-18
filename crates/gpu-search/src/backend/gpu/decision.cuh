#pragma once

// backend::gpu  — generic SavedFrameN / DecisionT templates and helper
// factories. The EML-specific layer pins concrete aliases (`SavedFrame`,
// `Decision`, `Frame`) by specifying `kMaxSavedSlots`.

#include <cstdint>

#include "../../syntax/eml/expr.cuh"

namespace backend::gpu {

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
