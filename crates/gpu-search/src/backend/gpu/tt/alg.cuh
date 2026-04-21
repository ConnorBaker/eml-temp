#pragma once

// backend::gpu::tt  — TT alg registry (1:1 with canonical-form Kinds).
// See backend/gpu/eml/alg.cuh for the rationale: alg tags used to be
// distinct empty structs, but they map 1:1 to syntax Kinds with no
// downstream use of the indirection, so `Algs` is just the tuple of
// canonical-form Kinds for the basis.

#include <cstdint>
#include <tuple>

#include "../../../rewrite/signature.cuh"
#include "../../../syntax/core.cuh"       // index_of_v
#include "../../../syntax/tt/kinds.cuh"

namespace backend::gpu::tt {

using Algs = std::tuple<syntax::tt::Mul, syntax::tt::Sub, syntax::tt::Add,
                        syntax::tt::Ln,  syntax::tt::Exp, syntax::tt::Recip>;

template <class Op>
inline constexpr uint8_t alg_index_v = index_of_v<Op, Algs>;

template <class Op>
using alg_tag_for = Op;

}  // namespace backend::gpu::tt
