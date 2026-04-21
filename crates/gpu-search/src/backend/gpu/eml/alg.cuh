#pragma once

// backend::gpu::eml  — EML alg registry.
//
// An "alg" is the runtime dispatch target for a canonical-form operator.
// In practice it's 1:1 with the operator's syntax Kind — AlgMul was
// historically a distinct empty struct mapping to syntax::eml::Mul, but
// the indirection had no downstream use. Algs now just IS the tuple of
// the operator Kinds; `alg_tag_for<Op> = Op` and `alg_index_v<Op>` is
// the Kind's position in `Algs`. hylo's `Decision::alg` is still a
// uint8_t index into this tuple.
//
// The same pattern works for any future basis — its alg registry is
// just its canonical-form Kind tuple. `backend/gpu/tt/alg.cuh` uses the
// same structure with `syntax::tt::*` kinds.

#include <cstdint>
#include <tuple>

#include "../../../rewrite/signature.cuh"
#include "../../../syntax/core.cuh"       // index_of_v
#include "../../../syntax/eml/kinds.cuh"

namespace backend::gpu::eml {

using Algs = std::tuple<syntax::eml::Mul, syntax::eml::Sub, syntax::eml::Add,
                        syntax::eml::Ln,  syntax::eml::Exp, syntax::eml::Recip>;

// `alg_index_v<Op>` is just the position of Op in `Algs`. The generic
// `index_of_v<T, Tuple>` in syntax/core.cuh already does this lookup;
// no basis-local reimplementation needed.
template <class Op>
inline constexpr uint8_t alg_index_v = index_of_v<Op, Algs>;

// Identity map — kept as a using-alias for call-site compatibility.
// Any caller that wrote `alg_tag_for<Op>` in the Alg-tag era gets Op
// itself under the new representation.
template <class Op>
using alg_tag_for = Op;

}  // namespace backend::gpu::eml
