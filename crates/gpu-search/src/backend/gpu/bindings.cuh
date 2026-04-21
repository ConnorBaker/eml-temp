#pragma once

// backend::gpu  — generic ChildExprs + Bindings aggregates keyed on a
// per-basis Tag. Used by MatchExtractBindings / MatchValueCheck and by
// the resolve-value machinery that Lower specializations call.
//
// ChildExprs holds one Expr per positional child kind; the Kinds
// parameter pack is informational (the storage is sized by the pack
// length). Bindings holds one Expr per normalized Var index, plus a
// seen-bitmask and a validity flag for non-linear match checks.

#include <cstddef>
#include <cstdint>

#include "basis_traits.cuh"

namespace backend::gpu {

template <class Tag, class... ChildKinds>
struct ChildExprs {
    expr_of_t<Tag> values[sizeof...(ChildKinds)];
    __device__ expr_of_t<Tag>& operator[](size_t i)       { return values[i]; }
    __device__ expr_of_t<Tag>  operator[](size_t i) const { return values[i]; }
};

template <class Tag, size_t N>
struct Bindings {
    expr_of_t<Tag> values[(N == 0) ? 1 : N];
    uint32_t seen = 0;    // bitmask: bit i set iff values[i] has been bound
    bool valid = true;    // false iff a non-linear re-binding disagreed
    __device__ expr_of_t<Tag>& operator[](size_t i)       { return values[i]; }
    __device__ expr_of_t<Tag>  operator[](size_t i) const { return values[i]; }
};

}  // namespace backend::gpu
