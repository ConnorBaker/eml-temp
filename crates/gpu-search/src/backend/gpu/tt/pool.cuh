#pragma once

// backend::gpu::tt  — per-thread State + basis-local helpers for TT.
// The pool data structure + intern helpers are the generic
// `backend::gpu::FlatPool<Policy>` + free-function suite from
// `backend/gpu/pool_machine.cuh`; this file supplies the TT-specific
// `PoolPolicy` and `init_state`, then re-exports the library helpers
// into the TT namespace.

#include <cstdint>

#include "../../../rewrite_kernel_config.cuh"
#include "../../../syntax/tt/expr.cuh"
#include "../../../syntax/tt/kinds.cuh"
#include "../../../theory/tt/seeds.cuh"
#include "../overflow.cuh"
#include "../pool_machine.cuh"

namespace backend::gpu::tt {

struct PoolPolicy {
    using Kinds = syntax::tt::Kinds;

    [[nodiscard]] __forceinline__ __device__
    static syntax::tt::Expr undef_expr() { return theory::tt::EXPR_UNDEF; }

    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr bool commutative_needs_swap(uint8_t a_disc, uint8_t a_idx,
                                                 uint8_t b_disc, uint8_t b_idx) {
        return syntax::tt::commutative_needs_swap(a_disc, a_idx, b_disc, b_idx);
    }
};

using State = backend::gpu::FlatPool<PoolPolicy>;

// Soft cap on State footprint (same policy as EML's).
static_assert(sizeof(State) <= POOL_SIZE * sizeof(syntax::tt::Node) + 16,
              "TT State has grown beyond its soft cap; re-profile "
              "kernel register pressure and occupancy before raising "
              "the bound.");

__forceinline__ __device__ void init_state(State* s) {
    #pragma unroll
    for (uint8_t i = 0; i < theory::tt::CANONICAL_COUNT; i++)
        s->pool[i] = theory::tt::CANONICAL_NODES[i];
    s->pool_size       = theory::tt::CANONICAL_COUNT;
    s->overflow        = false;
    s->overflow_reason = backend::gpu::OverflowReason::None;
}

using backend::gpu::set_overflow;
using backend::gpu::unary_child;
using backend::gpu::binary_children;
using backend::gpu::pool_to_expr;
using backend::gpu::intern;
using backend::gpu::intern_unary;
using backend::gpu::intern_binary;
using backend::gpu::intern_for;
using ChildPair = backend::gpu::ChildPair;

}  // namespace backend::gpu::tt
