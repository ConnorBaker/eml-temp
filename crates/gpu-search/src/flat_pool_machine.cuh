#pragma once

// Flat-pool execution machine.
//
// `backend::gpu::OverflowReason` is the one generic piece defined
// here — a basis-neutral enum naming the three abort paths. Everything
// State-bearing (struct, intern helpers, init_state) lives in the
// library's `backend/gpu/pool_machine.cuh` parameterized on a
// per-basis `PoolPolicy`; this file supplies EML's PoolPolicy +
// init_state + witness_leaf_expr and re-exports the library helpers
// into the `backend::gpu::eml` namespace so existing call sites keep
// their unqualified spellings.

#include <cstdint>

#include "rewrite_kernel_config.cuh"
#include "syntax/eml/expr.cuh"
#include "syntax/eml/kinds.cuh"

namespace backend::gpu {

// OverflowReason distinguishes the three causes of aborted rewriting
// so post-search diagnostics can point at the right knob.
//   None       — no overflow encountered.
//   PoolFull   — the flat pool reached POOL_SIZE; widen POOL_SIZE.
//   InternCap  — one disc hit INTERN_CAP; widen INTERN_CAP or diagnose
//                a canonicalization bug that's bloating a kind class.
//   HyloStack  — the trampoline Frame stack exceeded HYLO_STACK_SIZE;
//                widen HYLO_STACK_SIZE or trim plan depth.
enum class OverflowReason : uint8_t {
    None      = 0,
    PoolFull  = 1,
    InternCap = 2,
    HyloStack = 3,
};

}  // namespace backend::gpu

// Include order: syntax -> seeds -> pool_machine. EML's PoolPolicy +
// init_state reference theory::eml::EXPR_UNDEF / CANONICAL_NODES so
// seeds.cuh must be visible; pool_machine.cuh pulls in the generic
// FlatPool<Policy> template and free-function helpers.
#include "theory/eml/seeds.cuh"
#include "backend/gpu/pool_machine.cuh"

namespace backend::gpu::eml {

// PoolPolicy — EML's contract with the generic FlatPool machinery.
// Carries the Kinds tuple, the basis-specific Undef expr, and the
// per-namespace `commutative_needs_swap` (which has a priority table
// per basis).
struct PoolPolicy {
    using Kinds = syntax::eml::Kinds;

    [[nodiscard]] __forceinline__ __device__
    static syntax::eml::Expr undef_expr() { return theory::eml::EXPR_UNDEF; }

    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr bool commutative_needs_swap(uint8_t a_disc, uint8_t a_idx,
                                                 uint8_t b_disc, uint8_t b_idx) {
        return syntax::eml::commutative_needs_swap(a_disc, a_idx, b_disc, b_idx);
    }
};

using State = backend::gpu::FlatPool<PoolPolicy>;

// Soft cap on State footprint. GPU local-memory pressure scales with
// this; exceeding the cap likely regresses register spills and kernel
// occupancy (baseline: ~77ms / 37 regs / 82% occupancy per DESIGN).
// Raise deliberately and re-profile if State legitimately needs to grow.
static_assert(sizeof(State) <= POOL_SIZE * sizeof(syntax::eml::Node) + 16,
              "State grew beyond its soft cap; re-profile kernel register "
              "pressure and occupancy before raising the bound.");

// init_state — basis-specific because it copies theory-chosen seeds.
__forceinline__ __device__ void init_state(State* s) {
    #pragma unroll
    for (uint8_t i = 0; i < theory::eml::CANONICAL_COUNT; i++)
        s->pool[i] = theory::eml::CANONICAL_NODES[i];
    s->pool_size       = theory::eml::CANONICAL_COUNT;
    s->overflow        = false;
    s->overflow_reason = backend::gpu::OverflowReason::None;
}

// Pull library pool helpers into the `backend::gpu::eml` namespace so
// existing EML call sites keep writing `set_overflow(s, …)`,
// `intern_for<Op>(s, …)`, etc. without `backend::gpu::` qualification.
using backend::gpu::set_overflow;
using backend::gpu::unary_child;
using backend::gpu::binary_children;
using backend::gpu::pool_to_expr;
using backend::gpu::intern;
using backend::gpu::intern_unary;
using backend::gpu::intern_binary;
using backend::gpu::intern_for;
using ChildPair = backend::gpu::ChildPair;

// Map a witness leaf-kind byte to the kernel's Expr handle for that
// leaf. Must stay in sync with the host-side LeafKind encoding and
// EmlSearchBasis::leaf_expr. EML-specific — the mapping encodes the
// EML leaf alphabet (ONE/VAR0/VAR1/NEGINF).
[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr witness_leaf_expr(uint8_t kind) {
    // Matches EmlSearchBasis::Leaf: ONE=0, VAR0=1, VAR1=2, NEGINF=3.
    switch (kind) {
        case 0: return theory::eml::EXPR_RAT_ONE;
        case 1: return theory::eml::EXPR_VAR0;
        case 2: return theory::eml::EXPR_VAR1;
        case 3: return theory::eml::EXPR_NEGINF;
        default: return theory::eml::EXPR_UNDEF;
    }
}

}  // namespace backend::gpu::eml
