#pragma once

#include <cstdint>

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
