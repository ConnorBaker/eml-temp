#pragma once

#include <cstdint>

// Internal configuration for the flat-pool rewrite kernel.

// MAX_HITS caps the per-kernel-launch hit buffer. Overridable via
// `KERNEL_MAX_HITS` env var at build time (build.rs passes
// `-DKERNEL_MAX_HITS=N`). Default matches prior hard-coded value.
#ifndef KERNEL_MAX_HITS
#define KERNEL_MAX_HITS 1048576
#endif
inline constexpr int MAX_HITS = KERNEL_MAX_HITS;

inline constexpr int POOL_SIZE = 128;
static_assert(POOL_SIZE <= UINT8_MAX, "POOL_SIZE must fit in uint8_t");

inline constexpr int INTERN_CAP = 32;
static_assert(INTERN_CAP <= POOL_SIZE, "INTERN_CAP cannot exceed POOL_SIZE");

// HYLO_STACK_SIZE is the depth of the trampoline's Frame stack. The
// `+ 4` slack accommodates:
//   (a) worst-case CPS plan depth — current EML theory's deepest is
//       `PlanRecipMul` at 3 stages (2 inner + 1 outer) and `PlanSubLnLn`
//       at 3 stages.
//   (b) future plans up to a few stages deeper without a config bump.
// The `rewrite/plan_stack_audit.cuh` static_assert ties this constant
// to the backend's `max_saved_size_v<Plan>` across every plan in
// `SupportedShapes`, so adding a plan that exceeds the bound fails at
// compile time rather than producing silent HyloStack overflows.
inline constexpr int HYLO_STACK_SIZE = INTERN_CAP + 4;
inline constexpr uint32_t MAX_LEAVES = 16;
// The 4-leaf assignment fast path does `uint64_t{1} << (2 * num_leaves)`;
// shift ≥ 64 is undefined behaviour. Assert the bound here rather
// than rely on each kernel's runtime num_leaves ≤ MAX_LEAVES expectation.
static_assert(2u * MAX_LEAVES < 64u,
              "MAX_LEAVES * 2 must leave headroom under uint64_t shift width");

// Target-variable count for finite AOT kernel specializations. This
// is deliberately separate from Basis::ARITY, which is the search
// operator arity (2 for EML, 3 for TT, ...).
enum class TargetVars : uint8_t {
    Vars1 = 1,
    Vars2 = 2,
    Vars3 = 3,
    Vars4 = 4,
    Vars5 = 5,
    Vars6 = 6,
    Vars7 = 7,
    Vars8 = 8,
};

// Leaf alphabet policy for finite AOT kernel specializations. The
// production search/pilot entry points currently instantiate Minimal
// only; the basis templates support FullExtendedReal so adding an
// opt-in kernel does not require duplicating leaf logic.
enum class LeafPolicy : uint8_t { Minimal, FullExtendedReal };
