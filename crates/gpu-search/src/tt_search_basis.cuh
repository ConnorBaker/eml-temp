#pragma once

#include <concepts>

#include "backend/gpu/tt/traits.cuh"
#include "backend/gpu/tt/handlers.cuh"
#include "theory/tt/theory.cuh"
#include "theory/tt/audits.cuh"
#include "rewrite_kernel_config.cuh"
#include "search_basis_common.cuh"

// Search-specific encoding for the TT basis:
//
//   T(x, y, z) = exp(x) * ln(z) * recip(ln(x)) * recip(exp(y))
//
// This mirrors EmlSearchBasis but uses TT's backend/runtime and an
// arity-3 combine function. Target-variable count is independent of
// TT's operator arity; launchers decide which finite AOT
// specializations are shipped for each workload.

struct TtSearchBasis : search_basis::StandardOps<TtSearchBasis> {
    using runtime    = backend::gpu::tt::TtRuntime;
    using state_type = typename runtime::state_type;
    using expr_type  = typename runtime::expr_type;
    using tag        = backend::gpu::tt::tt_tag;

    static constexpr int ARITY = 3;
    static constexpr uint32_t MAX_TARGET_VARS = 3;

    enum class Leaf : uint8_t {
        ONE, VAR0, VAR1, VAR2, NEGINF, ZERO, POSINF, NUM_LEAVES_,
    };

    // StandardTargets is generated from expr_dag::target_catalog, the
    // same manifest that emits the Rust target-name mapping.
    using Targets = search_basis::StandardTargets<TtSearchBasis>;

    [[nodiscard]] __forceinline__ __device__
    static expr_type combine(state_type* s, const expr_type* children) {
        expr_type exp_x       = runtime::exp(s, children[0]);
        expr_type ln_z        = runtime::ln(s, children[2]);
        expr_type recip_ln_x  = runtime::recip(s, runtime::ln(s, children[0]));
        expr_type recip_exp_y = runtime::recip(s, runtime::exp(s, children[1]));

        expr_type exp_ratio = runtime::mul(s, exp_x, recip_exp_y);
        expr_type log_ratio = runtime::mul(s, ln_z, recip_ln_x);
        return runtime::mul(s, exp_ratio, log_ratio);
    }
};

static_assert(search_basis::all_targets_valid<TtSearchBasis>(TtSearchBasis::Targets{}),
              "every TT Target must implement build(State*) -> Expr");
