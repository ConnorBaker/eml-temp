#pragma once

#include "backend/gpu/eml/traits.cuh"
#include "backend/gpu/eml/handlers.cuh"
#include "theory/eml/theory.cuh"
#include "theory/eml/audits.cuh"
#include "rewrite_kernel_config.cuh"
#include "search_basis_common.cuh"

// Search-specific encoding for the current EML basis: target selection
// and internal-node expansion. The basis names
// `backend::gpu::eml::EmlRuntime` as its runtime; shared target/leaf
// helpers build their reference expressions through `EmlRuntime`.

struct EmlSearchBasis : search_basis::StandardOps<EmlSearchBasis> {
    using runtime    = backend::gpu::eml::EmlRuntime;
    using state_type = typename runtime::state_type;
    using expr_type  = typename runtime::expr_type;
    /// Tag the generic runtime layer (BasisTraits, classify_form)
    /// keys on. Declared here so kernels parameterized on `Basis`
    /// can reach it via `Basis::tag` rather than naming `eml_tag`
    /// directly. A TT search basis would set
    /// `using tag = backend::gpu::tt::tt_tag;`.
    using tag        = backend::gpu::eml::eml_tag;

    // Arity of the search-basis operator. EML's `eml(x, y)` is binary,
    // so children arrive in an `expr_type[2]`. Ternary bases like TT
    // expose ARITY = 3; the rewrite-search kernel reads this constant
    // at compile time to size its pop-and-combine helper.
    static constexpr int ARITY = 2;
    static constexpr uint32_t MAX_TARGET_VARS = 2;

    enum class Leaf : uint8_t {
        ONE, VAR0, VAR1, NEGINF, ZERO, POSINF, NUM_LEAVES_,
    };

    // StandardTargets is generated from expr_dag::target_catalog, the
    // same manifest that emits the Rust target-name mapping.
    using Targets = search_basis::StandardTargets<EmlSearchBasis>;

    [[nodiscard]] __forceinline__ __device__
    static expr_type combine(state_type* s, const expr_type* children) {
        // eml(x, y) = exp(x) - ln(y).
        return runtime::sub(s, runtime::exp(s, children[0]),
                               runtime::ln(s, children[1]));
    }
};

static_assert(search_basis::all_targets_valid<EmlSearchBasis>(EmlSearchBasis::Targets{}),
              "every Target must implement build(State*) -> Expr");
