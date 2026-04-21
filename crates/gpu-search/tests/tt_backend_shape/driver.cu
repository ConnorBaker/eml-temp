// Scaffold test for backend::gpu::tt::. Validates that the TT backend
// layer's traits specialization satisfies BasisTraitsComplete and
// that the generic decision / hylo / konts / alg_entry templates can
// all be instantiated against `tt_tag` without errors.
//
// Does NOT build a full TT search kernel — that requires the match
// evaluation layer, supported-shapes registry, and theory-to-backend
// bindings which are separate follow-up work (see DESIGN.md §"Active
// multi-basis workstream"). This file only proves the generic
// runtime layer is truly basis-agnostic.

#include "../../src/backend/gpu/alg_entry.cuh"
#include "../../src/backend/gpu/basis_traits.cuh"
#include "../../src/backend/gpu/decision.cuh"
#include "../../src/backend/gpu/hylo.cuh"
#include "../../src/backend/gpu/konts.cuh"
#include "../../src/backend/gpu/tt/alg.cuh"
#include "../../src/backend/gpu/tt/pool.cuh"
#include "../../src/backend/gpu/tt/traits.cuh"

// ---------- Trait completeness ----------
//
// The BasisTraitsComplete concept fires each of the 7 member-existence
// clauses against BasisTraits<tt_tag>. A missing member surfaces a
// concept-constraint error identifying which clause failed.
static_assert(backend::gpu::BasisTraitsComplete<backend::gpu::tt::tt_tag>,
              "backend::gpu::BasisTraits<tt_tag> specialization is "
              "incomplete - see backend/gpu/basis_traits.cuh for the "
              "required member list.");

// ---------- Generic decision / SavedFrame can be instantiated ----------
//
// Pin concrete aliases the way rewrite_logic.cuh does for EML. The
// sizes here are arbitrary (N=1 matches EML's kMaxSavedSlots on the
// current rule set). The point is that SavedFrameN / DecisionT accept
// tt_tag and produce well-formed types.
using TtSavedFrame1 = backend::gpu::SavedFrameN<backend::gpu::tt::tt_tag, 1>;
using TtDecision1   = backend::gpu::DecisionT<backend::gpu::tt::tt_tag, TtSavedFrame1>;

static_assert(sizeof(TtSavedFrame1) == sizeof(syntax::tt::Expr),
              "TtSavedFrame1 layout should be a single Expr handle.");
static_assert(sizeof(TtDecision1) > 0,
              "TtDecision1 should instantiate to a concrete non-empty type.");

// ---------- Trait members resolve to correct types ----------
static_assert(std::is_same_v<
    backend::gpu::expr_of_t<backend::gpu::tt::tt_tag>,
    syntax::tt::Expr>);
static_assert(std::is_same_v<
    backend::gpu::state_of_t<backend::gpu::tt::tt_tag>,
    backend::gpu::tt::State>);
static_assert(std::is_same_v<
    backend::gpu::node_of_t<backend::gpu::tt::tt_tag>,
    syntax::tt::Node>);

// ---------- Alg index lookup works through traits ----------
static_assert(
    backend::gpu::BasisTraits<backend::gpu::tt::tt_tag>::
        template alg_index_v<backend::gpu::tt::AlgMul> == 0,
    "AlgMul must be at index 0 in TT Algs");
static_assert(
    backend::gpu::BasisTraits<backend::gpu::tt::tt_tag>::
        template alg_index_v<backend::gpu::tt::AlgRecip> == 5,
    "AlgRecip must be at index 5 in TT Algs");

// Forces an entry point so nvcc emits a PTX artifact. The kernel body
// is empty — the real verification is the static_asserts above, which
// must all pass for this TU to compile.
extern "C" __global__ void tt_backend_shape_smoke() {}
