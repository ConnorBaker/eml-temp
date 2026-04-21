#pragma once

// backend::gpu  — generic hylo trampoline. Templated over:
//   * Tag         — basis tag (e.g., backend::gpu::eml::eml_tag)
//   * Decision    — DecisionT<Tag, SavedFrame>
//   * Frame       — {uint8_t kont_index; SavedFrame saved;}
//   * AlgDispatch — (state*, uint8_t alg, expr a, expr b) -> Decision
//   * KontDispatch— (state*, uint8_t kont, expr result, SavedFrame&) -> Decision
//
// Structurally identical to the pre-generic trampoline; only the
// hardcoded `syntax::eml::*` / `backend::gpu::eml::*` references have
// been replaced with BasisTraits<Tag> lookups.

#include <cstdint>

#include "../../rewrite_kernel_config.cuh"
#include "../../flat_pool_machine.cuh"  // OverflowReason
#include "basis_traits.cuh"

namespace backend::gpu {

template <class Tag, class Decision, class Frame, class AlgDispatch, class KontDispatch>
[[nodiscard]] __noinline__ __device__
expr_of_t<Tag> hylo_run(state_of_t<Tag>* s, uint8_t initial_alg,
                        expr_of_t<Tag> a, expr_of_t<Tag> b = {}) {
    Frame conts[HYLO_STACK_SIZE];
    int sp = 0;

    // Initial call is always operands form (a, b) with no prebuilt node.
    Decision d = AlgDispatch::run(s, initial_alg, a, b, /*prebuilt=*/false);

    for (;;) {
        switch (d.kind) {
            case Decision::TAIL:
                d = AlgDispatch::run(s, d.alg, d.val, d.arg2, d.prebuilt);
                break;
            case Decision::CALL: {
                if (sp >= HYLO_STACK_SIZE) [[unlikely]] {
                    // The basis's set_overflow lives in its own
                    // namespace (e.g., backend::gpu::eml::set_overflow);
                    // the traits struct doesn't expose it because the
                    // call path is fully owned by the basis — only
                    // hylo needs it, and hylo inherits the basis's
                    // State type. We call it unqualified and rely on
                    // ADL via the State type.
                    return set_overflow(s, OverflowReason::HyloStack);
                }
                conts[sp++] = {d.cont, d.frame};
                d = AlgDispatch::run(s, d.alg, d.val, d.arg2, d.prebuilt);
                break;
            }
            case Decision::DONE: {
                if (sp == 0) return d.val;
                Frame f = conts[--sp];
                d = KontDispatch::run(s, f.kont_index, d.val, f.saved);
                break;
            }
        }
    }
}

}  // namespace backend::gpu
