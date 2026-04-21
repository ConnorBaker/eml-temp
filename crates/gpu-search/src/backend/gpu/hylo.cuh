#pragma once

// backend::gpu  — generic hylo trampoline. Templated over:
//   * Decision    — DecisionT<SavedFrame>
//   * Frame       — {uint8_t kont_index; SavedFrame saved;}
//   * AlgDispatch — (State*, uint8_t alg, Expr a, Expr b) -> Decision
//   * KontDispatch— (State*, uint8_t kont, Expr result, SavedFrame& saved) -> Decision
//
// Structurally identical to the pre-framework trampoline; only the types
// and dispatch functions are parameterized.

#include <cstdint>

#include "../../rewrite_kernel_config.cuh"
#include "../../syntax/eml/expr.cuh"
#include "../../flat_pool_machine.cuh"
#include "../../theory/eml/seeds.cuh"
#include "decision.cuh"

namespace backend::gpu {

template <class Decision, class Frame, class AlgDispatch, class KontDispatch>
[[nodiscard]] __noinline__ __device__
syntax::eml::Expr hylo_run(backend::gpu::eml::State* s, uint8_t initial_alg,
                           syntax::eml::Expr a, syntax::eml::Expr b = {}) {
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
                    return backend::gpu::eml::set_overflow(s, OverflowReason::HyloStack);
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
