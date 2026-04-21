#pragma once

// backend::gpu::AlgEntry<Tag, Op, DispatchPolicy>  — generic
// alg-dispatch skeleton. Encapsulates the operand-form vs prebuilt-form
// decision, the `has_unwrap_rule` pass-through for unary ops, and the
// arity-based fork. All basis-specific lookups route through the
// `DispatchPolicy` struct the basis layer provides.
//
// The DispatchPolicy is a per-basis struct exposing three static
// member templates (binary dispatch, prebuilt-binary dispatch, unary
// dispatch). Each instantiates the basis's visit_expr + per-kind
// visitor. The generic AlgEntry knows nothing about which syntax's
// visit_expr is in play — its sole job is control flow.

#include <type_traits>

#include "../../rewrite/signature.cuh"   // rewrite::ArityOf, rewrite::binary_t
#include "../../rewrite/shape.cuh"       // rewrite::shapes::* (transitively used by plan.cuh)
#include "../../rewrite/plan.cuh"        // rewrite::plan::has_unwrap_rule
#include "basis_traits.cuh"              // BasisTraits<Tag>, expr_of_t, state_of_t

namespace backend::gpu {

// Per-basis DispatchPolicy contract (documented here; enforced at use
// site by SFINAE errors when a member is missing):
//
//   struct DispatchPolicy {
//       using Decision = ...;
//       template <class Op>
//       static Decision dispatch_binary(state_of_t<Tag>* s,
//                                       expr_of_t<Tag> a,
//                                       expr_of_t<Tag> b);
//       template <class Op>
//       static Decision dispatch_prebuilt_binary(state_of_t<Tag>* s,
//                                                expr_of_t<Tag> a);
//       template <class Op>
//       static Decision dispatch_unary(state_of_t<Tag>* s,
//                                      expr_of_t<Tag> target);
//   };
//
// AlgEntry also calls
// `BasisTraits<Tag>::template unary_child_for<Op>(*state, a)` for the
// has_unwrap_rule==false pre-built path; each basis's traits struct
// provides this.

template <class Tag, class Op, class DispatchPolicy>
struct AlgEntry {
    using Decision = typename DispatchPolicy::Decision;

    [[nodiscard]] __forceinline__ __device__
    static Decision apply(state_of_t<Tag>* s,
                          expr_of_t<Tag> a, expr_of_t<Tag> b,
                          bool prebuilt) {
        using arity = typename rewrite::ArityOf<Op>::type;
        if constexpr (std::is_same_v<arity, rewrite::binary_t>) {
            if (prebuilt) {
                return DispatchPolicy::template dispatch_prebuilt_binary<Op>(s, a);
            }
            return DispatchPolicy::template dispatch_binary<Op>(s, a, b);
        } else {
            // Unary. If the caller passed a pre-built Op node AND the
            // Op has no unwrap rule (no `Op(Op(x)) -> x` pattern),
            // decode to the child; otherwise pass through raw. Pre-
            // building an unwrap-eligible Op would trigger the
            // associated InversePair rule and strip a level — the
            // plan metaprogram forbids that case, but the runtime
            // check guards against it defensively.
            expr_of_t<Tag> target =
                (prebuilt && !rewrite::plan::has_unwrap_rule<Op>::value)
                    ? BasisTraits<Tag>::template unary_child_for<Op>(*s, a)
                    : a;
            return DispatchPolicy::template dispatch_unary<Op>(s, target);
        }
    }
};

}  // namespace backend::gpu
