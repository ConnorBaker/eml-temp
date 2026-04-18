#pragma once

// rewrite::classification  — classification tag types and the
// `ClassifyRule` priority template.
//
// Classification is library-computed from the normalized `(Match, Action)`
// pair. At this implementation level, classification is used by the audit
// layer; the backend does not branch on classification.

#include "program.cuh"
#include "match.cuh"
#include "action.cuh"
#include "expr.cuh"

namespace rewrite::classification {

struct LeftSide  {};
struct RightSide {};
struct Inward    {};
struct Outward   {};
struct LeftNested  {};
struct RightNested {};

template <class Op, class Side, class Seed>              struct Identity             {};
template <class Op, class Side, class MatchSeed, class ResultSeed> struct Absorber   {};
template <class Op, class E>                             struct SelfResult           {};
template <class Op, class Inv, class Seed, class Config> struct InverseCancel        {};
template <class F, class G>                              struct InversePair          {};
template <class Op, class F>                             struct ConstantEval         {};
template <class Op, class TriggerKind, class ResultSeed> struct Propagation          {};
template <class Outer, class Inner, class Wrap, class Direction> struct Homomorphism {};
template <class Outer, class Inner, class Wrap, class Inv>       struct HomomorphismWithInv {};
template <class Outer, class Inner>                      struct Distribution         {};
template <class Enc, class OuterOp, class Rewrite>       struct NegationInteraction  {};
template <class Enc, class OuterOp>                      struct NegationCompose      {};
template <class Op>                                      struct TerminalConstructor  {};
template <class M, class A>                              struct Rearrangement        {};

}  // namespace rewrite::classification

namespace rewrite {

// ClassifyRule: simple rearrangement fallback. A full priority-dispatch
// classifier is a future refinement; the audits in the current drop
// consult the Rule's meta tag directly rather than demanding a precise
// classification type.
template <class Theory, class R>
struct ClassifyRule {
    using type = classification::Rearrangement<typename R::match, typename R::action>;
};

template <class Theory, class R>
using ClassifyRule_t = typename ClassifyRule<Theory, R>::type;

template <class Theory, class Op>
struct ClassifyRule<Theory, Terminal<Op>> {
    using type = classification::TerminalConstructor<Op>;
};

}  // namespace rewrite
