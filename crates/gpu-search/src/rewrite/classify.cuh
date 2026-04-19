#pragma once

// rewrite::classification  — classification tag types and the
// `ClassifyRule` structural classifier.
//
// Classification is library-computed from the normalized `(Match, Action)`
// pair. Audits consume the classification to validate theory invariants
// (identity presence, inverse laws, distinct-identity-absorber, etc.).
//
// The classifier is a fold over the rule's Match/Action pair; it recognizes
// a fixed vocabulary of structural patterns and emits the corresponding
// classification tag. Rules outside the vocabulary are classified as
// `Rearrangement` — the audit layer treats Rearrangements as inert (they
// don't satisfy algebraic-role audits, but they don't violate them
// either).

#include <type_traits>

#include "program.cuh"
#include "match.cuh"
#include "action.cuh"
#include "expr.cuh"
#include "concepts.cuh"
#include "signature.cuh"  // IsCommutative trait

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
template <class Op, class Inv, class Side, class Seed>   struct InverseCancel        {};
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

namespace detail {

namespace mat = rewrite::match;
namespace act = rewrite::action;
namespace exp = rewrite::expr;

// ---------- Structural classifiers ----------
//
// Each classifier pattern-matches on (Match, Action). On success it
// supplies a `type` alias; on miss, no member. The top-level
// `structural_classify` consults them in priority order.

// Identity: Shape<Op, Exactly<Seed>, Var<0>> -> Return<Ref<0>>
// (LeftSide). Covers the canonical form for commutative Ops; for
// non-commutative Ops, left-identity is semantically wrong (e.g.,
// `Sub(0, x)` ≠ x), so the classifier requires `IsCommutative<Op>`
// (the library-level trait theories specialize). Non-commutative
// right-identity lives in classify_identity_right.
template <class M, class A> struct classify_identity_left { };
template <class Op, class Seed>
    requires IsCommutative_v<Op>
struct classify_identity_left<
    mat::Shape<Op, mat::Exactly<Seed>, mat::Var<0>>,
    act::Return<exp::Ref<0>>> {
    using type = classification::Identity<Op, classification::LeftSide, Seed>;
};

// Identity: Shape<Op, Var<0>, Exactly<Seed>> -> Return<Ref<0>>
// (RightSide). Valid for any op — `x ⋄ Seed = x` is a one-sided law.
template <class M, class A> struct classify_identity_right { };
template <class Op, class Seed>
struct classify_identity_right<
    mat::Shape<Op, mat::Var<0>, mat::Exactly<Seed>>,
    act::Return<exp::Ref<0>>> {
    using type = classification::Identity<Op, classification::RightSide, Seed>;
};

// SelfResult: Shape<Op, Var<0>, Var<0>> -> Return<Canonical<Seed>>
//        or   Shape<Op, Var<0>, Var<0>> -> Return<Ref<0>>
// (e.g., sub_self: Sub(x, x) -> 0; and could cover x AND x -> x patterns).
template <class M, class A> struct classify_self_result { };
template <class Op, class Seed>
struct classify_self_result<
    mat::Shape<Op, mat::Var<0>, mat::Var<0>>,
    act::Return<exp::Canonical<Seed>>> {
    using type = classification::SelfResult<Op, Seed>;
};
template <class Op>
struct classify_self_result<
    mat::Shape<Op, mat::Var<0>, mat::Var<0>>,
    act::Return<exp::Ref<0>>> {
    using type = classification::SelfResult<Op, mat::Var<0>>;
};

// Absorber / Propagation.
//
// Both emerge from `Shape<Op, Exactly<MatchSeed>, Var<_>> -> Return<Canonical<ResultSeed>>`
// (or the mirror). Distinction:
//   MatchSeed == ResultSeed -> Absorber (algebraic absorption).
//   MatchSeed != ResultSeed -> Propagation (domain trigger -> mapped value).
template <class M, class A> struct classify_absorb_left { };
template <class Op, class MatchSeed, class ResultSeed, int N>
struct classify_absorb_left<
    mat::Shape<Op, mat::Exactly<MatchSeed>, mat::Var<N>>,
    act::Return<exp::Canonical<ResultSeed>>> {
    using type = std::conditional_t<
        std::is_same_v<MatchSeed, ResultSeed>,
        classification::Absorber<Op, classification::LeftSide, MatchSeed, ResultSeed>,
        classification::Propagation<Op, MatchSeed, ResultSeed>>;
};

template <class M, class A> struct classify_absorb_right { };
template <class Op, class MatchSeed, class ResultSeed, int N>
struct classify_absorb_right<
    mat::Shape<Op, mat::Var<N>, mat::Exactly<MatchSeed>>,
    act::Return<exp::Canonical<ResultSeed>>> {
    using type = std::conditional_t<
        std::is_same_v<MatchSeed, ResultSeed>,
        classification::Absorber<Op, classification::RightSide, MatchSeed, ResultSeed>,
        classification::Propagation<Op, MatchSeed, ResultSeed>>;
};

// Unary propagation: Shape<UnaryOp, Exactly<MatchSeed>> -> Return<Canonical<ResultSeed>>
// (e.g., ln_zero: Ln(0) -> -inf).
template <class M, class A> struct classify_unary_propagation { };
template <class Op, class MatchSeed, class ResultSeed>
struct classify_unary_propagation<
    mat::Shape<Op, mat::Exactly<MatchSeed>>,
    act::Return<exp::Canonical<ResultSeed>>> {
    using type = std::conditional_t<
        std::is_same_v<MatchSeed, ResultSeed>,
        classification::Absorber<Op, classification::LeftSide, MatchSeed, ResultSeed>,
        classification::Propagation<Op, MatchSeed, ResultSeed>>;
};

// InverseCancel (LeftSide): Shape<Op, Var<0>, Shape<Inv, Var<0>>> -> Return<Canonical<Seed>>
// (e.g., mul_inverse_cancel: Mul(x, Recip(x)) -> 1).
template <class M, class A> struct classify_inverse_cancel_left { };
template <class Op, class Inv, class Seed>
struct classify_inverse_cancel_left<
    mat::Shape<Op, mat::Var<0>, mat::Shape<Inv, mat::Var<0>>>,
    act::Return<exp::Canonical<Seed>>> {
    using type = classification::InverseCancel<Op, Inv, classification::LeftSide, Seed>;
};

// InverseCancel (RightSide): mirror, for non-commutative Ops.
template <class M, class A> struct classify_inverse_cancel_right { };
template <class Op, class Inv, class Seed>
struct classify_inverse_cancel_right<
    mat::Shape<Op, mat::Shape<Inv, mat::Var<0>>, mat::Var<0>>,
    act::Return<exp::Canonical<Seed>>> {
    using type = classification::InverseCancel<Op, Inv, classification::RightSide, Seed>;
};

// InverseCancel via encoding form: Shape<Op, Var<0>, Shape<EncOp, Exactly<EncSeed>, Var<0>>>
// -> Return<Canonical<IdSeed>>. For theories with a NegationEncoding
// declaration like Negation<Sub(0, x), Add>, the inverse-law rule looks
// like Add(x, Sub(0, x)) -> 0 (non-linear match). Classify as
// InverseCancel<Op, EncOp, LeftSide, IdSeed>.
template <class M, class A> struct classify_inverse_cancel_enc_left { };
template <class Op, class EncOp, class EncSeed, class IdSeed>
struct classify_inverse_cancel_enc_left<
    mat::Shape<Op, mat::Var<0>,
               mat::Shape<EncOp, mat::Exactly<EncSeed>, mat::Var<0>>>,
    act::Return<exp::Canonical<IdSeed>>> {
    using type = classification::InverseCancel<Op, EncOp, classification::LeftSide, IdSeed>;
};

// InversePair: Shape<Outer, Shape<Inner, Var<0>>> -> Return<Ref<0>>
// (e.g., recip_recip: Recip(Recip(x)) -> x).
template <class M, class A> struct classify_inverse_pair { };
template <class Outer, class Inner>
struct classify_inverse_pair<
    mat::Shape<Outer, mat::Shape<Inner, mat::Var<0>>>,
    act::Return<exp::Ref<0>>> {
    using type = classification::InversePair<Outer, Inner>;
};

// ConstantEval: Shape<Op, Satisfies<0, P>, Satisfies<1, P>> -> Return<Compute<Prim, ...>>
// (e.g., mul_rat_rat). Arity-1 variant too.
template <class M, class A> struct classify_constant_eval { };
template <class Op, class P0, class P1, class Prim, class... Refs>
struct classify_constant_eval<
    mat::Shape<Op, mat::Satisfies<0, P0>, mat::Satisfies<1, P1>>,
    act::Return<exp::Compute<Prim, Refs...>>> {
    using type = classification::ConstantEval<Op, Prim>;
};
template <class Op, class P0, class Prim, class... Refs>
struct classify_constant_eval<
    mat::Shape<Op, mat::Satisfies<0, P0>>,
    act::Return<exp::Compute<Prim, Refs...>>> {
    using type = classification::ConstantEval<Op, Prim>;
};

// Homomorphism (Inward direction): Shape<Outer, Shape<Wrap, Var<0>>, Shape<Wrap, Var<1>>>
// -> Normalize<Build<Wrap, Build<Inner, Ref<0>, Ref<1>>>>.
// (e.g., add_ln_ln: Add(Ln(a), Ln(b)) -> Ln(Mul(a, b)).)
template <class M, class A> struct classify_homomorphism_inward { };
template <class Outer, class Wrap, class Inner, class... Refs>
struct classify_homomorphism_inward<
    mat::Shape<Outer, mat::Shape<Wrap, mat::Var<0>>, mat::Shape<Wrap, mat::Var<1>>>,
    act::Normalize<exp::Build<Wrap, exp::Build<Inner, Refs...>>>> {
    using type = classification::Homomorphism<Outer, Inner, Wrap, classification::Inward>;
};

// Distribution (unary outer): Shape<Outer, Shape<Inner, Var<0>, Var<1>>>
// -> Normalize<Build<Inner, Build<Outer, Ref<0>>, Build<Outer, Ref<1>>>>.
// Distinct from Homomorphism-Outward by Wrap == Inner (the outer
// result op equals the inner pattern op). EML example: recip_mul
// (Recip(Mul(a, b)) -> Mul(Recip(a), Recip(b))).
template <class M, class A> struct classify_distribution { };
template <class Outer, class Inner, class InnerArg0, class InnerArg1>
struct classify_distribution<
    mat::Shape<Outer, mat::Shape<Inner, mat::Var<0>, mat::Var<1>>>,
    act::Normalize<exp::Build<Inner,
        exp::Build<Outer, InnerArg0>,
        exp::Build<Outer, InnerArg1>>>> {
    using type = classification::Distribution<Outer, Inner>;
};

// Distribution (binary outer, left-distributive):
//   Shape<Outer, Var<0>, Shape<Inner, Var<1>, Var<2>>>
//   -> Normalize<Build<Inner,
//          Build<Outer, Ref<0>, Ref<1>>,
//          Build<Outer, Ref<0>, Ref<2>>>>
// E.g., Mul(x, Add(y, z)) -> Add(Mul(x, y), Mul(x, z)). Not currently
// used by EML but listed in the shape vocabulary per DESIGN §622.
template <class Outer, class Inner>
struct classify_distribution<
    mat::Shape<Outer, mat::Var<0>, mat::Shape<Inner, mat::Var<1>, mat::Var<2>>>,
    act::Normalize<exp::Build<Inner,
        exp::Build<Outer, exp::Ref<0>, exp::Ref<1>>,
        exp::Build<Outer, exp::Ref<0>, exp::Ref<2>>>>> {
    using type = classification::Distribution<Outer, Inner>;
};

// Distribution (binary outer, right-distributive):
//   Shape<Outer, Shape<Inner, Var<0>, Var<1>>, Var<2>>
//   -> Normalize<Build<Inner,
//          Build<Outer, Ref<0>, Ref<2>>,
//          Build<Outer, Ref<1>, Ref<2>>>>
// Mirror of the left case for non-commutative operators.
template <class Outer, class Inner>
struct classify_distribution<
    mat::Shape<Outer, mat::Shape<Inner, mat::Var<0>, mat::Var<1>>, mat::Var<2>>,
    act::Normalize<exp::Build<Inner,
        exp::Build<Outer, exp::Ref<0>, exp::Ref<2>>,
        exp::Build<Outer, exp::Ref<1>, exp::Ref<2>>>>> {
    using type = classification::Distribution<Outer, Inner>;
};

// Homomorphism (Outward direction): Shape<Outer, Shape<Inner, Var<0>, Var<1>>>
// -> Normalize<Build<Wrap, Build<Outer, Ref<0>>, Build<Outer, Ref<1>>>>
// where Wrap != Inner (distinguishing from Distribution above).
template <class M, class A> struct classify_homomorphism_outward { };
template <class Outer, class Inner, class Wrap, class InnerArg0, class InnerArg1>
    requires (!std::is_same_v<Wrap, Inner>)
struct classify_homomorphism_outward<
    mat::Shape<Outer, mat::Shape<Inner, mat::Var<0>, mat::Var<1>>>,
    act::Normalize<exp::Build<Wrap,
        exp::Build<Outer, InnerArg0>,
        exp::Build<Outer, InnerArg1>>>> {
    using type = classification::Homomorphism<Outer, Inner, Wrap, classification::Outward>;
};

// HomomorphismWithInv: Shape<Outer, Shape<Wrap, Var<0>>, Shape<Wrap, Var<1>>>
// -> Normalize<Build<Wrap, Build<Inner, Ref<0>, Build<InvOp, Ref<1>>>>>.
// The homomorphism exists only up to an inverse applied to the
// second operand — EML's Sub(Ln(a), Ln(b)) -> Ln(Mul(a, Recip(b))).
// Classifies as HomomorphismWithInv<Outer, Inner, Wrap, InvOp>.
template <class M, class A> struct classify_hom_with_inv { };
template <class Outer, class Wrap, class Inner, class InvOp>
struct classify_hom_with_inv<
    mat::Shape<Outer, mat::Shape<Wrap, mat::Var<0>>, mat::Shape<Wrap, mat::Var<1>>>,
    act::Normalize<exp::Build<Wrap,
        exp::Build<Inner, exp::Ref<0>,
            exp::Build<InvOp, exp::Ref<1>>>>>> {
    using type = classification::HomomorphismWithInv<Outer, Inner, Wrap, InvOp>;
};

// Detect whether Theory carries a NegationEncoding. Used by the
// neg_interaction / neg_compose classifiers both to name the real Enc
// and — via `has_neg_encoding_v` below — to gate firing at all.
template <class Theory, class = void> struct theory_neg_encoding { using type = void; };
template <class Theory>
struct theory_neg_encoding<Theory,
    std::void_t<typename Theory::NegationEncoding>> {
    using type = typename Theory::NegationEncoding;
};
template <class Theory>
using theory_neg_encoding_t = typename theory_neg_encoding<Theory>::type;

template <class Theory>
inline constexpr bool has_neg_encoding_v =
    !std::is_same_v<theory_neg_encoding_t<Theory>, void>;

// Extract the encoding's form outer op and declared inverse op. Only
// well-formed when has_neg_encoding_v<Theory>; the fallback primary
// returns void so callers can check `is_same_v<..., void>`.
template <class Theory, bool HasEnc = has_neg_encoding_v<Theory>>
struct theory_neg_form_op { using type = void; };

template <class Theory>
struct theory_neg_form_op<Theory, true> {
private:
    using Enc = typename Theory::NegationEncoding;
    template <class F> struct outer_op_of { using type = void; };
    template <class Op, class... Ps>
    struct outer_op_of<mat::Shape<Op, Ps...>> { using type = Op; };
public:
    using type = typename outer_op_of<typename Enc::form>::type;
};

template <class Theory>
using theory_neg_form_op_t = typename theory_neg_form_op<Theory>::type;

template <class Theory, bool HasEnc = has_neg_encoding_v<Theory>>
struct theory_neg_inverse_op { using type = void; };

template <class Theory>
struct theory_neg_inverse_op<Theory, true> {
    using type = typename Theory::NegationEncoding::inverse_op;
};

template <class Theory>
using theory_neg_inverse_op_t = typename theory_neg_inverse_op<Theory>::type;

// NegationInteraction via Rat-literal-(-1): Shape<Op, RatLit<K, -1>, Var<0>>
// -> Normalize<Build<NegOp, Canonical<Seed>, Ref<0>>>. Classic for EML:
// Mul(-1, x) -> Sub(0, x) encodes negation via Sub. Pinned: NegOp
// MUST equal the encoding's Form outer op (e.g., Sub for EML) — a rule
// whose RHS doesn't flow through the declared encoding falls to
// Rearrangement, preventing structural coincidence from classifying.
template <class Theory, class M, class A> struct classify_neg_interaction_lit { };
template <class Theory, class OuterOp, class K, int V, class NegOp, class Seed>
    requires (has_neg_encoding_v<Theory>
              && std::is_same_v<NegOp, theory_neg_form_op_t<Theory>>)
struct classify_neg_interaction_lit<Theory,
    mat::Shape<OuterOp, mat::RatLit<K, V>, mat::Var<0>>,
    act::Normalize<exp::Build<NegOp, exp::Canonical<Seed>, exp::Ref<0>>>> {
    using type = classification::NegationInteraction<
        theory_neg_encoding_t<Theory>, OuterOp,
        rewrite::expr::Build<NegOp, rewrite::expr::Canonical<Seed>, rewrite::expr::Ref<0>>>;
};

// NegationInteraction via nested-form (LeftSide): Shape<Op, Shape<NegOp,
// Exactly<Seed>, Var<0>>, Var<1>> -> Normalize<Build<NegOp, Ref<1>, Ref<0>>>.
// E.g., add_neg_left: Add(Sub(0, x), y) -> Sub(y, x). Pins NegOp to
// the encoding's Form outer op.
template <class Theory, class M, class A> struct classify_neg_interaction_left { };
template <class Theory, class OuterOp, class NegOp, class Seed>
    requires (has_neg_encoding_v<Theory>
              && !std::is_same_v<OuterOp, NegOp>
              && std::is_same_v<NegOp, theory_neg_form_op_t<Theory>>)
struct classify_neg_interaction_left<Theory,
    mat::Shape<OuterOp,
        mat::Shape<NegOp, mat::Exactly<Seed>, mat::Var<0>>,
        mat::Var<1>>,
    act::Normalize<exp::Build<NegOp, exp::Ref<1>, exp::Ref<0>>>> {
    using type = classification::NegationInteraction<
        theory_neg_encoding_t<Theory>, OuterOp,
        rewrite::expr::Build<NegOp, rewrite::expr::Ref<1>, rewrite::expr::Ref<0>>>;
};

// NegationInteraction via nested-form (RightSide): Shape<Op, Var<0>,
// Shape<NegOp, Exactly<Seed>, Var<1>>> -> Normalize<Build<NegOp, Ref<0>, Ref<1>>>.
// E.g., add_neg_right: Add(x, Sub(0, y)) -> Sub(x, y). Constrained so
// OuterOp != NegOp (NegationCompose case) AND NegOp == encoding's Form
// outer op.
template <class Theory, class M, class A> struct classify_neg_interaction_right { };
template <class Theory, class OuterOp, class NegOp, class Seed>
    requires (has_neg_encoding_v<Theory>
              && !std::is_same_v<OuterOp, NegOp>
              && std::is_same_v<NegOp, theory_neg_form_op_t<Theory>>)
struct classify_neg_interaction_right<Theory,
    mat::Shape<OuterOp,
        mat::Var<0>,
        mat::Shape<NegOp, mat::Exactly<Seed>, mat::Var<1>>>,
    act::Normalize<exp::Build<NegOp, exp::Ref<0>, exp::Ref<1>>>> {
    using type = classification::NegationInteraction<
        theory_neg_encoding_t<Theory>, OuterOp,
        rewrite::expr::Build<NegOp, rewrite::expr::Ref<0>, rewrite::expr::Ref<1>>>;
};

// NegationCompose: Shape<Op, Var<0>, Shape<Op, Exactly<Seed>, Var<1>>>
// -> Normalize<Build<InverseOp, Ref<0>, Ref<1>>>. Pinned: Op ==
// encoding's Form outer op AND InverseOp == encoding's inverse_op.
// This forecloses the "structurally-looks-like-NegationCompose but
// doesn't touch the encoding" case — e.g., a rule with mismatched
// InverseOp is legitimately Rearrangement, not NegationCompose.
template <class Theory, class M, class A> struct classify_neg_compose { };
template <class Theory, class Op, class Seed, class InverseOp>
    requires (has_neg_encoding_v<Theory>
              && std::is_same_v<Op, theory_neg_form_op_t<Theory>>
              && std::is_same_v<InverseOp, theory_neg_inverse_op_t<Theory>>)
struct classify_neg_compose<Theory,
    mat::Shape<Op, mat::Var<0>, mat::Shape<Op, mat::Exactly<Seed>, mat::Var<1>>>,
    act::Normalize<exp::Build<InverseOp, exp::Ref<0>, exp::Ref<1>>>> {
    using type = classification::NegationCompose<theory_neg_encoding_t<Theory>, Op>;
};

// ---------- classifier selection ----------
//
// Chain of lazy fallbacks. `first_with_type<Probe, Fallback>::type` is
// `typename Probe::type` if Probe supplies one, else
// `typename Fallback::type`. Because each Fallback has a `type` alias
// that itself may be a lazy chain, evaluation is deferred — unlike
// `std::conditional_t` which eagerly names both branches.
//
// Evaluation order vs DESIGN §636. DESIGN shows an `if constexpr` /
// `else if constexpr` chain with terminal first, most-specific next,
// Rearrangement last. This file builds the equivalent via
// `s16 -> s15 -> ... -> s1 -> s0=Rearrangement`.
//
// `type` resolution starts at `s16`, so the LAST-ADDED probe
// (classify_identity_left, at s16) is checked FIRST. If it doesn't
// supply a `type`, resolution falls back to s15 (classify_identity_right),
// then s14, ..., terminating at s0 = Rearrangement. So the source
// reads bottom-up but evaluates top-down relative to the chain.
//
// This is functionally equivalent to DESIGN's stated order because
// the classifier predicates are MUTUALLY EXCLUSIVE: a given
// (Match, Action) pair matches at most one category. If a future
// category overlaps an existing one, the first-match-in-chain order
// matters; add it at the right position below and extend the
// classifier coverage audit.
template <class, class = void> struct has_type : std::false_type {};
template <class T> struct has_type<T, std::void_t<typename T::type>> : std::true_type {};

template <class Probe, class Fallback, bool = has_type<Probe>::value>
struct first_with_type { using type = typename Fallback::type; };
template <class Probe, class Fallback>
struct first_with_type<Probe, Fallback, true> { using type = typename Probe::type; };

template <class M, class A>
struct fallback_rearrangement {
    using type = classification::Rearrangement<M, A>;
};

template <class Theory, class M, class A>
struct structural_classify {
    // Probes listed most-general LAST so the last-added probe (s_last)
    // is evaluated FIRST under lazy resolution; fallthrough terminates
    // at `fallback_rearrangement`. Adding a category that overlaps an
    // existing probe requires slotting it at the correct position.
    using s0  = fallback_rearrangement<M, A>;
    using s1  = first_with_type<classify_constant_eval<M, A>,              s0>;
    using s2  = first_with_type<classify_unary_propagation<M, A>,          s1>;
    using s3  = first_with_type<classify_absorb_right<M, A>,               s2>;
    using s4  = first_with_type<classify_absorb_left<M, A>,                s3>;
    using s5  = first_with_type<classify_homomorphism_outward<M, A>,       s4>;
    using s6  = first_with_type<classify_homomorphism_inward<M, A>,        s5>;
    using s7  = first_with_type<classify_hom_with_inv<M, A>,               s6>;
    using s8  = first_with_type<classify_distribution<M, A>,               s7>;
    using s9  = first_with_type<classify_inverse_cancel_enc_left<M, A>,    s8>;
    using s10 = first_with_type<classify_inverse_cancel_right<M, A>,       s9>;
    using s11 = first_with_type<classify_inverse_cancel_left<M, A>,        s10>;
    using s12 = first_with_type<classify_inverse_pair<M, A>,               s11>;
    using s13 = first_with_type<classify_self_result<M, A>,                s12>;
    // Theory-parameterized negation probes. neg_compose fires when
    // outer op == inner op (distinct from neg_interaction where they
    // differ — hence the requires-clause gates on the left/right probes).
    using s14 = first_with_type<classify_neg_compose<Theory, M, A>,        s13>;
    using s15 = first_with_type<classify_neg_interaction_right<Theory, M, A>, s14>;
    using s16 = first_with_type<classify_neg_interaction_left<Theory, M, A>,  s15>;
    using s17 = first_with_type<classify_neg_interaction_lit<Theory, M, A>,   s16>;
    using s18 = first_with_type<classify_identity_right<M, A>,             s17>;
    using s19 = first_with_type<classify_identity_left<M, A>,              s18>;
    using type = typename s19::type;
};

}  // namespace detail

// ClassifyRule: structural classification on the normalized (Match, Action)
// pair. Scoped / Guarded wrappers are transparent — their Inner rule's
// classification is what matters for the audit layer. Scope is tracked
// separately by `ScopeOf`.
template <class Theory, class R>
struct ClassifyRule {
    using type = classification::Rearrangement<R, R>;
};

template <class Theory, class M, class A, class Me>
    requires RuleC<Rule<M, A, Me>>
struct ClassifyRule<Theory, Rule<M, A, Me>> {
    using type = typename detail::structural_classify<Theory, M, A>::type;
};

template <class Theory, class Op>
struct ClassifyRule<Theory, Terminal<Op>> {
    using type = classification::TerminalConstructor<Op>;
};

template <class Theory, class D, class Inner>
struct ClassifyRule<Theory, Scoped<D, Inner>> : ClassifyRule<Theory, Inner> {};

template <class Theory, class G, class Inner>
struct ClassifyRule<Theory, Guarded<G, Inner>> : ClassifyRule<Theory, Inner> {};

template <class Theory, class R>
using ClassifyRule_t = typename ClassifyRule<Theory, R>::type;

}  // namespace rewrite
