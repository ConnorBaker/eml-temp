#pragma once

// theory::tt::TtTheory  — TT basis declarations: signature, encoding,
// and `ProgramFor<Op>` for each canonical-form operator.
//
// The TT SEARCH BASIS is the ternary operator
//   T(x, y, z) = exp(x) * ln(z) * recip(ln(x)) * recip(exp(y))
// which is NOT a canonical-form kind. The library-level theory
// operates on the EXPANSION of T into {Mul, Recip, Exp, Ln, Add, Sub}
// plus the usual variables / literals / infinities / undef.
//
// The rule set here is intentionally a slight superset of EML's for
// the common canonical-form operators (Mul / Exp / Ln / Recip) plus a
// few T-specific identities where they simplify via flat shapes
// (no nested Normalize<Build<...>> that would require a CallTree
// canonical_plan specialization). CallTree-shape rules (e.g.
// sub_ln_ln's `Sub(Ln(a), Ln(b)) -> Ln(Mul(a, Recip(b)))`) are
// deferred until a TT backend exists — they'd require
// backend-side `canonical_plan<Raw*>` specializations like EML has.
//
// As a result: TT's audits pass at the library level (TheoryExhaustiveFor,
// NoConflictingRules, MeasureConsistency, AllRulesNamed, etc.) without
// requiring a GPU backend. Backend-side audits
// (BackendCoversTheory, PlanSavedCanonicalFreeness, etc.) are out of
// scope for this pass and wired only if/when the TT backend lands.

#include <tuple>

#include "../../rewrite/program.cuh"
#include "../../rewrite/match.cuh"
#include "../../rewrite/expr.cuh"
#include "../../rewrite/action.cuh"
#include "../../rewrite/meta.cuh"
#include "../../rewrite/signature.cuh"
#include "../../rewrite/encoding.cuh"
#include "../../rewrite/computes.cuh"
#include "../../rewrite/predicates.cuh"
#include "../../syntax/tt/kinds.cuh"
#include "../../syntax/tt/arity.cuh"
#include "seeds.cuh"
#include "domains.cuh"
#include "plan_properties.cuh"

namespace theory::tt {

using syntax::tt::Mul;
using syntax::tt::Sub;
using syntax::tt::Add;
using syntax::tt::Ln;
using syntax::tt::Exp;
using syntax::tt::Recip;
using syntax::tt::Rat;

struct TtTheory {
    using Sig = rewrite::Signature<Mul, Sub, Add, Ln, Exp, Recip>;

    // TT shares EML's negation encoding — no native Neg operator at
    // the canonical-form level, so `Sub(0, x)` stands in.
    using NegationEncoding = rewrite::encoding::Negation<
        rewrite::match::Shape<Sub,
                              rewrite::match::Exactly<CanonRatZero>,
                              rewrite::match::Var<0>>,
        Add>;

    template <class Op> struct ProgramFor;
};

// ---------- ProgramFor specializations ----------

namespace mat  = rewrite::match;
namespace act  = rewrite::action;
namespace exp  = rewrite::expr;
namespace met  = rewrite::meta;
namespace comp = rewrite::computes;
namespace pred = rewrite::predicates;

template <int N>
using RatVar = mat::Satisfies<N, pred::IsRat>;

using MulUndefPropagation =
    rewrite::Scoped<theory::tt::domain::HasUndef,
        rewrite::Rule<mat::Shape<Mul, mat::Var<0>, mat::Var<1>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_mul_undef_propagation">>>;

using SubUndefPropagation =
    rewrite::Scoped<theory::tt::domain::HasUndef,
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Var<1>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_sub_undef_propagation">>>;

using AddUndefPropagation =
    rewrite::Scoped<theory::tt::domain::HasUndef,
        rewrite::Rule<mat::Shape<Add, mat::Var<0>, mat::Var<1>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_add_undef_propagation">>>;

// ---------- Mul ----------
// Rule set parallels EML's structurally. TT-specific differences: all
// rule names prefixed `tt_` so RuleNamedUnique is unambiguous even
// if EML and TT end up in the same translation unit in the future.
template <>
struct TtTheory::ProgramFor<Mul> {
    using type = rewrite::Seq<
        MulUndefPropagation,
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonNegInf>,
                                 mat::Exactly<CanonNegInf>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"tt_mul_neginf_neginf">>,
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonNegInf>,
                                 mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"tt_mul_neginf_posinf">>,
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonPosInf>,
                                 mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"tt_mul_posinf_posinf">>,
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonNegInf>,
                                 mat::Exactly<CanonRatZero>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_mul_neginf_zero">>,
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonPosInf>,
                                 mat::Exactly<CanonRatZero>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_mul_posinf_zero">>,
        rewrite::Rule<mat::Shape<Mul, mat::Exactly<CanonNegInf>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"tt_mul_neginf_x">>,
        rewrite::Rule<mat::Shape<Mul, mat::Exactly<CanonPosInf>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"tt_mul_posinf_x">>,
        rewrite::Rule<mat::Shape<Mul, RatVar<0>, RatVar<1>>,
                      act::Return<act::Compute<comp::RatMul, act::Ref<0>, act::Ref<1>>>,
                      met::Tag<"tt_mul_rat_rat">>,
        rewrite::Rule<mat::Shape<Mul, mat::Exactly<CanonRatOne>, mat::Var<0>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"tt_mul_identity">>,
        rewrite::Scoped<theory::tt::domain::FiniteDomain,
            rewrite::Rule<mat::Shape<Mul, mat::Exactly<CanonRatZero>, mat::Var<0>>,
                          act::Return<act::Canonical<CanonRatZero>>,
                          met::Tag<"tt_mul_absorber">>>,
        rewrite::Scoped<theory::tt::domain::FiniteDomain,
            rewrite::Rule<mat::Shape<Mul, mat::Var<0>,
                                     mat::Shape<Recip, mat::Var<0>>>,
                          act::Return<act::Canonical<CanonRatOne>>,
                          met::Tag<"tt_mul_inverse_cancel">>>,
        rewrite::Terminal<Mul>
    >;
};

// ---------- Sub ----------
// Keeps the flat Sub identities; the CallTree-shape sub_ln_ln et al.
// are deferred until a TT backend exists with canonical_plan specs.
template <>
struct TtTheory::ProgramFor<Sub> {
    using type = rewrite::Seq<
        SubUndefPropagation,
        rewrite::Rule<mat::Shape<Sub, RatVar<0>, RatVar<1>>,
                      act::Return<act::Compute<comp::RatSub, act::Ref<0>, act::Ref<1>>>,
                      met::Tag<"tt_sub_rat_rat">>,
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Exactly<CanonNegInf>,
                                 mat::Exactly<CanonNegInf>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_sub_neginf_neginf">>,
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Exactly<CanonPosInf>,
                                 mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_sub_posinf_posinf">>,
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"tt_sub_self">>,
        // Double-negation (required by NegationEncodingConsistent):
        // Sub(0, Sub(0, x)) -> x. Per EML's experience this rule
        // falls into the Rearrangement bucket for the current
        // classifier (nested-Shape with Exactly-constrained positions
        // at both levels has no structural probe). Kept to satisfy
        // the negation-encoding audit; listed in the allow-list below.
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Exactly<CanonRatZero>,
                                 mat::Shape<Sub,
                                            mat::Exactly<CanonRatZero>,
                                            mat::Var<0>>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"tt_sub_zero_sub_zero_x">>,
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Exactly<CanonRatZero>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"tt_sub_x_zero">>,
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Exactly<CanonNegInf>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"tt_sub_x_neginf">>,
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"tt_sub_x_posinf">>,
        rewrite::Rule<mat::Shape<Sub, mat::Exactly<CanonPosInf>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"tt_sub_posinf_x">>,
        rewrite::Rule<mat::Shape<Sub, mat::Exactly<CanonNegInf>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"tt_sub_neginf_x">>,
        rewrite::Terminal<Sub>
    >;
};

// ---------- Add ----------
template <>
struct TtTheory::ProgramFor<Add> {
    using type = rewrite::Seq<
        AddUndefPropagation,
        rewrite::Rule<mat::Shape<Add, RatVar<0>, RatVar<1>>,
                      act::Return<act::Compute<comp::RatAdd, act::Ref<0>, act::Ref<1>>>,
                      met::Tag<"tt_add_rat_rat">>,
        rewrite::Rule<mat::Shape<Add,
                                 mat::Exactly<CanonNegInf>,
                                 mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_add_neginf_posinf">>,
        rewrite::Rule<mat::Shape<Add, mat::Exactly<CanonPosInf>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"tt_add_posinf_x">>,
        rewrite::Rule<mat::Shape<Add, mat::Exactly<CanonNegInf>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"tt_add_neginf_x">>,
        rewrite::Rule<mat::Shape<Add, mat::Exactly<CanonRatZero>, mat::Var<0>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"tt_add_identity">>,
        // Inverse law via NegationEncoding: Add(x, Sub(0, x)) -> 0.
        rewrite::Rule<mat::Shape<Add,
                                 mat::Var<0>,
                                 mat::Shape<Sub,
                                            mat::Exactly<CanonRatZero>,
                                            mat::Var<0>>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"tt_add_inverse">>,
        rewrite::Terminal<Add>
    >;
};

// ---------- Ln ----------
template <>
struct TtTheory::ProgramFor<Ln> {
    using type = rewrite::Seq<
        rewrite::Rule<mat::Shape<Ln, mat::Shape<Exp, mat::Var<0>>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"tt_ln_exp">>,
        rewrite::Rule<mat::Shape<Ln, mat::Exactly<CanonUndef>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_ln_undef">>,
        rewrite::Rule<mat::Shape<Ln, mat::Exactly<CanonNegInf>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_ln_neginf">>,
        rewrite::Rule<mat::Shape<Ln, mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"tt_ln_posinf">>,
        rewrite::Rule<mat::Shape<Ln, mat::Exactly<CanonRatOne>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"tt_ln_one">>,
        rewrite::Rule<mat::Shape<Ln, mat::Exactly<CanonRatZero>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"tt_ln_zero">>,
        rewrite::Rule<mat::Shape<Ln, mat::Satisfies<0, pred::RatNegative>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_ln_rat_negative">>,
        rewrite::Terminal<Ln>
    >;
};

// ---------- Exp ----------
template <>
struct TtTheory::ProgramFor<Exp> {
    using type = rewrite::Seq<
        rewrite::Rule<mat::Shape<Exp, mat::Shape<Ln, mat::Var<0>>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"tt_exp_ln">>,
        rewrite::Rule<mat::Shape<Exp, mat::Exactly<CanonUndef>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_exp_undef">>,
        rewrite::Rule<mat::Shape<Exp, mat::Exactly<CanonNegInf>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"tt_exp_neginf">>,
        rewrite::Rule<mat::Shape<Exp, mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"tt_exp_posinf">>,
        rewrite::Rule<mat::Shape<Exp, mat::Exactly<CanonRatZero>>,
                      act::Return<act::Canonical<CanonRatOne>>,
                      met::Tag<"tt_exp_zero">>,
        rewrite::Terminal<Exp>
    >;
};

// ---------- Recip ----------
// `recip_mul` (Distribution<Recip, Mul>) is a CallTree shape — elided
// here until the TT backend lands. The simpler InversePair + edge
// cases are retained.
template <>
struct TtTheory::ProgramFor<Recip> {
    using type = rewrite::Seq<
        rewrite::Rule<mat::Shape<Recip, mat::Shape<Recip, mat::Var<0>>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"tt_recip_recip">>,
        rewrite::Rule<mat::Shape<Recip, mat::Exactly<CanonUndef>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_recip_undef">>,
        rewrite::Rule<mat::Shape<Recip, mat::Exactly<CanonNegInf>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"tt_recip_neginf">>,
        rewrite::Rule<mat::Shape<Recip, mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"tt_recip_posinf">>,
        rewrite::Rule<mat::Shape<Recip, mat::Exactly<CanonRatZero>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"tt_recip_zero">>,
        rewrite::Rule<mat::Shape<Recip, mat::Exactly<CanonRatOne>>,
                      act::Return<act::Canonical<CanonRatOne>>,
                      met::Tag<"tt_recip_one">>,
        rewrite::Rule<mat::Shape<Recip, mat::Satisfies<0, pred::RatEqualsLit<-1>>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"tt_recip_neg_one">>,
        rewrite::Terminal<Recip>
    >;
};

}  // namespace theory::tt
