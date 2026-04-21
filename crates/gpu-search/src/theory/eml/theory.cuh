#pragma once

// theory::eml::EmlTheory  — basis declarations: signature, encoding, and
// `ProgramFor<Op>` for each operator.
//
// Rules use the rewrite library's DSL. Their runtime lowering is provided
// by the backend's `RuntimeDispatch` delegates; this file provides the
// declarative AST that audits, shape extraction, and static interpreters
// consume.
//
// Shared rules come from `theory::common::standard_rules`, parameterized
// on `EmlTheory` via the `TheoryTraits` member types. Basis-specific
// rules (negation-encoding compose forms, CallTree homomorphisms, sign
// propagation, nested-Sub simplifications) stay inline below.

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
#include "../../syntax/eml/kinds.cuh"
#include "../../syntax/eml/arity.cuh"
#include "../../rewrite/plan.cuh"
#include "../common/standard_rules.cuh"
#include "seeds.cuh"
#include "domains.cuh"
#include "compute_properties.cuh"  // OverflowPolicy + theory_properties_of specializations
#include "plan_properties.cuh"     // rewrite::plan::has_unwrap_rule specializations

namespace theory::eml {

using syntax::eml::Mul;
using syntax::eml::Sub;
using syntax::eml::Add;
using syntax::eml::Ln;
using syntax::eml::Exp;
using syntax::eml::Recip;
using syntax::eml::Rat;

struct EmlTheory {
    using Sig = rewrite::Signature<Mul, Sub, Add, Ln, Exp, Recip>;

    using NegationEncoding = rewrite::encoding::Negation<
        rewrite::match::Shape<Sub,
                              rewrite::match::Exactly<CanonRatZero>,
                              rewrite::match::Var<0>>,
        Add>;

    // Member types exposed to theory::common::standard_rules. Satisfies
    // `theory::common::TheoryTraitsC`. The primary template below uses
    // this same struct as its `TheoryTraits` — EmlTheory IS its own
    // traits object.
    using Mul   = syntax::eml::Mul;
    using Sub   = syntax::eml::Sub;
    using Add   = syntax::eml::Add;
    using Ln    = syntax::eml::Ln;
    using Exp   = syntax::eml::Exp;
    using Recip = syntax::eml::Recip;
    using Rat   = syntax::eml::Rat;

    using CanonUndef   = theory::eml::CanonUndef;
    using CanonRatZero = theory::eml::CanonRatZero;
    using CanonRatOne  = theory::eml::CanonRatOne;
    using CanonNegInf  = theory::eml::CanonNegInf;
    using CanonPosInf  = theory::eml::CanonPosInf;

    using HasUndef     = theory::eml::domain::HasUndef;
    using FiniteDomain = theory::eml::domain::FiniteDomain;

    template <class Op> struct ProgramFor;
};

static_assert(theory::common::TheoryTraitsC<EmlTheory>,
              "EmlTheory must satisfy theory::common::TheoryTraitsC.");

// ---------- ProgramFor specializations ----------

namespace mat  = rewrite::match;
namespace act  = rewrite::action;
namespace exp  = rewrite::expr;
namespace met  = rewrite::meta;
namespace comp = rewrite::computes;
namespace pred = rewrite::predicates;
namespace sr   = theory::common::standard_rules;

// Helper: binds slot N and runtime-checks IsRat. Used on Compute operands
// whose primitive declares `input_kinds = tuple<Rat, ...>`.
template <int N>
using RatVar = mat::Satisfies<N, pred::IsRat>;

// ---------- Mul ----------
//
// Shared rules (from standard_rules): undef propagation, inf×inf,
// inf×zero, inf×var, rat×rat, identity, absorber, inverse cancel.
// EML-specific: sign-propagation rules for inf×signed-rat and the
// `mul_neg_one_bridge` Scoped rule (Mul(-1, x) → Sub(0, x)).
template <>
struct EmlTheory::ProgramFor<Mul> {
    using type = rewrite::Seq<
        sr::MulUndefPropagation<EmlTheory>,
        sr::MulNegInfNegInf<EmlTheory>,
        sr::MulNegInfPosInf<EmlTheory>,
        sr::MulPosInfPosInf<EmlTheory>,
        sr::MulNegInfZero<EmlTheory>,
        sr::MulPosInfZero<EmlTheory>,
        // EML-only: sign propagation on Inf × signed-rat.
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonNegInf>,
                                 mat::Satisfies<1, pred::RatNegative>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"mul_neginf_ratneg">>,
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonNegInf>,
                                 mat::Satisfies<1, pred::RatPositive>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"mul_neginf_ratpos">>,
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonPosInf>,
                                 mat::Satisfies<1, pred::RatNegative>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"mul_posinf_ratneg">>,
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonPosInf>,
                                 mat::Satisfies<1, pred::RatPositive>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"mul_posinf_ratpos">>,
        sr::MulNegInfX<EmlTheory>,
        sr::MulPosInfX<EmlTheory>,
        sr::MulRatRat<EmlTheory>,
        sr::MulIdentity<EmlTheory>,
        sr::MulAbsorber<EmlTheory>,
        // EML-only: bridge Mul(-1, x) → Sub(0, x) under FiniteDomain
        // so the kernel sees it as a negation encoding.
        rewrite::Scoped<theory::eml::domain::FiniteDomain,
            rewrite::Rule<mat::Shape<Mul, mat::RatLit<Rat, -1>, mat::Var<0>>,
                          act::Normalize<act::Build<Sub,
                                                    act::Canonical<CanonRatZero>,
                                                    act::Ref<0>>>,
                          met::Tag<"mul_neg_one_bridge">>>,
        sr::MulInverseCancel<EmlTheory>,
        rewrite::Terminal<Mul>
    >;
};

// ---------- Sub ----------
//
// Shared: undef propagation, rat×rat, inf-inf→undef, sub_self,
// double-negation, x-zero, x-inf, inf-x. EML-specific: sub_zero_ln
// (nested with Ln), nested-Sub rearrangements, sub_ln_ln
// HomomorphismWithInv.
template <>
struct EmlTheory::ProgramFor<Sub> {
    using type = rewrite::Seq<
        sr::SubUndefPropagation<EmlTheory>,
        sr::SubRatRat<EmlTheory>,
        sr::SubNegInfNegInf<EmlTheory>,
        sr::SubPosInfPosInf<EmlTheory>,
        sr::SubSelf<EmlTheory>,
        sr::SubZeroSubZeroX<EmlTheory>,
        sr::SubXZero<EmlTheory>,
        sr::SubXNegInf<EmlTheory>,
        sr::SubXPosInf<EmlTheory>,
        sr::SubPosInfX<EmlTheory>,
        sr::SubNegInfX<EmlTheory>,
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Exactly<CanonRatZero>,
                                 mat::Shape<Ln, mat::Var<0>>>,
                      act::Normalize<exp::Build<Ln,
                          exp::Build<Recip, act::Ref<0>>>>,
                      met::Tag<"sub_zero_ln">>,
        // Sub(x, Sub(0, y)) -> Add(x, y). Fires BEFORE the non-linear
        // sub_cancel rule below so Sub(0, Sub(0, Var<0>)) matches this
        // (x = 0, y = Var<0>) and doesn't accidentally cancel.
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Var<0>,
                                 mat::Shape<Sub,
                                            mat::Exactly<CanonRatZero>,
                                            mat::Var<1>>>,
                      act::Normalize<exp::Build<Add, act::Ref<0>, act::Ref<1>>>,
                      met::Tag<"sub_x_sub_zero_y">>,
        // Sub(x, Sub(x, y)) -> y (non-linear: both Var<0>s must match).
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Var<0>,
                                 mat::Shape<Sub, mat::Var<0>, mat::Var<1>>>,
                      act::Return<act::Ref<1>>,
                      met::Tag<"sub_x_sub_x_y">>,
        // Sub(Sub(x, y), Sub(x, z)) -> Sub(z, y). Non-linear: both
        // inner Subs' first operand (Var<0>) must match. Must precede
        // sub_sub_x_y_x to disambiguate when outer-right is itself a
        // Sub with matching first-Var.
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Shape<Sub, mat::Var<0>, mat::Var<1>>,
                                 mat::Shape<Sub, mat::Var<0>, mat::Var<2>>>,
                      act::Normalize<exp::Build<Sub, act::Ref<2>, act::Ref<1>>>,
                      met::Tag<"sub_sub_xy_sub_xz">>,
        // Sub(Sub(x, y), x) -> Sub(0, y). Non-linear: outer-right
        // equals inner-first.  Mathematically (x - y) - x = -y.
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Shape<Sub, mat::Var<0>, mat::Var<1>>,
                                 mat::Var<0>>,
                      act::Normalize<exp::Build<Sub,
                          act::Canonical<CanonRatZero>,
                          act::Ref<1>>>,
                      met::Tag<"sub_sub_x_y_x">>,
        // Sub(Sub(0, y), c) -> Sub(0, Add(y, c)). Two-stage: compute
        // Add(y, c), then negate. Matches the hand-coded
        // call<AlgAdd, KontNeg>(pa.rhs, be) branch of SubCase<Sub, _>.
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Shape<Sub,
                                            mat::Exactly<CanonRatZero>,
                                            mat::Var<0>>,
                                 mat::Var<1>>,
                      act::Normalize<exp::Build<Sub,
                          act::Canonical<CanonRatZero>,
                          exp::Build<Add, act::Ref<0>, act::Ref<1>>>>,
                      met::Tag<"sub_sub_zero_y_c">>,
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Shape<Ln, mat::Var<0>>,
                                 mat::Shape<Ln, mat::Var<1>>>,
                      act::Normalize<exp::Build<Ln,
                          exp::Build<Mul, act::Ref<0>,
                              exp::Build<Recip, act::Ref<1>>>>>,
                      met::Tag<"sub_ln_ln">>,
        rewrite::Terminal<Sub>
    >;
};

// ---------- Add ----------
//
// Shared: undef propagation, rat×rat, inf-interaction, identity,
// inverse. EML-specific: compose rules (add_neg_left, add_neg_right)
// and the CallTree-shape add_ln_ln homomorphism.
template <>
struct EmlTheory::ProgramFor<Add> {
    using type = rewrite::Seq<
        sr::AddUndefPropagation<EmlTheory>,
        sr::AddRatRat<EmlTheory>,
        sr::AddNegInfPosInf<EmlTheory>,
        sr::AddPosInfX<EmlTheory>,
        sr::AddNegInfX<EmlTheory>,
        sr::AddIdentity<EmlTheory>,
        sr::AddInverse<EmlTheory>,
        // Add(Sub(0, X), y) -> Sub(y, X). Two-form to cover both
        // commutative canonicalizations of Add's children — whether
        // Sub(0,X) ends up at position 0 or position 1 depends on
        // its pool idx vs. the other operand's.
        rewrite::Rule<mat::Shape<Add,
                                 mat::Shape<Sub,
                                            mat::Exactly<CanonRatZero>,
                                            mat::Var<0>>,
                                 mat::Var<1>>,
                      act::Normalize<exp::Build<Sub, act::Ref<1>, act::Ref<0>>>,
                      met::Tag<"add_neg_left">>,
        rewrite::Rule<mat::Shape<Add, mat::Var<0>,
                                 mat::Shape<Sub,
                                            mat::Exactly<CanonRatZero>,
                                            mat::Var<1>>>,
                      act::Normalize<exp::Build<Sub, act::Ref<0>, act::Ref<1>>>,
                      met::Tag<"add_neg_right">>,
        rewrite::Rule<mat::Shape<Add,
                                 mat::Shape<Ln, mat::Var<0>>,
                                 mat::Shape<Ln, mat::Var<1>>>,
                      act::Normalize<exp::Build<Ln,
                          exp::Build<Mul, act::Ref<0>, act::Ref<1>>>>,
                      met::Tag<"add_ln_ln">>,
        // add_self removed (#59) — see DESIGN.md Appendix C note.
        rewrite::Terminal<Add>
    >;
};

// ---------- Ln ----------
// All rules shared with TT.
template <>
struct EmlTheory::ProgramFor<Ln> {
    using type = rewrite::Seq<
        sr::LnExp<EmlTheory>,
        sr::LnUndef<EmlTheory>,
        sr::LnNegInf<EmlTheory>,
        sr::LnPosInf<EmlTheory>,
        sr::LnOne<EmlTheory>,
        sr::LnZero<EmlTheory>,
        sr::LnRatNegative<EmlTheory>,
        rewrite::Terminal<Ln>
    >;
};

// ---------- Exp ----------
// All rules shared with TT.
template <>
struct EmlTheory::ProgramFor<Exp> {
    using type = rewrite::Seq<
        sr::ExpLn<EmlTheory>,
        sr::ExpUndef<EmlTheory>,
        sr::ExpNegInf<EmlTheory>,
        sr::ExpPosInf<EmlTheory>,
        sr::ExpZero<EmlTheory>,
        rewrite::Terminal<Exp>
    >;
};

// ---------- Recip ----------
//
// Shared: recip-of-recip, special-value folds, recip_neg_one.
// EML-specific: recip_mul (Distribution<Recip, Mul> CallTree shape).
template <>
struct EmlTheory::ProgramFor<Recip> {
    using type = rewrite::Seq<
        sr::RecipRecip<EmlTheory>,
        sr::RecipUndef<EmlTheory>,
        sr::RecipNegInf<EmlTheory>,
        sr::RecipPosInf<EmlTheory>,
        sr::RecipZero<EmlTheory>,
        sr::RecipOne<EmlTheory>,
        sr::RecipNegOne<EmlTheory>,
        rewrite::Rule<mat::Shape<Recip, mat::Shape<Mul, mat::Var<0>, mat::Var<1>>>,
                      act::Normalize<exp::Build<Mul,
                          exp::Build<Recip, act::Ref<0>>,
                          exp::Build<Recip, act::Ref<1>>>>,
                      met::Tag<"recip_mul">>,
        rewrite::Terminal<Recip>
    >;
};

}  // namespace theory::eml
