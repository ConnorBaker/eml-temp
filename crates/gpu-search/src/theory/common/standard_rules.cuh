#pragma once

// theory::common::standard_rules  — rule templates shared by every EML-
// shaped theory (EML, TT, and any future basis that canonicalizes into
// the same Mul/Sub/Add/Ln/Exp/Recip algebra).
//
// Each template is parameterized over a TheoryTraits `T` that names the
// theory's Op types, canonical seeds, and domain predicates. Consuming
// theories alias these templates into their `ProgramFor<Op>::type`
// Seq, append basis-specific rules, and terminate with `Terminal<Op>`.
//
// See `theory::common::TheoryTraitsConcept` below for the contract each
// theory's Traits struct satisfies.
//
// DESIGN.md §"Active multi-basis workstream" — this layer implements the
// "shared theory::common::standard_rules" deliverable. Tag names are
// unprefixed and identical across theories; `RuleNamedUnique` audits
// per-theory so reuse is safe.

#include <concepts>
#include <type_traits>

#include "../../rewrite/action.cuh"
#include "../../rewrite/computes.cuh"
#include "../../rewrite/expr.cuh"
#include "../../rewrite/match.cuh"
#include "../../rewrite/meta.cuh"
#include "../../rewrite/predicates.cuh"
#include "../../rewrite/program.cuh"

namespace theory::common {

namespace mat  = rewrite::match;
namespace act  = rewrite::action;
namespace exp  = rewrite::expr;
namespace met  = rewrite::meta;
namespace comp = rewrite::computes;
namespace pred = rewrite::predicates;

// ---------- TheoryTraitsConcept ----------
//
// A theory's TheoryTraits struct must expose the following member types:
//
//   Op types (syntax kinds):   Mul, Sub, Add, Ln, Exp, Recip, Rat
//   Canonical seeds:           CanonUndef, CanonRatZero, CanonRatOne,
//                              CanonNegInf, CanonPosInf
//   Domain predicates:         HasUndef, FiniteDomain
//
// Concept constraints are checked with `static_assert` at the top of
// each `ProgramFor<Op>` specialization that imports from standard_rules;
// a missing member surfaces as `TheoryTraitsIncomplete<T>` in the
// compile trace.
template <class T>
concept TheoryTraitsC = requires {
    typename T::Mul;
    typename T::Sub;
    typename T::Add;
    typename T::Ln;
    typename T::Exp;
    typename T::Recip;
    typename T::Rat;

    typename T::CanonUndef;
    typename T::CanonRatZero;
    typename T::CanonRatOne;
    typename T::CanonNegInf;
    typename T::CanonPosInf;

    typename T::HasUndef;
    typename T::FiniteDomain;
};

// Runtime-Rat predicate helper. `Satisfies<N, IsRat>` binds position N
// (any kind accepted at compile time) and runtime-checks IsRat. Theories
// used `RatVar<N>` as a local alias; standard_rules provides the
// equivalent so shared templates don't need a per-theory alias.
template <int N>
using RatVar = mat::Satisfies<N, pred::IsRat>;

namespace standard_rules {

// =====================================================================
// Mul
// =====================================================================

template <TheoryTraitsC T>
using MulUndefPropagation =
    rewrite::Scoped<typename T::HasUndef,
        rewrite::Rule<
            mat::Shape<typename T::Mul, mat::Var<0>, mat::Var<1>>,
            act::Return<act::Canonical<typename T::CanonUndef>>,
            met::Tag<"mul_undef_propagation">>>;

template <TheoryTraitsC T>
using MulNegInfNegInf =
    rewrite::Rule<
        mat::Shape<typename T::Mul,
                   mat::Exactly<typename T::CanonNegInf>,
                   mat::Exactly<typename T::CanonNegInf>>,
        act::Return<act::Canonical<typename T::CanonPosInf>>,
        met::Tag<"mul_neginf_neginf">>;

template <TheoryTraitsC T>
using MulNegInfPosInf =
    rewrite::Rule<
        mat::Shape<typename T::Mul,
                   mat::Exactly<typename T::CanonNegInf>,
                   mat::Exactly<typename T::CanonPosInf>>,
        act::Return<act::Canonical<typename T::CanonNegInf>>,
        met::Tag<"mul_neginf_posinf">>;

template <TheoryTraitsC T>
using MulPosInfPosInf =
    rewrite::Rule<
        mat::Shape<typename T::Mul,
                   mat::Exactly<typename T::CanonPosInf>,
                   mat::Exactly<typename T::CanonPosInf>>,
        act::Return<act::Canonical<typename T::CanonPosInf>>,
        met::Tag<"mul_posinf_posinf">>;

template <TheoryTraitsC T>
using MulNegInfZero =
    rewrite::Rule<
        mat::Shape<typename T::Mul,
                   mat::Exactly<typename T::CanonNegInf>,
                   mat::Exactly<typename T::CanonRatZero>>,
        act::Return<act::Canonical<typename T::CanonUndef>>,
        met::Tag<"mul_neginf_zero">>;

template <TheoryTraitsC T>
using MulPosInfZero =
    rewrite::Rule<
        mat::Shape<typename T::Mul,
                   mat::Exactly<typename T::CanonPosInf>,
                   mat::Exactly<typename T::CanonRatZero>>,
        act::Return<act::Canonical<typename T::CanonUndef>>,
        met::Tag<"mul_posinf_zero">>;

template <TheoryTraitsC T>
using MulNegInfRatNegative =
    rewrite::Rule<
        mat::Shape<typename T::Mul,
                   mat::Exactly<typename T::CanonNegInf>,
                   mat::Satisfies<1, pred::RatNegative>>,
        act::Return<act::Canonical<typename T::CanonPosInf>>,
        met::Tag<"mul_neginf_ratneg">>;

template <TheoryTraitsC T>
using MulNegInfRatPositive =
    rewrite::Rule<
        mat::Shape<typename T::Mul,
                   mat::Exactly<typename T::CanonNegInf>,
                   mat::Satisfies<1, pred::RatPositive>>,
        act::Return<act::Canonical<typename T::CanonNegInf>>,
        met::Tag<"mul_neginf_ratpos">>;

template <TheoryTraitsC T>
using MulPosInfRatNegative =
    rewrite::Rule<
        mat::Shape<typename T::Mul,
                   mat::Exactly<typename T::CanonPosInf>,
                   mat::Satisfies<1, pred::RatNegative>>,
        act::Return<act::Canonical<typename T::CanonNegInf>>,
        met::Tag<"mul_posinf_ratneg">>;

template <TheoryTraitsC T>
using MulPosInfRatPositive =
    rewrite::Rule<
        mat::Shape<typename T::Mul,
                   mat::Exactly<typename T::CanonPosInf>,
                   mat::Satisfies<1, pred::RatPositive>>,
        act::Return<act::Canonical<typename T::CanonPosInf>>,
        met::Tag<"mul_posinf_ratpos">>;

template <TheoryTraitsC T>
using MulNegInfX =
    rewrite::Rule<
        mat::Shape<typename T::Mul,
                   mat::Exactly<typename T::CanonNegInf>,
                   mat::Var<0>>,
        act::Return<act::Canonical<typename T::CanonNegInf>>,
        met::Tag<"mul_neginf_x">>;

template <TheoryTraitsC T>
using MulPosInfX =
    rewrite::Rule<
        mat::Shape<typename T::Mul,
                   mat::Exactly<typename T::CanonPosInf>,
                   mat::Var<0>>,
        act::Return<act::Canonical<typename T::CanonPosInf>>,
        met::Tag<"mul_posinf_x">>;

template <TheoryTraitsC T>
using MulRatRat =
    rewrite::Rule<
        mat::Shape<typename T::Mul, RatVar<0>, RatVar<1>>,
        act::Return<act::Compute<comp::RatMul_<typename T::Rat>,
                                 act::Ref<0>, act::Ref<1>>>,
        met::Tag<"mul_rat_rat">>;

template <TheoryTraitsC T>
using MulIdentity =
    rewrite::Rule<
        mat::Shape<typename T::Mul,
                   mat::Exactly<typename T::CanonRatOne>,
                   mat::Var<0>>,
        act::Return<act::Ref<0>>,
        met::Tag<"mul_identity">>;

template <TheoryTraitsC T>
using MulAbsorber =
    rewrite::Scoped<typename T::FiniteDomain,
        rewrite::Rule<
            mat::Shape<typename T::Mul,
                       mat::Exactly<typename T::CanonRatZero>,
                       mat::Var<0>>,
            act::Return<act::Canonical<typename T::CanonRatZero>>,
            met::Tag<"mul_absorber">>>;

template <TheoryTraitsC T>
using MulNegOneBridge =
    rewrite::Scoped<typename T::FiniteDomain,
        rewrite::Rule<
            mat::Shape<typename T::Mul, mat::RatLit<typename T::Rat, -1>, mat::Var<0>>,
            act::Normalize<act::Build<typename T::Sub,
                                      act::Canonical<typename T::CanonRatZero>,
                                      act::Ref<0>>>,
            met::Tag<"mul_neg_one_bridge">>>;

template <TheoryTraitsC T>
using MulInverseCancel =
    rewrite::Scoped<typename T::FiniteDomain,
        rewrite::Rule<
            mat::Shape<typename T::Mul,
                       mat::Var<0>,
                       mat::Shape<typename T::Recip, mat::Var<0>>>,
            act::Return<act::Canonical<typename T::CanonRatOne>>,
            met::Tag<"mul_inverse_cancel">>>;

// =====================================================================
// Sub
// =====================================================================

template <TheoryTraitsC T>
using SubUndefPropagation =
    rewrite::Scoped<typename T::HasUndef,
        rewrite::Rule<
            mat::Shape<typename T::Sub, mat::Var<0>, mat::Var<1>>,
            act::Return<act::Canonical<typename T::CanonUndef>>,
            met::Tag<"sub_undef_propagation">>>;

template <TheoryTraitsC T>
using SubRatRat =
    rewrite::Rule<
        mat::Shape<typename T::Sub, RatVar<0>, RatVar<1>>,
        act::Return<act::Compute<comp::RatSub_<typename T::Rat>,
                                 act::Ref<0>, act::Ref<1>>>,
        met::Tag<"sub_rat_rat">>;

template <TheoryTraitsC T>
using SubNegInfNegInf =
    rewrite::Rule<
        mat::Shape<typename T::Sub,
                   mat::Exactly<typename T::CanonNegInf>,
                   mat::Exactly<typename T::CanonNegInf>>,
        act::Return<act::Canonical<typename T::CanonUndef>>,
        met::Tag<"sub_neginf_neginf">>;

template <TheoryTraitsC T>
using SubPosInfPosInf =
    rewrite::Rule<
        mat::Shape<typename T::Sub,
                   mat::Exactly<typename T::CanonPosInf>,
                   mat::Exactly<typename T::CanonPosInf>>,
        act::Return<act::Canonical<typename T::CanonUndef>>,
        met::Tag<"sub_posinf_posinf">>;

template <TheoryTraitsC T>
using SubSelf =
    rewrite::Rule<
        mat::Shape<typename T::Sub, mat::Var<0>, mat::Var<0>>,
        act::Return<act::Canonical<typename T::CanonRatZero>>,
        met::Tag<"sub_self">>;

// Double-negation: Sub(0, Sub(0, x)) -> x. Required by
// NegationEncodingConsistent. Classifier treats this as Rearrangement —
// each theory must list it in its allow-list.
template <TheoryTraitsC T>
using SubZeroSubZeroX =
    rewrite::Rule<
        mat::Shape<typename T::Sub,
                   mat::Exactly<typename T::CanonRatZero>,
                   mat::Shape<typename T::Sub,
                              mat::Exactly<typename T::CanonRatZero>,
                              mat::Var<0>>>,
        act::Return<act::Ref<0>>,
        met::Tag<"sub_zero_sub_zero_x">>;

template <TheoryTraitsC T>
using SubXZero =
    rewrite::Rule<
        mat::Shape<typename T::Sub, mat::Var<0>,
                   mat::Exactly<typename T::CanonRatZero>>,
        act::Return<act::Ref<0>>,
        met::Tag<"sub_x_zero">>;

template <TheoryTraitsC T>
using SubXNegInf =
    rewrite::Rule<
        mat::Shape<typename T::Sub, mat::Var<0>,
                   mat::Exactly<typename T::CanonNegInf>>,
        act::Return<act::Canonical<typename T::CanonPosInf>>,
        met::Tag<"sub_x_neginf">>;

template <TheoryTraitsC T>
using SubXPosInf =
    rewrite::Rule<
        mat::Shape<typename T::Sub, mat::Var<0>,
                   mat::Exactly<typename T::CanonPosInf>>,
        act::Return<act::Canonical<typename T::CanonNegInf>>,
        met::Tag<"sub_x_posinf">>;

template <TheoryTraitsC T>
using SubPosInfX =
    rewrite::Rule<
        mat::Shape<typename T::Sub,
                   mat::Exactly<typename T::CanonPosInf>, mat::Var<0>>,
        act::Return<act::Canonical<typename T::CanonPosInf>>,
        met::Tag<"sub_posinf_x">>;

template <TheoryTraitsC T>
using SubNegInfX =
    rewrite::Rule<
        mat::Shape<typename T::Sub,
                   mat::Exactly<typename T::CanonNegInf>, mat::Var<0>>,
        act::Return<act::Canonical<typename T::CanonNegInf>>,
        met::Tag<"sub_neginf_x">>;

template <TheoryTraitsC T>
using SubZeroLn =
    rewrite::Rule<
        mat::Shape<typename T::Sub,
                   mat::Exactly<typename T::CanonRatZero>,
                   mat::Shape<typename T::Ln, mat::Var<0>>>,
        act::Normalize<exp::Build<typename T::Ln,
            exp::Build<typename T::Recip, act::Ref<0>>>>,
        met::Tag<"sub_zero_ln">>;

template <TheoryTraitsC T>
using SubXSubZeroY =
    rewrite::Rule<
        mat::Shape<typename T::Sub,
                   mat::Var<0>,
                   mat::Shape<typename T::Sub,
                              mat::Exactly<typename T::CanonRatZero>,
                              mat::Var<1>>>,
        act::Normalize<exp::Build<typename T::Add, act::Ref<0>, act::Ref<1>>>,
        met::Tag<"sub_x_sub_zero_y">>;

template <TheoryTraitsC T>
using SubXSubXY =
    rewrite::Rule<
        mat::Shape<typename T::Sub,
                   mat::Var<0>,
                   mat::Shape<typename T::Sub, mat::Var<0>, mat::Var<1>>>,
        act::Return<act::Ref<1>>,
        met::Tag<"sub_x_sub_x_y">>;

template <TheoryTraitsC T>
using SubSubXYSubXZ =
    rewrite::Rule<
        mat::Shape<typename T::Sub,
                   mat::Shape<typename T::Sub, mat::Var<0>, mat::Var<1>>,
                   mat::Shape<typename T::Sub, mat::Var<0>, mat::Var<2>>>,
        act::Normalize<exp::Build<typename T::Sub, act::Ref<2>, act::Ref<1>>>,
        met::Tag<"sub_sub_xy_sub_xz">>;

template <TheoryTraitsC T>
using SubSubXYX =
    rewrite::Rule<
        mat::Shape<typename T::Sub,
                   mat::Shape<typename T::Sub, mat::Var<0>, mat::Var<1>>,
                   mat::Var<0>>,
        act::Normalize<exp::Build<typename T::Sub,
            act::Canonical<typename T::CanonRatZero>,
            act::Ref<1>>>,
        met::Tag<"sub_sub_x_y_x">>;

template <TheoryTraitsC T>
using SubSubZeroYC =
    rewrite::Rule<
        mat::Shape<typename T::Sub,
                   mat::Shape<typename T::Sub,
                              mat::Exactly<typename T::CanonRatZero>,
                              mat::Var<0>>,
                   mat::Var<1>>,
        act::Normalize<exp::Build<typename T::Sub,
            act::Canonical<typename T::CanonRatZero>,
            exp::Build<typename T::Add, act::Ref<0>, act::Ref<1>>>>,
        met::Tag<"sub_sub_zero_y_c">>;

template <TheoryTraitsC T>
using SubLnLn =
    rewrite::Rule<
        mat::Shape<typename T::Sub,
                   mat::Shape<typename T::Ln, mat::Var<0>>,
                   mat::Shape<typename T::Ln, mat::Var<1>>>,
        act::Normalize<exp::Build<typename T::Ln,
            exp::Build<typename T::Mul, act::Ref<0>,
                exp::Build<typename T::Recip, act::Ref<1>>>>>,
        met::Tag<"sub_ln_ln">>;

// =====================================================================
// Add
// =====================================================================

template <TheoryTraitsC T>
using AddUndefPropagation =
    rewrite::Scoped<typename T::HasUndef,
        rewrite::Rule<
            mat::Shape<typename T::Add, mat::Var<0>, mat::Var<1>>,
            act::Return<act::Canonical<typename T::CanonUndef>>,
            met::Tag<"add_undef_propagation">>>;

template <TheoryTraitsC T>
using AddRatRat =
    rewrite::Rule<
        mat::Shape<typename T::Add, RatVar<0>, RatVar<1>>,
        act::Return<act::Compute<comp::RatAdd_<typename T::Rat>,
                                 act::Ref<0>, act::Ref<1>>>,
        met::Tag<"add_rat_rat">>;

template <TheoryTraitsC T>
using AddNegInfPosInf =
    rewrite::Rule<
        mat::Shape<typename T::Add,
                   mat::Exactly<typename T::CanonNegInf>,
                   mat::Exactly<typename T::CanonPosInf>>,
        act::Return<act::Canonical<typename T::CanonUndef>>,
        met::Tag<"add_neginf_posinf">>;

template <TheoryTraitsC T>
using AddPosInfX =
    rewrite::Rule<
        mat::Shape<typename T::Add,
                   mat::Exactly<typename T::CanonPosInf>, mat::Var<0>>,
        act::Return<act::Canonical<typename T::CanonPosInf>>,
        met::Tag<"add_posinf_x">>;

template <TheoryTraitsC T>
using AddNegInfX =
    rewrite::Rule<
        mat::Shape<typename T::Add,
                   mat::Exactly<typename T::CanonNegInf>, mat::Var<0>>,
        act::Return<act::Canonical<typename T::CanonNegInf>>,
        met::Tag<"add_neginf_x">>;

template <TheoryTraitsC T>
using AddIdentity =
    rewrite::Rule<
        mat::Shape<typename T::Add,
                   mat::Exactly<typename T::CanonRatZero>, mat::Var<0>>,
        act::Return<act::Ref<0>>,
        met::Tag<"add_identity">>;

template <TheoryTraitsC T>
using AddInverse =
    rewrite::Rule<
        mat::Shape<typename T::Add,
                   mat::Var<0>,
                   mat::Shape<typename T::Sub,
                              mat::Exactly<typename T::CanonRatZero>,
                              mat::Var<0>>>,
        act::Return<act::Canonical<typename T::CanonRatZero>>,
        met::Tag<"add_inverse">>;

template <TheoryTraitsC T>
using AddNegLeft =
    rewrite::Rule<
        mat::Shape<typename T::Add,
                   mat::Shape<typename T::Sub,
                              mat::Exactly<typename T::CanonRatZero>,
                              mat::Var<0>>,
                   mat::Var<1>>,
        act::Normalize<exp::Build<typename T::Sub, act::Ref<1>, act::Ref<0>>>,
        met::Tag<"add_neg_left">>;

template <TheoryTraitsC T>
using AddNegRight =
    rewrite::Rule<
        mat::Shape<typename T::Add,
                   mat::Var<0>,
                   mat::Shape<typename T::Sub,
                              mat::Exactly<typename T::CanonRatZero>,
                              mat::Var<1>>>,
        act::Normalize<exp::Build<typename T::Sub, act::Ref<0>, act::Ref<1>>>,
        met::Tag<"add_neg_right">>;

template <TheoryTraitsC T>
using AddLnLn =
    rewrite::Rule<
        mat::Shape<typename T::Add,
                   mat::Shape<typename T::Ln, mat::Var<0>>,
                   mat::Shape<typename T::Ln, mat::Var<1>>>,
        act::Normalize<exp::Build<typename T::Ln,
            exp::Build<typename T::Mul, act::Ref<0>, act::Ref<1>>>>,
        met::Tag<"add_ln_ln">>;

// =====================================================================
// Ln
// =====================================================================

template <TheoryTraitsC T>
using LnExp =
    rewrite::Rule<
        mat::Shape<typename T::Ln,
                   mat::Shape<typename T::Exp, mat::Var<0>>>,
        act::Return<act::Ref<0>>,
        met::Tag<"ln_exp">>;

template <TheoryTraitsC T>
using LnUndef =
    rewrite::Rule<
        mat::Shape<typename T::Ln, mat::Exactly<typename T::CanonUndef>>,
        act::Return<act::Canonical<typename T::CanonUndef>>,
        met::Tag<"ln_undef">>;

template <TheoryTraitsC T>
using LnNegInf =
    rewrite::Rule<
        mat::Shape<typename T::Ln, mat::Exactly<typename T::CanonNegInf>>,
        act::Return<act::Canonical<typename T::CanonUndef>>,
        met::Tag<"ln_neginf">>;

template <TheoryTraitsC T>
using LnPosInf =
    rewrite::Rule<
        mat::Shape<typename T::Ln, mat::Exactly<typename T::CanonPosInf>>,
        act::Return<act::Canonical<typename T::CanonPosInf>>,
        met::Tag<"ln_posinf">>;

template <TheoryTraitsC T>
using LnOne =
    rewrite::Rule<
        mat::Shape<typename T::Ln, mat::Exactly<typename T::CanonRatOne>>,
        act::Return<act::Canonical<typename T::CanonRatZero>>,
        met::Tag<"ln_one">>;

template <TheoryTraitsC T>
using LnZero =
    rewrite::Rule<
        mat::Shape<typename T::Ln, mat::Exactly<typename T::CanonRatZero>>,
        act::Return<act::Canonical<typename T::CanonNegInf>>,
        met::Tag<"ln_zero">>;

template <TheoryTraitsC T>
using LnRatNegative =
    rewrite::Rule<
        mat::Shape<typename T::Ln,
                   mat::Satisfies<0, pred::RatNegative>>,
        act::Return<act::Canonical<typename T::CanonUndef>>,
        met::Tag<"ln_rat_negative">>;

// =====================================================================
// Exp
// =====================================================================

template <TheoryTraitsC T>
using ExpLn =
    rewrite::Rule<
        mat::Shape<typename T::Exp,
                   mat::Shape<typename T::Ln, mat::Var<0>>>,
        act::Return<act::Ref<0>>,
        met::Tag<"exp_ln">>;

template <TheoryTraitsC T>
using ExpUndef =
    rewrite::Rule<
        mat::Shape<typename T::Exp, mat::Exactly<typename T::CanonUndef>>,
        act::Return<act::Canonical<typename T::CanonUndef>>,
        met::Tag<"exp_undef">>;

template <TheoryTraitsC T>
using ExpNegInf =
    rewrite::Rule<
        mat::Shape<typename T::Exp, mat::Exactly<typename T::CanonNegInf>>,
        act::Return<act::Canonical<typename T::CanonRatZero>>,
        met::Tag<"exp_neginf">>;

template <TheoryTraitsC T>
using ExpPosInf =
    rewrite::Rule<
        mat::Shape<typename T::Exp, mat::Exactly<typename T::CanonPosInf>>,
        act::Return<act::Canonical<typename T::CanonPosInf>>,
        met::Tag<"exp_posinf">>;

template <TheoryTraitsC T>
using ExpZero =
    rewrite::Rule<
        mat::Shape<typename T::Exp, mat::Exactly<typename T::CanonRatZero>>,
        act::Return<act::Canonical<typename T::CanonRatOne>>,
        met::Tag<"exp_zero">>;

// =====================================================================
// Recip
// =====================================================================

template <TheoryTraitsC T>
using RecipRecip =
    rewrite::Rule<
        mat::Shape<typename T::Recip,
                   mat::Shape<typename T::Recip, mat::Var<0>>>,
        act::Return<act::Ref<0>>,
        met::Tag<"recip_recip">>;

template <TheoryTraitsC T>
using RecipUndef =
    rewrite::Rule<
        mat::Shape<typename T::Recip, mat::Exactly<typename T::CanonUndef>>,
        act::Return<act::Canonical<typename T::CanonUndef>>,
        met::Tag<"recip_undef">>;

template <TheoryTraitsC T>
using RecipNegInf =
    rewrite::Rule<
        mat::Shape<typename T::Recip, mat::Exactly<typename T::CanonNegInf>>,
        act::Return<act::Canonical<typename T::CanonRatZero>>,
        met::Tag<"recip_neginf">>;

template <TheoryTraitsC T>
using RecipPosInf =
    rewrite::Rule<
        mat::Shape<typename T::Recip, mat::Exactly<typename T::CanonPosInf>>,
        act::Return<act::Canonical<typename T::CanonRatZero>>,
        met::Tag<"recip_posinf">>;

template <TheoryTraitsC T>
using RecipZero =
    rewrite::Rule<
        mat::Shape<typename T::Recip, mat::Exactly<typename T::CanonRatZero>>,
        act::Return<act::Canonical<typename T::CanonUndef>>,
        met::Tag<"recip_zero">>;

template <TheoryTraitsC T>
using RecipOne =
    rewrite::Rule<
        mat::Shape<typename T::Recip, mat::Exactly<typename T::CanonRatOne>>,
        act::Return<act::Canonical<typename T::CanonRatOne>>,
        met::Tag<"recip_one">>;

template <TheoryTraitsC T>
using RecipNegOne =
    rewrite::Rule<
        mat::Shape<typename T::Recip,
                   mat::Satisfies<0, pred::RatEqualsLit<-1>>>,
        act::Return<act::Ref<0>>,
        met::Tag<"recip_neg_one">>;

template <TheoryTraitsC T>
using RecipMul =
    rewrite::Rule<
        mat::Shape<typename T::Recip,
                   mat::Shape<typename T::Mul, mat::Var<0>, mat::Var<1>>>,
        act::Normalize<exp::Build<typename T::Mul,
            exp::Build<typename T::Recip, act::Ref<0>>,
            exp::Build<typename T::Recip, act::Ref<1>>>>,
        met::Tag<"recip_mul">>;

}  // namespace standard_rules

// ---------- Standard ProgramFor registry ----------
//
// EML and TT currently share the complete canonical elementary theory.
// Keeping the rule sequences here makes the per-basis theory files pure
// trait declarations; adding a basis with the same canonical vocabulary no
// longer requires copying six ProgramFor lists.

template <TheoryTraitsC T, class Op>
struct StandardProgramFor;

template <TheoryTraitsC T>
struct StandardProgramFor<T, typename T::Mul> {
    using type = rewrite::Seq<
        standard_rules::MulUndefPropagation<T>,
        standard_rules::MulNegInfNegInf<T>,
        standard_rules::MulNegInfPosInf<T>,
        standard_rules::MulPosInfPosInf<T>,
        standard_rules::MulNegInfZero<T>,
        standard_rules::MulPosInfZero<T>,
        standard_rules::MulNegInfRatNegative<T>,
        standard_rules::MulNegInfRatPositive<T>,
        standard_rules::MulPosInfRatNegative<T>,
        standard_rules::MulPosInfRatPositive<T>,
        standard_rules::MulNegInfX<T>,
        standard_rules::MulPosInfX<T>,
        standard_rules::MulRatRat<T>,
        standard_rules::MulIdentity<T>,
        standard_rules::MulAbsorber<T>,
        standard_rules::MulNegOneBridge<T>,
        standard_rules::MulInverseCancel<T>,
        rewrite::Terminal<typename T::Mul>
    >;
};

template <TheoryTraitsC T>
struct StandardProgramFor<T, typename T::Sub> {
    using type = rewrite::Seq<
        standard_rules::SubUndefPropagation<T>,
        standard_rules::SubRatRat<T>,
        standard_rules::SubNegInfNegInf<T>,
        standard_rules::SubPosInfPosInf<T>,
        standard_rules::SubSelf<T>,
        standard_rules::SubZeroSubZeroX<T>,
        standard_rules::SubXZero<T>,
        standard_rules::SubXNegInf<T>,
        standard_rules::SubXPosInf<T>,
        standard_rules::SubPosInfX<T>,
        standard_rules::SubNegInfX<T>,
        standard_rules::SubZeroLn<T>,
        standard_rules::SubXSubZeroY<T>,
        standard_rules::SubXSubXY<T>,
        standard_rules::SubSubXYSubXZ<T>,
        standard_rules::SubSubXYX<T>,
        standard_rules::SubSubZeroYC<T>,
        standard_rules::SubLnLn<T>,
        rewrite::Terminal<typename T::Sub>
    >;
};

template <TheoryTraitsC T>
struct StandardProgramFor<T, typename T::Add> {
    using type = rewrite::Seq<
        standard_rules::AddUndefPropagation<T>,
        standard_rules::AddRatRat<T>,
        standard_rules::AddNegInfPosInf<T>,
        standard_rules::AddPosInfX<T>,
        standard_rules::AddNegInfX<T>,
        standard_rules::AddIdentity<T>,
        standard_rules::AddInverse<T>,
        standard_rules::AddNegLeft<T>,
        standard_rules::AddNegRight<T>,
        standard_rules::AddLnLn<T>,
        rewrite::Terminal<typename T::Add>
    >;
};

template <TheoryTraitsC T>
struct StandardProgramFor<T, typename T::Ln> {
    using type = rewrite::Seq<
        standard_rules::LnExp<T>,
        standard_rules::LnUndef<T>,
        standard_rules::LnNegInf<T>,
        standard_rules::LnPosInf<T>,
        standard_rules::LnOne<T>,
        standard_rules::LnZero<T>,
        standard_rules::LnRatNegative<T>,
        rewrite::Terminal<typename T::Ln>
    >;
};

template <TheoryTraitsC T>
struct StandardProgramFor<T, typename T::Exp> {
    using type = rewrite::Seq<
        standard_rules::ExpLn<T>,
        standard_rules::ExpUndef<T>,
        standard_rules::ExpNegInf<T>,
        standard_rules::ExpPosInf<T>,
        standard_rules::ExpZero<T>,
        rewrite::Terminal<typename T::Exp>
    >;
};

template <TheoryTraitsC T>
struct StandardProgramFor<T, typename T::Recip> {
    using type = rewrite::Seq<
        standard_rules::RecipRecip<T>,
        standard_rules::RecipUndef<T>,
        standard_rules::RecipNegInf<T>,
        standard_rules::RecipPosInf<T>,
        standard_rules::RecipZero<T>,
        standard_rules::RecipOne<T>,
        standard_rules::RecipNegOne<T>,
        standard_rules::RecipMul<T>,
        rewrite::Terminal<typename T::Recip>
    >;
};

}  // namespace theory::common
