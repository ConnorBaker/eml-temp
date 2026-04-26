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
// Rules are drawn from `theory::common::standard_rules`, parameterized
// on `TtTheory` via its member `TheoryTraits` types. TT inherits shared
// flat rules verbatim and adds the CallTree-shape homomorphism /
// distribution rules once the TT backend's supported-shape registry is
// visible.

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
#include "../common/standard_rules.cuh"
#include "seeds.cuh"
#include "domains.cuh"
#include "compute_properties.cuh"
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

    // TheoryTraitsC members consumed by theory::common::standard_rules.
    using Mul   = syntax::tt::Mul;
    using Sub   = syntax::tt::Sub;
    using Add   = syntax::tt::Add;
    using Ln    = syntax::tt::Ln;
    using Exp   = syntax::tt::Exp;
    using Recip = syntax::tt::Recip;
    using Rat   = syntax::tt::Rat;

    using CanonUndef   = theory::tt::CanonUndef;
    using CanonRatZero = theory::tt::CanonRatZero;
    using CanonRatOne  = theory::tt::CanonRatOne;
    using CanonNegInf  = theory::tt::CanonNegInf;
    using CanonPosInf  = theory::tt::CanonPosInf;

    using HasUndef     = theory::tt::domain::HasUndef;
    using FiniteDomain = theory::tt::domain::FiniteDomain;

    template <class Op> struct ProgramFor;
};

static_assert(theory::common::TheoryTraitsC<TtTheory>,
              "TtTheory must satisfy theory::common::TheoryTraitsC.");

namespace sr = theory::common::standard_rules;
namespace mat = rewrite::match;
namespace act = rewrite::action;
namespace exp = rewrite::expr;
namespace met = rewrite::meta;

// ---------- Mul ----------
// Subset of EML's Mul program — no sign-propagation rules for
// Inf × signed-rat, no `mul_neg_one_bridge`.
template <>
struct TtTheory::ProgramFor<Mul> {
    using type = rewrite::Seq<
        sr::MulUndefPropagation<TtTheory>,
        sr::MulNegInfNegInf<TtTheory>,
        sr::MulNegInfPosInf<TtTheory>,
        sr::MulPosInfPosInf<TtTheory>,
        sr::MulNegInfZero<TtTheory>,
        sr::MulPosInfZero<TtTheory>,
        sr::MulNegInfX<TtTheory>,
        sr::MulPosInfX<TtTheory>,
        sr::MulRatRat<TtTheory>,
        sr::MulIdentity<TtTheory>,
        sr::MulAbsorber<TtTheory>,
        sr::MulInverseCancel<TtTheory>,
        rewrite::Terminal<Mul>
    >;
};

// ---------- Sub ----------
// Subset of EML's Sub program — no sub_zero_ln or nested-Sub
// rearrangements yet. Retains flat identities, the double-negation
// (sub_zero_sub_zero_x) required by NegationEncodingConsistent, and the
// CallTree-shape sub_ln_ln homomorphism.
template <>
struct TtTheory::ProgramFor<Sub> {
    using type = rewrite::Seq<
        sr::SubUndefPropagation<TtTheory>,
        sr::SubRatRat<TtTheory>,
        sr::SubNegInfNegInf<TtTheory>,
        sr::SubPosInfPosInf<TtTheory>,
        sr::SubSelf<TtTheory>,
        sr::SubZeroSubZeroX<TtTheory>,
        sr::SubXZero<TtTheory>,
        sr::SubXNegInf<TtTheory>,
        sr::SubXPosInf<TtTheory>,
        sr::SubPosInfX<TtTheory>,
        sr::SubNegInfX<TtTheory>,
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
// Subset of EML's Add program — no add_neg_left/right yet. Includes
// the CallTree-shape add_ln_ln homomorphism.
template <>
struct TtTheory::ProgramFor<Add> {
    using type = rewrite::Seq<
        sr::AddUndefPropagation<TtTheory>,
        sr::AddRatRat<TtTheory>,
        sr::AddNegInfPosInf<TtTheory>,
        sr::AddPosInfX<TtTheory>,
        sr::AddNegInfX<TtTheory>,
        sr::AddIdentity<TtTheory>,
        sr::AddInverse<TtTheory>,
        rewrite::Rule<mat::Shape<Add,
                                 mat::Shape<Ln, mat::Var<0>>,
                                 mat::Shape<Ln, mat::Var<1>>>,
                      act::Normalize<exp::Build<Ln,
                          exp::Build<Mul, act::Ref<0>, act::Ref<1>>>>,
                      met::Tag<"add_ln_ln">>,
        rewrite::Terminal<Add>
    >;
};

// ---------- Ln / Exp ----------
// Identical to EML's programs.
template <>
struct TtTheory::ProgramFor<Ln> {
    using type = rewrite::Seq<
        sr::LnExp<TtTheory>,
        sr::LnUndef<TtTheory>,
        sr::LnNegInf<TtTheory>,
        sr::LnPosInf<TtTheory>,
        sr::LnOne<TtTheory>,
        sr::LnZero<TtTheory>,
        sr::LnRatNegative<TtTheory>,
        rewrite::Terminal<Ln>
    >;
};

template <>
struct TtTheory::ProgramFor<Exp> {
    using type = rewrite::Seq<
        sr::ExpLn<TtTheory>,
        sr::ExpUndef<TtTheory>,
        sr::ExpNegInf<TtTheory>,
        sr::ExpPosInf<TtTheory>,
        sr::ExpZero<TtTheory>,
        rewrite::Terminal<Exp>
    >;
};

// ---------- Recip ----------
// Subset of EML's Recip program plus the CallTree-shape recip_mul
// Distribution<Recip, Mul> rule.
template <>
struct TtTheory::ProgramFor<Recip> {
    using type = rewrite::Seq<
        sr::RecipRecip<TtTheory>,
        sr::RecipUndef<TtTheory>,
        sr::RecipNegInf<TtTheory>,
        sr::RecipPosInf<TtTheory>,
        sr::RecipZero<TtTheory>,
        sr::RecipOne<TtTheory>,
        sr::RecipNegOne<TtTheory>,
        rewrite::Rule<mat::Shape<Recip, mat::Shape<Mul, mat::Var<0>, mat::Var<1>>>,
                      act::Normalize<exp::Build<Mul,
                          exp::Build<Recip, act::Ref<0>>,
                          exp::Build<Recip, act::Ref<1>>>>,
                      met::Tag<"recip_mul">>,
        rewrite::Terminal<Recip>
    >;
};

}  // namespace theory::tt
