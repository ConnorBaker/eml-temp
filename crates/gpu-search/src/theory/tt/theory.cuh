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
// Mirrors EML's Mul program through shared theory-neutral templates.
template <>
struct TtTheory::ProgramFor<Mul> {
    using type = rewrite::Seq<
        sr::MulUndefPropagation<TtTheory>,
        sr::MulNegInfNegInf<TtTheory>,
        sr::MulNegInfPosInf<TtTheory>,
        sr::MulPosInfPosInf<TtTheory>,
        sr::MulNegInfZero<TtTheory>,
        sr::MulPosInfZero<TtTheory>,
        sr::MulNegInfRatNegative<TtTheory>,
        sr::MulNegInfRatPositive<TtTheory>,
        sr::MulPosInfRatNegative<TtTheory>,
        sr::MulPosInfRatPositive<TtTheory>,
        sr::MulNegInfX<TtTheory>,
        sr::MulPosInfX<TtTheory>,
        sr::MulRatRat<TtTheory>,
        sr::MulIdentity<TtTheory>,
        sr::MulAbsorber<TtTheory>,
        sr::MulNegOneBridge<TtTheory>,
        sr::MulInverseCancel<TtTheory>,
        rewrite::Terminal<Mul>
    >;
};

// ---------- Sub ----------
// Mirrors EML's Sub program through shared theory-neutral templates.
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
        sr::SubZeroLn<TtTheory>,
        sr::SubXSubZeroY<TtTheory>,
        sr::SubXSubXY<TtTheory>,
        sr::SubSubXYSubXZ<TtTheory>,
        sr::SubSubXYX<TtTheory>,
        sr::SubSubZeroYC<TtTheory>,
        sr::SubLnLn<TtTheory>,
        rewrite::Terminal<Sub>
    >;
};

// ---------- Add ----------
// Mirrors EML's Add program through shared theory-neutral templates.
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
        sr::AddNegLeft<TtTheory>,
        sr::AddNegRight<TtTheory>,
        sr::AddLnLn<TtTheory>,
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
// Mirrors EML's Recip program.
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
        sr::RecipMul<TtTheory>,
        rewrite::Terminal<Recip>
    >;
};

}  // namespace theory::tt
