#pragma once

// theory::eml::EmlTheory  — basis declarations: signature, encoding, and
// `ProgramFor<Op>` for each operator.
//
// Rules use the rewrite library's DSL. Their runtime lowering is provided
// by the backend's `RuntimeDispatch` delegates; this file provides the
// declarative AST that audits, shape extraction, and static interpreters
// consume.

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
#include "seeds.cuh"
#include "domains.cuh"
#include "compute_properties.cuh"  // OverflowPolicy + theory_properties_of specializations

namespace rewrite::plan {
// Recip has the `recip_recip: Recip(Recip(x)) -> x` unwrap rule.
// Plans whose stages produce pre-built Recip nodes would trigger
// this rule and lose a level. The metaprogram emits Identity
// BuildOp for such stages so no pre-built Recip node is created.
template <> struct has_unwrap_rule<syntax::eml::Recip> : std::true_type {};

// Ln has `ln_exp: Ln(Exp(x)) -> x`; Exp has `exp_ln: Exp(Ln(x)) -> x`.
// These unwrap when the INNER op matches — pre-building Ln(Exp(x)) is
// fine in general since the pre-built node's child decides. Only
// recip_recip is problematic at the outer-Op-equals-BuildOp level.
// Leave Ln/Exp with default (false) — they're safe to pre-build.
}  // namespace rewrite::plan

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

    template <class Op> struct ProgramFor;
};

// ---------- ProgramFor specializations ----------

namespace mat  = rewrite::match;
namespace act  = rewrite::action;
namespace exp  = rewrite::expr;
namespace met  = rewrite::meta;
namespace comp = rewrite::computes;
namespace pred = rewrite::predicates;

// Helper: binds slot N and runtime-checks IsRat. Used on Compute operands
// whose primitive declares `input_kinds = tuple<Rat, ...>`.
template <int N>
using RatVar = mat::Satisfies<N, pred::IsRat>;

// Universal rule: any binary node with an Undef child propagates Undef.
// Scoped<HasUndef> gates compile-time applicability to kind combinations
// where at least one child kind is Undef — so the rule's PTX is only
// emitted for those instantiations.
//
// One rule per binary op (Mul / Sub / Add) with a distinct Meta::name
// so the tracing build can attribute firings to the right op. Each is
// prefixed to its ProgramFor Seq below.
using MulUndefPropagation =
    rewrite::Scoped<theory::eml::domain::HasUndef,
        rewrite::Rule<mat::Shape<Mul, mat::Var<0>, mat::Var<1>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"mul_undef_propagation">>>;

using SubUndefPropagation =
    rewrite::Scoped<theory::eml::domain::HasUndef,
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Var<1>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"sub_undef_propagation">>>;

using AddUndefPropagation =
    rewrite::Scoped<theory::eml::domain::HasUndef,
        rewrite::Rule<mat::Shape<Add, mat::Var<0>, mat::Var<1>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"add_undef_propagation">>>;

// Mul
//
// Infinity rules fire after UndefPropagation and before the
// finite-domain-scoped rules. Under semantic kind-priority canon
// (commit 3e7f909), commutative Mul puts infinity kinds first, so
// patterns match "Exactly<CanonInf>" at pos 0 only. The zero-Inf
// rules precede the RatNegative/RatPositive sign rules, which
// precede the Var<0> fallback for non-Rat compounds.
template <>
struct EmlTheory::ProgramFor<Mul> {
    using type = rewrite::Seq<
        MulUndefPropagation,
        // Inf × Inf: same sign → PosInf, different → NegInf.
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonNegInf>,
                                 mat::Exactly<CanonNegInf>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"mul_neginf_neginf">>,
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonNegInf>,
                                 mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"mul_neginf_posinf">>,
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonPosInf>,
                                 mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"mul_posinf_posinf">>,
        // Inf × 0 → Undef (indeterminate form).
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonNegInf>,
                                 mat::Exactly<CanonRatZero>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"mul_neginf_zero">>,
        rewrite::Rule<mat::Shape<Mul,
                                 mat::Exactly<CanonPosInf>,
                                 mat::Exactly<CanonRatZero>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"mul_posinf_zero">>,
        // Inf × Rat with known sign — Rat negative flips Inf's sign.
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
        // Inf × anything-else (Var/compound, assumed positive per EML
        // convention). Follows the hand-coded MulCase behavior: non-Rat
        // non-Inf operands treated as positive for sign propagation.
        rewrite::Rule<mat::Shape<Mul, mat::Exactly<CanonNegInf>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"mul_neginf_x">>,
        rewrite::Rule<mat::Shape<Mul, mat::Exactly<CanonPosInf>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"mul_posinf_x">>,
        rewrite::Rule<mat::Shape<Mul, RatVar<0>, RatVar<1>>,
                      act::Return<act::Compute<comp::RatMul, act::Ref<0>, act::Ref<1>>>,
                      met::Tag<"mul_rat_rat">>,
        rewrite::Rule<mat::Shape<Mul, mat::Exactly<CanonRatOne>, mat::Var<0>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"mul_identity">>,
        rewrite::Scoped<theory::eml::domain::FiniteDomain,
            rewrite::Rule<mat::Shape<Mul, mat::Exactly<CanonRatZero>, mat::Var<0>>,
                          act::Return<act::Canonical<CanonRatZero>>,
                          met::Tag<"mul_absorber">>>,
        rewrite::Scoped<theory::eml::domain::FiniteDomain,
            rewrite::Rule<mat::Shape<Mul, mat::RatLit<Rat, -1>, mat::Var<0>>,
                          act::Normalize<act::Build<Sub,
                                                    act::Canonical<CanonRatZero>,
                                                    act::Ref<0>>>,
                          met::Tag<"mul_neg_one_bridge">>>,
        rewrite::Scoped<theory::eml::domain::FiniteDomain,
            rewrite::Rule<mat::Shape<Mul, mat::Var<0>,
                                     mat::Shape<Recip, mat::Var<0>>>,
                          act::Return<act::Canonical<CanonRatOne>>,
                          met::Tag<"mul_inverse_cancel">>>,
        rewrite::Terminal<Mul>
    >;
};

// Sub
template <>
struct EmlTheory::ProgramFor<Sub> {
    using type = rewrite::Seq<
        SubUndefPropagation,
        rewrite::Rule<mat::Shape<Sub, RatVar<0>, RatVar<1>>,
                      act::Return<act::Compute<comp::RatSub, act::Ref<0>, act::Ref<1>>>,
                      met::Tag<"sub_rat_rat">>,
        // Infinity-arithmetic cases must precede sub_self (since
        // Sub(PosInf, PosInf) matches both sub_self and sub_posinf_posinf
        // — we want the latter's Undef result per extended-real rules).
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Exactly<CanonNegInf>,
                                 mat::Exactly<CanonNegInf>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"sub_neginf_neginf">>,
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Exactly<CanonPosInf>,
                                 mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"sub_posinf_posinf">>,
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"sub_self">>,
        // Double-negation: Sub(0, Sub(0, x)) -> x. 1-step shortcut for
        // the 2-step path sub_x_sub_zero_y + add_identity. Placed
        // before sub_x_sub_zero_y (which would match first otherwise).
        // Required by strict NegationEncodingConsistent audit.
        rewrite::Rule<mat::Shape<Sub,
                                 mat::Exactly<CanonRatZero>,
                                 mat::Shape<Sub,
                                            mat::Exactly<CanonRatZero>,
                                            mat::Var<0>>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"sub_zero_sub_zero_x">>,
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Exactly<CanonRatZero>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"sub_x_zero">>,
        // Sub(x, -inf) = +inf for x != -inf (sub_neginf_neginf fires above).
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Exactly<CanonNegInf>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"sub_x_neginf">>,
        // Sub(x, +inf) = -inf for x != +inf (sub_posinf_posinf fires above).
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"sub_x_posinf">>,
        // Sub(+inf, x) = +inf for x finite — placed AFTER sub_x_neginf
        // so Sub(+inf, -inf) is correctly +inf (caught by sub_x_neginf
        // with Var<0>=+inf, returning +inf).
        rewrite::Rule<mat::Shape<Sub, mat::Exactly<CanonPosInf>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"sub_posinf_x">>,
        // Sub(-inf, x) = -inf for x finite.
        rewrite::Rule<mat::Shape<Sub, mat::Exactly<CanonNegInf>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"sub_neginf_x">>,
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

// Add
template <>
struct EmlTheory::ProgramFor<Add> {
    using type = rewrite::Seq<
        AddUndefPropagation,
        rewrite::Rule<mat::Shape<Add, RatVar<0>, RatVar<1>>,
                      act::Return<act::Compute<comp::RatAdd, act::Ref<0>, act::Ref<1>>>,
                      met::Tag<"add_rat_rat">>,
        // Infinity-arithmetic cases. Commutative canon puts NegInf
        // (idx 3) before PosInf (idx 4) before any finite-kind node
        // (idx 5+), so the patterns below align with the canonical
        // ordering.
        //
        // add_posinf_neginf must precede add_posinf_x / add_neginf_x
        // so (NegInf, PosInf) → Undef (not PosInf via add_posinf_x).
        rewrite::Rule<mat::Shape<Add,
                                 mat::Exactly<CanonNegInf>,
                                 mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"add_neginf_posinf">>,
        rewrite::Rule<mat::Shape<Add, mat::Exactly<CanonPosInf>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"add_posinf_x">>,
        rewrite::Rule<mat::Shape<Add, mat::Exactly<CanonNegInf>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"add_neginf_x">>,
        rewrite::Rule<mat::Shape<Add, mat::Exactly<CanonRatZero>, mat::Var<0>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"add_identity">>,
        // Inverse law: Add(x, Sub(0, x)) -> 0. 1-step shortcut for the
        // 2-step path add_neg_right + sub_self. Non-linear match: both
        // Var<0>s must bind to the same Expr. Placed before
        // add_neg_right (which would match and return Sub(x, x) via
        // Normalize). Required by strict NegationEncodingConsistent
        // audit.
        rewrite::Rule<mat::Shape<Add,
                                 mat::Var<0>,
                                 mat::Shape<Sub,
                                            mat::Exactly<CanonRatZero>,
                                            mat::Var<0>>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"add_inverse">>,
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
        // add_self removed (#59) — the rule as previously written was
        // incorrect: Add(x, x) normalized to Mul(1, x) which reduces
        // via mul_identity to x, rather than the mathematically
        // correct 2x. The hand-coded AddCase produced Mul(Rat 2, x)
        // via intern_rat(2), which stays un-simplified (correct
        // canonical form). Porting that to a framework rule needs
        // either (a) a new Canonical<CanonRatTwo> seed or (b) a
        // RatLit<N> action type. Neither is motivated by current
        // hit-count needs; Add(x, x) falls through to Terminal
        // (generic intern — stays as Add(x, x)), which is
        // semantically safe. See #59 for the investigation.
        rewrite::Terminal<Add>
    >;
};

// Ln
template <>
struct EmlTheory::ProgramFor<Ln> {
    using type = rewrite::Seq<
        rewrite::Rule<mat::Shape<Ln, mat::Shape<Exp, mat::Var<0>>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"ln_exp">>,
        rewrite::Rule<mat::Shape<Ln, mat::Exactly<CanonUndef>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"ln_undef">>,
        rewrite::Rule<mat::Shape<Ln, mat::Exactly<CanonNegInf>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"ln_neginf">>,
        rewrite::Rule<mat::Shape<Ln, mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"ln_posinf">>,
        rewrite::Rule<mat::Shape<Ln, mat::Exactly<CanonRatOne>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"ln_one">>,
        rewrite::Rule<mat::Shape<Ln, mat::Exactly<CanonRatZero>>,
                      act::Return<act::Canonical<CanonNegInf>>,
                      met::Tag<"ln_zero">>,
        rewrite::Rule<mat::Shape<Ln, mat::Satisfies<0, pred::RatNegative>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"ln_rat_negative">>,
        rewrite::Terminal<Ln>
    >;
};

// Exp
template <>
struct EmlTheory::ProgramFor<Exp> {
    using type = rewrite::Seq<
        rewrite::Rule<mat::Shape<Exp, mat::Shape<Ln, mat::Var<0>>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"exp_ln">>,
        rewrite::Rule<mat::Shape<Exp, mat::Exactly<CanonUndef>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"exp_undef">>,
        rewrite::Rule<mat::Shape<Exp, mat::Exactly<CanonNegInf>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"exp_neginf">>,
        rewrite::Rule<mat::Shape<Exp, mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonPosInf>>,
                      met::Tag<"exp_posinf">>,
        rewrite::Rule<mat::Shape<Exp, mat::Exactly<CanonRatZero>>,
                      act::Return<act::Canonical<CanonRatOne>>,
                      met::Tag<"exp_zero">>,
        rewrite::Terminal<Exp>
    >;
};

// Recip
template <>
struct EmlTheory::ProgramFor<Recip> {
    using type = rewrite::Seq<
        rewrite::Rule<mat::Shape<Recip, mat::Shape<Recip, mat::Var<0>>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"recip_recip">>,
        rewrite::Rule<mat::Shape<Recip, mat::Exactly<CanonUndef>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"recip_undef">>,
        rewrite::Rule<mat::Shape<Recip, mat::Exactly<CanonNegInf>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"recip_neginf">>,
        rewrite::Rule<mat::Shape<Recip, mat::Exactly<CanonPosInf>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"recip_posinf">>,
        rewrite::Rule<mat::Shape<Recip, mat::Exactly<CanonRatZero>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"recip_zero">>,
        rewrite::Rule<mat::Shape<Recip, mat::Exactly<CanonRatOne>>,
                      act::Return<act::Canonical<CanonRatOne>>,
                      met::Tag<"recip_one">>,
        rewrite::Rule<mat::Shape<Recip, mat::Satisfies<0, pred::RatEqualsLit<-1>>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"recip_neg_one">>,
        rewrite::Rule<mat::Shape<Recip, mat::Shape<Mul, mat::Var<0>, mat::Var<1>>>,
                      act::Normalize<exp::Build<Mul,
                          exp::Build<Recip, act::Ref<0>>,
                          exp::Build<Recip, act::Ref<1>>>>,
                      met::Tag<"recip_mul">>,
        rewrite::Terminal<Recip>
    >;
};

}  // namespace theory::eml
