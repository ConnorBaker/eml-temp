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
#include "seeds.cuh"
#include "domains.cuh"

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

namespace mat = rewrite::match;
namespace act = rewrite::action;
namespace exp = rewrite::expr;
namespace met = rewrite::meta;
namespace comp = rewrite::computes;

// Universal rule: any finite or Undef-containing binary node with Undef
// child propagates Undef. Added as a Scoped prefix to each binary op.
using UndefPropagationRule =
    rewrite::Scoped<theory::eml::domain::HasUndef,
        rewrite::Rule<mat::Shape<Mul, mat::Var<0>, mat::Var<1>>,
                      act::Return<act::Canonical<CanonUndef>>,
                      met::Tag<"undef_propagation">>>;

// Mul
template <>
struct EmlTheory::ProgramFor<Mul> {
    using type = rewrite::Seq<
        UndefPropagationRule,
        // constant eval over (Rat, Rat)
        rewrite::Rule<mat::Shape<Mul, mat::Var<0>, mat::Var<1>>,
                      act::Return<act::Compute<comp::RatMul, act::Ref<0>, act::Ref<1>>>,
                      met::Tag<"mul_rat_rat">>,
        // identity Mul(1, x) -> x (canonical child order puts Rat first)
        rewrite::Rule<mat::Shape<Mul, mat::Exactly<CanonRatOne>, mat::Var<0>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"mul_identity">>,
        // absorber Mul(0, x) -> 0, finite domain
        rewrite::Scoped<theory::eml::domain::FiniteDomain,
            rewrite::Rule<mat::Shape<Mul, mat::Exactly<CanonRatZero>, mat::Var<0>>,
                          act::Return<act::Canonical<CanonRatZero>>,
                          met::Tag<"mul_absorber">>>,
        // negation bridge Mul(-1, x) -> Sub(0, x)
        rewrite::Scoped<theory::eml::domain::FiniteDomain,
            rewrite::Rule<mat::Shape<Mul, mat::RatLit<Rat, -1>, mat::Var<0>>,
                          act::Normalize<act::Build<Sub,
                                                    act::Canonical<CanonRatZero>,
                                                    act::Ref<0>>>,
                          met::Tag<"mul_neg_one_bridge">>>,
        // inverse cancel Mul(x, Recip(x)) -> 1, finite domain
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
        UndefPropagationRule,
        // constant eval
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Var<1>>,
                      act::Return<act::Compute<comp::RatSub, act::Ref<0>, act::Ref<1>>>,
                      met::Tag<"sub_rat_rat">>,
        // self-subtract -> 0
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Var<0>>,
                      act::Return<act::Canonical<CanonRatZero>>,
                      met::Tag<"sub_self">>,
        // identity Sub(x, 0) -> x
        rewrite::Rule<mat::Shape<Sub, mat::Var<0>, mat::Exactly<CanonRatZero>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"sub_x_zero">>,
        // homomorphism Sub(Ln a, Ln b) -> Ln(Mul a (Recip b))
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
        UndefPropagationRule,
        rewrite::Rule<mat::Shape<Add, mat::Var<0>, mat::Var<1>>,
                      act::Return<act::Compute<comp::RatAdd, act::Ref<0>, act::Ref<1>>>,
                      met::Tag<"add_rat_rat">>,
        rewrite::Rule<mat::Shape<Add, mat::Exactly<CanonRatZero>, mat::Var<0>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"add_identity">>,
        // homomorphism Add(Ln a, Ln b) -> Ln(Mul a b)
        rewrite::Rule<mat::Shape<Add,
                                 mat::Shape<Ln, mat::Var<0>>,
                                 mat::Shape<Ln, mat::Var<1>>>,
                      act::Normalize<exp::Build<Ln,
                          exp::Build<Mul, act::Ref<0>, act::Ref<1>>>>,
                      met::Tag<"add_ln_ln">>,
        // self-add -> double
        rewrite::Rule<mat::Shape<Add, mat::Var<0>, mat::Var<0>>,
                      act::Normalize<exp::Build<Mul,
                          act::Canonical<CanonRatOne>, act::Ref<0>>>,
                      met::Tag<"add_self">>,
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
        rewrite::Terminal<Exp>
    >;
};

// Recip
template <>
struct EmlTheory::ProgramFor<Recip> {
    using type = rewrite::Seq<
        // Recip(Recip(x)) -> x
        rewrite::Rule<mat::Shape<Recip, mat::Shape<Recip, mat::Var<0>>>,
                      act::Return<act::Ref<0>>,
                      met::Tag<"recip_recip">>,
        // distribution Recip(Mul(a, b)) -> Mul(Recip a)(Recip b)
        rewrite::Rule<mat::Shape<Recip, mat::Shape<Mul, mat::Var<0>, mat::Var<1>>>,
                      act::Normalize<exp::Build<Mul,
                          exp::Build<Recip, act::Ref<0>>,
                          exp::Build<Recip, act::Ref<1>>>>,
                      met::Tag<"recip_mul">>,
        rewrite::Terminal<Recip>
    >;
};

}  // namespace theory::eml
