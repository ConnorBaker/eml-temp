#pragma once

// rewrite::  — Part VIII algebraic-law static_asserts.
//
// DESIGN §2548-2603 frames the Program AST as a free algebra:
//   * `Seq<...>` is a monoid under concatenation (identity = `Seq<>`,
//     associativity collapses under `NormalizeProgram`).
//   * `Scoped<D, ...>` is functorial in its inner Program. `AnyDomain`
//     is the identity functor; `NeverDomain` is the zero (drops the
//     scoped subtree entirely); composition folds into `Intersect`.
//
// The monoid and functor laws make refactorings — "move this rule to a
// shared universal fragment," "flatten this Seq," "collapse nested
// scopes" — obviously semantics-preserving. This file pins those laws
// as compile-time static_asserts so any regression in NormalizeProgram
// (or its helpers) fails at build time.

#include <type_traits>

#include "program.cuh"
#include "normalize.cuh"
#include "domain.cuh"
#include "match.cuh"
#include "action.cuh"
#include "expr.cuh"
#include "meta.cuh"

namespace rewrite::algebra_laws {

// ---------- Dummy program fragments ----------
//
// Self-contained Rule instances used only to spell out the laws.
// Structural identity (std::is_same_v) is the verification harness;
// semantic equivalence follows from NormalizeProgram's preservation
// properties.

namespace detail {

// Distinct Meta::Tag distinguishes these in std::is_same_v after
// Var renumbering (which collapses Var<1>/Var<2> to Var<0>).
using DummyRuleA = Rule<match::Var<0>, action::Return<expr::Ref<0>>, meta::Tag<"dummy_a">>;
using DummyRuleB = Rule<match::Var<0>, action::Return<expr::Ref<0>>, meta::Tag<"dummy_b">>;
using DummyRuleC = Rule<match::Var<0>, action::Return<expr::Ref<0>>, meta::Tag<"dummy_c">>;

struct DummyDom1 {
    using tag = DummyDom1;
    template <class Arity, class Kinds> static constexpr bool covers = true;
};
struct DummyDom2 {
    using tag = DummyDom2;
    template <class Arity, class Kinds> static constexpr bool covers = true;
};

}  // namespace detail

// ---------- Seq monoid laws ----------

// Left identity: Seq<>, Seq<A>  →  Seq<A>
static_assert(std::is_same_v<
    typename rewrite::detail::flatten_seq_t<Seq<Seq<>, detail::DummyRuleA>>,
    Seq<detail::DummyRuleA>>,
    "Seq monoid: left-identity law violated — Seq<>, R must flatten to R.");

// Right identity: Seq<A, Seq<>>  →  Seq<A>
static_assert(std::is_same_v<
    typename rewrite::detail::flatten_seq_t<Seq<detail::DummyRuleA, Seq<>>>,
    Seq<detail::DummyRuleA>>,
    "Seq monoid: right-identity law violated — R, Seq<> must flatten to R.");

// Associativity: Seq<Seq<A, B>, C>  →  Seq<A, B, C>  ←  Seq<A, Seq<B, C>>
static_assert(std::is_same_v<
    typename rewrite::detail::flatten_seq_t<
        Seq<Seq<detail::DummyRuleA, detail::DummyRuleB>, detail::DummyRuleC>>,
    Seq<detail::DummyRuleA, detail::DummyRuleB, detail::DummyRuleC>>,
    "Seq monoid: left-associated (Seq<Seq<A,B>, C>) fails to flatten.");

static_assert(std::is_same_v<
    typename rewrite::detail::flatten_seq_t<
        Seq<detail::DummyRuleA, Seq<detail::DummyRuleB, detail::DummyRuleC>>>,
    Seq<detail::DummyRuleA, detail::DummyRuleB, detail::DummyRuleC>>,
    "Seq monoid: right-associated (Seq<A, Seq<B,C>>) fails to flatten.");

static_assert(std::is_same_v<
    typename rewrite::detail::flatten_seq_t<
        Seq<Seq<detail::DummyRuleA, detail::DummyRuleB>, detail::DummyRuleC>>,
    typename rewrite::detail::flatten_seq_t<
        Seq<detail::DummyRuleA, Seq<detail::DummyRuleB, detail::DummyRuleC>>>>,
    "Seq monoid: associativity — left and right groupings must flatten "
    "to the same form under NormalizeProgram.");

// ---------- Scoped functor laws ----------

// Identity functor: Scoped<AnyDomain, P> normalizes to P.
static_assert(std::is_same_v<
    NormalizeProgram_t<Scoped<rewrite::domain::AnyDomain, detail::DummyRuleA>>,
    NormalizeProgram_t<detail::DummyRuleA>>,
    "Scoped functor: AnyDomain is the identity functor — "
    "Scoped<AnyDomain, P> must normalize to P.");

// Zero: Scoped<NeverDomain, P> normalizes to Seq<> (empty program).
static_assert(std::is_same_v<
    NormalizeProgram_t<Scoped<rewrite::domain::NeverDomain, detail::DummyRuleA>>,
    Seq<>>,
    "Scoped functor: NeverDomain must drop the scoped subtree to Seq<>.");

// Composition: Scoped<D1, Scoped<D2, P>>  ≡  Scoped<Intersect<D1, D2>, P>
// under NormalizeProgram. For D1 = D2 = AnyDomain, both collapse to P.
static_assert(std::is_same_v<
    NormalizeProgram_t<
        Scoped<rewrite::domain::AnyDomain,
               Scoped<rewrite::domain::AnyDomain, detail::DummyRuleA>>>,
    NormalizeProgram_t<detail::DummyRuleA>>,
    "Scoped functor: AnyDomain ∘ AnyDomain must collapse to identity.");

static_assert(std::is_same_v<
    NormalizeProgram_t<
        Scoped<detail::DummyDom1,
               Scoped<detail::DummyDom2, detail::DummyRuleA>>>,
    NormalizeProgram_t<
        Scoped<rewrite::domain::Intersect_t<
                   detail::DummyDom1, detail::DummyDom2>,
               detail::DummyRuleA>>>,
    "Scoped functor: nested scopes must fold into Intersect<D1, D2>.");

// Zero-absorbs-composition: Scoped<D1, Scoped<NeverDomain, P>> folds
// into Scoped<Intersect<D1, NeverDomain>, P> = Scoped<NeverDomain, P>,
// which drops to Seq<>. The zero propagates outward under the
// intersection.
static_assert(std::is_same_v<
    NormalizeProgram_t<
        Scoped<detail::DummyDom1,
               Scoped<rewrite::domain::NeverDomain, detail::DummyRuleA>>>,
    Seq<>>,
    "Scoped functor: NeverDomain absorbs via Intersect — an outer scope "
    "over an empty inner must drop the whole subtree to Seq<>.");

// ---------- Mixed Seq + Scoped interaction ----------

// Seq<Scoped<D, R>, Seq<>> normalizes to Seq<Scoped<D, R_normalized>>.
// The trailing empty Seq flattens away (Seq monoid right-identity),
// leaving a single-element Seq whose sole entry is the Scoped rule.
// This is the case that catches normalization composition bugs:
// flatten must run after Scoped-descent for Seq-within-Seq cases.
static_assert(std::is_same_v<
    NormalizeProgram_t<
        Seq<Scoped<detail::DummyDom1, detail::DummyRuleA>, Seq<>>>,
    Seq<Scoped<detail::DummyDom1, detail::DummyRuleA>>>,
    "Mixed Seq+Scoped: outer-Seq flattening must preserve the Scoped "
    "wrapper around the rule while dropping the trailing empty Seq.");

// Seq<Scoped<AnyDomain, R>, S> normalizes to Seq<R_normalized, S_normalized>
// — the AnyDomain unwraps, the flatten produces a flat Seq.
static_assert(std::is_same_v<
    NormalizeProgram_t<
        Seq<Scoped<rewrite::domain::AnyDomain, detail::DummyRuleA>,
            detail::DummyRuleB>>,
    Seq<detail::DummyRuleA, detail::DummyRuleB>>,
    "Mixed Seq+Scoped: AnyDomain drops its wrapper; outer Seq remains "
    "flat with both rules.");

// Seq<Scoped<NeverDomain, R>, S> normalizes to Seq<S_normalized> —
// the NeverDomain drops its subtree to Seq<>, which flattens away,
// leaving just the surviving sibling.
static_assert(std::is_same_v<
    NormalizeProgram_t<
        Seq<Scoped<rewrite::domain::NeverDomain, detail::DummyRuleA>,
            detail::DummyRuleB>>,
    Seq<detail::DummyRuleB>>,
    "Mixed Seq+Scoped: NeverDomain drops its subtree to Seq<>; the "
    "outer Seq flattens the empty sibling away.");

}  // namespace rewrite::algebra_laws
