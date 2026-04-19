#pragma once

// rewrite::  — Scope extraction from Programs + ShapeOrigin collection.
//
// DESIGN §836-881 specifies `ScopeOf_t<Program, Rule>` as a first-class
// library primitive: walk from the Program root to the given Rule leaf,
// threading an `AccumulatedScope` through `Scoped<D, Inner>` by
// `Intersect`ing, passing through `Guarded`/`Seq`, returning
// `NeverDomain` if the rule isn't reached. Used by NoConflictingRules
// (scope overlap test), CommutativeMonoid / AbelianGroup (scope
// reporting), and the ShapeOrigin collector below.
//
// `CollectShapeOrigins_t<Theory, Sig>` pairs every `ShapeOf_t<Action>`
// with the originating (Op, Rule) so `BackendCoversTheory` can surface
// the exact rule that needed an uncovered shape.

#include <tuple>
#include <type_traits>

#include "program.cuh"
#include "shape.cuh"
#include "domain.cuh"
#include "normalize.cuh"

namespace rewrite {

// ---------- ScopeOf_t<Program, Target> ----------
//
// `Target` is a Rule / Terminal instance that appears somewhere in
// `Program`. Returns the intersection of every `Scoped<D, ...>` on the
// path from Program's root to Target; `NeverDomain` if Target is not
// found. `Acc` threads the accumulated scope through recursion;
// defaults to AnyDomain at the top level.

namespace detail {

template <class Program, class Target, class Acc>
struct scope_of;

// Leaf match: the program IS the target. Accumulated scope is the answer.
template <class Target, class Acc>
struct scope_of<Target, Target, Acc> {
    using type = Acc;
};

// Scoped<D, Inner>: intersect D into the accumulator before recursing.
template <class D, class Inner, class Target, class Acc>
struct scope_of<Scoped<D, Inner>, Target, Acc> {
    using new_acc = rewrite::domain::Intersect_t<Acc, D>;
    using type = typename scope_of<Inner, Target, new_acc>::type;
};

// Guarded<G, Inner>: runtime predicate, no effect on static scope.
template <class G, class Inner, class Target, class Acc>
struct scope_of<Guarded<G, Inner>, Target, Acc>
    : scope_of<Inner, Target, Acc> {};

// Seq<First, Rest...>: try First; if found there, return; else recurse
// into Rest with the same Acc (scoped-sibling rules share the parent
// scope).
template <class Target, class Acc>
struct scope_of<Seq<>, Target, Acc> {
    using type = rewrite::domain::NeverDomain;
};

template <class First, class... Rest, class Target, class Acc>
struct scope_of<Seq<First, Rest...>, Target, Acc> {
private:
    using head = typename scope_of<First, Target, Acc>::type;
    using tail = typename scope_of<Seq<Rest...>, Target, Acc>::type;
public:
    // The head branch returned NeverDomain iff Target is absent there
    // (including the case of a negative match). We want the scope from
    // whichever branch actually contains Target, preferring head over
    // tail. NeverDomain is the sentinel "not found."
    using type = std::conditional_t<
        std::is_same_v<head, rewrite::domain::NeverDomain>,
        tail, head>;
};

// Non-matching leaves (Rule/Terminal whose identity differs from
// Target): not found here, return NeverDomain. Constrained to avoid
// ambiguity with the "Target == Program" base case when the leaf's
// type happens to equal Target.
template <class M, class A, class Me, class Target, class Acc>
    requires (!std::is_same_v<Rule<M, A, Me>, Target>)
struct scope_of<Rule<M, A, Me>, Target, Acc> {
    using type = rewrite::domain::NeverDomain;
};

template <class Op, class Target, class Acc>
    requires (!std::is_same_v<Terminal<Op>, Target>)
struct scope_of<Terminal<Op>, Target, Acc> {
    using type = rewrite::domain::NeverDomain;
};

}  // namespace detail

template <class Program, class Rule_>
using ScopeOf_t = typename detail::scope_of<
    Program, Rule_, rewrite::domain::AnyDomain>::type;

// ---------- ShapeOrigin triples + CollectShapeOrigins_t ----------
//
// Each entry names the Op whose program produced the shape, the Rule
// that classified to the shape (under ShapeOf_t), and the shape itself.
// Consumed by BackendCoversTheory so the Rule slot of
// BackendDoesNotSupportShape<Op, Rule, Shape> is populated.

template <class Op, class Rule_, class Shape> struct ShapeOrigin {};

namespace detail {

// Per-rule origin: map an Action-carrying Rule to a single-entry tuple
// containing ShapeOrigin<Op, Rule, ShapeOf_t<A>>. Terminal emits no
// shape (no Lower is consumed for the fallback path); non-Rule nodes
// emit nothing here and defer to the Seq walker.
template <class Op, class Node> struct origins_in {
    using type = std::tuple<>;
};

template <class Op, class M, class A, class Me>
struct origins_in<Op, Rule<M, A, Me>> {
    using type = std::tuple<ShapeOrigin<Op, Rule<M, A, Me>, ShapeOf_t<A>>>;
};

template <class Op, class D, class Inner>
struct origins_in<Op, Scoped<D, Inner>>
    : origins_in<Op, Inner> {};

template <class Op, class G, class Inner>
struct origins_in<Op, Guarded<G, Inner>>
    : origins_in<Op, Inner> {};

template <class Op, class... Rs>
struct origins_in<Op, Seq<Rs...>> {
    using type = decltype(std::tuple_cat(
        std::declval<typename origins_in<Op, Rs>::type>()...));
};

// Walk every Op in the signature and concatenate per-op origins.
template <class Theory, class OpsTuple> struct origins_across_ops;

template <class Theory>
struct origins_across_ops<Theory, std::tuple<>> {
    using type = std::tuple<>;
};

template <class Theory, class Op, class... Rest>
struct origins_across_ops<Theory, std::tuple<Op, Rest...>> {
    using this_op = typename origins_in<Op,
        CanonicalProgramFor_t<Theory, Op>>::type;
    using rest_of = typename origins_across_ops<Theory, std::tuple<Rest...>>::type;
    using type = decltype(std::tuple_cat(
        std::declval<this_op>(), std::declval<rest_of>()));
};

}  // namespace detail

template <class Theory, class Sig>
using CollectShapeOrigins_t = typename detail::origins_across_ops<
    Theory, typename Sig::ops>::type;

}  // namespace rewrite
