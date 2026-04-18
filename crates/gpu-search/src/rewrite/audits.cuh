#pragma once

// rewrite::  — theory and backend audits.
//
// These audits are the compile-time contract between theory and backend.
// At this implementation level they check the minimal set of invariants
// expressed in the current rule set: each operator in a signature has a
// ProgramFor specialization, and every rule's lowering shape is supported
// by the backend. Stricter audits (NoConflictingRules, algebraic role
// checks, measure consistency) are deferred — their tag types are declared
// so theories can depend on them when consumers exist.

#include <tuple>
#include <type_traits>

#include "program.cuh"
#include "signature.cuh"
#include "shape.cuh"
#include "classify.cuh"
#include "normalize.cuh"
#include "errors.cuh"

namespace rewrite {

namespace detail {

template <class T, class Tuple> struct tuple_contains;
template <class T> struct tuple_contains<T, std::tuple<>> : std::false_type {};
template <class T, class Head, class... Tail>
struct tuple_contains<T, std::tuple<Head, Tail...>>
    : std::conditional_t<std::is_same_v<T, Head>, std::true_type,
                         tuple_contains<T, std::tuple<Tail...>>> {};
template <class T, class Tuple>
inline constexpr bool tuple_contains_v = tuple_contains<T, Tuple>::value;

template <class Theory, class Op> struct has_program_for : std::false_type {};
template <class Theory, class Op>
requires requires { typename Theory::template ProgramFor<Op>::type; }
struct has_program_for<Theory, Op> : std::true_type {};

template <class Theory, class OpsTuple> struct all_ops_have_program;
template <class Theory, class... Ops>
struct all_ops_have_program<Theory, std::tuple<Ops...>>
    : std::bool_constant<(has_program_for<Theory, Ops>::value && ...)> {};

template <class Supported, class Shapes> struct check_shapes_covered;
template <class Supported>
struct check_shapes_covered<Supported, std::tuple<>> : std::true_type {};
template <class Supported, class Head, class... Tail>
struct check_shapes_covered<Supported, std::tuple<Head, Tail...>>
    : std::bool_constant<
        tuple_contains_v<Head, Supported> &&
        check_shapes_covered<Supported, std::tuple<Tail...>>::value> {};

template <class Theory, class Supported, class OpsTuple> struct backend_covers_ops;
template <class Theory, class Supported>
struct backend_covers_ops<Theory, Supported, std::tuple<>> : std::true_type {};
template <class Theory, class Supported, class Op, class... Rest>
struct backend_covers_ops<Theory, Supported, std::tuple<Op, Rest...>> {
    using shapes = CollectShapes_t<CanonicalProgramFor_t<Theory, Op>>;
    static constexpr bool value =
        check_shapes_covered<Supported, shapes>::value &&
        backend_covers_ops<Theory, Supported, std::tuple<Rest...>>::value;
};

}  // namespace detail

// Every op in Sig has a `ProgramFor<Op>` specialization on `Theory`.
template <class Sig, class Theory>
struct TheoryExhaustiveFor {
    static constexpr bool value = detail::all_ops_have_program<Theory, typename Sig::ops>::value;
};

// Backend's SupportedShapes covers every shape used by every rule in
// every operator's canonical program.
template <class Backend, class Theory, class Sig>
struct BackendCoversTheory {
    static constexpr bool value = detail::backend_covers_ops<
        Theory, typename Backend::SupportedShapes, typename Sig::ops>::value;
};

template <class Backend, class Theory, class Sig>
inline constexpr bool BackendCoversTheory_v = BackendCoversTheory<Backend, Theory, Sig>::value;

// ---------- NoConflictingRules ----------
//
// Validates that within each operator's canonical program, no two
// distinct rules carry the same Match pattern. Identical patterns on
// sibling rules always conflict — the first-match Seq dispatch would
// make the second unreachable, which almost always indicates a
// theory-authoring bug.
//
// This does NOT check for "overlapping but non-identical" patterns
// (e.g., `Shape<Mul, Var<0>, Var<1>>` is more general than
// `Shape<Mul, Exactly<CanonRatOne>, Var<0>>` — they overlap but are
// not identical). Overlap analysis is a separate audit that requires
// pattern subsumption checks; not yet implemented.

namespace detail {

// Pull each rule's Match type out of a Program (Seq of rules + optional
// Terminal). Scoped / Guarded are transparent wrappers — their Inner
// rule's Match is what matters for conflict detection.
template <class P> struct collect_matches { using type = std::tuple<>; };

template <class M, class A, class Me>
struct collect_matches<Rule<M, A, Me>> { using type = std::tuple<M>; };

template <class Op>
struct collect_matches<Terminal<Op>> { using type = std::tuple<>; };

template <class D, class Inner>
struct collect_matches<Scoped<D, Inner>> : collect_matches<Inner> {};

template <class G, class Inner>
struct collect_matches<Guarded<G, Inner>> : collect_matches<Inner> {};

template <class... Rs>
struct collect_matches<Seq<Rs...>> {
    using type = decltype(std::tuple_cat(
        std::declval<typename collect_matches<Rs>::type>()...));
};

// Count occurrences of T in Tuple.
template <class T, class Tuple> struct count_in;
template <class T> struct count_in<T, std::tuple<>> : std::integral_constant<size_t, 0> {};
template <class T, class Head, class... Tail>
struct count_in<T, std::tuple<Head, Tail...>>
    : std::integral_constant<size_t,
        (std::is_same_v<T, Head> ? 1 : 0)
        + count_in<T, std::tuple<Tail...>>::value> {};

// Any element with count > 1 is a duplicate.
template <class Tuple> struct has_duplicates;
template <> struct has_duplicates<std::tuple<>> : std::false_type {};
template <class Head, class... Tail>
struct has_duplicates<std::tuple<Head, Tail...>>
    : std::bool_constant<
        (count_in<Head, std::tuple<Tail...>>::value > 0)
        || has_duplicates<std::tuple<Tail...>>::value> {};

template <class Theory, class OpsTuple> struct no_conflicts_across_ops;
template <class Theory>
struct no_conflicts_across_ops<Theory, std::tuple<>> : std::true_type {};
template <class Theory, class Op, class... Rest>
struct no_conflicts_across_ops<Theory, std::tuple<Op, Rest...>> {
    using program = CanonicalProgramFor_t<Theory, Op>;
    using matches = typename collect_matches<program>::type;
    static constexpr bool value =
        !has_duplicates<matches>::value &&
        no_conflicts_across_ops<Theory, std::tuple<Rest...>>::value;
};

}  // namespace detail

// Every rule within each operator's canonical program has a distinct
// Match pattern (no two rules are literally identical-modulo-action).
// Takes the signature to iterate over theory ops.
template <class Theory, class Sig>
struct NoConflictingRules {
    static constexpr bool value =
        detail::no_conflicts_across_ops<Theory, typename Sig::ops>::value;
};

template <class Theory, class Sig>
inline constexpr bool NoConflictingRules_v = NoConflictingRules<Theory, Sig>::value;

// Placeholders matching the design's public API — default to true;
// their declaration reserves the ability for theories to consume them
// once their implementations are populated.
template <class Theory> struct NegationEncodingConsistent { static constexpr bool value = true; };
template <class Theory> struct NoCircularHomomorphisms    { static constexpr bool value = true; };

template <class Theory, class Op>
struct CommutativeMonoid { static constexpr bool value = true; };

template <class Theory, class Op>
struct AbelianGroup { static constexpr bool value = true; };

template <class Theory, class Op>
struct DistinctIdentityAbsorber { static constexpr bool value = true; };

}  // namespace rewrite
