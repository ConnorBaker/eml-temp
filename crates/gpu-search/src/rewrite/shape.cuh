#pragma once

// rewrite::shapes  — shape tag vocabulary, ShapeOf, and shape-origin
// collection. Shapes are the interface the backend lowers against.

#include <tuple>
#include <type_traits>

#include "action.cuh"
#include "expr.cuh"
#include "errors.cuh"
#include "normalize.cuh"
#include "program.cuh"

namespace rewrite::shapes {

struct PureReturn {};
template <class F>           struct ReturnCompute {};
template <class Op>          struct TailInto      {};
template <class Plan>        struct CallTree      {};
// CallChain was part of the initial vocabulary but no EML rule
// classifies to it — `CallTree` with zero saved frames is strictly
// more general. Deleted across the whole framework; re-add (here plus
// `KontsFor<CallChain<...>>` + `Lower<CallChain<...>>`) if a future
// theory needs linear Normalize-chains.

}  // namespace rewrite::shapes

namespace rewrite {

// Customization point: map an action's raw `expr::Build<...>` tree to
// its canonical `plan::Seq<Stage..., Tail>` form per DESIGN.md §"CPS
// transform: Plan and Stage".
//
// The general-case metaprogram IS implemented: each concrete theory
// (e.g., `backend/gpu/eml/supported_shapes.cuh`'s `derive::build_to_plan`)
// walks the Build tree and emits the canonical `plan::Seq`. The theory
// layer provides one canonical_plan specialization per raw action
// tree, each just delegating to its derive metaprogram:
//
//   template <>
//   struct rewrite::canonical_plan<backend::gpu::eml::RawAddLnLn> {
//       using type = typename backend::gpu::eml::derive::build_to_plan<
//           backend::gpu::eml::RawAddLnLn>::type;
//   };
//
// This library-layer primary is the fallback — a Build that a theory
// hasn't taught its metaprogram about trips `errors::UnsupportedPlanShape
// <Build>`'s static_assert (the sizeof forces completion, which
// instantiates the error template and surfaces the offending Build in
// the template trace).
template <class Build> struct canonical_plan {
    static_assert(sizeof(errors::UnsupportedPlanShape<Build>) == 0,
        "Missing rewrite::canonical_plan<Build> specialization. "
        "See errors::UnsupportedPlanShape<Build> in the compile trace.");
};

namespace detail {

// Is the expression a flat Ref / Canonical (no Build, no Compute)?
template <class E> struct is_flat_arg : std::false_type {};
template <int N>   struct is_flat_arg<expr::Ref<N>>       : std::true_type {};
template <class S> struct is_flat_arg<expr::Canonical<S>> : std::true_type {};
template <class E> inline constexpr bool is_flat_arg_v = is_flat_arg<E>::value;

template <class... Es> struct all_flat;
template <>              struct all_flat<> : std::true_type {};
template <class E, class... Rest> struct all_flat<E, Rest...>
    : std::bool_constant<is_flat_arg_v<E> && all_flat<Rest...>::value> {};

// Lazy Plan resolution — instantiates canonical_plan only when the
// action is non-flat. Keeps the TailInto branch from triggering the
// static_assert in the primary canonical_plan template.
template <bool AllFlat, class Build> struct plan_for_non_flat { using type = void; };
template <class Build> struct plan_for_non_flat<false, Build>
    { using type = typename canonical_plan<Build>::type; };

// Shape classification for an Action's semantic expression.
template <class A> struct shape_of_action;

// Return<Ref<N>>   / Return<Canonical<S>>       -> PureReturn
template <int N>
struct shape_of_action<action::Return<expr::Ref<N>>> { using type = shapes::PureReturn; };
template <class S>
struct shape_of_action<action::Return<expr::Canonical<S>>> { using type = shapes::PureReturn; };

// Return<Compute<F, args...>>                    -> ReturnCompute<F>
template <class F, class... Args>
struct shape_of_action<action::Return<expr::Compute<F, Args...>>> {
    using type = shapes::ReturnCompute<F>;
};

// Normalize<Build<Op, args-all-flat>>             -> TailInto<Op>
// Normalize<Build<Op, some-non-flat>>             -> CallTree<canonical_plan<Build>>
template <class Outer, class... Args>
struct shape_of_action<action::Normalize<expr::Build<Outer, Args...>>> {
private:
    static constexpr bool all_flat_ = all_flat<Args...>::value;
    using lazy_plan = plan_for_non_flat<all_flat_, expr::Build<Outer, Args...>>;
public:
    using type = std::conditional_t<all_flat_,
        shapes::TailInto<Outer>,
        shapes::CallTree<typename lazy_plan::type>>;
};

template <class A> using shape_of_action_t = typename shape_of_action<A>::type;

}  // namespace detail

template <class A>
using ShapeOf_t = detail::shape_of_action_t<A>;

// Walk every Rule in every operator's canonical program; emit
// `std::tuple<ShapeOf_t<A>...>` (with duplicates — dedup happens at the
// backend's `SupportedShapes` level).
namespace detail {

template <class P> struct collect_shapes_in { using type = std::tuple<>; };

template <class M, class A, class Me>
struct collect_shapes_in<Rule<M, A, Me>> {
    using type = std::tuple<shape_of_action_t<A>>;
};

template <class Op>
struct collect_shapes_in<Terminal<Op>> { using type = std::tuple<>; };

template <class D, class Inner>
struct collect_shapes_in<Scoped<D, Inner>> : collect_shapes_in<Inner> {};

template <class G, class Inner>
struct collect_shapes_in<Guarded<G, Inner>> : collect_shapes_in<Inner> {};

template <class... Rs>
struct collect_shapes_in<Seq<Rs...>> {
    using type = decltype(std::tuple_cat(
        std::declval<typename collect_shapes_in<Rs>::type>()...));
};

}  // namespace detail

template <class Program>
using CollectShapes_t = typename detail::collect_shapes_in<Program>::type;

// Derive the backend shape registry for a theory directly from every
// rule action in its normalized ProgramFor<Op> lists. Backends still
// lower concrete shape tags, but they no longer maintain a parallel
// hand-written list that can drift from the theory.
namespace detail {

template <class T, class Tuple> struct shape_tuple_contains;
template <class T>
struct shape_tuple_contains<T, std::tuple<>> : std::false_type {};
template <class T, class Head, class... Tail>
struct shape_tuple_contains<T, std::tuple<Head, Tail...>>
    : std::conditional_t<
        std::is_same_v<T, Head>,
        std::true_type,
        shape_tuple_contains<T, std::tuple<Tail...>>> {};

template <class T, class Tuple>
inline constexpr bool shape_tuple_contains_v =
    shape_tuple_contains<T, Tuple>::value;

template <class Seen, class Rest> struct dedupe_shape_tuple;
template <class Seen>
struct dedupe_shape_tuple<Seen, std::tuple<>> { using type = Seen; };
template <class... Seen, class Head, class... Rest>
struct dedupe_shape_tuple<std::tuple<Seen...>, std::tuple<Head, Rest...>>
    : std::conditional_t<
        shape_tuple_contains_v<Head, std::tuple<Seen...>>,
        dedupe_shape_tuple<std::tuple<Seen...>, std::tuple<Rest...>>,
        dedupe_shape_tuple<std::tuple<Seen..., Head>, std::tuple<Rest...>>> {};

template <class Tuple>
using dedupe_shape_tuple_t =
    typename dedupe_shape_tuple<std::tuple<>, Tuple>::type;

template <class Theory, class OpsTuple> struct collect_shapes_across_ops;

template <class Theory>
struct collect_shapes_across_ops<Theory, std::tuple<>> {
    using type = std::tuple<>;
};

template <class Theory, class Op, class... Rest>
struct collect_shapes_across_ops<Theory, std::tuple<Op, Rest...>> {
    using head = CollectShapes_t<CanonicalProgramFor_t<Theory, Op>>;
    using tail = typename collect_shapes_across_ops<
        Theory, std::tuple<Rest...>>::type;
    using type = decltype(std::tuple_cat(
        std::declval<head>(), std::declval<tail>()));
};

}  // namespace detail

template <class Theory, class Sig>
using SupportedShapesFor_t =
    detail::dedupe_shape_tuple_t<
        typename detail::collect_shapes_across_ops<
            Theory, typename Sig::ops>::type>;

}  // namespace rewrite
