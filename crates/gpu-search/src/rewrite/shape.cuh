#pragma once

// rewrite::shapes  — shape tag vocabulary, ShapeOf, and shape-origin
// collection. Shapes are the interface the backend lowers against.

#include <tuple>
#include <type_traits>

#include "action.cuh"
#include "expr.cuh"
#include "program.cuh"

namespace rewrite::shapes {

struct PureReturn {};
template <class F>           struct ReturnCompute {};
template <class Op>          struct TailInto      {};
template <class... OpChain>  struct CallChain     {};
template <class Plan>        struct CallTree      {};

}  // namespace rewrite::shapes

namespace rewrite {

// Customization point: map an action's raw `expr::Build<...>` tree to
// its canonical `plan::Seq<Stage..., Tail>` form per DESIGN.md §"CPS
// transform: Plan and Stage". Specialize in the theory/backend layer
// for each concrete Build shape used by a non-flat Normalize action.
//
// The general `normalize_to_plan` metaprogram (DESIGN lines 1623-1638)
// would derive these automatically; it is not yet implemented, so each
// concrete plan must be hand-specialized. Uncovered Builds trigger a
// deferred static_assert in the primary template.
template <class Build> struct canonical_plan {
    static_assert(sizeof(Build*) == 0,
        "rewrite::canonical_plan<Build>: no specialization for this "
        "action tree. Add one in the theory's supported_shapes layer "
        "(or implement the general normalize_to_plan metaprogram).");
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

}  // namespace rewrite
