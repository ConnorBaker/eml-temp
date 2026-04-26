#pragma once

// backend::gpu  — generic match evaluator. Compile-time Shape
// applicability (`MatchAppliesAt`), runtime bindings extraction
// (`MatchExtractBindings`), and runtime value / predicate check
// (`MatchValueCheck`) parameterized on a basis Tag.
//
// The heavy lifting lives in three basis-neutral concerns:
//   - Predicate eval: `eval_on_expr<Tag, Pred>` specializes per
//     library predicate and routes through BasisTraits<Tag> for
//     kind discriminators / Rat value / special-value kind tags.
//   - Pool walker: `walk<Tag, Pattern, N>::{extract,check}` visits
//     Shape<Op, ...> nodes by calling BasisTraits<Tag>::unary_child_for /
//     binary_children_for; non-Shape patterns fall through to typed
//     Var/Satisfies/Exactly/RatLit/SameId/Where/AnyKind handlers.
//   - Shape dispatch: `MatchExtractBindings<Tag, M>` and
//     `MatchValueCheck<Tag, M>` unpack an outer Shape into per-
//     position walks with a running Bindings<Tag, N> cursor.
//
// `MatchAppliesAt<M, Op, Ks...>` is purely structural (std::is_same
// on kind types) — no Tag needed. The Op and Ks are already basis-
// specific by provenance.

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>

#include "../../rewrite/match.cuh"
#include "../../rewrite/predicates.cuh"
#include "../../syntax/core.cuh"   // index_of_v
#include "basis_traits.cuh"
#include "bindings.cuh"

namespace backend::gpu {

// disc-of-kind helper: look up K's position in BasisTraits<Tag>::kinds.
// Every kind the runtime sees comes from that tuple by construction,
// so this is effectively `disc_v<K>` in the basis's syntax namespace
// without spelling the namespace.
template <class Tag, class K>
inline constexpr uint8_t disc_for_v = index_of_v<K, typename BasisTraits<Tag>::kinds>;

// ---------- MatchAppliesAt: compile-time kind compatibility ----------
//
// Structural check: given a Match `M`, does its outer Shape
// match the operator Op and positional child kinds Ks...?
// No Tag parameter — all the reasoning is on kind types, which
// are already basis-specific by where they came from.

namespace detail_match {

template <class Pattern, class K>
struct position_kind_matches : std::false_type {};

template <int N, class K>
struct position_kind_matches<rewrite::match::Var<N>, K> : std::true_type {};

template <int N, class P, class K>
struct position_kind_matches<rewrite::match::Satisfies<N, P>, K> : std::true_type {};

template <class K1, class K2>
struct position_kind_matches<rewrite::match::AnyKind<K1>, K2>
    : std::is_same<K1, K2> {};

template <class Seed, class K>
struct position_kind_matches<rewrite::match::Exactly<Seed>, K>
    : std::is_same<typename Seed::kind, K> {};

template <class K1, int V, class K2>
struct position_kind_matches<rewrite::match::RatLit<K1, V>, K2>
    : std::is_same<K1, K2> {};

template <class OpK, class... Ps, class K>
struct position_kind_matches<rewrite::match::Shape<OpK, Ps...>, K>
    : std::is_same<OpK, K> {};

template <int M, int N, class K>
struct position_kind_matches<rewrite::match::SameId<M, N>, K> : std::true_type {};

template <class P, class K>
struct position_kind_matches<rewrite::match::Where<P>, K> : std::true_type {};

template <class Patterns, class Kinds> struct all_positions_match;
template <> struct all_positions_match<std::tuple<>, std::tuple<>> : std::true_type {};

template <class P, class... Ps, class K, class... Ks>
struct all_positions_match<std::tuple<P, Ps...>, std::tuple<K, Ks...>>
    : std::bool_constant<
        position_kind_matches<P, K>::value &&
        all_positions_match<std::tuple<Ps...>, std::tuple<Ks...>>::value> {};

}  // namespace detail_match

template <class M, class Op, class... ChildKinds>
struct MatchAppliesAt : std::false_type {};

template <class M_Op, class... Ps, class Op, class... Ks>
struct MatchAppliesAt<rewrite::match::Shape<M_Op, Ps...>, Op, Ks...>
    : std::bool_constant<
        std::is_same_v<M_Op, Op> && sizeof...(Ps) == sizeof...(Ks) &&
        detail_match::all_positions_match<std::tuple<Ps...>, std::tuple<Ks...>>::value> {};

// ---------- Predicate evaluator ----------

namespace detail_pred {

template <class>
struct dependent_false : std::false_type {};

template <class Tag, class Pred>
struct eval_on_expr {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>*, expr_of_t<Tag>) {
        static_assert(dependent_false<Pred>::value,
                      "No GPU predicate evaluator specialization exists for this predicate. "
                      "Add detail_pred::eval_on_expr<Tag, Pred> before using it in "
                      "Where<P> or Satisfies<N, P>.");
        return false;
    }
};

template <class Tag, class K>
struct eval_on_expr<Tag, rewrite::predicates::KindEquals<K>> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>*, expr_of_t<Tag> e) {
        return e.disc() == disc_for_v<Tag, K>;
    }
};

template <class Tag>
struct eval_on_expr<Tag, rewrite::predicates::IsRat> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>*, expr_of_t<Tag> e) {
        return e.disc() == disc_for_v<Tag, typename BasisTraits<Tag>::rat_kind>;
    }
};

template <class Tag>
struct eval_on_expr<Tag, rewrite::predicates::IsUndef> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>*, expr_of_t<Tag> e) {
        return e.disc() == disc_for_v<Tag, typename BasisTraits<Tag>::undef_kind>;
    }
};

template <class Tag>
struct eval_on_expr<Tag, rewrite::predicates::IsFinite> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>*, expr_of_t<Tag> e) {
        const uint8_t d = e.disc();
        return d != disc_for_v<Tag, typename BasisTraits<Tag>::undef_kind>
            && d != disc_for_v<Tag, typename BasisTraits<Tag>::neg_inf_kind>
            && d != disc_for_v<Tag, typename BasisTraits<Tag>::pos_inf_kind>;
    }
};

template <class Tag>
struct eval_on_expr<Tag, rewrite::predicates::IsInfinite> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>*, expr_of_t<Tag> e) {
        const uint8_t d = e.disc();
        return d == disc_for_v<Tag, typename BasisTraits<Tag>::neg_inf_kind>
            || d == disc_for_v<Tag, typename BasisTraits<Tag>::pos_inf_kind>;
    }
};

template <class Tag, int V>
struct eval_on_expr<Tag, rewrite::predicates::RatEqualsLit<V>> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        return e.disc() == disc_for_v<Tag, typename BasisTraits<Tag>::rat_kind>
            && BasisTraits<Tag>::rat_value(s, e) == V;
    }
};

template <class Tag, int Lo, int Hi>
struct eval_on_expr<Tag, rewrite::predicates::RatInRange<Lo, Hi>> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        if (e.disc() != disc_for_v<Tag, typename BasisTraits<Tag>::rat_kind>) return false;
        const int v = BasisTraits<Tag>::rat_value(s, e);
        return v >= Lo && v <= Hi;
    }
};

template <class Tag>
struct eval_on_expr<Tag, rewrite::predicates::RatPositive> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        return e.disc() == disc_for_v<Tag, typename BasisTraits<Tag>::rat_kind>
            && BasisTraits<Tag>::rat_value(s, e) > 0;
    }
};

template <class Tag>
struct eval_on_expr<Tag, rewrite::predicates::RatNegative> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        return e.disc() == disc_for_v<Tag, typename BasisTraits<Tag>::rat_kind>
            && BasisTraits<Tag>::rat_value(s, e) < 0;
    }
};

template <class Tag>
struct eval_on_expr<Tag, rewrite::predicates::RatZero> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        return e.disc() == disc_for_v<Tag, typename BasisTraits<Tag>::rat_kind>
            && BasisTraits<Tag>::rat_value(s, e) == 0;
    }
};

template <class Tag>
struct eval_on_expr<Tag, rewrite::predicates::RatNonZero> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        return e.disc() == disc_for_v<Tag, typename BasisTraits<Tag>::rat_kind>
            && BasisTraits<Tag>::rat_value(s, e) != 0;
    }
};

template <class Tag, int M, int N>
struct eval_on_expr<Tag, rewrite::predicates::RatEq<M, N>> {
    static_assert(N != 0, "RatEq<M, N> requires N != 0");
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        if (e.disc() != disc_for_v<Tag, typename BasisTraits<Tag>::rat_kind>) return false;
        const long long v = static_cast<long long>(BasisTraits<Tag>::rat_value(s, e));
        return v * static_cast<long long>(N) == static_cast<long long>(M);
    }
};

template <class Tag, int M, int N>
struct eval_on_expr<Tag, rewrite::predicates::RatLess<M, N>> {
    static_assert(N != 0, "RatLess<M, N> requires N != 0");
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        if (e.disc() != disc_for_v<Tag, typename BasisTraits<Tag>::rat_kind>) return false;
        const long long lhs =
            static_cast<long long>(BasisTraits<Tag>::rat_value(s, e)) * static_cast<long long>(N);
        const long long rhs = static_cast<long long>(M);
        if constexpr (N > 0) {
            return lhs < rhs;
        } else {
            return lhs > rhs;
        }
    }
};

template <class Tag, class A, class B>
struct eval_on_expr<Tag, rewrite::predicates::And<A, B>> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        return eval_on_expr<Tag, A>::on_expr(s, e)
            && eval_on_expr<Tag, B>::on_expr(s, e);
    }
};

template <class Tag, class A, class B>
struct eval_on_expr<Tag, rewrite::predicates::Or<A, B>> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        return eval_on_expr<Tag, A>::on_expr(s, e)
            || eval_on_expr<Tag, B>::on_expr(s, e);
    }
};

template <class Tag, class P>
struct eval_on_expr<Tag, rewrite::predicates::Not<P>> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        return !eval_on_expr<Tag, P>::on_expr(s, e);
    }
};

template <class Tag, class... Ps>
struct eval_on_expr<Tag, rewrite::predicates::All<Ps...>> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        return (eval_on_expr<Tag, Ps>::on_expr(s, e) && ...);
    }
};

template <class Tag, class... Ps>
struct eval_on_expr<Tag, rewrite::predicates::Any<Ps...>> {
    __device__ __forceinline__ static bool
    on_expr(state_of_t<Tag>* s, expr_of_t<Tag> e) {
        return (eval_on_expr<Tag, Ps>::on_expr(s, e) || ...);
    }
};

}  // namespace detail_pred

// ---------- Pool walker ----------

namespace detail_walk {

// walk<Tag, Pattern, N>::{extract,check}(s, e, b) — walk Pattern against
// the Expr e, either binding values into b (extract) or evaluating
// predicates / equality checks (check). Non-linear enforcement: the
// first occurrence of Var<K>/Satisfies<K,P> binds slot K (and sets
// seen bit K). Later occurrences check equality with the earlier bind.

template <class Tag, class Pattern, size_t N>
struct walk {
    __device__ __forceinline__ static bool
    extract(state_of_t<Tag>*, expr_of_t<Tag>, Bindings<Tag, N>&) { return true; }

    __device__ __forceinline__ static bool
    check(state_of_t<Tag>*, expr_of_t<Tag>, const Bindings<Tag, N>&) { return true; }
};

template <class Tag, int K_idx, size_t N>
struct walk<Tag, rewrite::match::Var<K_idx>, N> {
    __device__ __forceinline__ static bool
    extract(state_of_t<Tag>*, expr_of_t<Tag> e, Bindings<Tag, N>& b) {
        constexpr uint32_t mask = 1u << K_idx;
        if (b.seen & mask) {
            return b.values[K_idx] == e;
        }
        b.values[K_idx] = e;
        b.seen |= mask;
        return true;
    }
    __device__ __forceinline__ static bool
    check(state_of_t<Tag>*, expr_of_t<Tag>, const Bindings<Tag, N>&) { return true; }
};

template <class Tag, int K_idx, class P, size_t N>
struct walk<Tag, rewrite::match::Satisfies<K_idx, P>, N> {
    __device__ __forceinline__ static bool
    extract(state_of_t<Tag>*, expr_of_t<Tag> e, Bindings<Tag, N>& b) {
        constexpr uint32_t mask = 1u << K_idx;
        if (b.seen & mask) {
            return b.values[K_idx] == e;
        }
        b.values[K_idx] = e;
        b.seen |= mask;
        return true;
    }
    __device__ __forceinline__ static bool
    check(state_of_t<Tag>* s, expr_of_t<Tag> e, const Bindings<Tag, N>&) {
        return detail_pred::eval_on_expr<Tag, P>::on_expr(s, e);
    }
};

template <class Tag, class K, size_t N>
struct walk<Tag, rewrite::match::AnyKind<K>, N> {
    __device__ __forceinline__ static bool
    extract(state_of_t<Tag>*, expr_of_t<Tag>, Bindings<Tag, N>&) { return true; }
    __device__ __forceinline__ static bool
    check(state_of_t<Tag>*, expr_of_t<Tag> e, const Bindings<Tag, N>&) {
        return e.disc() == disc_for_v<Tag, K>;
    }
};

template <class Tag, class Seed, size_t N>
struct walk<Tag, rewrite::match::Exactly<Seed>, N> {
    __device__ __forceinline__ static bool
    extract(state_of_t<Tag>*, expr_of_t<Tag>, Bindings<Tag, N>&) { return true; }
    __device__ __forceinline__ static bool
    check(state_of_t<Tag>*, expr_of_t<Tag> e, const Bindings<Tag, N>&) {
        return e == Seed::expr();
    }
};

template <class Tag, class K, int V, size_t N>
struct walk<Tag, rewrite::match::RatLit<K, V>, N> {
    __device__ __forceinline__ static bool
    extract(state_of_t<Tag>*, expr_of_t<Tag>, Bindings<Tag, N>&) { return true; }
    __device__ __forceinline__ static bool
    check(state_of_t<Tag>* s, expr_of_t<Tag> e, const Bindings<Tag, N>&) {
        return e.disc() == disc_for_v<Tag, K>
            && BasisTraits<Tag>::rat_value(s, e) == V;
    }
};

template <class Tag, int I, int J, size_t N>
struct walk<Tag, rewrite::match::SameId<I, J>, N> {
    static_assert(I >= 0 && J >= 0, "SameId<I, J> indices must be non-negative");
    static_assert(static_cast<size_t>(I) < N && static_cast<size_t>(J) < N,
                  "SameId<I, J> references an index not bound by a sibling "
                  "Var<I>/Satisfies<I, _> in this match tree.");
    __device__ __forceinline__ static bool
    extract(state_of_t<Tag>*, expr_of_t<Tag>, Bindings<Tag, N>&) { return true; }
    __device__ __forceinline__ static bool
    check(state_of_t<Tag>*, expr_of_t<Tag> e, const Bindings<Tag, N>& b) {
        return e == b.values[I] && e == b.values[J];
    }
};

template <class Tag, class P, size_t N>
struct walk<Tag, rewrite::match::Where<P>, N> {
    __device__ __forceinline__ static bool
    extract(state_of_t<Tag>*, expr_of_t<Tag>, Bindings<Tag, N>&) { return true; }
    __device__ __forceinline__ static bool
    check(state_of_t<Tag>* s, expr_of_t<Tag> e, const Bindings<Tag, N>&) {
        return detail_pred::eval_on_expr<Tag, P>::on_expr(s, e);
    }
};

// Nested Shape: walk the pool to read children, recurse into each
// position. Arity gate is a static_assert on the Kind's intrinsic
// `is_unary` / `is_binary` properties (inherited from KindBase),
// so a unary pattern against a binary Op (or vice versa) is a
// compile error, not a silent runtime false. Shape<K> with a
// nullary (valued) K is a compile error too — use Exactly<Seed>
// or AnyKind<K>/RatLit<K,V> for those.

template <class Tag, class Op, class P0, size_t N>
struct walk<Tag, rewrite::match::Shape<Op, P0>, N> {
    static_assert(Op::is_unary,
                  "Shape<Op, P0> requires Op to be a unary Kind. "
                  "For binary Ops, use Shape<Op, P0, P1>. For nullary "
                  "Ops (leaf kinds), use Exactly<Seed> or AnyKind<K>.");

    __device__ __forceinline__ static bool
    extract(state_of_t<Tag>* s, expr_of_t<Tag> e, Bindings<Tag, N>& b) {
        if (e.disc() != disc_for_v<Tag, Op>) return false;
        expr_of_t<Tag> c = BasisTraits<Tag>::template unary_child_for<Op>(*s, e);
        return walk<Tag, P0, N>::extract(s, c, b);
    }
    __device__ __forceinline__ static bool
    check(state_of_t<Tag>* s, expr_of_t<Tag> e, const Bindings<Tag, N>& b) {
        if (e.disc() != disc_for_v<Tag, Op>) return false;
        expr_of_t<Tag> c = BasisTraits<Tag>::template unary_child_for<Op>(*s, e);
        return walk<Tag, P0, N>::check(s, c, b);
    }
};

template <class Tag, class Op, class P0, class P1, size_t N>
struct walk<Tag, rewrite::match::Shape<Op, P0, P1>, N> {
    static_assert(Op::is_binary,
                  "Shape<Op, P0, P1> requires Op to be a binary Kind. "
                  "For unary Ops, use Shape<Op, P0>.");

    __device__ __forceinline__ static bool
    extract(state_of_t<Tag>* s, expr_of_t<Tag> e, Bindings<Tag, N>& b) {
        if (e.disc() != disc_for_v<Tag, Op>) return false;
        auto cp = BasisTraits<Tag>::template binary_children_for<Op>(*s, e);
        if (!walk<Tag, P0, N>::extract(s, cp.lhs, b)) return false;
        return walk<Tag, P1, N>::extract(s, cp.rhs, b);
    }
    __device__ __forceinline__ static bool
    check(state_of_t<Tag>* s, expr_of_t<Tag> e, const Bindings<Tag, N>& b) {
        if (e.disc() != disc_for_v<Tag, Op>) return false;
        auto cp = BasisTraits<Tag>::template binary_children_for<Op>(*s, e);
        return walk<Tag, P0, N>::check(s, cp.lhs, b)
            && walk<Tag, P1, N>::check(s, cp.rhs, b);
    }
};

}  // namespace detail_walk

// ---------- MatchExtractBindings ----------

template <class Tag, class M> struct MatchExtractBindings;

template <class Tag, class M_Op, class... Ps>
struct MatchExtractBindings<Tag, rewrite::match::Shape<M_Op, Ps...>> {
    static constexpr size_t N =
        rewrite::match::bound_var_count_v<rewrite::match::Shape<M_Op, Ps...>>;

    template <class... Ks>
    __device__ __forceinline__ static Bindings<Tag, N>
    capture(state_of_t<Tag>* s, const ChildExprs<Tag, Ks...>& cs) {
        Bindings<Tag, N> b{};
        b.valid = extract_impl<0, Ps...>(s, cs, b);
        return b;
    }

private:
    template <size_t I, class First, class... Rest, class... Ks>
    __device__ __forceinline__ static bool
    extract_impl(state_of_t<Tag>* s, const ChildExprs<Tag, Ks...>& cs, Bindings<Tag, N>& b) {
        if (!detail_walk::walk<Tag, First, N>::extract(s, cs.values[I], b)) return false;
        if constexpr (sizeof...(Rest) > 0) {
            return extract_impl<I + 1, Rest...>(s, cs, b);
        }
        return true;
    }

    template <size_t I, class... Ks>
    __device__ __forceinline__ static bool
    extract_impl(state_of_t<Tag>*, const ChildExprs<Tag, Ks...>&, Bindings<Tag, N>&) {
        return true;
    }
};

// ---------- MatchValueCheck ----------

template <class Tag, class M> struct MatchValueCheck;

template <class Tag, class M_Op, class... Ps>
struct MatchValueCheck<Tag, rewrite::match::Shape<M_Op, Ps...>> {
    static constexpr size_t N =
        rewrite::match::bound_var_count_v<rewrite::match::Shape<M_Op, Ps...>>;

    template <class... Ks>
    __device__ __forceinline__ static bool
    holds(state_of_t<Tag>* s, const ChildExprs<Tag, Ks...>& cs, const Bindings<Tag, N>& b) {
        return check_impl<0, Ps...>(s, cs, b);
    }

private:
    template <size_t I, class First, class... Rest, class... Ks>
    __device__ __forceinline__ static bool
    check_impl(state_of_t<Tag>* s, const ChildExprs<Tag, Ks...>& cs, const Bindings<Tag, N>& b) {
        if (!detail_walk::walk<Tag, First, N>::check(s, cs.values[I], b)) return false;
        if constexpr (sizeof...(Rest) > 0) {
            return check_impl<I + 1, Rest...>(s, cs, b);
        }
        return true;
    }

    template <size_t I, class... Ks>
    __device__ __forceinline__ static bool
    check_impl(state_of_t<Tag>*, const ChildExprs<Tag, Ks...>&, const Bindings<Tag, N>&) {
        return true;
    }
};

}  // namespace backend::gpu
