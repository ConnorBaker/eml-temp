#pragma once

// backend::gpu::eml  — Match evaluation: compile-time applicability,
// runtime pool walking for bindings, and runtime value / predicate checks.
//
// `MatchAppliesAt<M, Op, Ks...>` is a compile-time structural check:
// does M's outer Shape match the operator and its positional child kinds?
//
// `MatchExtractBindings<M>::capture(s, cs)` walks the pool following M's
// Shape tree, placing every Var<N>/Satisfies<N,_> binding into a
// `Bindings<N>` aggregate.
//
// `MatchValueCheck<M>::holds(s, cs, b)` walks the same tree and
// evaluates the runtime leaves (Exactly, RatLit, SameId, Satisfies,
// Where) against the extracted bindings.

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>

#include "../../../rewrite/match.cuh"
#include "../../../rewrite/predicates.cuh"
#include "../../../syntax/eml/kinds.cuh"
#include "../../../syntax/eml/expr.cuh"
#include "../../../flat_pool_machine.cuh"

namespace backend::gpu::eml {

// ChildExprs and Bindings aggregates.

template <class... ChildKinds>
struct ChildExprs {
    syntax::eml::Expr values[sizeof...(ChildKinds)];
    __device__ syntax::eml::Expr& operator[](size_t i)       { return values[i]; }
    __device__ syntax::eml::Expr  operator[](size_t i) const { return values[i]; }
};

template <size_t N>
struct Bindings {
    syntax::eml::Expr values[(N == 0) ? 1 : N];
    uint32_t seen = 0;    // bitmask: bit i set iff values[i] has been bound
    bool valid = true;    // false iff a non-linear re-binding disagreed
    __device__ syntax::eml::Expr& operator[](size_t i)       { return values[i]; }
    __device__ syntax::eml::Expr  operator[](size_t i) const { return values[i]; }
};

// ---------- MatchAppliesAt: compile-time kind compatibility ----------

namespace detail_match {

// position_kind_matches<Pi, Ki>::value — can the pattern Pi possibly apply
// when the positional child's compile-time kind is Ki?
template <class Pattern, class K>
struct position_kind_matches : std::false_type {};

// Var<N> binds any kind.
template <int N, class K>
struct position_kind_matches<rewrite::match::Var<N>, K> : std::true_type {};

// Satisfies<N, Pred> binds any kind (runtime predicate checked later).
template <int N, class P, class K>
struct position_kind_matches<rewrite::match::Satisfies<N, P>, K> : std::true_type {};

// AnyKind<K1>: Ki must equal K1.
template <class K1, class K2>
struct position_kind_matches<rewrite::match::AnyKind<K1>, K2>
    : std::is_same<K1, K2> {};

// Exactly<Seed>: Ki must be Seed's declared kind.
template <class Seed, class K>
struct position_kind_matches<rewrite::match::Exactly<Seed>, K>
    : std::is_same<typename Seed::kind, K> {};

// RatLit<K1, V>: Ki must equal K1.
template <class K1, int V, class K2>
struct position_kind_matches<rewrite::match::RatLit<K1, V>, K2>
    : std::is_same<K1, K2> {};

// Nested Shape<OpK, NestedPs...>: Ki must equal OpK. Inner kinds can't
// be known at compile time (they're dynamic pool contents); the extract
// walker handles those at runtime.
template <class OpK, class... Ps, class K>
struct position_kind_matches<rewrite::match::Shape<OpK, Ps...>, K>
    : std::is_same<OpK, K> {};

// SameId<M, N> is runtime-only.
template <int M, int N, class K>
struct position_kind_matches<rewrite::match::SameId<M, N>, K> : std::true_type {};

// Where<Pred> is runtime-only.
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

// Primary: non-Shape matches never apply at the outer position.
template <class M, class Op, class... ChildKinds>
struct MatchAppliesAt : std::false_type {};

template <class M_Op, class... Ps, class Op, class... Ks>
struct MatchAppliesAt<rewrite::match::Shape<M_Op, Ps...>, Op, Ks...>
    : std::bool_constant<
        std::is_same_v<M_Op, Op> && sizeof...(Ps) == sizeof...(Ks) &&
        detail_match::all_positions_match<std::tuple<Ps...>, std::tuple<Ks...>>::value> {};

// ---------- Predicate evaluator ----------

namespace detail_pred {

template <class Pred>
struct eval_on_expr {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State*, syntax::eml::Expr) { return true; }
};

template <class K>
struct eval_on_expr<rewrite::predicates::KindEquals<K>> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State*, syntax::eml::Expr e) {
        return e.disc() == syntax::eml::disc_v<K>;
    }
};

template <> struct eval_on_expr<rewrite::predicates::IsRat> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State*, syntax::eml::Expr e) {
        return e.disc() == syntax::eml::disc_v<syntax::eml::Rat>;
    }
};

template <> struct eval_on_expr<rewrite::predicates::IsUndef> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State*, syntax::eml::Expr e) {
        return e.disc() == syntax::eml::disc_v<syntax::eml::Undef>;
    }
};

template <> struct eval_on_expr<rewrite::predicates::IsFinite> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State*, syntax::eml::Expr e) {
        uint8_t d = e.disc();
        return d != syntax::eml::disc_v<syntax::eml::Undef>
            && d != syntax::eml::disc_v<syntax::eml::NegInf>
            && d != syntax::eml::disc_v<syntax::eml::PosInf>;
    }
};

template <> struct eval_on_expr<rewrite::predicates::IsInfinite> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State*, syntax::eml::Expr e) {
        uint8_t d = e.disc();
        return d == syntax::eml::disc_v<syntax::eml::NegInf>
            || d == syntax::eml::disc_v<syntax::eml::PosInf>;
    }
};

template <int V>
struct eval_on_expr<rewrite::predicates::RatEqualsLit<V>> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State* s, syntax::eml::Expr e) {
        return e.disc() == syntax::eml::disc_v<syntax::eml::Rat>
            && s->pool[e.idx()].rat() == V;
    }
};

template <int Lo, int Hi>
struct eval_on_expr<rewrite::predicates::RatInRange<Lo, Hi>> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State* s, syntax::eml::Expr e) {
        if (e.disc() != syntax::eml::disc_v<syntax::eml::Rat>) return false;
        int v = s->pool[e.idx()].rat();
        return v >= Lo && v <= Hi;
    }
};

template <> struct eval_on_expr<rewrite::predicates::RatPositive> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State* s, syntax::eml::Expr e) {
        return e.disc() == syntax::eml::disc_v<syntax::eml::Rat>
            && s->pool[e.idx()].rat() > 0;
    }
};

template <> struct eval_on_expr<rewrite::predicates::RatNegative> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State* s, syntax::eml::Expr e) {
        return e.disc() == syntax::eml::disc_v<syntax::eml::Rat>
            && s->pool[e.idx()].rat() < 0;
    }
};

template <> struct eval_on_expr<rewrite::predicates::RatZero> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State* s, syntax::eml::Expr e) {
        return e.disc() == syntax::eml::disc_v<syntax::eml::Rat>
            && s->pool[e.idx()].rat() == 0;
    }
};

template <> struct eval_on_expr<rewrite::predicates::RatNonZero> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State* s, syntax::eml::Expr e) {
        return e.disc() == syntax::eml::disc_v<syntax::eml::Rat>
            && s->pool[e.idx()].rat() != 0;
    }
};

template <class A, class B>
struct eval_on_expr<rewrite::predicates::And<A, B>> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State* s, syntax::eml::Expr e) {
        return eval_on_expr<A>::on_expr(s, e) && eval_on_expr<B>::on_expr(s, e);
    }
};

template <class A, class B>
struct eval_on_expr<rewrite::predicates::Or<A, B>> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State* s, syntax::eml::Expr e) {
        return eval_on_expr<A>::on_expr(s, e) || eval_on_expr<B>::on_expr(s, e);
    }
};

template <class P>
struct eval_on_expr<rewrite::predicates::Not<P>> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State* s, syntax::eml::Expr e) {
        return !eval_on_expr<P>::on_expr(s, e);
    }
};

template <class... Ps>
struct eval_on_expr<rewrite::predicates::All<Ps...>> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State* s, syntax::eml::Expr e) {
        return (eval_on_expr<Ps>::on_expr(s, e) && ...);
    }
};

template <class... Ps>
struct eval_on_expr<rewrite::predicates::Any<Ps...>> {
    __device__ __forceinline__ static bool
    on_expr(backend::gpu::eml::State* s, syntax::eml::Expr e) {
        return (eval_on_expr<Ps>::on_expr(s, e) || ...);
    }
};

}  // namespace detail_pred

// ---------- Pool walker: extract bindings + check values ----------

namespace detail_walk {

template <class Op>
[[nodiscard]] __forceinline__ __device__
syntax::eml::Expr read_unary_child(backend::gpu::eml::State* s, syntax::eml::Expr parent) {
    return backend::gpu::eml::unary_child(*s, parent.template as<Op>());
}

template <class Op>
[[nodiscard]] __forceinline__ __device__
backend::gpu::eml::ChildPair read_binary_children(backend::gpu::eml::State* s, syntax::eml::Expr parent) {
    return backend::gpu::eml::binary_children(*s, parent.template as<Op>());
}

// walk<Pattern, N>::extract(s, e, b) — walk pattern against expr e,
// bind every Var/Satisfies into b. Returns false on non-linear mismatch.
// Non-linear enforcement: the first occurrence of Var<K>/Satisfies<K,P>
// binds slot K (and sets seen bit K). Subsequent occurrences check that
// the new expr equals the previously-bound value.
template <class Pattern, size_t N>
struct walk {
    __device__ __forceinline__ static bool
    extract(backend::gpu::eml::State*, syntax::eml::Expr, Bindings<N>&) { return true; }

    __device__ __forceinline__ static bool
    check(backend::gpu::eml::State*, syntax::eml::Expr, const Bindings<N>&) { return true; }
};

template <int K_idx, size_t N>
struct walk<rewrite::match::Var<K_idx>, N> {
    __device__ __forceinline__ static bool
    extract(backend::gpu::eml::State*, syntax::eml::Expr e, Bindings<N>& b) {
        constexpr uint32_t mask = 1u << K_idx;
        if (b.seen & mask) {
            return b.values[K_idx] == e;
        }
        b.values[K_idx] = e;
        b.seen |= mask;
        return true;
    }
    __device__ __forceinline__ static bool
    check(backend::gpu::eml::State*, syntax::eml::Expr, const Bindings<N>&) { return true; }
};

template <int K_idx, class P, size_t N>
struct walk<rewrite::match::Satisfies<K_idx, P>, N> {
    __device__ __forceinline__ static bool
    extract(backend::gpu::eml::State*, syntax::eml::Expr e, Bindings<N>& b) {
        constexpr uint32_t mask = 1u << K_idx;
        if (b.seen & mask) {
            return b.values[K_idx] == e;
        }
        b.values[K_idx] = e;
        b.seen |= mask;
        return true;
    }
    __device__ __forceinline__ static bool
    check(backend::gpu::eml::State* s, syntax::eml::Expr e, const Bindings<N>&) {
        return detail_pred::eval_on_expr<P>::on_expr(s, e);
    }
};

template <class K, size_t N>
struct walk<rewrite::match::AnyKind<K>, N> {
    __device__ __forceinline__ static bool
    extract(backend::gpu::eml::State*, syntax::eml::Expr, Bindings<N>&) { return true; }
    __device__ __forceinline__ static bool
    check(backend::gpu::eml::State*, syntax::eml::Expr e, const Bindings<N>&) {
        return e.disc() == syntax::eml::disc_v<K>;
    }
};

template <class Seed, size_t N>
struct walk<rewrite::match::Exactly<Seed>, N> {
    __device__ __forceinline__ static bool
    extract(backend::gpu::eml::State*, syntax::eml::Expr, Bindings<N>&) { return true; }
    __device__ __forceinline__ static bool
    check(backend::gpu::eml::State*, syntax::eml::Expr e, const Bindings<N>&) {
        return e == Seed::expr();
    }
};

template <class K, int V, size_t N>
struct walk<rewrite::match::RatLit<K, V>, N> {
    __device__ __forceinline__ static bool
    extract(backend::gpu::eml::State*, syntax::eml::Expr, Bindings<N>&) { return true; }
    __device__ __forceinline__ static bool
    check(backend::gpu::eml::State* s, syntax::eml::Expr e, const Bindings<N>&) {
        return e.disc() == syntax::eml::disc_v<K> && s->pool[e.idx()].rat() == V;
    }
};

template <int I, int J, size_t N>
struct walk<rewrite::match::SameId<I, J>, N> {
    __device__ __forceinline__ static bool
    extract(backend::gpu::eml::State*, syntax::eml::Expr, Bindings<N>&) { return true; }
    __device__ __forceinline__ static bool
    check(backend::gpu::eml::State*, syntax::eml::Expr, const Bindings<N>& b) {
        return b.values[I] == b.values[J];
    }
};

template <class P, size_t N>
struct walk<rewrite::match::Where<P>, N> {
    __device__ __forceinline__ static bool
    extract(backend::gpu::eml::State*, syntax::eml::Expr, Bindings<N>&) { return true; }
    __device__ __forceinline__ static bool
    check(backend::gpu::eml::State* s, syntax::eml::Expr e, const Bindings<N>&) {
        return detail_pred::eval_on_expr<P>::on_expr(s, e);
    }
};

// Nested Shape: walk the pool to get children, recurse into each position.
// The unary specialization requires `is_unary_v<Op>`; binary requires
// `is_binary_v<Op>`. A Shape template arg count that doesn't match the
// Op's arity is a compile error, not a silent runtime false. This
// forecloses the case where a future nullary op (e.g., a valued Kind)
// slips into a Shape<...> pattern and silently matches.

template <class Op, class P0, size_t N>
struct walk<rewrite::match::Shape<Op, P0>, N> {
    static_assert(syntax::eml::is_unary_v<Op>,
                  "Shape<Op, P0> requires Op to be a unary Kind. "
                  "For binary Ops, use Shape<Op, P0, P1>. For nullary "
                  "Ops (leaf kinds), use Exactly<Seed> or AnyKind<K>.");

    __device__ __forceinline__ static bool
    extract(backend::gpu::eml::State* s, syntax::eml::Expr e, Bindings<N>& b) {
        if (e.disc() != syntax::eml::disc_v<Op>) return false;
        syntax::eml::Expr c = read_unary_child<Op>(s, e);
        return walk<P0, N>::extract(s, c, b);
    }
    __device__ __forceinline__ static bool
    check(backend::gpu::eml::State* s, syntax::eml::Expr e, const Bindings<N>& b) {
        if (e.disc() != syntax::eml::disc_v<Op>) return false;
        syntax::eml::Expr c = read_unary_child<Op>(s, e);
        return walk<P0, N>::check(s, c, b);
    }
};

template <class Op, class P0, class P1, size_t N>
struct walk<rewrite::match::Shape<Op, P0, P1>, N> {
    static_assert(syntax::eml::is_binary_v<Op>,
                  "Shape<Op, P0, P1> requires Op to be a binary Kind. "
                  "For unary Ops, use Shape<Op, P0>.");

    __device__ __forceinline__ static bool
    extract(backend::gpu::eml::State* s, syntax::eml::Expr e, Bindings<N>& b) {
        if (e.disc() != syntax::eml::disc_v<Op>) return false;
        auto p = read_binary_children<Op>(s, e);
        syntax::eml::Expr c0 = backend::gpu::eml::pool_to_expr(*s, p.lhs);
        syntax::eml::Expr c1 = backend::gpu::eml::pool_to_expr(*s, p.rhs);
        if (!walk<P0, N>::extract(s, c0, b)) return false;
        return walk<P1, N>::extract(s, c1, b);
    }
    __device__ __forceinline__ static bool
    check(backend::gpu::eml::State* s, syntax::eml::Expr e, const Bindings<N>& b) {
        if (e.disc() != syntax::eml::disc_v<Op>) return false;
        auto p = read_binary_children<Op>(s, e);
        syntax::eml::Expr c0 = backend::gpu::eml::pool_to_expr(*s, p.lhs);
        syntax::eml::Expr c1 = backend::gpu::eml::pool_to_expr(*s, p.rhs);
        return walk<P0, N>::check(s, c0, b) && walk<P1, N>::check(s, c1, b);
    }
};

}  // namespace detail_walk

// ---------- MatchExtractBindings ----------

template <class M> struct MatchExtractBindings;

template <class M_Op, class... Ps>
struct MatchExtractBindings<rewrite::match::Shape<M_Op, Ps...>> {
    static constexpr size_t N =
        rewrite::match::bound_var_count_v<rewrite::match::Shape<M_Op, Ps...>>;

    template <class... Ks>
    __device__ __forceinline__ static Bindings<N>
    capture(backend::gpu::eml::State* s, const ChildExprs<Ks...>& cs) {
        Bindings<N> b{};
        b.valid = extract_impl<0, Ps...>(s, cs, b);
        return b;
    }

private:
    template <size_t I, class First, class... Rest, class... Ks>
    __device__ __forceinline__ static bool
    extract_impl(backend::gpu::eml::State* s, const ChildExprs<Ks...>& cs, Bindings<N>& b) {
        if (!detail_walk::walk<First, N>::extract(s, cs.values[I], b)) return false;
        if constexpr (sizeof...(Rest) > 0) {
            return extract_impl<I + 1, Rest...>(s, cs, b);
        }
        return true;
    }

    template <size_t I, class... Ks>
    __device__ __forceinline__ static bool
    extract_impl(backend::gpu::eml::State*, const ChildExprs<Ks...>&, Bindings<N>&) {
        return true;
    }
};

// ---------- MatchValueCheck ----------

template <class M> struct MatchValueCheck;

template <class M_Op, class... Ps>
struct MatchValueCheck<rewrite::match::Shape<M_Op, Ps...>> {
    static constexpr size_t N =
        rewrite::match::bound_var_count_v<rewrite::match::Shape<M_Op, Ps...>>;

    template <class... Ks>
    __device__ __forceinline__ static bool
    holds(backend::gpu::eml::State* s, const ChildExprs<Ks...>& cs, const Bindings<N>& b) {
        return check_impl<0, Ps...>(s, cs, b);
    }

private:
    template <size_t I, class First, class... Rest, class... Ks>
    __device__ __forceinline__ static bool
    check_impl(backend::gpu::eml::State* s, const ChildExprs<Ks...>& cs, const Bindings<N>& b) {
        if (!detail_walk::walk<First, N>::check(s, cs.values[I], b)) return false;
        if constexpr (sizeof...(Rest) > 0) {
            return check_impl<I + 1, Rest...>(s, cs, b);
        }
        return true;
    }

    template <size_t I, class... Ks>
    __device__ __forceinline__ static bool
    check_impl(backend::gpu::eml::State*, const ChildExprs<Ks...>&, const Bindings<N>&) {
        return true;
    }
};

}  // namespace backend::gpu::eml
