#pragma once

#include <concepts>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

// Reusable type-level building blocks for typed term-rewrite languages.
// A basis-specific language header can define constructor marker types,
// collect them into a Kinds tuple, and then derive discriminators and
// compile-time metadata from that registry.

struct nullary_t {};
struct unary_t {};
struct binary_t {};

struct finite_t {};
struct nonfinite_t {};

struct singleton_t {};
struct nonsingleton_t {};

struct commutative_t {};
struct noncommutative_t {};

template <class Arity_, class Finiteness_, class Singleton_, class Commutativity_>
struct KindOptions {
    using arity = Arity_;
    using finiteness = Finiteness_;
    using singleton = Singleton_;
    using commutativity = Commutativity_;
};

template <class Opts>
struct KindBase {
    using arity = typename Opts::arity;
    using finiteness = typename Opts::finiteness;
    using singleton = typename Opts::singleton;
    using commutativity = typename Opts::commutativity;

    static constexpr bool is_unary =
        std::is_same_v<arity, unary_t>;
    static constexpr bool is_binary =
        std::is_same_v<arity, binary_t>;
    static constexpr bool is_commutative =
        std::is_same_v<commutativity, commutative_t>;
    static constexpr bool is_finite =
        std::is_same_v<finiteness, finite_t>;
    static constexpr bool is_singleton =
        std::is_same_v<singleton, singleton_t>;
};

template <class Finiteness, class Singleton = singleton_t>
using NullaryKind = KindBase<KindOptions<nullary_t, Finiteness, Singleton, noncommutative_t>>;

template <class Finiteness>
using ValueKind = KindBase<KindOptions<nullary_t, Finiteness, nonsingleton_t, noncommutative_t>>;

template <class Finiteness>
using UnaryKind = KindBase<KindOptions<unary_t, Finiteness, nonsingleton_t, noncommutative_t>>;

template <class Finiteness, class Commutativity = noncommutative_t>
using BinaryKind = KindBase<KindOptions<binary_t, Finiteness, nonsingleton_t, Commutativity>>;

template <class K, class List>
struct IndexOf;

template <class K, class... Tail>
struct IndexOf<K, std::tuple<K, Tail...>> : std::integral_constant<uint8_t, 0> {};

template <class K, class Head, class... Tail>
struct IndexOf<K, std::tuple<Head, Tail...>>
    : std::integral_constant<uint8_t, static_cast<uint8_t>(1 + IndexOf<K, std::tuple<Tail...>>::value)> {};

template <class K, class List>
inline constexpr uint8_t index_of_v = IndexOf<K, List>::value;

template <class List>
struct TupleHead;

template <class Head, class... Tail>
struct TupleHead<std::tuple<Head, Tail...>> {
    using type = Head;
};

template <class List>
using tuple_head_t = typename TupleHead<List>::type;
