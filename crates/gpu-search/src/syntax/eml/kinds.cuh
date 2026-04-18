#pragma once

// syntax::eml::*  — pure kind tags for the EML basis.
//
// Tag structs, the Kinds tuple, KindTraits, and the is_*_v predicates live
// here. Runtime handle types (Expr, Id, Node) live in the sibling
// `expr.cuh`. Rewrite-library Arity/KindsAllowed specializations live in
// `arity.cuh`.

#include "../../term_rewrite_core.cuh"

namespace syntax::eml {

struct Undef  : NullaryKind<nonfinite_t> {};
struct NegInf : NullaryKind<nonfinite_t> {};
struct PosInf : NullaryKind<nonfinite_t> {};
struct Var0   : NullaryKind<finite_t> {};
struct Var1   : NullaryKind<finite_t> {};
struct Rat    : ValueKind<finite_t> {};
struct Exp    : UnaryKind<finite_t> {};
struct Ln     : UnaryKind<finite_t> {};
struct Recip  : UnaryKind<finite_t> {};
struct Sub    : BinaryKind<finite_t> {};
struct Add    : BinaryKind<finite_t, commutative_t> {};
struct Mul    : BinaryKind<finite_t, commutative_t> {};

using Kinds = std::tuple<Undef, NegInf, PosInf, Var0, Var1,
                         Rat, Exp, Ln, Recip, Sub, Add, Mul>;

template <class K>
struct KindTraits : K {
    static constexpr uint8_t disc = index_of_v<K, Kinds>;
};

template <class K>
concept Kind = requires {
    { KindTraits<K>::disc }           -> std::same_as<const uint8_t&>;
    { KindTraits<K>::is_unary }       -> std::same_as<const bool&>;
    { KindTraits<K>::is_binary }      -> std::same_as<const bool&>;
    { KindTraits<K>::is_commutative } -> std::same_as<const bool&>;
    { KindTraits<K>::is_finite }      -> std::same_as<const bool&>;
    { KindTraits<K>::is_singleton }   -> std::same_as<const bool&>;
};

template <class... Ks>
constexpr bool all_kinds(std::tuple<Ks...>) { return (Kind<Ks> && ...); }

static_assert(all_kinds(Kinds{}),
              "every type in Kinds must specialize KindTraits with all fields");

template <Kind K> inline constexpr uint8_t disc_v           = KindTraits<K>::disc;
template <Kind K> inline constexpr bool    is_unary_v       = KindTraits<K>::is_unary;
template <Kind K> inline constexpr bool    is_binary_v      = KindTraits<K>::is_binary;
template <Kind K> inline constexpr bool    is_commutative_v = KindTraits<K>::is_commutative;
template <Kind K> inline constexpr bool    is_finite_v      = KindTraits<K>::is_finite;
template <Kind K> inline constexpr bool    is_infinite_v    = !KindTraits<K>::is_finite && !std::is_same_v<K, Undef>;
template <Kind K> inline constexpr bool    is_singleton_v   = KindTraits<K>::is_singleton;

}  // namespace syntax::eml
