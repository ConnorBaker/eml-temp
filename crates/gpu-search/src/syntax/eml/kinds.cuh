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

// ---------- Semantic kind priority (Part II canonicalization) ----------
//
// Per DESIGN §"Canonical child ordering for commutative operators"
// (lines 160-195): commutative operators canonicalize children by
// kind-level priority (special values < literals < variables <
// compounds), with pool-index tie-break within a priority class.
// Rule authors write the canonical form only; mirror pairs collapse.

template <class K> struct KindPriority : std::integral_constant<uint8_t, 3> {};  // compounds default
template <> struct KindPriority<Undef>  : std::integral_constant<uint8_t, 0> {};
template <> struct KindPriority<NegInf> : std::integral_constant<uint8_t, 0> {};
template <> struct KindPriority<PosInf> : std::integral_constant<uint8_t, 0> {};
template <> struct KindPriority<Rat>    : std::integral_constant<uint8_t, 1> {};
template <> struct KindPriority<Var0>   : std::integral_constant<uint8_t, 2> {};
template <> struct KindPriority<Var1>   : std::integral_constant<uint8_t, 2> {};

template <Kind K> inline constexpr uint8_t kind_priority_v = KindPriority<K>::value;

// Runtime priority lookup from a node's disc value. Used by
// `intern_binary` for commutative ops. The lookup table is local
// constexpr — NVCC doesn't see namespace-scope constexpr variables
// from device code. Order matches the Kinds tuple.
[[nodiscard]] __forceinline__ __host__ __device__
constexpr uint8_t priority_of_disc(uint8_t disc) {
    // Matches Kinds = <Undef, NegInf, PosInf, Var0, Var1, Rat,
    //                  Exp, Ln, Recip, Sub, Add, Mul>.
    constexpr uint8_t table[12] = {
        kind_priority_v<Undef>,  kind_priority_v<NegInf>, kind_priority_v<PosInf>,
        kind_priority_v<Var0>,   kind_priority_v<Var1>,   kind_priority_v<Rat>,
        kind_priority_v<Exp>,    kind_priority_v<Ln>,     kind_priority_v<Recip>,
        kind_priority_v<Sub>,    kind_priority_v<Add>,    kind_priority_v<Mul>,
    };
    return table[disc];
}

}  // namespace syntax::eml
