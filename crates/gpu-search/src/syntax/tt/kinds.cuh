#pragma once

// syntax::tt::*  — pure kind tags for the TT (T-ternary) basis.
//
// The TT basis searches over the ternary operator
//   T(x, y, z) = exp(x) / ln(x) * ln(z) / e^y
//             = exp(x) * ln(z) * recip(ln(x)) * recip(exp(y))
//
// At the rewrite-library level, T's canonical form uses the standard
// elementary-arithmetic operators (Mul / Recip / Exp / Ln plus the
// usual variables and special values). T itself is the SEARCH atom —
// it lives in the search basis layer, not in the canonical-form
// alphabet. So this Kinds set mirrors EML's, with one addition:
// `Var2` (T is ternary, so its search trees take three free variables).
//
// Parallel-namespace design: TT's kind types are DISTINCT from EML's
// even when their semantics overlap (e.g. `syntax::tt::Mul` ≠
// `syntax::eml::Mul`). This is required because the pool-side
// discriminator (`disc_v<K>`) is the index of K in the namespace's
// Kinds tuple — different tuples → different discs → different
// runtime contracts. Sharing kind STRUCTS via aliasing would make
// a single `Mul` ambiguous between two theories' Pool layouts.

#include "../core.cuh"

namespace syntax::tt {

struct Undef  : NullaryKind<nonfinite_t> {};
struct NegInf : NullaryKind<nonfinite_t> {};
struct PosInf : NullaryKind<nonfinite_t> {};
struct Var0   : NullaryKind<finite_t> {};
struct Var1   : NullaryKind<finite_t> {};
struct Var2   : NullaryKind<finite_t> {};
struct Rat    : ValueKind<finite_t> {};
struct Exp    : UnaryKind<finite_t> {};
struct Ln     : UnaryKind<finite_t> {};
struct Recip  : UnaryKind<finite_t> {};
struct Sub    : BinaryKind<finite_t> {};
struct Add    : BinaryKind<finite_t, commutative_t> {};
struct Mul    : BinaryKind<finite_t, commutative_t> {};

using Kinds = std::tuple<Undef, NegInf, PosInf, Var0, Var1, Var2,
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
// Same priority bands as EML's syntax::eml — special values < literals
// < variables < compounds. Var2 joins Var0/Var1 in the variable band.

template <class K> struct KindPriority : std::integral_constant<uint8_t, 3> {};
template <> struct KindPriority<Undef>  : std::integral_constant<uint8_t, 0> {};
template <> struct KindPriority<NegInf> : std::integral_constant<uint8_t, 0> {};
template <> struct KindPriority<PosInf> : std::integral_constant<uint8_t, 0> {};
template <> struct KindPriority<Rat>    : std::integral_constant<uint8_t, 1> {};
template <> struct KindPriority<Var0>   : std::integral_constant<uint8_t, 2> {};
template <> struct KindPriority<Var1>   : std::integral_constant<uint8_t, 2> {};
template <> struct KindPriority<Var2>   : std::integral_constant<uint8_t, 2> {};

template <Kind K> inline constexpr uint8_t kind_priority_v = KindPriority<K>::value;

[[nodiscard]] __forceinline__ __host__ __device__
constexpr uint8_t priority_of_disc(uint8_t disc) {
    constexpr uint8_t table[13] = {
        kind_priority_v<Undef>,  kind_priority_v<NegInf>, kind_priority_v<PosInf>,
        kind_priority_v<Var0>,   kind_priority_v<Var1>,   kind_priority_v<Var2>,
        kind_priority_v<Rat>,
        kind_priority_v<Exp>,    kind_priority_v<Ln>,     kind_priority_v<Recip>,
        kind_priority_v<Sub>,    kind_priority_v<Add>,    kind_priority_v<Mul>,
    };
    return table[disc];
}

[[nodiscard]] __forceinline__ __host__ __device__
constexpr bool commutative_needs_swap(uint8_t a_disc, uint8_t a_idx,
                                      uint8_t b_disc, uint8_t b_idx) {
    const uint8_t a_pri = priority_of_disc(a_disc);
    const uint8_t b_pri = priority_of_disc(b_disc);
    return (a_pri > b_pri) || (a_pri == b_pri && a_idx > b_idx);
}

// ---------- Canonicalization invariants (mirror of EML's I2 audit) ----------

static_assert(priority_of_disc(disc_v<Undef>)  == 0, "Undef priority");
static_assert(priority_of_disc(disc_v<Var2>)   == 2, "Var2 priority (new vs EML)");
static_assert(priority_of_disc(disc_v<Mul>)    == 3, "Mul priority (compound default)");
static_assert(!commutative_needs_swap(disc_v<Var0>, 5, disc_v<Var2>, 7),
              "Var0 (idx 5) precedes Var2 (idx 7) within band 2");
static_assert(commutative_needs_swap(disc_v<Var2>, 7, disc_v<Var0>, 5),
              "Var2 idx 7 must swap past Var0 idx 5");

}  // namespace syntax::tt
