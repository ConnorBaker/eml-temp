#pragma once

// syntax::eml::*  — pure kind tags for the EML basis.
//
// Tag structs + the `Kinds` tuple are the only basis-unique parts.
// `KindTraits` / `Kind` concept / `is_*_v` predicates come from the
// generic `syntax::KindTraitsFor<Kinds, K>` machinery in
// `syntax/kind_traits.cuh`.
//
// Runtime handle types (Expr, Id, Node) live in the sibling `expr.cuh`
// (also thin aliases into the library). Rewrite-library
// Arity/KindsAllowed specializations live in `arity.cuh`.

#include <string_view>

#include "../core.cuh"
#include "../kind_traits.cuh"

namespace syntax::eml {

// Each kind exposes a `static constexpr std::string_view egglog_name` —
// the symbol used when rendering rules to `.egg` via
// `rewrite::renderers::EgglogGenerator`. Keeping the names on the kind
// tags keeps the renderer basis-neutral: per-theory alias headers
// (`theory::eml` using these kinds) inherit the names automatically,
// and any renamed kind surfaces as a compile error at the renderer
// site rather than silent drift in downstream `.egg` output.

struct Undef  : NullaryKind<nonfinite_t> {
    static constexpr std::string_view egglog_name = "Undef";
};
struct NegInf : NullaryKind<nonfinite_t> {
    static constexpr std::string_view egglog_name = "NegInf";
};
struct PosInf : NullaryKind<nonfinite_t> {
    static constexpr std::string_view egglog_name = "PosInf";
};
struct Var0   : NullaryKind<finite_t> {
    static constexpr std::string_view egglog_name = "Var0";
};
struct Var1   : NullaryKind<finite_t> {
    static constexpr std::string_view egglog_name = "Var1";
};
struct Rat    : ValueKind<finite_t> {
    static constexpr std::string_view egglog_name = "Rat";
};
struct Exp    : UnaryKind<finite_t> {
    static constexpr std::string_view egglog_name = "Exp";
};
struct Ln     : UnaryKind<finite_t> {
    static constexpr std::string_view egglog_name = "Ln";
};
struct Recip  : UnaryKind<finite_t> {
    static constexpr std::string_view egglog_name = "Recip";
};
struct Sub    : BinaryKind<finite_t> {
    static constexpr std::string_view egglog_name = "Sub";
};
struct Add    : BinaryKind<finite_t, commutative_t> {
    static constexpr std::string_view egglog_name = "Add";
};
struct Mul    : BinaryKind<finite_t, commutative_t> {
    static constexpr std::string_view egglog_name = "Mul";
};

using Kinds = std::tuple<Undef, NegInf, PosInf, Var0, Var1,
                         Rat, Exp, Ln, Recip, Sub, Add, Mul>;

template <class K>
using KindTraits = syntax::KindTraitsFor<Kinds, K>;

template <class K>
concept Kind = syntax::KindOf<Kinds, K>;

static_assert(syntax::all_kinds<Kinds>(Kinds{}),
              "every type in Kinds must satisfy KindOf<Kinds, K>");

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

// Pure swap-decision used by `intern_binary`. Extracted so the
// canonicalization rule is callable at compile time and can be
// property-tested via static_asserts below. A `true` return means
// intern_binary should swap children to canonicalize.
//
// Rule: lower priority class wins position 0; within a priority
// class, lower pool idx wins position 0.
[[nodiscard]] __forceinline__ __host__ __device__
constexpr bool commutative_needs_swap(uint8_t a_disc, uint8_t a_idx,
                                      uint8_t b_disc, uint8_t b_idx) {
    const uint8_t a_pri = priority_of_disc(a_disc);
    const uint8_t b_pri = priority_of_disc(b_disc);
    return (a_pri > b_pri) || (a_pri == b_pri && a_idx > b_idx);
}

// ---------- Canonicalization invariants (I2 property audit) ----------
//
// Compile-time property tests for `commutative_needs_swap`. These
// encode DESIGN §"Canonical child ordering" (lines 160-195) as
// static_assertions so a regression in the priority table or swap
// rule surfaces at compile time, not as a mysterious K-count drift.

// Well-formed priority table: monotone across priority bands.
static_assert(priority_of_disc(disc_v<Undef>)  == 0, "Undef priority");
static_assert(priority_of_disc(disc_v<NegInf>) == 0, "NegInf priority");
static_assert(priority_of_disc(disc_v<PosInf>) == 0, "PosInf priority");
static_assert(priority_of_disc(disc_v<Rat>)    == 1, "Rat priority");
static_assert(priority_of_disc(disc_v<Var0>)   == 2, "Var0 priority");
static_assert(priority_of_disc(disc_v<Var1>)   == 2, "Var1 priority");
static_assert(priority_of_disc(disc_v<Mul>)    == 3, "Mul priority (compound default)");
static_assert(priority_of_disc(disc_v<Recip>)  == 3, "Recip priority (compound default)");

// Across-band: lower priority kind always wins position 0 regardless of idx.
static_assert(!commutative_needs_swap(disc_v<Rat>, 9,  disc_v<Mul>, 0),
              "Rat (pri 1) must precede Mul (pri 3) even with higher idx");
static_assert( commutative_needs_swap(disc_v<Mul>, 0,  disc_v<Rat>, 9),
              "Mul (pri 3) must be swapped past Rat (pri 1)");
static_assert(!commutative_needs_swap(disc_v<Undef>, 5, disc_v<Var0>, 0),
              "Undef (pri 0) must precede Var0 (pri 2) even with higher idx");

// Within-band: lower idx wins.
static_assert(!commutative_needs_swap(disc_v<Mul>, 3, disc_v<Recip>, 7),
              "Same priority class (3): idx 3 precedes idx 7");
static_assert( commutative_needs_swap(disc_v<Recip>, 7, disc_v<Mul>, 3),
              "Same priority class (3): idx 7 must be swapped past idx 3");

// I2 antisymmetry (for distinct (disc, idx) pairs):
//   needs_swap(a, b) XOR needs_swap(b, a) is TRUE
//   (exactly one of the two orderings is canonical).
static_assert(commutative_needs_swap(disc_v<Mul>, 5, disc_v<Rat>, 2)
           != commutative_needs_swap(disc_v<Rat>, 2, disc_v<Mul>, 5),
              "commutative_needs_swap must be antisymmetric");
static_assert(commutative_needs_swap(disc_v<Var0>, 3, disc_v<Var1>, 1)
           != commutative_needs_swap(disc_v<Var1>, 1, disc_v<Var0>, 3),
              "commutative_needs_swap must be antisymmetric within band");

// Reflexive case: identical (disc, idx) → no swap needed (intern_binary
// for Op(x, x) is always fine in either argument order).
static_assert(!commutative_needs_swap(disc_v<Var0>, 7, disc_v<Var0>, 7),
              "identical (disc, idx) must not trigger swap");

}  // namespace syntax::eml
