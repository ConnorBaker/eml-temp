#pragma once

#include "term_rewrite_core.cuh"

// EML-specific language declaration built on top of the reusable typed
// term-rewrite core. Future bases can define their own constructor set,
// Kinds registry, canonical seeds, and handles in a sibling header
// while reusing the same core machinery.

// Constructor types (no enum - each constructor is a C++ type).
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

// std::tuple used as a type list (never instantiated).
using Kinds = std::tuple<Undef, NegInf, PosInf, Var0, Var1,
                         Rat, Exp, Ln, Recip, Sub, Add, Mul>;

// KindTraits<K>: metadata view over the constructor type. The constructor
// type itself carries arity/commutativity/finiteness/singleton metadata;
// KindTraits only adds the discriminator derived from the type-list order.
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

class Expr;

template <Kind K>
class Id;

// Expr: erased handle (2 bytes). Packs discriminator (high byte) and
// pool index (low byte) in a uint16_t for single-instruction equality.
class Expr {
    union {
        struct { uint8_t _idx; uint8_t _disc; };
        uint16_t _bits;
    };
    constexpr Expr(uint8_t idx, uint8_t disc) : _idx(idx), _disc(disc) {}
public:
    Expr() = default;

    template <Kind K>
    constexpr Expr(Id<K> id) : Expr(id.idx(), disc_v<K>) {}

    [[nodiscard]] __forceinline__ constexpr uint8_t idx()  const { return _idx; }
    [[nodiscard]] __forceinline__ constexpr uint8_t disc() const { return _disc; }

    [[nodiscard]] __forceinline__ constexpr bool operator==(Expr o) const { return _bits == o._bits; }
    [[nodiscard]] __forceinline__ constexpr bool operator!=(Expr o) const { return _bits != o._bits; }

    template <Kind K>
    [[nodiscard]] __forceinline__ constexpr bool holds() const { return _disc == disc_v<K>; }

    template <Kind K>
    [[nodiscard]] __forceinline__ constexpr Id<K> as() const { return Id<K>{_idx}; }

    [[nodiscard]] __forceinline__ static constexpr Expr _from_raw(uint8_t disc, uint8_t idx) {
        return Expr(idx, disc);
    }
};

// Id<K>: typed handle carrying the constructor type at compile time.
// Stores only a pool index. The discriminator is known statically from K.
template <Kind K>
class Id {
    uint8_t _idx;
public:
    using kind = K;

    Id() = default;
    explicit constexpr Id(uint8_t idx) : _idx(idx) {}

    [[nodiscard]] __forceinline__ constexpr uint8_t idx() const { return _idx; }
    [[nodiscard]] __forceinline__ constexpr bool operator==(Id o) const { return _idx == o._idx; }
    [[nodiscard]] __forceinline__ constexpr Expr erase() const { return Expr(*this); }
};

// Unified pool entry (uint32_t packed).
class Node {
    union {
        struct { uint8_t _disc; uint8_t _c1; uint8_t _c2; uint8_t _pad; };
        uint32_t _bits;
    };
public:
    Node() = default;
    constexpr Node(uint8_t disc, int8_t c1, uint8_t c2)
        : _disc(disc), _c1(static_cast<uint8_t>(c1)), _c2(c2), _pad(0) {}

    [[nodiscard]] __forceinline__ constexpr uint8_t disc() const { return _disc; }
    [[nodiscard]] __forceinline__ constexpr uint8_t c1()   const { return _c1; }
    [[nodiscard]] __forceinline__ constexpr uint8_t c2()   const { return _c2; }
    [[nodiscard]] __forceinline__ constexpr int8_t  rat()  const { return static_cast<int8_t>(_c1); }
    [[nodiscard]] __forceinline__ constexpr bool operator==(Node o) const { return _bits == o._bits; }

    [[nodiscard]] __forceinline__ constexpr Expr to_expr(uint8_t idx) const {
        return Expr::_from_raw(_disc, idx);
    }
};

// Canonical constants (pre-allocated at fixed pool indices). The canonical
// slots are declared once here; both the named Expr constants and init_state
// derive from the same declarations.
template <Kind K, uint8_t Index, int8_t C1 = 0, uint8_t C2 = 0>
struct CanonicalSeed {
    using kind = K;
    static constexpr uint8_t idx = Index;

    [[nodiscard]] __forceinline__ static constexpr Node node() {
        return {disc_v<K>, C1, C2};
    }

    [[nodiscard]] __forceinline__ static constexpr Expr expr() {
        return Id<K>(idx).erase();
    }
};

using CanonUndef   = CanonicalSeed<Undef,  0>;
using CanonRatZero = CanonicalSeed<Rat,    1, 0, 0>;
using CanonRatOne  = CanonicalSeed<Rat,    2, 1, 0>;
using CanonNegInf  = CanonicalSeed<NegInf, 3>;
using CanonPosInf  = CanonicalSeed<PosInf, 4>;
using CanonVar0    = CanonicalSeed<Var0,   5>;
using CanonVar1    = CanonicalSeed<Var1,   6>;

static constexpr __device__ Node CANONICAL_NODES[] = {
    CanonUndef::node(),
    CanonRatZero::node(),
    CanonRatOne::node(),
    CanonNegInf::node(),
    CanonPosInf::node(),
    CanonVar0::node(),
    CanonVar1::node(),
};

static constexpr uint8_t CANONICAL_COUNT =
    static_cast<uint8_t>(sizeof(CANONICAL_NODES) / sizeof(CANONICAL_NODES[0]));

static_assert(CanonUndef::idx == 0);
static_assert(CanonRatZero::idx == 1);
static_assert(CanonRatOne::idx == 2);
static_assert(CanonNegInf::idx == 3);
static_assert(CanonPosInf::idx == 4);
static_assert(CanonVar0::idx == 5);
static_assert(CanonVar1::idx == 6);
static_assert(CANONICAL_COUNT == 7);
static_assert(CanonVar1::idx + 1 == CANONICAL_COUNT);

static constexpr __device__ Expr EXPR_UNDEF    = CanonUndef::expr();
static constexpr __device__ Expr EXPR_RAT_ZERO = CanonRatZero::expr();
static constexpr __device__ Expr EXPR_RAT_ONE  = CanonRatOne::expr();
static constexpr __device__ Expr EXPR_NEGINF   = CanonNegInf::expr();
static constexpr __device__ Expr EXPR_POSINF   = CanonPosInf::expr();
static constexpr __device__ Expr EXPR_VAR0     = CanonVar0::expr();
static constexpr __device__ Expr EXPR_VAR1     = CanonVar1::expr();

template <class Canon>
consteval bool canonical_seed_is_consistent() {
    using K = typename Canon::kind;
    constexpr Node seeded = Canon::node();
    constexpr Node stored = CANONICAL_NODES[Canon::idx];
    constexpr Expr expr = Canon::expr();

    return stored.disc() == seeded.disc()
        && stored.c1() == seeded.c1()
        && stored.c2() == seeded.c2()
        && expr.idx() == Canon::idx
        && expr.disc() == disc_v<K>;
}

static_assert(canonical_seed_is_consistent<CanonUndef>());
static_assert(canonical_seed_is_consistent<CanonRatZero>());
static_assert(canonical_seed_is_consistent<CanonRatOne>());
static_assert(canonical_seed_is_consistent<CanonNegInf>());
static_assert(canonical_seed_is_consistent<CanonPosInf>());
static_assert(canonical_seed_is_consistent<CanonVar0>());
static_assert(canonical_seed_is_consistent<CanonVar1>());
