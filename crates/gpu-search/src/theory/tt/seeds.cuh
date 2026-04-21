#pragma once

// theory::tt  — canonical seed declarations for the TT basis.
//
// Mirror of theory::eml::seeds plus CanonVar2. Each seed names a fixed
// pool slot and the Node it initializes. If a GPU backend for TT is
// added, `CANONICAL_NODES` is the array `init_state` copies into every
// thread's pool.

#include "../../syntax/tt/expr.cuh"

namespace theory::tt {

template <syntax::tt::Kind K, uint8_t Index, int8_t C1 = 0, uint8_t C2 = 0>
struct CanonicalSeed {
    using kind = K;
    static constexpr uint8_t idx = Index;

    [[nodiscard]] __forceinline__ static constexpr syntax::tt::Node node() {
        return {syntax::tt::disc_v<K>, C1, C2};
    }

    [[nodiscard]] __forceinline__ static constexpr syntax::tt::Expr expr() {
        return syntax::tt::Id<K>(idx).erase();
    }
};

using CanonUndef   = CanonicalSeed<syntax::tt::Undef,  0>;
using CanonRatZero = CanonicalSeed<syntax::tt::Rat,    1, 0, 0>;
using CanonRatOne  = CanonicalSeed<syntax::tt::Rat,    2, 1, 0>;
using CanonNegInf  = CanonicalSeed<syntax::tt::NegInf, 3>;
using CanonPosInf  = CanonicalSeed<syntax::tt::PosInf, 4>;
using CanonVar0    = CanonicalSeed<syntax::tt::Var0,   5>;
using CanonVar1    = CanonicalSeed<syntax::tt::Var1,   6>;
using CanonVar2    = CanonicalSeed<syntax::tt::Var2,   7>;

static constexpr syntax::tt::Node CANONICAL_NODES[] = {
    CanonUndef::node(),
    CanonRatZero::node(),
    CanonRatOne::node(),
    CanonNegInf::node(),
    CanonPosInf::node(),
    CanonVar0::node(),
    CanonVar1::node(),
    CanonVar2::node(),
};

static constexpr uint8_t CANONICAL_COUNT =
    static_cast<uint8_t>(sizeof(CANONICAL_NODES) / sizeof(CANONICAL_NODES[0]));

static_assert(CanonUndef::idx == 0);
static_assert(CanonVar2::idx == 7);
static_assert(CANONICAL_COUNT == 8);

static constexpr syntax::tt::Expr EXPR_UNDEF    = CanonUndef::expr();
static constexpr syntax::tt::Expr EXPR_RAT_ZERO = CanonRatZero::expr();
static constexpr syntax::tt::Expr EXPR_RAT_ONE  = CanonRatOne::expr();
static constexpr syntax::tt::Expr EXPR_NEGINF   = CanonNegInf::expr();
static constexpr syntax::tt::Expr EXPR_POSINF   = CanonPosInf::expr();
static constexpr syntax::tt::Expr EXPR_VAR0     = CanonVar0::expr();
static constexpr syntax::tt::Expr EXPR_VAR1     = CanonVar1::expr();
static constexpr syntax::tt::Expr EXPR_VAR2     = CanonVar2::expr();

template <class Canon>
consteval bool canonical_seed_is_consistent() {
    using K = typename Canon::kind;
    constexpr syntax::tt::Node seeded = Canon::node();
    constexpr syntax::tt::Node stored = CANONICAL_NODES[Canon::idx];
    constexpr syntax::tt::Expr expr = Canon::expr();

    return stored.disc() == seeded.disc()
        && stored.c1() == seeded.c1()
        && stored.c2() == seeded.c2()
        && expr.idx() == Canon::idx
        && expr.disc() == syntax::tt::disc_v<K>;
}

static_assert(canonical_seed_is_consistent<CanonUndef>());
static_assert(canonical_seed_is_consistent<CanonRatZero>());
static_assert(canonical_seed_is_consistent<CanonRatOne>());
static_assert(canonical_seed_is_consistent<CanonNegInf>());
static_assert(canonical_seed_is_consistent<CanonPosInf>());
static_assert(canonical_seed_is_consistent<CanonVar0>());
static_assert(canonical_seed_is_consistent<CanonVar1>());
static_assert(canonical_seed_is_consistent<CanonVar2>());

}  // namespace theory::tt
