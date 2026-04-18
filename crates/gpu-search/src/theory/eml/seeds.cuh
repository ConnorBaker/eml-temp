#pragma once

// theory::eml  — canonical seed declarations. Each seed names a fixed
// pool slot and the Node it is initialized to. `CANONICAL_NODES` is the
// array `init_state` copies into every thread's pool.

#include "../../syntax/eml/expr.cuh"

namespace theory::eml {

template <syntax::eml::Kind K, uint8_t Index, int8_t C1 = 0, uint8_t C2 = 0>
struct CanonicalSeed {
    using kind = K;
    static constexpr uint8_t idx = Index;

    [[nodiscard]] __forceinline__ static constexpr syntax::eml::Node node() {
        return {syntax::eml::disc_v<K>, C1, C2};
    }

    [[nodiscard]] __forceinline__ static constexpr syntax::eml::Expr expr() {
        return syntax::eml::Id<K>(idx).erase();
    }
};

using CanonUndef   = CanonicalSeed<syntax::eml::Undef,  0>;
using CanonRatZero = CanonicalSeed<syntax::eml::Rat,    1, 0, 0>;
using CanonRatOne  = CanonicalSeed<syntax::eml::Rat,    2, 1, 0>;
using CanonNegInf  = CanonicalSeed<syntax::eml::NegInf, 3>;
using CanonPosInf  = CanonicalSeed<syntax::eml::PosInf, 4>;
using CanonVar0    = CanonicalSeed<syntax::eml::Var0,   5>;
using CanonVar1    = CanonicalSeed<syntax::eml::Var1,   6>;

static constexpr __device__ syntax::eml::Node CANONICAL_NODES[] = {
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

static constexpr __device__ syntax::eml::Expr EXPR_UNDEF    = CanonUndef::expr();
static constexpr __device__ syntax::eml::Expr EXPR_RAT_ZERO = CanonRatZero::expr();
static constexpr __device__ syntax::eml::Expr EXPR_RAT_ONE  = CanonRatOne::expr();
static constexpr __device__ syntax::eml::Expr EXPR_NEGINF   = CanonNegInf::expr();
static constexpr __device__ syntax::eml::Expr EXPR_POSINF   = CanonPosInf::expr();
static constexpr __device__ syntax::eml::Expr EXPR_VAR0     = CanonVar0::expr();
static constexpr __device__ syntax::eml::Expr EXPR_VAR1     = CanonVar1::expr();

template <class Canon>
consteval bool canonical_seed_is_consistent() {
    using K = typename Canon::kind;
    constexpr syntax::eml::Node seeded = Canon::node();
    constexpr syntax::eml::Node stored = CANONICAL_NODES[Canon::idx];
    constexpr syntax::eml::Expr expr = Canon::expr();

    return stored.disc() == seeded.disc()
        && stored.c1() == seeded.c1()
        && stored.c2() == seeded.c2()
        && expr.idx() == Canon::idx
        && expr.disc() == syntax::eml::disc_v<K>;
}

static_assert(canonical_seed_is_consistent<CanonUndef>());
static_assert(canonical_seed_is_consistent<CanonRatZero>());
static_assert(canonical_seed_is_consistent<CanonRatOne>());
static_assert(canonical_seed_is_consistent<CanonNegInf>());
static_assert(canonical_seed_is_consistent<CanonPosInf>());
static_assert(canonical_seed_is_consistent<CanonVar0>());
static_assert(canonical_seed_is_consistent<CanonVar1>());

}  // namespace theory::eml
