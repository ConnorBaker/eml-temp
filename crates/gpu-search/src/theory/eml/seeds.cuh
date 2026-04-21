#pragma once

// theory::eml  — canonical seed declarations. Each seed names a fixed
// pool slot and the Node it is initialized to. `CANONICAL_NODES` is the
// array `init_state` copies into every thread's pool.
//
// The generic `CanonicalSeed<Kinds, K, idx, c1, c2>` template +
// `canonical_seed_is_consistent` audit live in
// `theory/common/canonical_seed.cuh`; this file binds them to EML's
// Kinds universe and emits the basis-specific seed list.

#include "../../syntax/eml/expr.cuh"
#include "../common/canonical_seed.cuh"

namespace theory::eml {

template <syntax::eml::Kind K, uint8_t Index, int8_t C1 = 0, uint8_t C2 = 0>
using CanonicalSeed = theory::common::CanonicalSeed<syntax::eml::Kinds, K, Index, C1, C2>;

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

// Self-consistency (library): seed's node disc matches Kind's position
// in Kinds, and expr agrees on (disc, idx). `canonical_seed_self_consistent`
// lives in theory/common/canonical_seed.cuh.
static_assert(theory::common::canonical_seed_self_consistent<syntax::eml::Kinds, CanonUndef>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::eml::Kinds, CanonRatZero>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::eml::Kinds, CanonRatOne>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::eml::Kinds, CanonNegInf>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::eml::Kinds, CanonPosInf>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::eml::Kinds, CanonVar0>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::eml::Kinds, CanonVar1>());

// Array-consistency: CANONICAL_NODES[Canon::idx] matches the declared
// node() for each seed. Can't be generic because CANONICAL_NODES is a
// namespace-scope constexpr, not a template parameter.
static_assert(CANONICAL_NODES[CanonUndef::idx]   == CanonUndef::node());
static_assert(CANONICAL_NODES[CanonRatZero::idx] == CanonRatZero::node());
static_assert(CANONICAL_NODES[CanonRatOne::idx]  == CanonRatOne::node());
static_assert(CANONICAL_NODES[CanonNegInf::idx]  == CanonNegInf::node());
static_assert(CANONICAL_NODES[CanonPosInf::idx]  == CanonPosInf::node());
static_assert(CANONICAL_NODES[CanonVar0::idx]    == CanonVar0::node());
static_assert(CANONICAL_NODES[CanonVar1::idx]    == CanonVar1::node());

}  // namespace theory::eml
