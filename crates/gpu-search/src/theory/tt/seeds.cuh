#pragma once

// theory::tt  — canonical seed declarations for the TT basis.
//
// Mirror of theory::eml::seeds plus CanonVar2. Each seed names a fixed
// pool slot and the Node it initializes. `CANONICAL_NODES` is the
// array a TT backend's `init_state` copies into every thread's pool.
//
// The generic `CanonicalSeed<Kinds, K, idx, c1, c2>` template +
// `canonical_seed_is_consistent` audit live in
// `theory/common/canonical_seed.cuh`.

#include "../../syntax/tt/expr.cuh"
#include "../common/canonical_seed.cuh"

namespace theory::tt {

template <syntax::tt::Kind K, uint8_t Index, int8_t C1 = 0, uint8_t C2 = 0>
using CanonicalSeed = theory::common::CanonicalSeed<syntax::tt::Kinds, K, Index, C1, C2>;

using CanonUndef   = CanonicalSeed<syntax::tt::Undef,  0>;
using CanonRatZero = CanonicalSeed<syntax::tt::Rat,    1, 0, 0>;
using CanonRatOne  = CanonicalSeed<syntax::tt::Rat,    2, 1, 0>;
using CanonNegInf  = CanonicalSeed<syntax::tt::NegInf, 3>;
using CanonPosInf  = CanonicalSeed<syntax::tt::PosInf, 4>;
using CanonVar0    = CanonicalSeed<syntax::tt::Var0,   5>;
using CanonVar1    = CanonicalSeed<syntax::tt::Var1,   6>;
using CanonVar2    = CanonicalSeed<syntax::tt::Var2,   7>;

static constexpr __device__ syntax::tt::Node CANONICAL_NODES[] = {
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

static constexpr __device__ syntax::tt::Expr EXPR_UNDEF    = CanonUndef::expr();
static constexpr __device__ syntax::tt::Expr EXPR_RAT_ZERO = CanonRatZero::expr();
static constexpr __device__ syntax::tt::Expr EXPR_RAT_ONE  = CanonRatOne::expr();
static constexpr __device__ syntax::tt::Expr EXPR_NEGINF   = CanonNegInf::expr();
static constexpr __device__ syntax::tt::Expr EXPR_POSINF   = CanonPosInf::expr();
static constexpr __device__ syntax::tt::Expr EXPR_VAR0     = CanonVar0::expr();
static constexpr __device__ syntax::tt::Expr EXPR_VAR1     = CanonVar1::expr();
static constexpr __device__ syntax::tt::Expr EXPR_VAR2     = CanonVar2::expr();

static_assert(theory::common::canonical_seed_self_consistent<syntax::tt::Kinds, CanonUndef>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::tt::Kinds, CanonRatZero>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::tt::Kinds, CanonRatOne>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::tt::Kinds, CanonNegInf>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::tt::Kinds, CanonPosInf>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::tt::Kinds, CanonVar0>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::tt::Kinds, CanonVar1>());
static_assert(theory::common::canonical_seed_self_consistent<syntax::tt::Kinds, CanonVar2>());

static_assert(CANONICAL_NODES[CanonUndef::idx]   == CanonUndef::node());
static_assert(CANONICAL_NODES[CanonRatZero::idx] == CanonRatZero::node());
static_assert(CANONICAL_NODES[CanonRatOne::idx]  == CanonRatOne::node());
static_assert(CANONICAL_NODES[CanonNegInf::idx]  == CanonNegInf::node());
static_assert(CANONICAL_NODES[CanonPosInf::idx]  == CanonPosInf::node());
static_assert(CANONICAL_NODES[CanonVar0::idx]    == CanonVar0::node());
static_assert(CANONICAL_NODES[CanonVar1::idx]    == CanonVar1::node());
static_assert(CANONICAL_NODES[CanonVar2::idx]    == CanonVar2::node());

}  // namespace theory::tt
