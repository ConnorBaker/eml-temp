#pragma once

// theory::common  — generic `CanonicalSeed<Kinds, K, Index, C1, C2>`
// template and a self-consistency audit. Per-basis
// `theory/<basis>/seeds.cuh` headers instantiate the template for
// each canonical pool slot plus declare the `CANONICAL_NODES` array +
// `EXPR_*` aliases — the basis-specific bits. The template machinery
// itself used to live duplicated in every basis's seeds.cuh.

#include <cstdint>

#include "../../syntax/expr.cuh"
#include "../../syntax/kind_traits.cuh"

namespace theory::common {

// CanonicalSeed binds a Kind K to a fixed pool slot (Index) and a
// Node payload (C1, C2). `node()` returns the Node stored at that
// slot; `expr()` returns the Expr handle pointing at it. C1/C2
// default to 0 for nullary / singleton kinds; parametric value
// kinds (e.g. Rat) pass the stored value as C1.
template <class Kinds, class K, uint8_t Index, int8_t C1 = 0, uint8_t C2 = 0>
struct CanonicalSeed {
    using kind = K;
    static constexpr uint8_t idx = Index;

    [[nodiscard]] __forceinline__ static constexpr syntax::Node<Kinds> node() {
        return {syntax::KindTraitsFor<Kinds, K>::disc, C1, C2};
    }

    [[nodiscard]] __forceinline__ static constexpr syntax::BasicExpr<Kinds> expr() {
        return syntax::BasicId<Kinds, K>(idx).erase();
    }
};

// Self-consistency audit: the Canon's `node()` disc must match its
// Kind's position in the Kinds tuple, and `expr()` must agree on
// (disc, idx). Catches cases where the wrong Kind or Index was
// passed to the template. A COMPLEMENTARY audit in each basis's
// seeds.cuh checks that `CANONICAL_NODES[Canon::idx] == Canon::node()`
// — that one can't be generic because the array is a namespace-scope
// constexpr variable, not a template parameter.
template <class Kinds, class Canon>
consteval bool canonical_seed_self_consistent() {
    using K = typename Canon::kind;
    constexpr syntax::Node<Kinds> seeded = Canon::node();
    constexpr syntax::BasicExpr<Kinds> expr = Canon::expr();

    return seeded.disc() == syntax::KindTraitsFor<Kinds, K>::disc
        && expr.idx() == Canon::idx
        && expr.disc() == syntax::KindTraitsFor<Kinds, K>::disc;
}

}  // namespace theory::common
