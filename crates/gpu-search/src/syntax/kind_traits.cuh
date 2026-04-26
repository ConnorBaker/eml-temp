#pragma once

// syntax  — generic kind traits parameterized on a basis's Kinds tuple.
//
// `KindTraitsFor<Kinds, K>` inherits from K (picking up is_unary /
// is_binary / is_commutative / is_finite / is_singleton from the
// KindBase<Options> mixin) and adds the discriminator `disc =
// index_of_v<K, Kinds>`.
//
// `KindBaseC<K>` is the concept every Kind tag satisfies — it just
// checks the five `is_*` bool members inherited from `KindBase`. The
// concept is basis-agnostic: it describes the STRUCTURE of a Kind, not
// its membership in any particular Kinds universe.
//
// `KindOf<Kinds, K>` layers the universe check on top — it additionally
// requires `disc` to resolve, which means K must be a member of `Kinds`.
// Per-basis namespaces declare an aliased `concept Kind = KindOf<Kinds,
// K>;` so call sites can keep writing unadorned `Kind K`.
//
// All per-basis kinds.cuh headers used to hand-roll these definitions
// verbatim; with the factoring here they shrink to a Kinds-tuple
// declaration plus one `using`/`concept` alias.

#include <concepts>
#include <cstdint>
#include <tuple>
#include <type_traits>

#include "core.cuh"

namespace syntax {

// Generic KindTraits: inherits is_*_v members from K (via KindBase),
// plus computes disc via index_of_v against the Kinds tuple.
template <class Kinds, class K>
struct KindTraitsFor : K {
    static constexpr uint8_t disc = index_of_v<K, Kinds>;
};

// Structural concept: K exposes the five bool members KindBase provides.
// Basis-agnostic — does NOT check Kinds membership.
template <class K>
concept KindBaseC = requires {
    { K::is_unary }       -> std::same_as<const bool&>;
    { K::is_binary }      -> std::same_as<const bool&>;
    { K::is_commutative } -> std::same_as<const bool&>;
    { K::is_finite }      -> std::same_as<const bool&>;
    { K::is_singleton }   -> std::same_as<const bool&>;
};

// Universe concept: K is a KindBase AND is in the `Kinds` tuple (so
// `disc` resolves to a valid index). Per-basis `Kind` concepts alias
// to `KindOf<BasisKinds, K>`.
template <class Kinds, class K>
concept KindOf = KindBaseC<K> && requires {
    { KindTraitsFor<Kinds, K>::disc } -> std::same_as<const uint8_t&>;
};

// Audit helper: every K in the tuple must satisfy KindBaseC. Per-basis
// kinds.cuh headers static_assert against this after declaring Kinds.
template <class Kinds, class... Ks>
constexpr bool all_kinds(std::tuple<Ks...>) {
    return ((KindOf<Kinds, Ks>) && ...);
}

// Runtime lookup table derived from a basis's Kinds tuple. Device
// code that only has a pool node's discriminator can ask for arity /
// value-ness / commutativity without duplicating per-basis disc
// schedules. The arrays are local constexpr so each kernel
// instantiation specializes to its basis and NVCC can fold the lookup
// just like the old hand-written range checks.
template <class Kinds>
struct RuntimeKindTable;

template <class... Ks>
struct RuntimeKindTable<std::tuple<Ks...>> {
    static constexpr uint8_t count = static_cast<uint8_t>(sizeof...(Ks));

    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr uint8_t arity(uint8_t disc) {
        constexpr uint8_t table[] = {
            static_cast<uint8_t>(Ks::is_binary ? 2 : (Ks::is_unary ? 1 : 0))...
        };
        return table[disc];
    }

    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr bool is_value(uint8_t disc) {
        constexpr bool table[] = {
            (!Ks::is_singleton && !Ks::is_unary && !Ks::is_binary)...
        };
        return table[disc];
    }

    [[nodiscard]] __forceinline__ __host__ __device__
    static constexpr bool is_commutative(uint8_t disc) {
        constexpr bool table[] = { Ks::is_commutative... };
        return table[disc];
    }
};

}  // namespace syntax
