#pragma once

// syntax  — generic handle types (`BasicExpr<Kinds>`, `BasicId<Kinds,
// K>`, `Node<Kinds>`) keyed on a Kinds tuple. Per-basis namespaces
// alias these to their concrete Kinds so call sites keep writing
// `Expr` / `Id<K>` / `Node` unadorned.
//
// Design rationale: all three handle types were previously duplicated
// per basis (same unions, same bit layouts, same template methods)
// because `disc_v<K>` resolved against a namespace-local Kinds tuple.
// Factoring here parameterizes the handle types on Kinds directly;
// `disc_v<K>` resolution moves into `KindTraitsFor<Kinds, K>::disc`.
//
// `Node<Kinds>::to_expr(idx)` is templated on Kinds so the Node's
// `disc` byte gets lifted into a `BasicExpr<Kinds>` of the right
// flavor. Node's data layout is Kinds-agnostic (disc+c1+c2+pad), but
// carrying the Kinds template param keeps the type system honest —
// an `eml::Node` and `tt::Node` are distinct types even though their
// memory layouts are identical.

#include <cstdint>
#include <type_traits>

#include "kind_traits.cuh"

namespace syntax {

template <class Kinds> class BasicExpr;

template <class Kinds, class K>
class BasicId {
    uint8_t _idx;
public:
    using kind = K;

    BasicId() = default;
    explicit constexpr BasicId(uint8_t idx) : _idx(idx) {}

    [[nodiscard]] __forceinline__ constexpr uint8_t idx() const { return _idx; }
    [[nodiscard]] __forceinline__ constexpr bool operator==(BasicId o) const { return _idx == o._idx; }
    [[nodiscard]] __forceinline__ constexpr BasicExpr<Kinds> erase() const;
};

template <class Kinds>
class BasicExpr {
    union {
        struct { uint8_t _idx; uint8_t _disc; };
        uint16_t _bits;
    };
    constexpr BasicExpr(uint8_t idx, uint8_t disc) : _idx(idx), _disc(disc) {}
public:
    BasicExpr() = default;

    template <class K>
        requires KindOf<Kinds, K>
    constexpr BasicExpr(BasicId<Kinds, K> id)
        : BasicExpr(id.idx(), KindTraitsFor<Kinds, K>::disc) {}

    [[nodiscard]] __forceinline__ constexpr uint8_t idx()  const { return _idx; }
    [[nodiscard]] __forceinline__ constexpr uint8_t disc() const { return _disc; }

    // Runtime uses `_bits == o._bits` (one 16-bit compare); constexpr
    // uses field-wise to avoid reading the inactive `_bits` union
    // member. See `Node::operator==` below for the detailed rationale.
    [[nodiscard]] __forceinline__ constexpr bool operator==(BasicExpr o) const {
        if (std::is_constant_evaluated()) {
            return _idx == o._idx && _disc == o._disc;
        }
        return _bits == o._bits;
    }
    [[nodiscard]] __forceinline__ constexpr bool operator!=(BasicExpr o) const {
        return !(*this == o);
    }

    template <class K>
        requires KindOf<Kinds, K>
    [[nodiscard]] __forceinline__ constexpr bool holds() const {
        return _disc == KindTraitsFor<Kinds, K>::disc;
    }

    template <class K>
        requires KindOf<Kinds, K>
    [[nodiscard]] __forceinline__ constexpr BasicId<Kinds, K> as() const {
        return BasicId<Kinds, K>{_idx};
    }

    [[nodiscard]] __forceinline__ static constexpr BasicExpr _from_raw(uint8_t disc, uint8_t idx) {
        return BasicExpr(idx, disc);
    }
};

// Out-of-class erase (now that BasicExpr is complete).
template <class Kinds, class K>
constexpr BasicExpr<Kinds> BasicId<Kinds, K>::erase() const {
    return BasicExpr<Kinds>(*this);
}

// Pool node. Parameterized on Kinds only so `to_expr(idx)` returns the
// right BasicExpr flavor; the data layout is basis-agnostic.
template <class Kinds>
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
    // operator==: runtime path uses the `_bits` uint32_t compare (one
    // 32-bit load + one compare); constexpr path compares fields
    // individually because reading an inactive union member is UB
    // under strict constexpr rules. `std::is_constant_evaluated()`
    // picks the right branch at instantiation. A prior naive fix
    // used only the field-wise form and regressed NCU duration from
    // ~77ms to ~107ms on the K=17 mul search kernel (NVCC didn't
    // fold the three byte compares into a single wide load); the
    // bifurcated form restores the original codegen.
    [[nodiscard]] __forceinline__ constexpr bool operator==(Node o) const {
        if (std::is_constant_evaluated()) {
            return _disc == o._disc && _c1 == o._c1 && _c2 == o._c2;
        }
        return _bits == o._bits;
    }

    [[nodiscard]] __forceinline__ constexpr BasicExpr<Kinds> to_expr(uint8_t idx) const {
        return BasicExpr<Kinds>::_from_raw(_disc, idx);
    }
};

}  // namespace syntax
