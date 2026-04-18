#pragma once

// syntax::eml  — erased Expr handle, typed Id<K>, and packed Node entry.
//
// These are runtime handle types used by the pool and every kernel-level
// operation. They are part of the syntax layer because they are keyed on
// `Kinds` / `disc_v<K>` from `kinds.cuh`.

#include "kinds.cuh"

namespace syntax::eml {

class Expr;

template <Kind K>
class Id;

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

}  // namespace syntax::eml
