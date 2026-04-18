#pragma once

// backend::gpu::eml  — per-(Op, ChildKinds...) Decision-returning
// handlers for EML. Structurally identical to the pre-framework
// `MulCase`/`SubCase`/etc. specializations so the hot-path PTX stays
// identical to the baseline. `InterpretForRuntime` delegates here via
// `EmlBackend::RuntimeDispatch<Op, Ks...>::run(s, cs)`.

#include <concepts>
#include <cstdint>
#include <type_traits>

#include "../../../rewrite_kernel_config.cuh"
#include "../../../syntax/eml/kinds.cuh"
#include "../../../syntax/eml/expr.cuh"
#include "../../../theory/eml/seeds.cuh"
#include "../../../flat_pool_machine.cuh"
#include "../../../term_rewrite_dispatch.cuh"
#include "../decision.cuh"
#include "alg.cuh"

namespace backend::gpu::eml {

// Bring commonly-used types/symbols into scope for this file. Every name
// used below resolves through these; no dependence on global aliases.
using syntax::eml::Expr;
using syntax::eml::Id;
using syntax::eml::Node;
using syntax::eml::Kinds;
using syntax::eml::Undef;
using syntax::eml::NegInf;
using syntax::eml::PosInf;
using syntax::eml::Var0;
using syntax::eml::Var1;
using syntax::eml::Rat;
using syntax::eml::Exp;
using syntax::eml::Ln;
using syntax::eml::Recip;
using syntax::eml::Sub;
using syntax::eml::Add;
using syntax::eml::Mul;
using syntax::eml::disc_v;
using theory::eml::EXPR_UNDEF;
using theory::eml::EXPR_NEGINF;
using theory::eml::EXPR_POSINF;
using theory::eml::EXPR_RAT_ZERO;
using theory::eml::EXPR_RAT_ONE;
using backend::gpu::State;
using backend::gpu::ChildPair;
using backend::gpu::unary_child;
using backend::gpu::binary_children;
using backend::gpu::pool_to_expr;
using backend::gpu::intern;
using backend::gpu::intern_unary;
using backend::gpu::intern_binary;

// kMaxSavedSlots is pinned by the EML theory's Plan set. Current plans
// save at most one Expr across a stage (`Sub(Ln a, Ln b)` saves `a` while
// it reciprocates `b`). We allocate two slots for headroom.
constexpr size_t kMaxSavedSlots = 2;

using SavedFrame = backend::gpu::SavedFrameN<kMaxSavedSlots>;
using Decision   = backend::gpu::DecisionT<SavedFrame>;

struct Frame { uint8_t kont_index; SavedFrame saved; };

// Forward declarations of the Kont tuple and kont indexing, populated in
// `supported_shapes.cuh`.
struct KontLn;
struct KontMul;
struct KontRecipMul;
struct KontMulLn;
struct KontNeg;

using Konts = std::tuple<KontLn, KontMul, KontRecipMul, KontMulLn, KontNeg>;

template <class K>
inline constexpr uint8_t kont_index_v = detail::index_of<K, Konts>::value;

// ---------- Factories packaged for this concrete Decision type. ----------
[[nodiscard]] __forceinline__ __device__
Decision done(Expr v) {
    Decision d{}; d.kind = Decision::DONE; d.val = v; return d;
}

template <class A>
[[nodiscard]] __forceinline__ __device__
Decision tail(Expr x, Expr y = {}) {
    Decision d{};
    d.kind = Decision::TAIL;
    d.alg  = alg_index_v<A>;
    d.val  = x;
    d.arg2 = y;
    return d;
}

template <class A, class K>
[[nodiscard]] __forceinline__ __device__
Decision call(Expr x, Expr saved, Expr y = {}) {
    Decision d{};
    d.kind = Decision::CALL;
    d.alg  = alg_index_v<A>;
    d.cont = kont_index_v<K>;
    d.val  = x;
    d.arg2 = y;
    d.frame.slots[0] = saved;
    return d;
}

// --- rat helpers used by constant-eval rules ---
template <class K>
[[nodiscard]] __forceinline__ __device__
int8_t rat_value(const State& s, Id<K> id) {
    static_assert(std::is_same_v<K, Rat>, "rat_value requires Rat");
    return s.pool[id.idx()].rat();
}

[[nodiscard]] __forceinline__ __device__
Expr intern_rat(State* s, int8_t val) {
    return intern(s, disc_v<Rat>, val, 0);
}

[[nodiscard]] __forceinline__ __device__
Expr rat_arith(State* s, int v) {
    if (v < -128 || v > 127) [[unlikely]] { s->overflow = true; return EXPR_UNDEF; }
    return intern_rat(s, static_cast<int8_t>(v));
}

// ---------- Concept helpers ----------
template <class K>
concept ExactInfiniteKind =
    std::same_as<K, NegInf> || std::same_as<K, PosInf>;

template <class K>
concept ExactFiniteKind =
    std::same_as<K, Var0>  || std::same_as<K, Var1> ||
    std::same_as<K, Rat>   || std::same_as<K, Exp>  ||
    std::same_as<K, Ln>    || std::same_as<K, Recip> ||
    std::same_as<K, Sub>   || std::same_as<K, Add>  ||
    std::same_as<K, Mul>;

template <class K>
concept LnInternKind =
    std::same_as<K, Var0>  || std::same_as<K, Var1> ||
    std::same_as<K, Ln>    || std::same_as<K, Recip> ||
    std::same_as<K, Sub>   || std::same_as<K, Add>  ||
    std::same_as<K, Mul>;

template <class K>
concept ExpInternKind =
    std::same_as<K, Var0>  || std::same_as<K, Var1> ||
    std::same_as<K, Exp>   || std::same_as<K, Recip> ||
    std::same_as<K, Sub>   || std::same_as<K, Add>  ||
    std::same_as<K, Mul>;

template <class K>
concept RecipInternKind =
    std::same_as<K, Var0>  || std::same_as<K, Var1> ||
    std::same_as<K, Exp>   || std::same_as<K, Ln>   ||
    std::same_as<K, Sub>   || std::same_as<K, Add>;

template <class Result>
struct HandledCase {
    using result_type = Result;
    static constexpr bool handled = true;
};

template <class K>
struct ReturnExprUndefCase : HandledCase<Expr> {
    [[nodiscard]] __forceinline__ __device__
    static Expr apply(State*, Id<K>) { return EXPR_UNDEF; }
};

template <class K>
struct ReturnExprPosInfCase : HandledCase<Expr> {
    [[nodiscard]] __forceinline__ __device__
    static Expr apply(State*, Id<K>) { return EXPR_POSINF; }
};

template <class K>
struct ReturnExprRatZeroCase : HandledCase<Expr> {
    [[nodiscard]] __forceinline__ __device__
    static Expr apply(State*, Id<K>) { return EXPR_RAT_ZERO; }
};

template <class K>
struct ReturnUnaryChildExprCase : HandledCase<Expr> {
    [[nodiscard]] __forceinline__ __device__
    static Expr apply(State* s, Id<K> x) { return unary_child(*s, x); }
};

template <class K, class Op>
struct InternUnaryExprCase : HandledCase<Expr> {
    [[nodiscard]] __forceinline__ __device__
    static Expr apply(State* s, Id<K> x) { return intern_unary<Op>(s, x.idx()); }
};

template <class K>
struct DoneExprUndefCase : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State*, Id<K>) { return done(EXPR_UNDEF); }
};

template <class K>
struct DoneExprRatZeroCase : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State*, Id<K>) { return done(EXPR_RAT_ZERO); }
};

template <class K>
struct DoneUnaryChildCase : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Id<K> x) { return done(unary_child(*s, x)); }
};

template <class K, class Op>
struct DoneInternUnaryCase : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Id<K> x) { return done(intern_unary<Op>(s, x.idx())); }
};

// ---------- Per-operator case specializations ----------

template <class K>
struct LnCase;

template <class K>
    requires (std::same_as<K, Undef> || std::same_as<K, NegInf>)
struct LnCase<K> : ReturnExprUndefCase<K> {};

template <>
struct LnCase<PosInf> : ReturnExprPosInfCase<PosInf> {};

template <>
struct LnCase<Exp> : ReturnUnaryChildExprCase<Exp> {};

template <>
struct LnCase<Rat> : HandledCase<Expr> {
    [[nodiscard]] __forceinline__ __device__
    static Expr apply(State* s, Id<Rat> x) {
        int8_t v = rat_value(*s, x);
        if (v == 1) return EXPR_RAT_ZERO;
        if (v == 0) return EXPR_NEGINF;
        if (v < 0) [[unlikely]] return EXPR_UNDEF;
        return intern_unary<Ln>(s, x.idx());
    }
};

template <LnInternKind K>
struct LnCase<K> : InternUnaryExprCase<K, Ln> {};

template <class K>
struct ExpCase;

template <>
struct ExpCase<Undef> : ReturnExprUndefCase<Undef> {};

template <>
struct ExpCase<NegInf> : ReturnExprRatZeroCase<NegInf> {};

template <>
struct ExpCase<PosInf> : ReturnExprPosInfCase<PosInf> {};

template <>
struct ExpCase<Ln> : ReturnUnaryChildExprCase<Ln> {};

template <>
struct ExpCase<Rat> : HandledCase<Expr> {
    [[nodiscard]] __forceinline__ __device__
    static Expr apply(State* s, Id<Rat> x) {
        return rat_value(*s, x) == 0 ? EXPR_RAT_ONE
                                     : intern_unary<Exp>(s, x.idx());
    }
};

template <ExpInternKind K>
struct ExpCase<K> : InternUnaryExprCase<K, Exp> {};

template <class K>
struct RecipCase;

template <>
struct RecipCase<Undef> : DoneExprUndefCase<Undef> {};

template <ExactInfiniteKind K>
struct RecipCase<K> : DoneExprRatZeroCase<K> {};

template <>
struct RecipCase<Recip> : DoneUnaryChildCase<Recip> {};

template <>
struct RecipCase<Rat> : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Id<Rat> x) {
        Expr xe = x.erase();
        int8_t v = rat_value(*s, x);
        if (v == 1 || v == -1) return done(xe);
        if (v == 0) [[unlikely]] return done(EXPR_UNDEF);
        return done(intern_unary<Recip>(s, x.idx()));
    }
};

template <>
struct RecipCase<Mul> : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Id<Mul> x) {
        ChildPair p = binary_children(*s, x);
        return call<AlgRecip, KontRecipMul>(pool_to_expr(*s, p.lhs),
                                            pool_to_expr(*s, p.rhs));
    }
};

template <RecipInternKind K>
struct RecipCase<K> : DoneInternUnaryCase<K, Recip> {};

template <class A, class B>
struct MulCase;

template <class A, class B>
    requires (std::same_as<A, Undef> || std::same_as<B, Undef>)
struct MulCase<A, B> : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State*, Id<A>, Id<B>) { return done(EXPR_UNDEF); }
};

template <class A, class B>
    requires (!(std::same_as<A, Undef> || std::same_as<B, Undef>)
              && (ExactInfiniteKind<A> || ExactInfiniteKind<B>))
struct MulCase<A, B> : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Id<A> a, Id<B> b) {
        Expr ae = a.erase(), be = b.erase();
        if (ae == EXPR_RAT_ZERO || be == EXPR_RAT_ZERO) return done(EXPR_UNDEF);

        bool a_neg = std::same_as<A, NegInf>;
        bool b_neg = std::same_as<B, NegInf>;
        if constexpr (std::same_as<A, Rat>) a_neg = rat_value(*s, a) < 0;
        if constexpr (std::same_as<B, Rat>) b_neg = rat_value(*s, b) < 0;
        return done((a_neg != b_neg) ? EXPR_NEGINF : EXPR_POSINF);
    }
};

template <>
struct MulCase<Rat, Rat> : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Id<Rat> a, Id<Rat> b) {
        return done(rat_arith(s,
            static_cast<int>(rat_value(*s, a)) * static_cast<int>(rat_value(*s, b))));
    }
};

template <ExactFiniteKind A, ExactFiniteKind B>
    requires (!(std::same_as<A, Rat> && std::same_as<B, Rat>))
struct MulCase<A, B> : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Id<A> a, Id<B> b) {
        Expr ae = a.erase(), be = b.erase();
        if (ae == EXPR_RAT_ONE) return done(be);
        if (be == EXPR_RAT_ONE) return done(ae);
        if (ae == EXPR_RAT_ZERO || be == EXPR_RAT_ZERO) return done(EXPR_RAT_ZERO);

        if constexpr (std::same_as<A, Rat>) {
            if (rat_value(*s, a) == -1) return tail<AlgSub>(EXPR_RAT_ZERO, be);
        }
        if constexpr (std::same_as<B, Rat>) {
            if (rat_value(*s, b) == -1) return tail<AlgSub>(EXPR_RAT_ZERO, ae);
        }
        if constexpr (std::same_as<A, Recip>) {
            if (unary_child(*s, a) == be) return done(EXPR_RAT_ONE);
        }
        if constexpr (std::same_as<B, Recip>) {
            if (unary_child(*s, b) == ae) return done(EXPR_RAT_ONE);
        }
        return done(intern_binary<Mul>(s, ae, be));
    }
};

template <class A, class B>
struct SubCase;

template <class A, class B>
    requires (std::same_as<A, Undef> || std::same_as<B, Undef>)
struct SubCase<A, B> : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State*, Id<A>, Id<B>) { return done(EXPR_UNDEF); }
};

template <class A, class B>
    requires (!(std::same_as<A, Undef> || std::same_as<B, Undef>)
              && (ExactInfiniteKind<A> || ExactInfiniteKind<B>))
struct SubCase<A, B> : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State*, Id<A>, Id<B>) {
        if constexpr (std::same_as<A, NegInf> && std::same_as<B, NegInf>) return done(EXPR_UNDEF);
        if constexpr (std::same_as<A, PosInf> && std::same_as<B, PosInf>) return done(EXPR_UNDEF);
        if constexpr (std::same_as<B, NegInf>) return done(EXPR_POSINF);
        if constexpr (std::same_as<B, PosInf>) return done(EXPR_NEGINF);
        if constexpr (std::same_as<A, PosInf>) return done(EXPR_POSINF);
        return done(EXPR_NEGINF);
    }
};

template <ExactFiniteKind A, ExactFiniteKind B>
struct SubCase<A, B> : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Id<A> a, Id<B> b) {
        Expr ae = a.erase(), be = b.erase();
        if (ae == be) return done(EXPR_RAT_ZERO);
        if constexpr (std::same_as<A, Rat> && std::same_as<B, Rat>) {
            return done(rat_arith(s,
                static_cast<int>(rat_value(*s, a)) - static_cast<int>(rat_value(*s, b))));
        }
        if (be == EXPR_RAT_ZERO) return done(ae);
        if (ae == EXPR_RAT_ZERO) {
            if constexpr (std::same_as<B, Ln>) {
                return call<AlgRecip, KontLn>(unary_child(*s, b), {});
            }
            if constexpr (std::same_as<B, Sub>) {
                ChildPair p = binary_children(*s, b);
                if (pool_to_expr(*s, p.lhs) == EXPR_RAT_ZERO)
                    return done(pool_to_expr(*s, p.rhs));
            }
        }
        if constexpr (std::same_as<B, Sub>) {
            ChildPair pb = binary_children(*s, b);
            if (pool_to_expr(*s, pb.lhs) == EXPR_RAT_ZERO)
                return tail<AlgAdd>(ae, pool_to_expr(*s, pb.rhs));
            if (ae == pool_to_expr(*s, pb.lhs))
                return done(pool_to_expr(*s, pb.rhs));
        }
        if constexpr (std::same_as<A, Sub>) {
            ChildPair pa = binary_children(*s, a);
            if (pool_to_expr(*s, pa.lhs) == be)
                return tail<AlgSub>(EXPR_RAT_ZERO, pool_to_expr(*s, pa.rhs));
            if (pool_to_expr(*s, pa.lhs) == EXPR_RAT_ZERO)
                return call<AlgAdd, KontNeg>(pool_to_expr(*s, pa.rhs), {}, be);
        }
        if constexpr (std::same_as<A, Sub> && std::same_as<B, Sub>) {
            ChildPair pa = binary_children(*s, a);
            ChildPair pb = binary_children(*s, b);
            if (pa.lhs == pb.lhs)
                return tail<AlgSub>(pool_to_expr(*s, pb.rhs), pool_to_expr(*s, pa.rhs));
        }
        if constexpr (std::same_as<A, Ln> && std::same_as<B, Ln>) {
            return call<AlgRecip, KontMulLn>(unary_child(*s, b), unary_child(*s, a));
        }
        return done(intern_binary<Sub>(s, ae, be));
    }
};

template <class A, class B>
struct AddCase;

template <class A, class B>
    requires (std::same_as<A, Undef> || std::same_as<B, Undef>)
struct AddCase<A, B> : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State*, Id<A>, Id<B>) { return done(EXPR_UNDEF); }
};

template <class A, class B>
    requires (!(std::same_as<A, Undef> || std::same_as<B, Undef>)
              && (ExactInfiniteKind<A> || ExactInfiniteKind<B>))
struct AddCase<A, B> : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State*, Id<A>, Id<B>) {
        if constexpr ((std::same_as<A, PosInf> && std::same_as<B, NegInf>) ||
                      (std::same_as<A, NegInf> && std::same_as<B, PosInf>))
            return done(EXPR_UNDEF);
        if constexpr (std::same_as<A, PosInf> || std::same_as<B, PosInf>) return done(EXPR_POSINF);
        return done(EXPR_NEGINF);
    }
};

template <ExactFiniteKind A, ExactFiniteKind B>
struct AddCase<A, B> : HandledCase<Decision> {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Id<A> a, Id<B> b) {
        Expr ae = a.erase(), be = b.erase();
        if constexpr (std::same_as<A, Rat> && std::same_as<B, Rat>) {
            return done(rat_arith(s,
                static_cast<int>(rat_value(*s, a)) + static_cast<int>(rat_value(*s, b))));
        }
        if (ae == EXPR_RAT_ZERO) return done(be);
        if (be == EXPR_RAT_ZERO) return done(ae);
        if constexpr (std::same_as<A, Sub>) {
            ChildPair pa = binary_children(*s, a);
            if (pool_to_expr(*s, pa.lhs) == EXPR_RAT_ZERO)
                return tail<AlgSub>(be, pool_to_expr(*s, pa.rhs));
        }
        if constexpr (std::same_as<B, Sub>) {
            ChildPair pb = binary_children(*s, b);
            if (pool_to_expr(*s, pb.lhs) == EXPR_RAT_ZERO)
                return tail<AlgSub>(ae, pool_to_expr(*s, pb.rhs));
        }
        if constexpr (std::same_as<A, Ln> && std::same_as<B, Ln>) {
            return call<AlgMul, KontLn>(unary_child(*s, a), {}, unary_child(*s, b));
        }
        if (ae == be) return tail<AlgMul>(intern_rat(s, 2), ae);
        return done(intern_binary<Add>(s, ae, be));
    }
};

static_assert(UnaryCaseAudit<LnCase,  Expr,     Kinds>::value, "LnCase must cover every kind");
static_assert(UnaryCaseAudit<ExpCase, Expr,     Kinds>::value, "ExpCase must cover every kind");
static_assert(UnaryCaseAudit<RecipCase, Decision, Kinds>::value, "RecipCase must cover every kind");
static_assert(BinaryCaseAudit<MulCase, Decision, Kinds>::value, "MulCase must cover every pair");
static_assert(BinaryCaseAudit<SubCase, Decision, Kinds>::value, "SubCase must cover every pair");
static_assert(BinaryCaseAudit<AddCase, Decision, Kinds>::value, "AddCase must cover every pair");

// ---------- Visitors ----------

template <template <class> class Case>
struct UnaryVisitor {
    State* s;
    template <class K>
    [[nodiscard]] __forceinline__ __device__
    auto operator()(Id<K> id) const { return Case<K>::apply(s, id); }
};

template <template <class, class> class Case, class A>
struct BinaryRightVisitor {
    State* s;
    Id<A> lhs;
    template <class B>
    [[nodiscard]] __forceinline__ __device__
    auto operator()(Id<B> rhs) const { return Case<A, B>::apply(s, lhs, rhs); }
};

template <template <class, class> class Case>
struct BinaryLeftVisitor {
    State* s;
    Expr rhs;
    template <class A>
    [[nodiscard]] __forceinline__ __device__
    auto operator()(Id<A> lhs) const {
        BinaryRightVisitor<Case, A> right{s, lhs};
        return visit_expr(rhs, right);
    }
};

[[nodiscard]] __forceinline__ __device__
Expr sym_ln(State* s, Expr x) {
    return visit_expr(x, UnaryVisitor<LnCase>{s});
}

[[nodiscard]] __forceinline__ __device__
Expr sym_exp(State* s, Expr x) {
    return visit_expr(x, UnaryVisitor<ExpCase>{s});
}

// ---------- Alg handlers (Decision-returning) ----------
//
// Each handler supports two CALL/TAIL conventions (per DESIGN.md):
//   * Legacy operand form: `apply(s, a, b)` where `a` is the primary
//     argument. For binary ops, `b` is the second operand (Rat, Expr,
//     etc.). For unary ops, `b` is ignored (legacy callers pass `{}`
//     defaulting to EXPR_UNDEF, which is not EXPR_EMPTY).
//   * Pre-built-node form (DESIGN single-arg CALL, lines 1218-1219):
//     `b == backend::gpu::EXPR_EMPTY`. `a` is a pre-built node of the
//     alg's operator kind (for binary: Op(lhs, rhs); for unary:
//     Op(child)). The handler decodes the node and simplifies the
//     children via the same Case dispatch.
//
// The distinguisher `b == EXPR_EMPTY` (disc=255, idx=255) is chosen
// outside the range of any legitimate Expr — see decision.cuh.

struct AlgRecipHandler {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Expr a, Expr b) {
        Expr target = (b == backend::gpu::EXPR_EMPTY)
            ? unary_child(*s, a.template as<Recip>())
            : a;
        return visit_expr(target, UnaryVisitor<RecipCase>{s});
    }
};

struct AlgMulHandler {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Expr a, Expr b) {
        if (b == backend::gpu::EXPR_EMPTY) {
            ChildPair p = binary_children(*s, a.template as<Mul>());
            Expr lhs = pool_to_expr(*s, p.lhs);
            Expr rhs = pool_to_expr(*s, p.rhs);
            return visit_expr(lhs, BinaryLeftVisitor<MulCase>{s, rhs});
        }
        return visit_expr(a, BinaryLeftVisitor<MulCase>{s, b});
    }
};

struct AlgSubHandler {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Expr a, Expr b) {
        if (b == backend::gpu::EXPR_EMPTY) {
            ChildPair p = binary_children(*s, a.template as<Sub>());
            Expr lhs = pool_to_expr(*s, p.lhs);
            Expr rhs = pool_to_expr(*s, p.rhs);
            return visit_expr(lhs, BinaryLeftVisitor<SubCase>{s, rhs});
        }
        return visit_expr(a, BinaryLeftVisitor<SubCase>{s, b});
    }
};

struct AlgAddHandler {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Expr a, Expr b) {
        if (b == backend::gpu::EXPR_EMPTY) {
            ChildPair p = binary_children(*s, a.template as<Add>());
            Expr lhs = pool_to_expr(*s, p.lhs);
            Expr rhs = pool_to_expr(*s, p.rhs);
            return visit_expr(lhs, BinaryLeftVisitor<AddCase>{s, rhs});
        }
        return visit_expr(a, BinaryLeftVisitor<AddCase>{s, b});
    }
};

struct AlgLnHandler {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Expr a, Expr b) {
        Expr target = (b == backend::gpu::EXPR_EMPTY)
            ? unary_child(*s, a.template as<Ln>())
            : a;
        return done(sym_ln(s, target));
    }
};

struct AlgExpHandler {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Expr a, Expr b) {
        Expr target = (b == backend::gpu::EXPR_EMPTY)
            ? unary_child(*s, a.template as<Exp>())
            : a;
        return done(sym_exp(s, target));
    }
};

template <class AlgTag> struct handler_for;
template <> struct handler_for<AlgMul>   { using type = AlgMulHandler;   };
template <> struct handler_for<AlgSub>   { using type = AlgSubHandler;   };
template <> struct handler_for<AlgAdd>   { using type = AlgAddHandler;   };
template <> struct handler_for<AlgLn>    { using type = AlgLnHandler;    };
template <> struct handler_for<AlgExp>   { using type = AlgExpHandler;   };
template <> struct handler_for<AlgRecip> { using type = AlgRecipHandler; };

// ---------- Runtime alg dispatch ----------
struct AlgDispatch {
    template <class Head, class... Tail>
    [[nodiscard]] __forceinline__ __device__
    static Decision impl(State* s, uint8_t a, Expr x, Expr y, std::tuple<Head, Tail...>) {
        if (a == alg_index_v<Head>) return handler_for<Head>::type::apply(s, x, y);
        if constexpr (sizeof...(Tail) > 0)
            return impl(s, a, x, y, std::tuple<Tail...>{});
        __builtin_unreachable();
    }

    [[nodiscard]] __forceinline__ __device__
    static Decision run(State* s, uint8_t a, Expr x, Expr y) {
        return impl(s, a, x, y, Algs{});
    }
};

// ---------- Konts (continuation handlers) ----------
//
// Each Kont exposes `handle<Decision, SF, KontsTuple>` — the uniform
// signature the generic `backend::gpu::detail::kont_dispatch_impl`
// expects. The KontsTuple template parameter is unused by the
// hand-coded Konts here (they set d.cont directly via the local
// `kont_index_v<K>` which shares the basis's Konts tuple), but is
// required for compatibility with synthesized TreeKonts that use it
// to resolve forward continuation indices.

struct KontLn {
    template <class Decision_, class SF, class /*KontsTuple*/>
    [[nodiscard]] __forceinline__ __device__
    static Decision_ handle(State* s, Expr result, const SF& /*f*/) {
        return done(sym_ln(s, result));
    }
};

struct KontMul {
    template <class Decision_, class SF, class /*KontsTuple*/>
    [[nodiscard]] __forceinline__ __device__
    static Decision_ handle(State* /*s*/, Expr result, const SF& f) {
        return tail<AlgMul>(f.slots[0], result);
    }
};

struct KontRecipMul {
    template <class Decision_, class SF, class /*KontsTuple*/>
    [[nodiscard]] __forceinline__ __device__
    static Decision_ handle(State* /*s*/, Expr result, const SF& f) {
        return call<AlgRecip, KontMul>(f.slots[0], result);
    }
};

struct KontMulLn {
    template <class Decision_, class SF, class /*KontsTuple*/>
    [[nodiscard]] __forceinline__ __device__
    static Decision_ handle(State* /*s*/, Expr result, const SF& f) {
        return call<AlgMul, KontLn>(f.slots[0], {}, result);
    }
};

struct KontNeg {
    template <class Decision_, class SF, class /*KontsTuple*/>
    [[nodiscard]] __forceinline__ __device__
    static Decision_ handle(State* /*s*/, Expr result, const SF& /*f*/) {
        return tail<AlgSub>(EXPR_RAT_ZERO, result);
    }
};

}  // namespace backend::gpu::eml
