#pragma once

#include "eml_rewrite_language.cuh"
#include "flat_pool_machine.cuh"
#include "rewrite_kernel_config.cuh"
#include "term_rewrite_dispatch.cuh"

// EML-specific rewrite theory layered on top of the typed language and
// the flat-pool rewrite machine.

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

// ------------ Alg / Kont type lists ------------
// Forward-declared so the Decision factories can compute indices. Full
// definitions appear after the case classes and visitors they delegate to.

struct AlgRecip;
struct AlgMul;
struct AlgSub;
struct AlgAdd;

using Algs = std::tuple<AlgRecip, AlgMul, AlgSub, AlgAdd>;
using Alg  = uint8_t;  // runtime index into Algs

struct KontLn;
struct KontMul;
struct KontRecipMul;
struct KontMulLn;
struct KontNeg;

using Konts = std::tuple<KontLn, KontMul, KontRecipMul, KontMulLn, KontNeg>;
using Kont  = uint8_t;  // runtime index into Konts

// Unified Decision record for both alg and kont dispatch.
// Alg context:  TAIL = restart alg;  CALL = push cont & restart alg;
//               DONE = start unwinding with d.val.
// Kont context: TAIL / CALL identical;
//               DONE = continue unwinding with d.val as new result.
struct Decision {
    enum Kind : uint8_t { DONE, TAIL, CALL } kind;
    Expr val;    // DONE: result; TAIL/CALL: first alg arg
    Expr arg2;   // TAIL/CALL: second alg arg
    Alg  alg;    // TAIL/CALL
    Kont cont;   // CALL
    Expr saved;  // CALL: saved value for the pushed frame
};

[[nodiscard]] __forceinline__ constexpr Decision done(Expr v) {
    return {Decision::DONE, v, {}, 0, 0, {}};
}

template <class A>
[[nodiscard]] __forceinline__ constexpr Decision tail(Expr x, Expr y = {}) {
    return {Decision::TAIL, x, y, index_of_v<A, Algs>, 0, {}};
}

template <class A, class K>
[[nodiscard]] __forceinline__ constexpr Decision call(Expr x, Expr saved, Expr y = {}) {
    return {Decision::CALL, x, y, index_of_v<A, Algs>, index_of_v<K, Konts>, saved};
}

struct Frame { Kont k; Expr saved; };

// ------------ Case classes ------------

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

static_assert(UnaryCaseAudit<LnCase, Expr, Kinds>::value, "LnCase must cover every kind");
static_assert(UnaryCaseAudit<ExpCase, Expr, Kinds>::value, "ExpCase must cover every kind");
static_assert(UnaryCaseAudit<RecipCase, Decision, Kinds>::value, "RecipCase must cover every kind");
static_assert(BinaryCaseAudit<MulCase, Decision, Kinds>::value, "MulCase must cover every pair");
static_assert(BinaryCaseAudit<SubCase, Decision, Kinds>::value, "SubCase must cover every pair");
static_assert(BinaryCaseAudit<AddCase, Decision, Kinds>::value, "AddCase must cover every pair");

// ------------ Visitors ------------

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

// ------------ Alg handlers (full definitions) ------------

struct AlgRecip {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Expr a, Expr /*b*/) {
        return visit_expr(a, UnaryVisitor<RecipCase>{s});
    }
};

struct AlgMul {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Expr a, Expr b) {
        return visit_expr(a, BinaryLeftVisitor<MulCase>{s, b});
    }
};

struct AlgSub {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Expr a, Expr b) {
        return visit_expr(a, BinaryLeftVisitor<SubCase>{s, b});
    }
};

struct AlgAdd {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Expr a, Expr b) {
        return visit_expr(a, BinaryLeftVisitor<AddCase>{s, b});
    }
};

template <class A>
concept AlgC = requires (State* s, Expr x, Expr y) {
    { A::apply(s, x, y) } -> std::same_as<Decision>;
};

template <class... As>
constexpr bool all_algs_valid(std::tuple<As...>) { return (AlgC<As> && ...); }
static_assert(all_algs_valid(Algs{}),
              "every Alg must implement apply(State*, Expr, Expr) -> Decision");

template <class Head, class... Tail>
[[nodiscard]] __forceinline__ __device__
Decision alg_dispatch_impl(State* s, Alg a, Expr x, Expr y, std::tuple<Head, Tail...>) {
    if (a == index_of_v<Head, Algs>) return Head::apply(s, x, y);
    if constexpr (sizeof...(Tail) > 0)
        return alg_dispatch_impl(s, a, x, y, std::tuple<Tail...>{});
    __builtin_unreachable();
}

[[nodiscard]] __forceinline__ __device__
Decision alg_dispatch(State* s, Alg a, Expr x, Expr y) {
    return alg_dispatch_impl(s, a, x, y, Algs{});
}

// ------------ Kont handlers (full definitions) ------------
// apply() returns a Decision interpreted in unwinding context:
//   DONE  : continue unwinding with d.val as the new result
//   TAIL  : exit unwinding, restart alg with (d.alg, d.val, d.arg2)
//   CALL  : push {d.cont, d.saved}, exit unwinding, restart alg

struct KontLn {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* s, Expr result, Expr /*saved*/) {
        return done(sym_ln(s, result));
    }
};

struct KontMul {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* /*s*/, Expr result, Expr saved) {
        return tail<AlgMul>(saved, result);
    }
};

struct KontRecipMul {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* /*s*/, Expr result, Expr saved) {
        // push {KontMul, result}, then start RECIP(saved)
        return call<AlgRecip, KontMul>(saved, result);
    }
};

struct KontMulLn {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* /*s*/, Expr result, Expr saved) {
        // push {KontLn, {}}, then start MUL(saved, result)
        return call<AlgMul, KontLn>(saved, {}, result);
    }
};

struct KontNeg {
    [[nodiscard]] __forceinline__ __device__
    static Decision apply(State* /*s*/, Expr result, Expr /*saved*/) {
        return tail<AlgSub>(EXPR_RAT_ZERO, result);
    }
};

template <class K>
concept KontC = requires (State* s, Expr r, Expr sv) {
    { K::apply(s, r, sv) } -> std::same_as<Decision>;
};

template <class... Ks>
constexpr bool all_konts_valid(std::tuple<Ks...>) { return (KontC<Ks> && ...); }
static_assert(all_konts_valid(Konts{}),
              "every Kont must implement apply(State*, Expr, Expr) -> Decision");

template <class Head, class... Tail>
[[nodiscard]] __forceinline__ __device__
Decision kont_dispatch_impl(State* s, Kont k, Expr result, Expr saved, std::tuple<Head, Tail...>) {
    if (k == index_of_v<Head, Konts>) return Head::apply(s, result, saved);
    if constexpr (sizeof...(Tail) > 0)
        return kont_dispatch_impl(s, k, result, saved, std::tuple<Tail...>{});
    __builtin_unreachable();
}

[[nodiscard]] __forceinline__ __device__
Decision kont_dispatch(State* s, Kont k, Expr result, Expr saved) {
    return kont_dispatch_impl(s, k, result, saved, Konts{});
}

// ------------ Trampoline ------------

[[nodiscard]] __noinline__ __device__
Expr hylo(State* s, Alg initial_alg, Expr a, Expr b = {}) {
    Frame conts[HYLO_STACK_SIZE];
    int sp = 0;

    Decision d = alg_dispatch(s, initial_alg, a, b);

    for (;;) {
        switch (d.kind) {
            case Decision::TAIL:
                d = alg_dispatch(s, d.alg, d.val, d.arg2);
                break;
            case Decision::CALL: {
                if (sp >= HYLO_STACK_SIZE) [[unlikely]] { s->overflow = true; return EXPR_UNDEF; }
                conts[sp++] = {d.cont, d.saved};
                d = alg_dispatch(s, d.alg, d.val, d.arg2);
                break;
            }
            case Decision::DONE: {
                if (sp == 0) return d.val;
                Frame f = conts[--sp];
                d = kont_dispatch(s, f.k, d.val, f.saved);
                break;
            }
        }
    }
}

[[nodiscard]] __forceinline__ __device__
Expr sym_recip(State* s, Expr x)        { return hylo(s, index_of_v<AlgRecip, Algs>, x); }
[[nodiscard]] __forceinline__ __device__
Expr sym_mul(State* s, Expr a, Expr b)  { return hylo(s, index_of_v<AlgMul, Algs>, a, b); }
[[nodiscard]] __forceinline__ __device__
Expr sym_sub(State* s, Expr a, Expr b)  { return hylo(s, index_of_v<AlgSub, Algs>, a, b); }
[[nodiscard]] __forceinline__ __device__
Expr sym_add(State* s, Expr a, Expr b)  { return hylo(s, index_of_v<AlgAdd, Algs>, a, b); }

struct EmlRewriteTheory {
    using state_type = State;
    using expr_type = Expr;

    [[nodiscard]] __forceinline__ __device__
    static expr_type undef_expr() { return EXPR_UNDEF; }

    [[nodiscard]] __forceinline__ __device__
    static bool is_undef(expr_type e) { return e == EXPR_UNDEF; }

    [[nodiscard]] __forceinline__ __device__
    static bool overflowed(const state_type& s) { return s.overflow; }

    __forceinline__ __device__
    static void init(state_type* s) { init_state(s); }

    [[nodiscard]] __forceinline__ __device__
    static expr_type ln(state_type* s, expr_type x) { return sym_ln(s, x); }

    [[nodiscard]] __forceinline__ __device__
    static expr_type exp(state_type* s, expr_type x) { return sym_exp(s, x); }

    [[nodiscard]] __forceinline__ __device__
    static expr_type recip(state_type* s, expr_type x) { return sym_recip(s, x); }

    [[nodiscard]] __forceinline__ __device__
    static expr_type sub(state_type* s, expr_type a, expr_type b) { return sym_sub(s, a, b); }

    [[nodiscard]] __forceinline__ __device__
    static expr_type add(state_type* s, expr_type a, expr_type b) { return sym_add(s, a, b); }

    [[nodiscard]] __forceinline__ __device__
    static expr_type mul(state_type* s, expr_type a, expr_type b) { return sym_mul(s, a, b); }
};
