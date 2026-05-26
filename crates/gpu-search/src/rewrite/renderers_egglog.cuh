#pragma once

// rewrite::renderers::egglog  — kernel-faithful egglog renderer.
//
// Two `InterpretForStatic` consumers that walk a theory's canonical
// programs and emit:
//   * `EgglogRuleRenderer`     → egg rewrite/rule forms (`.egg` text)
//   * `EgglogFidelityRenderer` → per-rule fidelity records (JSON text)
//
// Running both with `rewrite::render_theory<EgglogRuleRenderer, …>`
// and `rewrite::render_theory<EgglogFidelityRenderer, …>` produces
// a paired `.egg` file and a `.fidelity.json` sidecar. The sidecar
// buckets each rule as `Faithful` (egglog translation matches the
// kernel's semantics exactly) or `Approximate` (translation is best
// effort — used for rules with non-linear Var bindings, overflow-
// sensitive Compute primitives, or Scoped domains egglog can't
// decide from child kinds alone). Faithful rules land on the
// `kernel-faithful` egg ruleset; Approximate on `kernel-approximate`.
// The downstream audit uses the two rulesets to partition missed
// merges — a faithful-only missed merge names an equality the
// kernel's own rules could derive by re-entering but ordered-first-
// match doesn't reach.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "action.cuh"
#include "classify.cuh"
#include "computes.cuh"
#include "expr.cuh"
#include "match.cuh"
#include "meta.cuh"
#include "normalize.cuh"
#include "predicates.cuh"
#include "program.cuh"

namespace rewrite::renderers::egglog_detail {

// ============================================================
// Per-predicate egglog emission — single source of truth
// ============================================================
//
// `predicate_egg<P>` is THE trait that defines how a predicate
// renders into egglog. Each faithful predicate specializes it
// with two members:
//
//   * `static constexpr bool has_branch = true;`
//   * `static std::string emit(const std::string& var);`
//
// The default primary template sets `has_branch = false` and
// does not declare `emit`. Consumers derive:
//
//   * `is_faithful_predicate_v<P>` reads `has_branch`.
//   * `predicate_to_egg<P>(var)` dispatches to `emit(var)` via
//     an `if constexpr (has_branch)`, returning empty string on
//     the non-faithful branch.
//
// The invariant "every faithful predicate has an emission branch"
// is STRUCTURAL rather than nominal: setting `has_branch = true`
// without supplying `emit` is a compile error at the `emit`
// call site (no parallel trait to keep in sync). Adding a new
// faithful predicate requires exactly one specialization.
//
// `Or<A, B>` and `Not<P>` deliberately have no specialization:
// egglog's `:when` list is conjunctive, so disjunction would
// require emitting one rule per disjunct, and negation would
// require stratified evaluation. Rules using either stay on
// `kernel-approximate` because `has_branch = false`.

template <class P> struct predicate_egg {
    static constexpr bool has_branch = false;
};

template <> struct predicate_egg<predicates::IsFinite> {
    static constexpr bool has_branch = true;
    static std::string emit(const std::string& var) {
        return "(finite-kind " + var + ")";
    }
};
template <> struct predicate_egg<predicates::IsInfinite> {
    static constexpr bool has_branch = true;
    static std::string emit(const std::string& var) {
        return "(is-infinite " + var + ")";
    }
};
template <> struct predicate_egg<predicates::IsUndef> {
    static constexpr bool has_branch = true;
    static std::string emit(const std::string& var) {
        return "(is-Undef " + var + ")";
    }
};
template <> struct predicate_egg<predicates::IsRat> {
    static constexpr bool has_branch = true;
    static std::string emit(const std::string& var) {
        return "(is-Rat " + var + ")";
    }
};
// Rat sign/zero predicates — populated by analysis rules emitted
// from `emit_analysis_rules` below.
template <> struct predicate_egg<predicates::RatPositive> {
    static constexpr bool has_branch = true;
    static std::string emit(const std::string& var) {
        return "(rat-positive " + var + ")";
    }
};
template <> struct predicate_egg<predicates::RatNegative> {
    static constexpr bool has_branch = true;
    static std::string emit(const std::string& var) {
        return "(rat-negative " + var + ")";
    }
};
template <> struct predicate_egg<predicates::RatZero> {
    static constexpr bool has_branch = true;
    static std::string emit(const std::string& var) {
        return "(rat-zero " + var + ")";
    }
};
template <> struct predicate_egg<predicates::RatNonZero> {
    static constexpr bool has_branch = true;
    static std::string emit(const std::string& var) {
        return "(rat-nonzero " + var + ")";
    }
};
// Parameterized: per-kind kind check via the `is-<K>` relation.
template <class K> struct predicate_egg<predicates::KindEquals<K>> {
    static constexpr bool has_branch = true;
    static std::string emit(const std::string& var) {
        return std::string{"(is-"} + std::string{K::egglog_name}
             + " " + var + ")";
    }
};

inline std::string rat_expr_literal(int numerator, int denominator) {
    std::string out = "(Rat (bigrat (bigint ";
    out += std::to_string(numerator);
    out += ") (bigint ";
    out += std::to_string(denominator);
    out += ")))";
    return out;
}

// Parameterized: direct rational-literal equality — pattern-match
// the Rat constructor against a concrete BigRat literal.
template <int V> struct predicate_egg<predicates::RatEqualsLit<V>> {
    static constexpr bool has_branch = true;
    static std::string emit(const std::string& var) {
        return std::string{"(= "} + var + " " + rat_expr_literal(V, 1) + ")";
    }
};
template <int M, int N> struct predicate_egg<predicates::RatEq<M, N>> {
    static_assert(N != 0, "RatEq<M, N> requires N != 0");
    static constexpr bool has_branch = true;
    static std::string emit(const std::string& var) {
        return std::string{"(= "} + var + " " + rat_expr_literal(M, N) + ")";
    }
};
template <int M, int N> struct predicate_egg<predicates::RatLess<M, N>> {
    static_assert(N != 0, "RatLess<M, N> requires N != 0");
    static constexpr bool has_branch = true;
    static std::string emit(const std::string& var) {
        return std::string{"(< "} + var + " " + rat_expr_literal(M, N) + ")";
    }
};
// Compositional: `And<A, B>` faithful iff both sides faithful;
// emit both side-conditions space-joined (egglog's `:when` list
// is itself conjunctive, so the concatenation lands as an AND).
template <class A, class B>
struct predicate_egg<predicates::And<A, B>> {
    static constexpr bool has_branch =
        predicate_egg<A>::has_branch && predicate_egg<B>::has_branch;
    static std::string emit(const std::string& var) {
        // Only reachable when has_branch (both A and B have
        // `emit` members).
        std::string l = predicate_egg<A>::emit(var);
        std::string r = predicate_egg<B>::emit(var);
        if (l.empty()) return r;
        if (r.empty()) return l;
        return l + " " + r;
    }
};

// Consumer 1: faithfulness check used by the fidelity classifier.
template <class P>
inline constexpr bool is_faithful_predicate_v =
    predicate_egg<P>::has_branch;

// Consumer 2: side-condition rendering used by rule emission.
// The `if constexpr (has_branch)` gate ensures `emit` is only
// instantiated when it exists, making a "faithful but no emit"
// predicate a compile error here (not a silent empty string).
template <class P>
inline std::string predicate_to_egg(const std::string& var) {
    if constexpr (predicate_egg<P>::has_branch) {
        return predicate_egg<P>::emit(var);
    } else {
        return {};
    }
}

// ============================================================
// Match structural probes for the fidelity classifier
// ============================================================

// Collect the set of `Var<N>` / `Satisfies<N, _>` indices referenced
// in a Match tree. Non-linear binding — an index appearing twice —
// signals kernel-vs-egglog semantics disagreement (pool-handle vs
// e-class equality).

template <class M> struct var_indices_fold {
    static constexpr void collect(std::vector<int>&) {}
};
template <int N> struct var_indices_fold<match::Var<N>> {
    static void collect(std::vector<int>& out) { out.push_back(N); }
};
template <int N, class P>
struct var_indices_fold<match::Satisfies<N, P>> {
    static void collect(std::vector<int>& out) { out.push_back(N); }
};
template <class Op, class... Ps>
struct var_indices_fold<match::Shape<Op, Ps...>> {
    static void collect(std::vector<int>& out) {
        (var_indices_fold<Ps>::collect(out), ...);
    }
};

template <class M>
inline bool is_non_linear() {
    std::vector<int> seen;
    var_indices_fold<M>::collect(seen);
    for (size_t i = 0; i < seen.size(); ++i) {
        for (size_t j = i + 1; j < seen.size(); ++j) {
            if (seen[i] == seen[j]) return true;
        }
    }
    return false;
}

// Does the Match tree contain a `SameId<M, N>` anywhere?
template <class M> struct match_contains_sameid : std::false_type {};
template <int Mi, int Ni>
struct match_contains_sameid<match::SameId<Mi, Ni>> : std::true_type {};
template <class Op, class... Ps>
struct match_contains_sameid<match::Shape<Op, Ps...>>
    : std::bool_constant<(match_contains_sameid<Ps>::value || ...)> {};

// Are all Where/Satisfies predicates in the faithful set?
template <class M> struct match_preds_faithful : std::true_type {};
template <class P>
struct match_preds_faithful<match::Where<P>>
    : std::bool_constant<is_faithful_predicate_v<P>> {};
template <int N, class P>
struct match_preds_faithful<match::Satisfies<N, P>>
    : std::bool_constant<is_faithful_predicate_v<P>> {};
template <class Op, class... Ps>
struct match_preds_faithful<match::Shape<Op, Ps...>>
    : std::bool_constant<(match_preds_faithful<Ps>::value && ...)> {};

// ------------------------------------------------------------
// SameId soundness: compile-time index-set subset check.
//
// `SameId<M, N>` emits `?vM` as its pattern token and a side
// condition `(= ?vM ?vN)`. For this to match the intended
// "these two positions alias" semantics, BOTH indices must be
// bound by a sibling `Var<M>` / `Var<N>` (or `Satisfies<M,_>` /
// `Satisfies<N,_>`) elsewhere in the same match tree. If either
// index has no sibling binder, egglog treats `?vM` or `?vN` as
// a fresh variable at the SameId position, and the side
// condition reduces to "any expression is equal to itself" — a
// tautology that makes the rule match indiscriminately.
//
// The traits below compute (at compile time) the set of indices
// actually bound by `Var`/`Satisfies` in a match tree and the
// set of indices referenced by `SameId` nodes. A static_assert
// in `render_rule` enforces that referenced ⊆ bound.
// ------------------------------------------------------------

// Concat helpers for index_sequence: pairwise via `concat_two`,
// variadic via `concat_seqs`. A local copy because
// `concat_index_seq_t` is defined later in the file and we need
// these up here for the SameId-soundness traits.
template <class, class> struct concat_two;
template <size_t... A, size_t... B>
struct concat_two<std::index_sequence<A...>, std::index_sequence<B...>> {
    using type = std::index_sequence<A..., B...>;
};
template <class... Seqs> struct concat_seqs;
template <> struct concat_seqs<> { using type = std::index_sequence<>; };
template <class S> struct concat_seqs<S> { using type = S; };
template <class A, class B, class... Rest>
struct concat_seqs<A, B, Rest...> {
    using type = typename concat_seqs<
        typename concat_two<A, B>::type, Rest...>::type;
};

template <class M> struct bound_idx_seq { using type = std::index_sequence<>; };
template <int N> struct bound_idx_seq<match::Var<N>> {
    using type = std::index_sequence<static_cast<size_t>(N)>;
};
template <int N, class P> struct bound_idx_seq<match::Satisfies<N, P>> {
    using type = std::index_sequence<static_cast<size_t>(N)>;
};
// SameId contributes nothing to the bound set — it references
// indices but does not introduce fresh bindings.
template <int Mi, int Ni> struct bound_idx_seq<match::SameId<Mi, Ni>> {
    using type = std::index_sequence<>;
};
template <class Op, class... Ps>
struct bound_idx_seq<match::Shape<Op, Ps...>> {
    using type = typename concat_seqs<
        typename bound_idx_seq<Ps>::type...>::type;
};

template <class M> struct sameid_ref_seq { using type = std::index_sequence<>; };
template <int Mi, int Ni>
struct sameid_ref_seq<match::SameId<Mi, Ni>> {
    using type = std::index_sequence<static_cast<size_t>(Mi),
                                      static_cast<size_t>(Ni)>;
};
template <class Op, class... Ps>
struct sameid_ref_seq<match::Shape<Op, Ps...>> {
    using type = typename concat_seqs<
        typename sameid_ref_seq<Ps>::type...>::type;
};

template <size_t X, class Bound> struct idx_in_seq : std::false_type {};
template <size_t X, size_t H, size_t... T>
struct idx_in_seq<X, std::index_sequence<H, T...>>
    : std::bool_constant<(X == H)
                      || idx_in_seq<X, std::index_sequence<T...>>::value> {};

template <class Ref, class Bound> struct idx_seq_subset : std::true_type {};
template <size_t R, size_t... Rs, class Bound>
struct idx_seq_subset<std::index_sequence<R, Rs...>, Bound>
    : std::bool_constant<idx_in_seq<R, Bound>::value
                      && idx_seq_subset<std::index_sequence<Rs...>, Bound>::value> {};

template <class M>
inline constexpr bool sameid_indices_bound_v =
    idx_seq_subset<typename sameid_ref_seq<M>::type,
                    typename bound_idx_seq<M>::type>::value;

// ============================================================
// Action/Expr compute fidelity: every Compute primitive in the tree
// must declare egglog_respects_overflow == true.
// ============================================================

template <class E> struct expr_computes_faithful : std::true_type {};
template <class Prim, class... Args>
struct expr_computes_faithful<expr::Compute<Prim, Args...>>
    : std::bool_constant<Prim::egglog_respects_overflow
                     && (expr_computes_faithful<Args>::value && ...)> {};
template <class Op, class... Args>
struct expr_computes_faithful<expr::Build<Op, Args...>>
    : std::bool_constant<(expr_computes_faithful<Args>::value && ...)> {};

template <class A> struct action_computes_faithful;
template <class E>
struct action_computes_faithful<action::Return<E>>
    : expr_computes_faithful<E> {};
template <class E>
struct action_computes_faithful<action::Normalize<E>>
    : expr_computes_faithful<E> {};

// ============================================================
// Rule fidelity
// ============================================================

enum class Fidelity : uint8_t { Faithful, Approximate };

inline constexpr const char* ruleset_name(Fidelity f) {
    return f == Fidelity::Faithful ? "kernel-faithful" : "kernel-approximate";
}
inline constexpr const char* fidelity_label(Fidelity f) {
    return f == Fidelity::Faithful ? "Faithful" : "Approximate";
}

// The type-level portion of fidelity — doesn't include enclosing
// Scoped fidelity which is known only at render time (via the
// thread-local scope stack). `render_rule` combines the two.
template <class M, class A>
constexpr Fidelity static_rule_fidelity() {
    if constexpr (!match_preds_faithful<M>::value) return Fidelity::Approximate;
    else if constexpr (match_contains_sameid<M>::value) return Fidelity::Approximate;
    else if constexpr (!action_computes_faithful<A>::value) return Fidelity::Approximate;
    else return Fidelity::Faithful;
}

// ============================================================
// Scope tracking (thread-local stack)
// ============================================================

struct ScopeEntry {
    std::string predicate;
    bool        decidable;
    /// True iff the domain's coverage is a conjunction of per-child
    /// kind conditions. The renderer emits one AND-conjoined rule for
    /// conjunction domains. Disjunction domains (e.g. HasUndef —
    /// covers iff *some* child is Undef) are emitted as one rule per
    /// covered child alternative.
    bool        is_conjunction;
};

inline std::vector<ScopeEntry>& scope_stack() {
    thread_local std::vector<ScopeEntry> stack;
    return stack;
}

inline bool scope_stack_is_decidable() {
    for (auto& e : scope_stack()) if (!e.decidable) return false;
    return true;
}

// ============================================================
// Helpers: names + literals
// ============================================================

inline std::string var_name(int n) {
    return std::string{"?v"} + std::to_string(n);
}

// A Rat-value kind: nullary (not Unary, not Binary) but NOT singleton.
// Exactly the kinds declared via `ValueKind<...>` in syntax/core.cuh.
// Avoids compile-time string_view comparisons (NVCC C++20 constexpr
// comparisons on string_view are rough-edged).
template <class K>
inline constexpr bool is_rat_value_kind =
    !K::is_unary && !K::is_binary && !K::is_singleton;

template <class Seed>
inline std::string seed_egg_literal() {
    using K = typename Seed::kind;
    if constexpr (is_rat_value_kind<K>) {
        auto n = Seed::node();
        int8_t num = n.rat();
        // Egglog's BigRat literals wrap numerator/denominator in
        // `(bigint N)` per the convention used by bases/reduce_common.egg.
        return rat_expr_literal(static_cast<int>(num), 1);
    } else {
        return std::string{"("} + std::string{K::egglog_name} + ")";
    }
}

// The old `predicate_to_egg` function and its per-predicate
// detector traits (is_kind_equals / is_rat_equals_lit / is_pred_and
// + their helpers) have been folded into the `predicate_egg<P>`
// trait near the top of this file. See that trait for the
// single-source-of-truth specializations; the forwarding
// `predicate_to_egg<P>(var)` consumer lives there too.

// ============================================================
// Match tree → (pattern string, rule-level side conditions)
// ============================================================

struct MatchRender {
    std::string pattern;
    std::vector<std::string> where;
};

template <class M> inline MatchRender render_match();

// Scalar leaves
template <int N>
inline MatchRender render_match_leaf(match::Var<N>) {
    return MatchRender{var_name(N), {}};
}
// Per-rule counter for synthesized variables (AnyKind has no bound-var
// index). Reset at the start of each rule render via
// `reset_synthesized_counter()` called from EgglogRuleRenderer::render_rule.
// Keeping this a thread_local rather than a static ensures parallel
// renders don't trample each other; the reset happens on each entry so
// names are deterministic within one rule emission.
inline int& synthesized_var_counter() {
    thread_local int counter = 0;
    return counter;
}
inline void reset_synthesized_counter() { synthesized_var_counter() = 0; }

template <class K>
inline MatchRender render_match_leaf(match::AnyKind<K>) {
    // AnyKind has no bound-var index. Synthesize a locally-unique var
    // scoped to the current rule emission (counter reset per rule).
    std::string v = "?vany" + std::to_string(++synthesized_var_counter());
    MatchRender r{v, {}};
    r.where.push_back(
        std::string{"(is-"} + std::string{K::egglog_name} + " " + v + ")");
    return r;
}
template <class Seed>
inline MatchRender render_match_leaf(match::Exactly<Seed>) {
    return MatchRender{seed_egg_literal<Seed>(), {}};
}
template <class K, int V>
inline MatchRender render_match_leaf(match::RatLit<K, V>) {
    return MatchRender{rat_expr_literal(V, 1), {}};
}
template <int N, class P>
inline MatchRender render_match_leaf(match::Satisfies<N, P>) {
    std::string v = var_name(N);
    MatchRender r{v, {}};
    auto w = predicate_to_egg<P>(v);
    if (!w.empty()) r.where.push_back(std::move(w));
    return r;
}
template <int M, int N>
inline MatchRender render_match_leaf(match::SameId<M, N>) {
    // SameId<M, N> asserts that the bindings at positions M and N
    // alias under pool-handle identity. Egglog expresses this via
    // SHARED VARIABLE NAMES in the pattern — but the renderer emits
    // each child independently so it can't directly rename sibling
    // `Var<N>` occurrences. Instead: emit `?vM` at this position
    // AND a side-condition `(= ?vM ?vN)` that requires egglog's
    // e-class unification at match time. Egglog's e-class equality
    // is STRICTLY STRONGER than the kernel's pool-handle identity
    // (saturation may merge more), so rules using SameId stay
    // classified Approximate via `match_contains_sameid<M>::value`.
    // The emission is now SOUND rather than syntactically-valid-
    // but-never-firing.
    MatchRender r;
    r.pattern = var_name(M);
    r.where.push_back(std::string{"(= "}
        + var_name(M) + " " + var_name(N) + ")");
    return r;
}
template <class P>
inline MatchRender render_match_leaf(match::Where<P>) {
    // `match::Where<P>` has no bound-var index: egglog has no
    // free-floating position-less predicate, so there's no
    // correct side-condition variable to reference. (The prior
    // implementation emitted `(predicate ?)` with a bare `?`,
    // which is not a valid egglog variable.) Use
    // `match::Satisfies<N, P>` instead, which attaches the
    // predicate to a specific bound var. If a caller somehow
    // reaches this specialization, fire a compile error that
    // explains the fix.
    //
    // Dependent-on-P false-constant so the assert only fires
    // when the template is instantiated.
    static_assert(!std::is_same_v<P, P>,
        "match::Where<P> has no egglog rendering — use "
        "match::Satisfies<N, P> to attach the predicate to a "
        "specific bound var index.");
    return MatchRender{};
}

// Shape<Op, Ps...>
template <class Op, class... Ps>
inline MatchRender render_match_leaf(match::Shape<Op, Ps...>) {
    MatchRender out;
    out.pattern = std::string{"("} + std::string{Op::egglog_name};
    auto append_child = [&](auto child_tag) {
        using Child = typename decltype(child_tag)::type;
        MatchRender c = render_match<Child>();
        out.pattern += std::string{" "} + c.pattern;
        for (auto& w : c.where) out.where.push_back(std::move(w));
    };
    (append_child(std::type_identity<Ps>{}), ...);
    out.pattern += std::string{")"};
    return out;
}

template <class M>
inline MatchRender render_match() {
    return render_match_leaf(M{});
}

// ============================================================
// Expression tree → RHS string
// ============================================================

template <class E> inline std::string render_expr();
template <class E> inline std::string render_expr_in_compute();

// Rat-payload variable name for Ref<N> used inside a Compute<...>.
// Paired with a `(= ?vN (Rat ?rN))` clause emitted in the rule's
// :when list so that Compute's BigRat arithmetic operates on the
// extracted payload, not on the Expr-typed ?vN.
inline std::string rat_name(int n) {
    return std::string{"?r"} + std::to_string(n);
}

// ---- Outside-Compute rendering (default) ----

template <int N>
inline std::string render_expr_leaf(expr::Ref<N>) { return var_name(N); }

template <class Seed>
inline std::string render_expr_leaf(expr::Canonical<Seed>) {
    return seed_egg_literal<Seed>();
}

template <class Op, class... Args>
inline std::string render_expr_leaf(expr::Build<Op, Args...>) {
    std::string out = std::string{"("} + std::string{Op::egglog_name};
    ((out += std::string{" "} + render_expr<Args>()), ...);
    out += std::string{")"};
    return out;
}

// A Compute<Prim, Args...> in Action position: Prim::egglog_form is
// an egglog BigRat operator (`+`, `-`, `*`, `neg`). Operands are
// BigRat-typed — we render each arg in "inside-compute" mode which
// maps `Ref<N>` to the extracted `?rN` Rat payload. The entire
// operator is wrapped in the theory's `Rat` constructor so the
// rule's RHS stays an `Expr`.
template <class Prim, class... Args>
inline std::string render_expr_leaf(expr::Compute<Prim, Args...>) {
    std::string out = std::string{"(Rat ("} + std::string{Prim::egglog_form};
    ((out += std::string{" "} + render_expr_in_compute<Args>()), ...);
    out += std::string{"))"};
    return out;
}

template <class E>
inline std::string render_expr() { return render_expr_leaf(E{}); }

// ---- Inside-Compute rendering (arg position, BigRat-typed) ----
//
// Ref<N> in Compute arg position becomes `?rN` — the BigRat payload
// extracted via a `(= ?vN (Rat ?rN))` side condition that the rule
// emission adds to :when. Canonical<Seed> in Compute arg position
// would mean a literal rational — we handle the Rat-seed case by
// emitting the inner BigRat literal directly (`(bigrat ...)`).
// Nested Compute<Prim, ...> in arg position stays on BigRat —
// emit the raw operator call without the `(Rat ...)` wrap.
// Nested Build<Op, ...> in arg position is malformed (can't get an
// Expr-typed thing from a BigRat context); render as a comment so
// the rule fails to load if such a thing ever ships.

template <class Args_leaf> inline std::string render_expr_in_compute_leaf(Args_leaf);

template <int N>
inline std::string render_expr_in_compute_leaf(expr::Ref<N>) { return rat_name(N); }

template <class Seed>
inline std::string render_expr_in_compute_leaf(expr::Canonical<Seed>) {
    // A Canonical<Rat-seed> inside Compute emits its inner BigRat
    // literal directly. Non-Rat seeds shouldn't appear as Compute
    // args by the Compute primitive's kind contract; render a
    // placeholder that will fail to parse if that invariant breaks.
    using K = typename Seed::kind;
    if constexpr (is_rat_value_kind<K>) {
        auto n = Seed::node();
        int8_t num = n.rat();
        return std::string{"(bigrat (bigint "}
             + std::to_string(static_cast<int>(num)) + ") (bigint 1))";
    } else {
        return std::string{"<non-Rat-seed-in-Compute-arg>"};
    }
}

template <class Prim, class... Args>
inline std::string render_expr_in_compute_leaf(expr::Compute<Prim, Args...>) {
    std::string out = std::string{"("} + std::string{Prim::egglog_form};
    ((out += std::string{" "} + render_expr_in_compute<Args>()), ...);
    out += std::string{")"};
    return out;
}

template <class Op, class... Args>
inline std::string render_expr_in_compute_leaf(expr::Build<Op, Args...>) {
    // Build is an Expr-valued construct; it shouldn't appear inside a
    // BigRat-typed Compute arg. Emit a recognizable placeholder so the
    // egg load surfaces the shape mismatch.
    return std::string{"<Build-in-Compute-arg>"};
}

template <class E>
inline std::string render_expr_in_compute() { return render_expr_in_compute_leaf(E{}); }

// Compile-time trait: `compute_ref_extractions<E>::indices` is a
// std::index_sequence<...> listing the distinct `Ref<N>` indices
// that appear inside `expr::Compute<...>` subtrees of E. The rule
// renderer emits a `(= ?vN (Rat ?rN))` :when clause for each.

template <class Seq1, class Seq2> struct concat_index_seq;
template <size_t... A, size_t... B>
struct concat_index_seq<std::index_sequence<A...>, std::index_sequence<B...>> {
    using type = std::index_sequence<A..., B...>;
};
template <class S1, class S2>
using concat_index_seq_t = typename concat_index_seq<S1, S2>::type;

// Forward declarations — refs_used_in_compute and its fold helper
// recurse through each other so both templates must be visible
// before any specialization references them.
template <class E, bool InsideCompute = false> struct refs_used_in_compute;
template <bool InsideCompute, class... Es>     struct refs_used_in_compute_fold;

// Primary template (non-expr leaves: nothing to collect).
template <class E, bool InsideCompute>
struct refs_used_in_compute { using type = std::index_sequence<>; };

template <int N, bool InsideCompute>
struct refs_used_in_compute<expr::Ref<N>, InsideCompute> {
    using type = std::conditional_t<
        InsideCompute,
        std::index_sequence<static_cast<size_t>(N)>,
        std::index_sequence<>>;
};

template <class Seed, bool InsideCompute>
struct refs_used_in_compute<expr::Canonical<Seed>, InsideCompute> {
    using type = std::index_sequence<>;
};

template <class Op, class... Args, bool InsideCompute>
struct refs_used_in_compute<expr::Build<Op, Args...>, InsideCompute> {
    using type = typename refs_used_in_compute_fold<InsideCompute, Args...>::type;
};

template <class Prim, class... Args, bool InsideCompute>
struct refs_used_in_compute<expr::Compute<Prim, Args...>, InsideCompute> {
    // Children inherit InsideCompute = true.
    using type = typename refs_used_in_compute_fold<true, Args...>::type;
};

template <bool InsideCompute, class... Es>
struct refs_used_in_compute_fold { using type = std::index_sequence<>; };
template <bool InsideCompute, class Head, class... Rest>
struct refs_used_in_compute_fold<InsideCompute, Head, Rest...> {
    using type = concat_index_seq_t<
        typename refs_used_in_compute<Head, InsideCompute>::type,
        typename refs_used_in_compute_fold<InsideCompute, Rest...>::type>;
};

// Action wrappers forward to the inner expression. Neither wrapper
// is itself a Compute, so InsideCompute stays false at the root.
template <class A, bool InsideCompute>
struct refs_used_in_compute_action;
template <class E, bool InsideCompute>
struct refs_used_in_compute_action<action::Return<E>, InsideCompute>
    : refs_used_in_compute<E, InsideCompute> {};
template <class E, bool InsideCompute>
struct refs_used_in_compute_action<action::Normalize<E>, InsideCompute>
    : refs_used_in_compute<E, InsideCompute> {};

// Deduplicate a sorted-or-unsorted index_sequence into a sorted+unique form.
// N is small (≤ Ref count ≤ a handful), so the O(N²) form is fine.
template <class Seq> struct index_seq_sort_unique { using type = std::index_sequence<>; };
template <size_t Head, size_t... Tail>
struct index_seq_sort_unique<std::index_sequence<Head, Tail...>> {
private:
    template <size_t X, class S> struct insert_unique;
    template <size_t X> struct insert_unique<X, std::index_sequence<>> {
        using type = std::index_sequence<X>;
    };
    template <size_t X, size_t H, size_t... T>
    struct insert_unique<X, std::index_sequence<H, T...>> {
        using type = std::conditional_t<
            (X == H),
            std::index_sequence<H, T...>,
            std::conditional_t<
                (X < H),
                std::index_sequence<X, H, T...>,
                concat_index_seq_t<std::index_sequence<H>,
                    typename insert_unique<X, std::index_sequence<T...>>::type>>>;
    };
public:
    using type = typename insert_unique<Head,
        typename index_seq_sort_unique<std::index_sequence<Tail...>>::type>::type;
};

template <class A>
using compute_extraction_indices_t =
    typename index_seq_sort_unique<
        typename refs_used_in_compute_action<A, false>::type>::type;

// Push `(= ?vN (Rat ?rN))` extraction clauses for each referenced
// index. Written as a function template (not a generic lambda)
// because NVCC 12.x has historically been flaky on
// `[&]<size_t... Is>(std::index_sequence<Is...>)` syntax inside
// host-side C++20 code, and a silent lambda-template no-op would
// drop the extraction clauses — Compute-using rules would then
// render without the `(Rat ?r)` payload binding and fail egglog's
// type check. This mirrors the `emit_constructors` pattern.
template <size_t... Is>
inline void emit_rat_extractions(std::vector<std::string>& out,
                                  std::index_sequence<Is...>) {
    ((out.push_back(
        std::string{"(= "} + var_name(static_cast<int>(Is))
        + " (Rat " + rat_name(static_cast<int>(Is)) + "))"
    )), ...);
}

// The prior `predicate_has_egg_branch<P>` companion trait and its
// static_assert chain have been deleted: the `predicate_egg<P>`
// trait near the top of this file now owns both the faithfulness
// bit (`has_branch`) and the emission (`emit`), eliminating the
// nominal-pairing drift the chain was guarding.

// ============================================================
// Action → RHS
// ============================================================

template <class A> struct _action_inner;
template <class E> struct _action_inner<action::Return<E>>    { using type = E; };
template <class E> struct _action_inner<action::Normalize<E>> { using type = E; };

template <class A>
inline std::string render_action() {
    using E = typename _action_inner<A>::type;
    return render_expr<E>();
}

}  // namespace rewrite::renderers::egglog_detail

namespace rewrite::renderers {

// `EgglogRuleRenderer` — emits `.egg` rewrite/rule forms.
struct EgglogRuleRenderer {
    template <class Op>
    static std::string render_op_header() {
        return std::string{";; op "} + std::string{Op::egglog_name} + "\n";
    }
    template <class Op>
    static std::string render_op_footer() { return "\n"; }

    template <class Theory, class M, class A, class Me>
    static std::string render_rule() {
        using namespace egglog_detail;

        // Compile-time soundness check: every index referenced by a
        // SameId<M, N> in the match tree must also be bound by a
        // sibling Var<M> / Satisfies<M, _>. See `sameid_ref_seq`
        // and `bound_idx_seq` for the index-set derivation. Without
        // a sibling binder, the emitted `(= ?vM ?vN)` side condition
        // reduces to a tautology and the rule matches everything.
        static_assert(sameid_indices_bound_v<M>,
            "SameId<M, N> references an index not bound by a sibling "
            "Var<M> / Satisfies<M, _> elsewhere in the same match "
            "tree. The rule would match indiscriminately.");

        // Reset per-rule synthesized-variable counter so AnyKind vars
        // get deterministic names within this emission.
        reset_synthesized_counter();

        const bool non_linear  = is_non_linear<M>();
        const bool scope_ok    = scope_stack_is_decidable();
        constexpr Fidelity stat = static_rule_fidelity<M, A>();
        // A rule is Faithful only when every source of approximation
        // is absent:
        //   * static_rule_fidelity (matcher/action structural checks)
        //   * no non-linear Var bindings (e-class vs pool-handle gap)
        //   * every enclosing Scoped is decidable from kinds. Conjunction
        //     scopes emit one rule with AND conditions; disjunction scopes
        //     emit one rule per child alternative.
        const Fidelity fid =
            (stat == Fidelity::Faithful && !non_linear && scope_ok)
                ? Fidelity::Faithful
                : Fidelity::Approximate;

        MatchRender mr = render_match<M>();
        std::string rhs = render_action<A>();

        // Scope-level :when conditions. Iterate the ACTUAL bound Var
        // indices (non-contiguous-safe) rather than `[0, bound_var_count_v)`:
        // a Match pattern that binds Var<0> and Var<3> (skipping 1,2)
        // would otherwise reference unbound `?v1`, `?v2` and fail to
        // load in egglog.
        std::vector<int> bound_indices;
        var_indices_fold<M>::collect(bound_indices);
        // Dedup (non-linear Var binds the same index twice).
        std::sort(bound_indices.begin(), bound_indices.end());
        bound_indices.erase(std::unique(bound_indices.begin(),
                                         bound_indices.end()),
                            bound_indices.end());
        std::vector<std::vector<std::string>> scope_when_alternatives(1);
        for (auto& e : scope_stack()) {
            if (!e.decidable) continue;
            if (e.is_conjunction) {
                for (int idx : bound_indices) {
                    std::string cond = std::string{"("} + e.predicate + " "
                                     + var_name(idx) + ")";
                    for (auto& alt : scope_when_alternatives) alt.push_back(cond);
                }
            } else {
                std::vector<std::vector<std::string>> next;
                for (int idx : bound_indices) {
                    std::string cond = std::string{"("} + e.predicate + " "
                                     + var_name(idx) + ")";
                    for (auto alt : scope_when_alternatives) {
                        alt.push_back(cond);
                        next.push_back(std::move(alt));
                    }
                }
                scope_when_alternatives = std::move(next);
            }
        }

        // Rat-payload extractions: for each `Ref<N>` that appears
        // inside a `Compute<...>` subtree of the Action, add a
        // `(= ?vN (Rat ?rN))` :when clause so the Compute's BigRat
        // arithmetic operates on the extracted payload `?rN`, not
        // on the Expr-typed `?vN`. Without these, the emitted RHS
        // of a Compute-using rule would type-fail in egglog (BigRat
        // operators on Expr arguments).
        std::vector<std::string> rat_extractions;
        using ExtractionIndices = compute_extraction_indices_t<A>;
        egglog_detail::emit_rat_extractions(rat_extractions, ExtractionIndices{});

        std::string out;
        for (std::size_t alt_idx = 0; alt_idx < scope_when_alternatives.size(); ++alt_idx) {
            auto& scope_whens = scope_when_alternatives[alt_idx];
            out += "(rule ((= e ";
            out += mr.pattern;
            out += ")";
            for (auto& w : mr.where)         { out += " "; out += w; }
            for (auto& w : scope_whens)      { out += " "; out += w; }
            for (auto& w : rat_extractions)  { out += " "; out += w; }
            out += ") ((union e ";
            out += rhs;
            out += "))";
            out += " :ruleset ";
            out += ruleset_name(fid);
            out += " :name \"";
            out += Me::name;
            if (scope_when_alternatives.size() > 1) {
                out += "_";
                out += std::to_string(alt_idx);
            }
            out += "\")\n";
        }
        return out;
    }

    template <class Op>
    static std::string render_terminal() {
        return std::string{";;   terminal "} + std::string{Op::egglog_name} + "\n";
    }

    template <class D>
    static std::string render_scoped_open() {
        using namespace egglog_detail;
        if constexpr (D::egglog_decidable_from_kinds) {
            scope_stack().push_back({
                std::string{D::egglog_predicate},
                true,
                D::egglog_is_conjunction,
            });
        } else {
            scope_stack().push_back({std::string{}, false, false});
        }
        return {};
    }
    template <class D>
    static std::string render_scoped_close() {
        egglog_detail::scope_stack().pop_back();
        return {};
    }

    template <class G>
    static std::string render_guarded_open() {
        // Guarded<G, Inner> wraps a rule with a runtime Guard
        // predicate that the matcher-visibility check can't see.
        // If we emitted the inner rule without the Guard, egg would
        // fire in cases the kernel wouldn't — a permissive (i.e.,
        // unsound-on-faithful) direction. Push a scope stack entry
        // marked `!decidable` so `scope_stack_is_decidable()`
        // returns false; the inner rule lands on
        // `kernel-approximate` instead. No theory uses Guarded
        // today, so this is a latent correctness guardrail rather
        // than an active code path.
        egglog_detail::scope_stack().push_back({
            std::string{"<opaque-guard>"}, false, false});
        return {};
    }
    template <class G>
    static std::string render_guarded_close() {
        egglog_detail::scope_stack().pop_back();
        return {};
    }

    template <class... Rs>
    static std::string render_seq_open() { return {}; }
    template <class... Rs>
    static std::string render_seq_close() { return {}; }
    static std::string render_seq_sep() { return {}; }
};

// `EgglogFidelityRenderer` — emits one JSON record per rule.
struct EgglogFidelityRenderer {
    template <class Op>
    static std::string render_op_header() { return {}; }
    template <class Op>
    static std::string render_op_footer() { return {}; }

    template <class Theory, class M, class A, class Me>
    static std::string render_rule() {
        using namespace egglog_detail;
        // Mirror EgglogRuleRenderer's compile-time soundness check —
        // the fidelity sidecar must agree on the same rule set.
        static_assert(sameid_indices_bound_v<M>,
            "SameId<M, N> references an unbound index (fidelity renderer).");

        const bool non_linear   = is_non_linear<M>();
        const bool scope_ok     = scope_stack_is_decidable();
        constexpr Fidelity stat = static_rule_fidelity<M, A>();
        const Fidelity fid =
            (stat == Fidelity::Faithful && !non_linear && scope_ok)
                ? Fidelity::Faithful
                : Fidelity::Approximate;

        const char* reason = "";
        if (non_linear) reason = "NonLinearVar";
        else if constexpr (match_contains_sameid<M>::value) reason = "SameId";
        else if constexpr (!match_preds_faithful<M>::value) reason = "NonFaithfulPredicate";
        else if constexpr (!action_computes_faithful<A>::value)
            reason = "OverflowSensitiveCompute";
        else if (!scope_ok) reason = "OpaqueScope";

        std::string scope_name;
        for (auto& e : scope_stack()) {
            if (!scope_name.empty()) scope_name += "+";
            scope_name += e.predicate.empty() ? std::string{"<opaque>"} : e.predicate;
        }

        std::string out = "{";
        out += "\"tag\":\"";     out += Me::name;            out += "\"";
        out += ",\"fidelity\":\""; out += fidelity_label(fid); out += "\"";
        out += ",\"ruleset\":\""; out += ruleset_name(fid);   out += "\"";
        if (fid == Fidelity::Approximate && *reason) {
            out += ",\"reason\":\""; out += reason; out += "\"";
        }
        if (!scope_name.empty()) {
            out += ",\"scope\":\""; out += scope_name; out += "\"";
        }
        out += "}";
        return out;
    }

    template <class Op>
    static std::string render_terminal() { return {}; }

    template <class D>
    static std::string render_scoped_open() {
        using namespace egglog_detail;
        if constexpr (D::egglog_decidable_from_kinds) {
            scope_stack().push_back({
                std::string{D::egglog_predicate},
                true,
                D::egglog_is_conjunction,
            });
        } else {
            scope_stack().push_back({std::string{}, false, false});
        }
        return {};
    }
    template <class D>
    static std::string render_scoped_close() {
        egglog_detail::scope_stack().pop_back();
        return {};
    }

    template <class G>
    static std::string render_guarded_open() {
        // Mirrors EgglogRuleRenderer — mark the scope opaque so the
        // rule inside classifies Approximate.
        egglog_detail::scope_stack().push_back({
            std::string{"<opaque-guard>"}, false, false});
        return {};
    }
    template <class G>
    static std::string render_guarded_close() {
        egglog_detail::scope_stack().pop_back();
        return {};
    }

    template <class... Rs>
    static std::string render_seq_open() { return {}; }
    template <class... Rs>
    static std::string render_seq_close() { return {}; }
    static std::string render_seq_sep() { return ","; }
};

// ============================================================
// Theory preamble: datatype + BigRat + analysis relations
// ============================================================

namespace egglog_detail {

template <class K>
inline void emit_one_constructor(std::string& out) {
    out += std::string{"  ("} + std::string{K::egglog_name};
    if constexpr (K::is_binary) {
        out += " Expr Expr";
    } else if constexpr (K::is_unary) {
        out += " Expr";
    } else if constexpr (is_rat_value_kind<K>) {
        out += " BigRat";
    }
    out += std::string{")\n"};
}

template <class Kinds, size_t... Is>
inline std::string emit_constructors(std::index_sequence<Is...>) {
    std::string out;
    (emit_one_constructor<std::tuple_element_t<Is, Kinds>>(out), ...);
    return out;
}

// ---------- Analysis-rule emission ----------
//
// The relations declared in the preamble (`finite-kind`, `has-undef`,
// `rat-positive`, `is-<K>`, etc.) are only useful if some rule
// populates them. Emit one population rule per (kind, relation) combo:
//
//   is-<K>: one rule per K — `(rule ((= e (<K-ctor> …))) ((is-K e)))`
//   finite-kind: one rule per kind whose top constructor is finite
//     (i.e., not NegInf/PosInf/Undef). These seed `finite-kind e` for
//     every pattern whose top-level kind is finite. Note: this matches
//     the kernel's per-child-kind FiniteDomain semantics (check the
//     IMMEDIATE top constructor), not a recursive all-subterm-finite.
//   has-undef: populated only for the Undef constructor.
//   rat-positive/negative/zero/nonzero: populated by matching on the
//     Rat constructor's BigRat payload and inspecting its sign.
//
// Populator helpers are emitted as constructor-aware patterns that
// work uniformly across kinds. Binary Op emits `(<name> ?a ?b)`;
// unary emits `(<name> ?a)`; nullary-singleton emits `(<name>)`;
// value kind (Rat) emits `(<name> ?v)`.

template <class K>
inline std::string kind_constructor_pattern() {
    // Emit "(<ctor> …)" with distinct variable names per child slot
    // and the value-payload slot if the kind is a ValueKind.
    std::string out = std::string{"("} + std::string{K::egglog_name};
    if constexpr (K::is_binary) {
        out += " ?a ?b";
    } else if constexpr (K::is_unary) {
        out += " ?a";
    } else if constexpr (is_rat_value_kind<K>) {
        out += " ?r";
    }
    // nullary-singleton: nothing
    out += ")";
    return out;
}

// Analysis rules populate relations (`is-<K>`, `finite-kind`,
// `is-infinite`, `has-undef`, `rat-positive/negative/zero/nonzero`)
// that faithful rules gate on. An analysis rule is only useful if
// some ruleset that contains it gets saturated — a rule with no
// `:ruleset` annotation goes into egglog's default ruleset and is
// skipped when the driver runs `(saturate kernel-faithful)` only.
//
// Since egglog allows at most one `:ruleset` per rule, we emit each
// analysis rule TWICE — once tagged `:ruleset kernel-faithful` and
// once `:ruleset kernel-approximate`. The two emissions share the
// same e-graph, so either saturation populates the relation for
// both ruleset consumers. Verbose but robust: any schedule that
// saturates at least one of the kernel rulesets gets the analyses
// for free.

template <class K>
inline std::string emit_is_kind_rule_in(const char* rs) {
    // (rule ((= e <pattern>)) ((is-<K> e)) :ruleset <rs>)
    std::string out = "(rule ((= e ";
    out += kind_constructor_pattern<K>();
    out += ")) ((is-";
    out += std::string{K::egglog_name};
    out += " e)) :ruleset ";
    out += rs;
    out += ")\n";
    return out;
}
template <class K>
inline std::string emit_is_kind_rule() {
    return emit_is_kind_rule_in<K>("kernel-faithful")
         + emit_is_kind_rule_in<K>("kernel-approximate");
}

template <class K>
inline std::string emit_finite_kind_rule_in(const char* rs) {
    // Emit only for finite kinds. Non-finite kinds (NegInf, PosInf,
    // Undef) are deliberately omitted so `finite-kind e` is never
    // derivable when e's top constructor is one of those.
    if constexpr (K::is_finite) {
        std::string out = "(rule ((= e ";
        out += kind_constructor_pattern<K>();
        out += ")) ((finite-kind e)) :ruleset ";
        out += rs;
        out += ")\n";
        return out;
    } else {
        return std::string{};
    }
}
template <class K>
inline std::string emit_finite_kind_rule() {
    return emit_finite_kind_rule_in<K>("kernel-faithful")
         + emit_finite_kind_rule_in<K>("kernel-approximate");
}

template <class K>
inline std::string emit_is_infinite_rule_in(const char* rs) {
    // Emit only for non-finite kinds EXCEPT Undef: that means NegInf
    // and PosInf. The `is-infinite` relation is used by rules with
    // the `IsInfinite` predicate; `IsUndef` has its own relation.
    if constexpr (!K::is_finite) {
        if (std::string_view{K::egglog_name} != std::string_view{"Undef"}) {
            std::string out = "(rule ((= e ";
            out += kind_constructor_pattern<K>();
            out += ")) ((is-infinite e)) :ruleset ";
            out += rs;
            out += ")\n";
            return out;
        }
    }
    return std::string{};
}
template <class K>
inline std::string emit_is_infinite_rule() {
    return emit_is_infinite_rule_in<K>("kernel-faithful")
         + emit_is_infinite_rule_in<K>("kernel-approximate");
}

template <class K>
inline std::string emit_has_undef_rule_in(const char* rs) {
    // Populate `has-undef` ONLY for the Undef constructor. Per the
    // domain semantics in theory/eml/domains.cuh, HasUndef's covers
    // predicate checks whether a bound child's IMMEDIATE kind is
    // Undef — not a recursive property. (Rules under
    // Scoped<HasUndef, …> additionally require has-undef on SOME
    // bound var; EgglogRuleRenderer emits one rule per bound-var
    // alternative for disjunction scopes.
    if (std::string_view{K::egglog_name} == std::string_view{"Undef"}) {
        return std::string{"(rule ((= e "}
             + kind_constructor_pattern<K>()
             + std::string{")) ((has-undef e)) :ruleset "}
             + rs
             + std::string{")\n"};
    }
    return std::string{};
}
template <class K>
inline std::string emit_has_undef_rule() {
    return emit_has_undef_rule_in<K>("kernel-faithful")
         + emit_has_undef_rule_in<K>("kernel-approximate");
}

// `has-one-infinite`: populated when the top constructor is NegInf
// or PosInf. This mirrors the semantics of `is-infinite` but lives
// in its own relation so the HasOneInfinite domain (defined in the
// theory's domains.cuh for both EML and TT) can gate rules on
// "this expr is one of the infinite kinds". No theory currently
// uses `Scoped<HasOneInfinite, ...>`, but the relation is declared
// in the preamble so the populator has to exist to avoid a dead
// `:when (has-one-infinite ?v)` clause if such a rule is added.
template <class K>
inline std::string emit_has_one_infinite_rule_in(const char* rs) {
    if constexpr (!K::is_finite) {
        if (std::string_view{K::egglog_name} != std::string_view{"Undef"}) {
            std::string out = "(rule ((= e ";
            out += kind_constructor_pattern<K>();
            out += ")) ((has-one-infinite e)) :ruleset ";
            out += rs;
            out += ")\n";
            return out;
        }
    }
    return std::string{};
}
template <class K>
inline std::string emit_has_one_infinite_rule() {
    return emit_has_one_infinite_rule_in<K>("kernel-faithful")
         + emit_has_one_infinite_rule_in<K>("kernel-approximate");
}

template <class Kinds, size_t... Is>
inline std::string emit_analysis_rules(std::index_sequence<Is...>) {
    std::string out;
    // is-<K>: one per kind. Grouped first for readability.
    out += ";; ---- is-<K> relations (top-constructor discrimination) ----\n";
    (( out += emit_is_kind_rule<std::tuple_element_t<Is, Kinds>>() ), ...);
    out += "\n;; ---- finite-kind (top constructor is finite) ----\n";
    (( out += emit_finite_kind_rule<std::tuple_element_t<Is, Kinds>>() ), ...);
    out += "\n;; ---- is-infinite (NegInf or PosInf) ----\n";
    (( out += emit_is_infinite_rule<std::tuple_element_t<Is, Kinds>>() ), ...);
    out += "\n;; ---- has-undef (top constructor is Undef) ----\n";
    (( out += emit_has_undef_rule<std::tuple_element_t<Is, Kinds>>() ), ...);
    out += "\n;; ---- has-one-infinite (top constructor is NegInf or PosInf) ----\n";
    (( out += emit_has_one_infinite_rule<std::tuple_element_t<Is, Kinds>>() ), ...);
    // Rat-value predicates: match the Rat constructor's BigRat payload.
    // Rendered independently of the Kinds iteration because they
    // reference the Rat constructor name directly; egglog's BigRat
    // sort supports comparison with `(bigrat n d)` literals.
    //
    // Egglog's `BigRat` literals require `(bigint N)` wrappers for
    // numerator and denominator (see bases/reduce_common.egg which
    // uses the same form). Bare i64 literals fail the load-time
    // type check with "Expect expression 0 to have type BigInt".
    //
    // Same duplication strategy as the kind-level rules above: once
    // per fidelity ruleset so either saturation populates the
    // rat-sign relations.
    out += "\n;; ---- rat-sign predicates (inspect Rat's BigRat payload) ----\n";
    for (const char* rs : {"kernel-faithful", "kernel-approximate"}) {
        out += "(rule ((= e (Rat ?r)) (> ?r (bigrat (bigint 0) (bigint 1)))) ((rat-positive e)) :ruleset "; out += rs; out += ")\n";
        out += "(rule ((= e (Rat ?r)) (< ?r (bigrat (bigint 0) (bigint 1)))) ((rat-negative e)) :ruleset "; out += rs; out += ")\n";
        out += "(rule ((= e (Rat ?r)) (= ?r (bigrat (bigint 0) (bigint 1)))) ((rat-zero e)) :ruleset ";     out += rs; out += ")\n";
        out += "(rule ((= e (Rat ?r)) (!= ?r (bigrat (bigint 0) (bigint 1)))) ((rat-nonzero e)) :ruleset "; out += rs; out += ")\n";
    }
    return out;
}

template <class K>
inline std::string emit_is_kind_relation_decl() {
    return std::string{"(relation is-"}
         + std::string{K::egglog_name}
         + std::string{" (Expr))\n"};
}

template <class Kinds, size_t... Is>
inline std::string emit_is_kind_relation_decls(std::index_sequence<Is...>) {
    std::string out;
    (( out += emit_is_kind_relation_decl<std::tuple_element_t<Is, Kinds>>() ), ...);
    return out;
}

}  // namespace egglog_detail

template <class Theory>
inline std::string egglog_preamble() {
    using Kinds = typename Theory::Sig::kinds;
    constexpr auto seq = std::make_index_sequence<std::tuple_size_v<Kinds>>{};
    std::string out;
    out += ";; Auto-generated by rewrite::renderers::egglog.\n";
    out += ";; DO NOT EDIT — regenerate via tests/egglog_emit/driver.cu.\n\n";
    out += "(datatype Expr\n";
    out += egglog_detail::emit_constructors<Kinds>(seq);
    out += ")\n\n";
    out += ";; ---- Analysis relations ----\n";
    out += "(relation finite-kind (Expr))\n";
    out += "(relation has-undef (Expr))\n";
    out += "(relation has-one-infinite (Expr))\n";
    out += "(relation is-infinite (Expr))\n";
    out += "(relation rat-positive (Expr))\n";
    out += "(relation rat-negative (Expr))\n";
    out += "(relation rat-zero (Expr))\n";
    out += "(relation rat-nonzero (Expr))\n";
    out += egglog_detail::emit_is_kind_relation_decls<Kinds>(seq);
    out += "\n;; ---- Rulesets ----\n";
    out += "(ruleset kernel-faithful)\n";
    out += "(ruleset kernel-approximate)\n";
    out += "\n;; ---- Analysis rules (populate relations from top constructor) ----\n";
    out += egglog_detail::emit_analysis_rules<Kinds>(seq);
    return out;
}

}  // namespace rewrite::renderers
