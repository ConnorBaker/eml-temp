#pragma once

// rewrite::  — normalization of Rules and Programs.
//
// `NormalizeRule_t<R>` renumbers `Var` indices in the match to 0..N-1 (in
// left-to-right traversal order, first-occurrence wins) and renames `Ref`s
// in the action to match. `NormalizeProgram_t<P>` flattens nested `Seq`s
// and drops `Scoped<AnyDomain, P>`.
//
// Var renumbering lets NoConflictingRules compare matches up to
// variable-name alpha-equivalence (e.g., `Shape<Mul, Var<3>, Var<1>>`
// and `Shape<Mul, Var<0>, Var<1>>` are recognized as structurally equal
// after normalization).
//
// EML rules are already written in canonical variable order, so
// normalization is a no-op for them in practice; the audit is the
// primary consumer.

#include <tuple>
#include <type_traits>

#include "program.cuh"
#include "match.cuh"
#include "action.cuh"
#include "expr.cuh"
#include "domain.cuh"
#include "errors.cuh"

namespace rewrite {

namespace detail {

// Flatten nested Seq (e.g. Seq<Seq<A, B>, C> -> Seq<A, B, C>) into a flat
// list, preserving order. Seq<> is the empty list.
template <class P> struct flatten_one { using type = std::tuple<P>; };
template <class... Rs> struct flatten_one<Seq<Rs...>> {
    using type = decltype(std::tuple_cat(std::declval<typename flatten_one<Rs>::type>()...));
};

template <class Tuple> struct as_seq;
template <class... Rs> struct as_seq<std::tuple<Rs...>> { using type = Seq<Rs...>; };

template <class P> using flatten_seq_t =
    typename as_seq<typename flatten_one<P>::type>::type;

// ---------- Var renumbering ----------
//
// Walk a Match / Action tree threading a `Seen` tuple of integer
// constants (the original Var indices encountered, in first-occurrence
// order). Each Var<N> / Satisfies<N, _> / Ref<N> is remapped to its
// position in Seen. SameId<M,N> references those existing binders and
// is remapped in a second pass after the full binder order is known.

template <int N> using int_const = std::integral_constant<int, N>;

// pos_in<T, Tuple>: 0-based position of T in Tuple, or -1 if absent.
template <class T, class Tuple> struct pos_in;
template <class T> struct pos_in<T, std::tuple<>> : std::integral_constant<int, -1> {};
template <class T, class... Rest>
struct pos_in<T, std::tuple<T, Rest...>> : std::integral_constant<int, 0> {};
template <class T, class Head, class... Rest>
struct pos_in<T, std::tuple<Head, Rest...>> {
private:
    static constexpr int tail = pos_in<T, std::tuple<Rest...>>::value;
public:
    static constexpr int value = (tail == -1) ? -1 : 1 + tail;
};

// append_if_new<T, Tuple>: Tuple if T is already in it, else Tuple with T appended.
template <class T, class Tuple> struct append_if_new {
    using type = std::conditional_t<
        pos_in<T, Tuple>::value >= 0,
        Tuple,
        decltype(std::tuple_cat(std::declval<Tuple>(),
                                std::declval<std::tuple<T>>()))>;
};

// idx_for<N, Tuple>: pos_in<int_const<N>, Tuple>; append Tuple if absent.
// Produces <new_idx, new_seen>.
template <int N, class Seen> struct idx_for {
    using key = int_const<N>;
    using new_seen = typename append_if_new<key, Seen>::type;
    static constexpr int value = (pos_in<key, Seen>::value >= 0)
        ? pos_in<key, Seen>::value
        : std::tuple_size_v<Seen>;
};

// ---------- Match binder collection ----------
//
// First pass: collect every Var<N>/Satisfies<N,P> binder in
// left-to-right first-occurrence order. SameId<M,N> is deliberately
// not a binder; it is checked against this final set in the second
// pass. This two-pass shape lets SameId refer to sibling binders that
// appear later in the match tree.

template <class M, class Seen> struct collect_match_seen { using type = Seen; };

template <int N, class Seen>
struct collect_match_seen<match::Var<N>, Seen> {
    using type = typename idx_for<N, Seen>::new_seen;
};

template <int N, class P, class Seen>
struct collect_match_seen<match::Satisfies<N, P>, Seen> {
    using type = typename idx_for<N, Seen>::new_seen;
};

template <class Seen, class... Ps> struct collect_shape_seen;
template <class Seen>
struct collect_shape_seen<Seen> { using type = Seen; };
template <class Seen, class P, class... Rest>
struct collect_shape_seen<Seen, P, Rest...> {
    using after_first = typename collect_match_seen<P, Seen>::type;
    using type = typename collect_shape_seen<after_first, Rest...>::type;
};

template <class Op, class... Ps, class Seen>
struct collect_match_seen<match::Shape<Op, Ps...>, Seen> {
    using type = typename collect_shape_seen<Seen, Ps...>::type;
};

// ---------- Match renumbering ----------
//
// `renumber_match<M, Seen>` yields the renamed match using the final
// Seen tuple from `collect_match_seen`. It does not append new binders;
// missing entries are bugs in the caller and fire static_asserts.

template <class M, class Seen> struct renumber_match;

// Leaf: Var<N>.
template <int N, class Seen>
struct renumber_match<match::Var<N>, Seen> {
    static constexpr int mapped = pos_in<int_const<N>, Seen>::value;
    static_assert(mapped >= 0, "Var<N> missing from collected match binder set");
    using type     = match::Var<mapped>;
    using new_seen = Seen;
};

// Leaf: Satisfies<N, P>.
template <int N, class P, class Seen>
struct renumber_match<match::Satisfies<N, P>, Seen> {
    static constexpr int mapped = pos_in<int_const<N>, Seen>::value;
    static_assert(mapped >= 0, "Satisfies<N, P> missing from collected match binder set");
    using type     = match::Satisfies<mapped, P>;
    using new_seen = Seen;
};

template <int M, int N, class Seen>
struct renumber_match<match::SameId<M, N>, Seen> {
    static constexpr int mapped_m = pos_in<int_const<M>, Seen>::value;
    static constexpr int mapped_n = pos_in<int_const<N>, Seen>::value;
    static_assert(mapped_m >= 0 && mapped_n >= 0,
                  "SameId<M, N> references an index with no sibling Var/Satisfies binder");
    using type     = match::SameId<mapped_m, mapped_n>;
    using new_seen = Seen;
};

template <class P, class Seen>
struct renumber_match<match::Where<P>, Seen> {
    using type     = match::Where<P>;
    using new_seen = Seen;
};

// Leaf: Exactly<Seed>, RatLit<K, V>, AnyKind<K> — no Var.
template <class Seed, class Seen>
struct renumber_match<match::Exactly<Seed>, Seen> {
    using type     = match::Exactly<Seed>;
    using new_seen = Seen;
};
template <class K, int V, class Seen>
struct renumber_match<match::RatLit<K, V>, Seen> {
    using type     = match::RatLit<K, V>;
    using new_seen = Seen;
};
template <class K, class Seen>
struct renumber_match<match::AnyKind<K>, Seen> {
    using type     = match::AnyKind<K>;
    using new_seen = Seen;
};

// Recursive: Shape<Op, Ps...>. Thread Seen through each P in order.
template <class Seen, class... Ps> struct renumber_shape_children;
template <class Seen>
struct renumber_shape_children<Seen> {
    using types    = std::tuple<>;
    using new_seen = Seen;
};
template <class Seen, class P, class... Rest>
struct renumber_shape_children<Seen, P, Rest...> {
    using first_r      = renumber_match<P, Seen>;
    using rest_r       = renumber_shape_children<Seen, Rest...>;
    using types        = decltype(std::tuple_cat(
        std::declval<std::tuple<typename first_r::type>>(),
        std::declval<typename rest_r::types>()));
    using new_seen     = typename rest_r::new_seen;
};

template <class Tuple> struct tuple_to_shape;
template <class Op, class... Ps>
struct tuple_to_shape<std::tuple<Op, Ps...>> { using type = match::Shape<Op, Ps...>; };

template <class Op, class... Ps, class Seen>
struct renumber_match<match::Shape<Op, Ps...>, Seen> {
    using walker   = renumber_shape_children<Seen, Ps...>;
    using type     = typename tuple_to_shape<
        decltype(std::tuple_cat(
            std::declval<std::tuple<Op>>(),
            std::declval<typename walker::types>()))>::type;
    using new_seen = typename walker::new_seen;
};

// ---------- Action renumbering ----------
//
// Use the Seen built from the Match — so Ref<N> in the action maps to
// the same new index as Var<N> did.

template <class A, class Seen> struct renumber_action;

template <int N, class Seen>
struct renumber_action<expr::Ref<N>, Seen> {
    static constexpr int mapped = pos_in<int_const<N>, Seen>::value;
    static_assert(mapped >= 0, "Action refers to a Ref<N> with no matching Var<N> in the rule");
    using type = expr::Ref<mapped>;
};

template <class S, class Seen>
struct renumber_action<expr::Canonical<S>, Seen> {
    using type = expr::Canonical<S>;
};

template <class Op, class... Cs, class Seen>
struct renumber_action<expr::Build<Op, Cs...>, Seen> {
    using type = expr::Build<Op, typename renumber_action<Cs, Seen>::type...>;
};

template <class Prim, class... As, class Seen>
struct renumber_action<expr::Compute<Prim, As...>, Seen> {
    using type = expr::Compute<Prim, typename renumber_action<As, Seen>::type...>;
};

template <class E, class Seen>
struct renumber_action<action::Return<E>, Seen> {
    using type = action::Return<typename renumber_action<E, Seen>::type>;
};

template <class E, class Seen>
struct renumber_action<action::Normalize<E>, Seen> {
    using type = action::Normalize<typename renumber_action<E, Seen>::type>;
};

// Rule normalization: build Seen from Match, then renumber Action using
// the same Seen so Match and Action indices stay consistent.
template <class R> struct normalize_rule { using type = R; };
template <class M, class A, class Me>
struct normalize_rule<Rule<M, A, Me>> {
    using seen = typename collect_match_seen<M, std::tuple<>>::type;
    using match_r = renumber_match<M, seen>;
    using type = Rule<
        typename match_r::type,
        typename renumber_action<A, seen>::type,
        Me>;
};
template <class R> using normalize_rule_t = typename normalize_rule<R>::type;

// Walk a flattened Program and normalize every Rule leaf.
template <class Seq> struct normalize_all_rules;
template <class... Rs>
struct normalize_all_rules<Seq<Rs...>> {
    using type = Seq<normalize_rule_t<Rs>...>;
};

// Scoped / Guarded are structural wrappers — normalization recurses into
// their inner program. Terminal is unchanged.
template <class P> struct normalize_structure;
template <class P> using normalize_structure_t = typename normalize_structure<P>::type;

template <class... Rs>
struct normalize_structure<Seq<Rs...>> {
    using flat = flatten_seq_t<Seq<normalize_structure_t<Rs>...>>;
    using type = flat;
};

// Scoped<AnyDomain, Inner>: AnyDomain is the identity scope; drop it
// per DESIGN §822. Normalization recurses into Inner first.
template <class Inner>
struct normalize_structure<Scoped<rewrite::domain::AnyDomain, Inner>> {
    using type = normalize_structure_t<Inner>;
};

// Scoped<NeverDomain, Inner>: empty scope. The rule/subtree can never
// fire; drop to Seq<> so it vanishes from dispatch. Keeps the
// normalized program minimal and lets downstream audits skip
// impossible branches.
template <class Inner>
struct normalize_structure<Scoped<rewrite::domain::NeverDomain, Inner>> {
    using type = Seq<>;
};

// Nested Scoped<D1, Scoped<D2, Inner>> folds into
// Scoped<Intersect<D1, D2>, Inner>. Constrained so D1 is neither
// AnyDomain nor NeverDomain (those are handled by the outer-specific
// specializations above — otherwise both partials match). D2 can be
// anything: Intersect handles Any/Never, and the re-entry into
// normalize_structure_t picks the correct single-layer specialization.
template <class D1, class D2, class Inner>
    requires (!std::is_same_v<D1, rewrite::domain::AnyDomain>
              && !std::is_same_v<D1, rewrite::domain::NeverDomain>)
struct normalize_structure<Scoped<D1, Scoped<D2, Inner>>> {
    using type = normalize_structure_t<
        Scoped<rewrite::domain::Intersect_t<D1, D2>, Inner>>;
};

template <class D, class Inner>
struct normalize_structure<Scoped<D, Inner>> {
    using type = Scoped<D, normalize_structure_t<Inner>>;
};

template <class G, class Inner>
struct normalize_structure<Guarded<G, Inner>> {
    using type = Guarded<G, normalize_structure_t<Inner>>;
};

template <class M, class A, class Me>
struct normalize_structure<Rule<M, A, Me>> {
    using type = normalize_rule_t<Rule<M, A, Me>>;
};

template <class Op>
struct normalize_structure<Terminal<Op>> { using type = Terminal<Op>; };

// ---------- Terminal-last structural invariants (DESIGN §550-559) ----
//
// After structural normalization, the outermost Seq must contain
// exactly one `Terminal<Op>` and it must be the final element. These
// helpers inspect the normalized Program; `ProgramC<Program>` applies
// them via static_assert so a malformed theory trips
// `errors::TerminalNotLast<Op, Program>` at concept-check time.

template <class P> struct count_terminals : std::integral_constant<int, 0> {};
template <class Op>
struct count_terminals<Terminal<Op>> : std::integral_constant<int, 1> {};
template <class D, class Inner>
struct count_terminals<Scoped<D, Inner>> : count_terminals<Inner> {};
template <class G, class Inner>
struct count_terminals<Guarded<G, Inner>> : count_terminals<Inner> {};
template <class... Rs>
struct count_terminals<Seq<Rs...>>
    : std::integral_constant<int, (count_terminals<Rs>::value + ... + 0)> {};
template <class P> inline constexpr int count_terminals_v = count_terminals<P>::value;

// terminal_is_last<P>: true iff P's outermost Seq has Terminal<Op> as
// its last element, OR P is itself Terminal<Op>. Non-Seq / non-Terminal
// Programs are "not last" (must be embedded in a Seq ending with
// Terminal).
template <class P> struct terminal_is_last : std::false_type {};
template <class Op>
struct terminal_is_last<Terminal<Op>> : std::true_type {};
template <class Op>
struct terminal_is_last<Seq<Terminal<Op>>> : std::true_type {};
template <class First, class Second, class... Rest>
struct terminal_is_last<Seq<First, Second, Rest...>>
    : terminal_is_last<Seq<Second, Rest...>> {};
template <class D, class Inner>
struct terminal_is_last<Scoped<D, Inner>> : terminal_is_last<Inner> {};
template <class G, class Inner>
struct terminal_is_last<Guarded<G, Inner>> : terminal_is_last<Inner> {};
template <class P> inline constexpr bool terminal_is_last_v = terminal_is_last<P>::value;

// terminal_outside_scopes<P>: true iff no Terminal<Op> appears inside
// a `Scoped<D, ...>` or `Guarded<G, ...>` wrapper. Terminal placement
// under a potentially-empty scope (NeverDomain via Intersect) risks
// dropping the entire op's fallback at normalize time — a subtle
// silent failure. Theories should put Terminal at the outermost Seq.
// `ProgramC<P>` enforces this alongside terminal_is_last.
template <class P> struct terminal_outside_scopes : std::true_type {};
template <class Op>
struct terminal_outside_scopes<Terminal<Op>> : std::true_type {};
template <class... Rs>
struct terminal_outside_scopes<Seq<Rs...>>
    : std::bool_constant<(terminal_outside_scopes<Rs>::value && ...)> {};
template <class M, class A, class Me>
struct terminal_outside_scopes<Rule<M, A, Me>> : std::true_type {};
// Scoped/Guarded inside: walk the inner; if a Terminal shows up there,
// it's misplaced.
namespace has_terminal_detail {
template <class P> struct has_terminal : std::false_type {};
template <class Op> struct has_terminal<Terminal<Op>> : std::true_type {};
template <class M, class A, class Me> struct has_terminal<Rule<M, A, Me>> : std::false_type {};
template <class... Rs>
struct has_terminal<Seq<Rs...>>
    : std::bool_constant<(has_terminal<Rs>::value || ...)> {};
template <class D, class Inner>
struct has_terminal<Scoped<D, Inner>> : has_terminal<Inner> {};
template <class G, class Inner>
struct has_terminal<Guarded<G, Inner>> : has_terminal<Inner> {};
}  // namespace has_terminal_detail
template <class D, class Inner>
struct terminal_outside_scopes<Scoped<D, Inner>>
    : std::bool_constant<!has_terminal_detail::has_terminal<Inner>::value> {};
template <class G, class Inner>
struct terminal_outside_scopes<Guarded<G, Inner>>
    : std::bool_constant<!has_terminal_detail::has_terminal<Inner>::value> {};
template <class P>
inline constexpr bool terminal_outside_scopes_v = terminal_outside_scopes<P>::value;

// terminal_op_of<P>: the Op of the (first) Terminal inside P. Assumes
// count_terminals_v<P> >= 1 (caller checks). Used to populate the
// TerminalNotLast error template with a useful Op.
template <class P> struct terminal_op_of { using type = void; };
template <class Op>
struct terminal_op_of<Terminal<Op>> { using type = Op; };
template <class D, class Inner>
struct terminal_op_of<Scoped<D, Inner>> : terminal_op_of<Inner> {};
template <class G, class Inner>
struct terminal_op_of<Guarded<G, Inner>> : terminal_op_of<Inner> {};
template <class First, class... Rest>
struct terminal_op_of<Seq<First, Rest...>> {
    using head = typename terminal_op_of<First>::type;
    using type = std::conditional_t<std::is_same_v<head, void>,
        typename terminal_op_of<Seq<Rest...>>::type, head>;
};
template <> struct terminal_op_of<Seq<>> { using type = void; };
template <class P> using terminal_op_of_t = typename terminal_op_of<P>::type;

// program_well_formed_v<P>: exactly one Terminal, it is last, AND
// it doesn't sit inside a Scoped/Guarded wrapper that could make it
// conditionally disappear after normalization.
template <class P>
inline constexpr bool program_well_formed_v =
    (count_terminals_v<P> == 1)
    && terminal_is_last_v<P>
    && terminal_outside_scopes_v<P>;

}  // namespace detail

// ---------- Public program-structure helpers ----------
//
// These lift the analysis primitives out of `detail::` so callers
// (ProgramC, audits, static interpreters) reference them without
// reaching into library internals. Implementations stay in detail.

template <class P>
inline constexpr int count_terminals_v = detail::count_terminals_v<P>;

template <class P>
inline constexpr bool terminal_is_last_v = detail::terminal_is_last_v<P>;

template <class P>
inline constexpr bool terminal_outside_scopes_v = detail::terminal_outside_scopes_v<P>;

template <class P>
using terminal_op_of_t = detail::terminal_op_of_t<P>;

template <class P>
inline constexpr bool program_well_formed_v = detail::program_well_formed_v<P>;

template <class R>
using NormalizeRule_t = detail::normalize_rule_t<R>;

// NormalizeProgram: purely structural. Flattens nested Seq, drops
// AnyDomain/NeverDomain Scopes, folds nested Scopes via Intersect.
// The Terminal-last invariant check (DESIGN §550-559) lives separately
// in `ProgramC<P>` (concepts.cuh) and in `CanonicalProgramFor_t`'s
// static_assert, so algebra-law scaffolding can normalize
// sub-fragments without a Terminal.
template <class P>
using NormalizeProgram_t = detail::normalize_structure_t<P>;

template <class P>
struct NormalizeProgram { using type = NormalizeProgram_t<P>; };

// CanonicalProgramFor_t: Theory-level entry point. Applies the
// Terminal-last invariant — every operator's canonical program MUST
// have exactly one Terminal<Op> and it MUST be the last element of
// the outermost Seq. `TerminalNotLast<Op, Program>` surfaces the
// failing theory in the compile trace.
//
// The wrapper fires two parallel checks:
//   * A dependent-on-P static_assert emitting the named error via
//     template-argument trail.
//   * A requires-clause via `rewrite::ProgramC<P>` (declared in
//     concepts.cuh) that prevents the alias from instantiating at
//     all if P is malformed — catches the error at the concept
//     boundary before any downstream interpreter sees the type.
// concepts.cuh is included at the bottom via `concepts_adapter.cuh`
// to avoid a circular include (ProgramC's concept body references
// program_well_formed_v defined in THIS file).
namespace detail {
template <class P>
struct canonical_check {
    static_assert(program_well_formed_v<P>,
                  "CanonicalProgramFor_t: the theory's ProgramFor<Op> must "
                  "normalize to a Program with exactly one Terminal<Op> as "
                  "the last element of the outermost Seq. See "
                  "errors::TerminalNotLast in the template trace.");
    using type = P;
    using diagnostic = std::conditional_t<program_well_formed_v<P>, void,
        errors::TerminalNotLast<terminal_op_of_t<P>, P>>;
};
}  // namespace detail

template <class Theory, class Op>
using CanonicalProgramFor_t =
    typename detail::canonical_check<
        NormalizeProgram_t<typename Theory::template ProgramFor<Op>::type>>::type;

}  // namespace rewrite
