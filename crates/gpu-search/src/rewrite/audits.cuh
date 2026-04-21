#pragma once

// rewrite::  — theory and backend audits.
//
// These audits are the compile-time contract between theory and backend.
// Per DESIGN §"The audit set", each audit reports a specific failure by
// template-instantiation trail:
//
//   * TheoryExhaustiveFor<Sig, Theory>    — every op has a ProgramFor.
//   * BackendCoversTheory<Bk, Th, Sig>    — backend covers every shape.
//   * NoConflictingRules<Theory, Sig>     — no two rules with equal match.
//   * CommutativeMonoid<Theory, Op>       — Identity<Op, _, _> present.
//   * AbelianGroup<Theory, Op>            — CM + (InverseCancel OR NegEnc).
//   * DistinctIdentityAbsorber<Theory, Op> — identity seed != absorber seed.
//   * NegationEncodingConsistent<Theory>  — (weak) the declared form is
//                                            consistent with an InverseOp rule.
//   * NoCircularHomomorphisms<Theory>     — no Inward + Outward pair for
//                                            (Outer, Inner, Wrap).

#include <tuple>
#include <type_traits>

#include "program.cuh"
#include "signature.cuh"
#include "shape.cuh"
#include "classify.cuh"
#include "normalize.cuh"
#include "errors.cuh"
#include "domain.cuh"
#include "concepts.cuh"
#include "scope.cuh"
#include "plan.cuh"
#include "meta.cuh"

namespace rewrite {

namespace detail {

template <class T, class Tuple> struct tuple_contains;
template <class T> struct tuple_contains<T, std::tuple<>> : std::false_type {};
template <class T, class Head, class... Tail>
struct tuple_contains<T, std::tuple<Head, Tail...>>
    : std::conditional_t<std::is_same_v<T, Head>, std::true_type,
                         tuple_contains<T, std::tuple<Tail...>>> {};
template <class T, class Tuple>
inline constexpr bool tuple_contains_v = tuple_contains<T, Tuple>::value;

template <class Theory, class Op> struct has_program_for : std::false_type {};
template <class Theory, class Op>
requires requires { typename Theory::template ProgramFor<Op>::type; }
struct has_program_for<Theory, Op> : std::true_type {};

template <class Theory, class OpsTuple> struct all_ops_have_program;
template <class Theory, class... Ops>
struct all_ops_have_program<Theory, std::tuple<Ops...>>
    : std::bool_constant<(has_program_for<Theory, Ops>::value && ...)> {};

template <class Supported, class Shapes> struct check_shapes_covered;
template <class Supported>
struct check_shapes_covered<Supported, std::tuple<>> : std::true_type {};
template <class Supported, class Head, class... Tail>
struct check_shapes_covered<Supported, std::tuple<Head, Tail...>>
    : std::bool_constant<
        tuple_contains_v<Head, Supported> &&
        check_shapes_covered<Supported, std::tuple<Tail...>>::value> {};

template <class Theory, class Supported, class OpsTuple> struct backend_covers_ops;
template <class Theory, class Supported>
struct backend_covers_ops<Theory, Supported, std::tuple<>> : std::true_type {};
template <class Theory, class Supported, class Op, class... Rest>
struct backend_covers_ops<Theory, Supported, std::tuple<Op, Rest...>> {
    using shapes = CollectShapes_t<CanonicalProgramFor_t<Theory, Op>>;
    static constexpr bool value =
        check_shapes_covered<Supported, shapes>::value &&
        backend_covers_ops<Theory, Supported, std::tuple<Rest...>>::value;
};

}  // namespace detail

// Every op in Sig has a `ProgramFor<Op>` specialization on `Theory`.
//
// Diagnostic: when the audit fails, `diagnostic` is
// `errors::MissingProgramFor<Op>` for the FIRST Op missing a
// ProgramFor; when it passes, `diagnostic` is `void`. Consumers can
// static_assert on `std::is_same_v<diagnostic, void>` to surface the
// specific missing Op in NVCC's template trace.
// Note: no `ProgramC<CanonicalProgramFor_t<Theory, FirstOp>>` gate here
// — that was the previous design but it made the whole audit
// unreachable when FirstOp was the missing ProgramFor (the requires
// clause would fail substitution before `diagnostic` could surface
// `MissingProgramFor<FirstOp>`). Per-Op program well-formedness is the
// job of a separate audit; this one's single responsibility is
// exhaustiveness.
template <class Sig, class Theory>
    requires SignatureC<Sig> && TheoryC<Theory>
struct TheoryExhaustiveFor {
    static constexpr bool value = detail::all_ops_have_program<Theory, typename Sig::ops>::value;

private:
    template <class OpsTuple> struct find_missing { using type = void; };
    template <class Op, class... Rest>
    struct find_missing<std::tuple<Op, Rest...>> {
        using type = std::conditional_t<
            detail::has_program_for<Theory, Op>::value,
            typename find_missing<std::tuple<Rest...>>::type,
            errors::MissingProgramFor<Op>>;
    };
public:
    using diagnostic = typename find_missing<typename Sig::ops>::type;
};

// Backend's SupportedShapes covers every shape used by every rule in
// every operator's canonical program. The diagnostic uses
// CollectShapeOrigins_t so the BackendDoesNotSupportShape template
// names the specific (Op, Rule, Shape) triple.
template <class Backend, class Theory, class Sig>
    requires SignatureC<Sig> && TheoryC<Theory>
struct BackendCoversTheory {
    static constexpr bool value = detail::backend_covers_ops<
        Theory, typename Backend::SupportedShapes, typename Sig::ops>::value;

private:
    // Walk every ShapeOrigin triple (Op, Rule, Shape). At the first
    // triple whose Shape is missing from SupportedShapes, emit
    // errors::BackendDoesNotSupportShape<Op, Rule, Shape>.
    template <class OriginsTup> struct find_missing_origin { using type = void; };
    template <class Op, class Rule_, class Shape, class... Rest>
    struct find_missing_origin<std::tuple<ShapeOrigin<Op, Rule_, Shape>, Rest...>> {
        using type = std::conditional_t<
            detail::tuple_contains_v<Shape, typename Backend::SupportedShapes>,
            typename find_missing_origin<std::tuple<Rest...>>::type,
            errors::BackendDoesNotSupportShape<Op, Rule_, Shape>>;
    };
public:
    using diagnostic = typename find_missing_origin<
        CollectShapeOrigins_t<Theory, Sig>>::type;
};

template <class Backend, class Theory, class Sig>
inline constexpr bool BackendCoversTheory_v = BackendCoversTheory<Backend, Theory, Sig>::value;

// ---------- Classification-walker over a Program ----------
//
// Produces the flat tuple of classification tags for every Rule /
// Terminal in a Program. Scoped / Guarded are transparent. Used by the
// algebraic audits below.

namespace detail {

template <class Theory, class P>
struct collect_classifications { using type = std::tuple<>; };

template <class Theory, class M, class A, class Me>
struct collect_classifications<Theory, Rule<M, A, Me>> {
    using type = std::tuple<ClassifyRule_t<Theory, Rule<M, A, Me>>>;
};

template <class Theory, class Op>
struct collect_classifications<Theory, Terminal<Op>> {
    using type = std::tuple<ClassifyRule_t<Theory, Terminal<Op>>>;
};

template <class Theory, class D, class Inner>
struct collect_classifications<Theory, Scoped<D, Inner>>
    : collect_classifications<Theory, Inner> {};

template <class Theory, class G, class Inner>
struct collect_classifications<Theory, Guarded<G, Inner>>
    : collect_classifications<Theory, Inner> {};

template <class Theory, class... Rs>
struct collect_classifications<Theory, Seq<Rs...>> {
    using type = decltype(std::tuple_cat(
        std::declval<typename collect_classifications<Theory, Rs>::type>()...));
};

template <class Theory, class Op>
using classifications_for_op_t = typename collect_classifications<
    Theory, CanonicalProgramFor_t<Theory, Op>>::type;

// Collect classifications across every op in the signature.
template <class Theory, class OpsTuple> struct classifications_all_ops;
template <class Theory>
struct classifications_all_ops<Theory, std::tuple<>> { using type = std::tuple<>; };
template <class Theory, class Op, class... Rest>
struct classifications_all_ops<Theory, std::tuple<Op, Rest...>> {
    using head = classifications_for_op_t<Theory, Op>;
    using tail = typename classifications_all_ops<Theory, std::tuple<Rest...>>::type;
    using type = decltype(std::tuple_cat(std::declval<head>(), std::declval<tail>()));
};

template <class Theory, class Sig>
using classifications_theory_t = typename classifications_all_ops<
    Theory, typename Sig::ops>::type;

// ---------- any_is<Pred, Tuple> ----------
// Pred<T>::value must be constexpr bool.
template <template <class> class Pred, class Tuple> struct any_is;
template <template <class> class Pred>
struct any_is<Pred, std::tuple<>> : std::false_type {};
template <template <class> class Pred, class Head, class... Tail>
struct any_is<Pred, std::tuple<Head, Tail...>>
    : std::bool_constant<Pred<Head>::value || any_is<Pred, std::tuple<Tail...>>::value> {};

// ---------- Classification predicate builders ----------

template <class Op>
struct is_identity_of {
    template <class C> struct pred : std::false_type {};
    template <class Side, class Seed>
    struct pred<classification::Identity<Op, Side, Seed>> : std::true_type {};
};

template <class Op>
struct is_absorber_of {
    template <class C> struct pred : std::false_type {};
    template <class Side, class MS, class RS>
    struct pred<classification::Absorber<Op, Side, MS, RS>> : std::true_type {};
};

template <class Op>
struct is_inverse_cancel_of {
    template <class C> struct pred : std::false_type {};
    template <class Inv, class Side, class Seed>
    struct pred<classification::InverseCancel<Op, Inv, Side, Seed>> : std::true_type {};
};

// Extract seed from first Identity<Op, _, Seed> found; or `void` if none.
template <class Op, class Tuple> struct find_identity_seed;
template <class Op>
struct find_identity_seed<Op, std::tuple<>> { using type = void; };
template <class Op, class Side, class Seed, class... Rest>
struct find_identity_seed<Op, std::tuple<classification::Identity<Op, Side, Seed>, Rest...>> {
    using type = Seed;
};
template <class Op, class Head, class... Rest>
struct find_identity_seed<Op, std::tuple<Head, Rest...>>
    : find_identity_seed<Op, std::tuple<Rest...>> {};

// Extract match seed from first Absorber<Op, _, MS, _>.
template <class Op, class Tuple> struct find_absorber_seed;
template <class Op>
struct find_absorber_seed<Op, std::tuple<>> { using type = void; };
template <class Op, class Side, class MS, class RS, class... Rest>
struct find_absorber_seed<Op, std::tuple<classification::Absorber<Op, Side, MS, RS>, Rest...>> {
    using type = MS;
};
template <class Op, class Head, class... Rest>
struct find_absorber_seed<Op, std::tuple<Head, Rest...>>
    : find_absorber_seed<Op, std::tuple<Rest...>> {};

// ---------- NegationEncoding detection ----------

template <class Theory, class = void> struct has_neg_encoding : std::false_type {};
template <class Theory>
struct has_neg_encoding<Theory, std::void_t<typename Theory::NegationEncoding>>
    : std::true_type {};

template <class Theory, class = void> struct neg_inverse_op { using type = void; };
template <class Theory>
struct neg_inverse_op<Theory, std::void_t<typename Theory::NegationEncoding>> {
    using type = typename Theory::NegationEncoding::inverse_op;
};
template <class Theory>
using neg_inverse_op_t = typename neg_inverse_op<Theory>::type;

}  // namespace detail

// ---------- Rule records with scope + classification ----------
//
// `RuleRecord<Match, Scope, Class>` carries the triple NoConflictingRules
// needs to check. `collect_rule_records<Program, Scope>` walks the
// Program, accumulating the enclosing scope at each Scoped<D, Inner>
// descent (via `Intersect_t`), and emits one record per Rule leaf.
// Guarded<G, Inner> is transparent (Guards are runtime predicates, not
// scope).

namespace detail {

template <class M, class Scope, class Class>
struct RuleRecord {
    using match          = M;
    using scope          = Scope;
    using classification = Class;
};

template <class Theory, class Program, class Scope>
struct collect_rule_records { using type = std::tuple<>; };

template <class Theory, class M, class A, class Me, class Scope>
struct collect_rule_records<Theory, Rule<M, A, Me>, Scope> {
    using type = std::tuple<
        RuleRecord<M, Scope, ClassifyRule_t<Theory, Rule<M, A, Me>>>>;
};

template <class Theory, class Op, class Scope>
struct collect_rule_records<Theory, Terminal<Op>, Scope> {
    using type = std::tuple<>;
};

template <class Theory, class D, class Inner, class Scope>
struct collect_rule_records<Theory, Scoped<D, Inner>, Scope>
    : collect_rule_records<Theory, Inner, rewrite::domain::Intersect_t<Scope, D>> {};

template <class Theory, class G, class Inner, class Scope>
struct collect_rule_records<Theory, Guarded<G, Inner>, Scope>
    : collect_rule_records<Theory, Inner, Scope> {};

template <class Theory, class... Rs, class Scope>
struct collect_rule_records<Theory, Seq<Rs...>, Scope> {
    using type = decltype(std::tuple_cat(
        std::declval<
            typename collect_rule_records<Theory, Rs, Scope>::type>()...));
};

// ---------- Conflict check ----------
//
// Two records conflict when:
//   1. Same normalized Match (structural equality),
//   2. Overlapping scopes (Intersect_t != NeverDomain),
//   3. Different classifications.
// Matching-but-compatible classifications (same tag) are intentional
// — e.g., two identical-match rules that both classify as Identity
// would be a harmless duplicate, not a conflict.

template <class R1, class R2> struct records_conflict {
    static constexpr bool value =
        std::is_same_v<typename R1::match, typename R2::match>
        && rewrite::domain::Overlaps_v<typename R1::scope, typename R2::scope>
        && !std::is_same_v<typename R1::classification, typename R2::classification>;
};

template <class R, class Tuple> struct any_conflict_with;
template <class R>
struct any_conflict_with<R, std::tuple<>> : std::false_type {};
template <class R, class Head, class... Tail>
struct any_conflict_with<R, std::tuple<Head, Tail...>>
    : std::bool_constant<
        records_conflict<R, Head>::value
        || any_conflict_with<R, std::tuple<Tail...>>::value> {};

template <class Tuple> struct any_pair_conflicts;
template <> struct any_pair_conflicts<std::tuple<>> : std::false_type {};
template <class Head, class... Tail>
struct any_pair_conflicts<std::tuple<Head, Tail...>>
    : std::bool_constant<
        any_conflict_with<Head, std::tuple<Tail...>>::value
        || any_pair_conflicts<std::tuple<Tail...>>::value> {};

template <class Theory, class OpsTuple> struct no_conflicts_across_ops;
template <class Theory>
struct no_conflicts_across_ops<Theory, std::tuple<>> : std::true_type {};
template <class Theory, class Op, class... Rest>
struct no_conflicts_across_ops<Theory, std::tuple<Op, Rest...>> {
    using program = CanonicalProgramFor_t<Theory, Op>;
    using records = typename collect_rule_records<
        Theory, program, rewrite::domain::AnyDomain>::type;
    static constexpr bool value =
        !any_pair_conflicts<records>::value &&
        no_conflicts_across_ops<Theory, std::tuple<Rest...>>::value;
};

}  // namespace detail

// NoConflictingRules: per DESIGN §"NoConflictingRules precision"
// (lines 2460-2488). Two rules conflict iff their normalized matches
// are structurally equal, their scopes overlap, and their
// classifications differ. Under the semantic child-ordering
// commitment (Part II), commutative operators canonicalize child
// order at intern time, so "Mul(1, x)" and "Mul(x, 1)" collapse to
// equal matches and this audit catches any classification
// disagreement.
template <class Theory, class Sig>
    requires SignatureC<Sig> && TheoryC<Theory>
struct NoConflictingRules {
    static constexpr bool value =
        detail::no_conflicts_across_ops<Theory, typename Sig::ops>::value;

private:
    // Walk ops/records; at the first conflict, emit
    // errors::ConflictingRules<Op, Record1, Record2>.
    template <class OpsTuple> struct find_conflict { using type = void; };
    template <class Op, class... Rest>
    struct find_conflict<std::tuple<Op, Rest...>> {
        using program = CanonicalProgramFor_t<Theory, Op>;
        using records = typename detail::collect_rule_records<
            Theory, program, rewrite::domain::AnyDomain>::type;
        template <class Tup> struct pair_conflict_in { using type = void; };
        template <class Head, class... Tail>
        struct pair_conflict_in<std::tuple<Head, Tail...>> {
            template <class Rec> struct find_partner { using type = void; };
            template <class P1, class... Ps>
            struct find_partner<std::tuple<P1, Ps...>> {
                using type = std::conditional_t<
                    detail::records_conflict<Head, P1>::value,
                    errors::ConflictingRules<Op, Head, P1>,
                    typename find_partner<std::tuple<Ps...>>::type>;
            };
            using head_result = typename find_partner<std::tuple<Tail...>>::type;
            using type = std::conditional_t<
                std::is_same_v<head_result, void>,
                typename pair_conflict_in<std::tuple<Tail...>>::type,
                head_result>;
        };
        using this_op_result = typename pair_conflict_in<records>::type;
        using type = std::conditional_t<
            std::is_same_v<this_op_result, void>,
            typename find_conflict<std::tuple<Rest...>>::type,
            this_op_result>;
    };
public:
    using diagnostic = typename find_conflict<typename Sig::ops>::type;
};

template <class Theory, class Sig>
inline constexpr bool NoConflictingRules_v = NoConflictingRules<Theory, Sig>::value;

// ---------- CommutativeMonoid<Theory, Op> ----------
// Identity<Op, _, _> present somewhere in ProgramFor<Op>. Under the
// semantic child-ordering commitment (Part II), commutative operators
// canonicalize their children at intern time, so a single
// `Shape<Op, Exactly<Seed>, Var<0>>` is the canonical form covering
// both Mul(1, x) and Mul(x, 1); one Identity classification suffices.

template <class Theory, class Op>
struct CommutativeMonoid {
private:
    using classes = detail::classifications_for_op_t<Theory, Op>;
    template <class C>
    using pred = typename detail::is_identity_of<Op>::template pred<C>;
public:
    static constexpr bool value = detail::any_is<pred, classes>::value;
    using diagnostic = std::conditional_t<value, void,
        errors::MissingIdentity<Theory, Op, classification::LeftSide>>;
};

template <class Theory, class Op>
inline constexpr bool CommutativeMonoid_v = CommutativeMonoid<Theory, Op>::value;

// ---------- UnconditionalCommutativeMonoid<Theory, Op> ----------
//
// Stricter variant of CommutativeMonoid per DESIGN §719-720. Requires
// the Identity rule be `Scoped<AnyDomain, ...>` (i.e. no domain
// restriction), meaning the monoid law holds across the entire
// operator's domain, not just a subdomain. Use when callers require
// the total-domain guarantee.

namespace detail {

template <class Theory, class Op, class Program>
struct find_identity_rule { using type = void; };

template <class Theory, class Op, class M, class A, class Me>
struct find_identity_rule<Theory, Op, Rule<M, A, Me>> {
private:
    using classif = ClassifyRule_t<Theory, Rule<M, A, Me>>;
    template <class C> struct matches_identity : std::false_type {};
    template <class Op2, class Side, class Seed>
    struct matches_identity<classification::Identity<Op2, Side, Seed>>
        : std::bool_constant<std::is_same_v<Op2, Op>> {};
public:
    using type = std::conditional_t<matches_identity<classif>::value,
        Rule<M, A, Me>, void>;
};

template <class Theory, class Op, class D, class Inner>
struct find_identity_rule<Theory, Op, Scoped<D, Inner>>
    : find_identity_rule<Theory, Op, Inner> {};

template <class Theory, class Op, class G, class Inner>
struct find_identity_rule<Theory, Op, Guarded<G, Inner>>
    : find_identity_rule<Theory, Op, Inner> {};

template <class Theory, class Op, class First, class... Rest>
struct find_identity_rule<Theory, Op, Seq<First, Rest...>> {
private:
    using head = typename find_identity_rule<Theory, Op, First>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>,
        typename find_identity_rule<Theory, Op, Seq<Rest...>>::type,
        head>;
};

template <class Theory, class Op>
struct find_identity_rule<Theory, Op, Seq<>> { using type = void; };

}  // namespace detail

template <class Theory, class Op>
struct UnconditionalCommutativeMonoid {
private:
    static constexpr bool has_id = CommutativeMonoid<Theory, Op>::value;
    using id_rule = typename detail::find_identity_rule<
        Theory, Op, CanonicalProgramFor_t<Theory, Op>>::type;
    using id_scope = std::conditional_t<
        std::is_same_v<id_rule, void>,
        rewrite::domain::NeverDomain,
        ScopeOf_t<CanonicalProgramFor_t<Theory, Op>, id_rule>>;
public:
    // Unconditional iff the Identity rule's scope is exactly AnyDomain
    // (not restricted to any subdomain).
    static constexpr bool value =
        has_id && std::is_same_v<id_scope, rewrite::domain::AnyDomain>;
    using diagnostic = std::conditional_t<value, void,
        errors::MissingIdentity<Theory, Op, classification::LeftSide>>;
};

template <class Theory, class Op>
inline constexpr bool UnconditionalCommutativeMonoid_v =
    UnconditionalCommutativeMonoid<Theory, Op>::value;

// ---------- AbelianGroup<Theory, Op> ----------
// CommutativeMonoid + (InverseCancel OR NegationEncoding::inverse_op == Op).
// The second disjunct lets EmlTheory's Add satisfy AbelianGroup via the
// declared `Negation<Sub(0, x), Add>` encoding without requiring an
// explicit non-linear `Add(x, Sub(0, x)) -> 0` rule.

template <class Theory, class Op>
struct AbelianGroup {
private:
    using classes = detail::classifications_for_op_t<Theory, Op>;
    template <class C>
    using has_inv_cancel = typename detail::is_inverse_cancel_of<Op>::template pred<C>;
    static constexpr bool cm = CommutativeMonoid<Theory, Op>::value;
    static constexpr bool direct_inv =
        detail::any_is<has_inv_cancel, classes>::value;
    static constexpr bool via_neg_enc =
        detail::has_neg_encoding<Theory>::value
        && std::is_same_v<detail::neg_inverse_op_t<Theory>, Op>;
public:
    static constexpr bool value = cm && (direct_inv || via_neg_enc);
    using diagnostic = std::conditional_t<value, void,
        errors::MissingInverseCancel<Theory, Op>>;
};

template <class Theory, class Op>
inline constexpr bool AbelianGroup_v = AbelianGroup<Theory, Op>::value;

// ---------- DistinctIdentityAbsorber<Theory, Op> ----------
// If Op declares both an Identity and an Absorber, their match seeds
// must differ. A theory with `Mul(1, x) -> x` and `Mul(1, x) -> 1`
// would mean the same seed plays incompatible roles — always a bug.
// When either role is absent, the audit is vacuously true.

template <class Theory, class Op>
struct DistinctIdentityAbsorber {
private:
    using classes = detail::classifications_for_op_t<Theory, Op>;
    using id_seed  = typename detail::find_identity_seed<Op, classes>::type;
    using abs_seed = typename detail::find_absorber_seed<Op, classes>::type;
public:
    static constexpr bool value =
        std::is_same_v<id_seed, void>
        || std::is_same_v<abs_seed, void>
        || !std::is_same_v<id_seed, abs_seed>;
    using diagnostic = std::conditional_t<value, void,
        errors::IdentityAbsorberCollision<Theory, Op, id_seed>>;
};

template <class Theory, class Op>
inline constexpr bool DistinctIdentityAbsorber_v =
    DistinctIdentityAbsorber<Theory, Op>::value;

// ---------- NegationEncodingConsistent<Theory> ----------
// If the theory declares a `NegationEncoding<Form, InverseOp>`, the
// audit verifies:
//   (1) InverseOp has a ProgramFor.
//   (2) ProgramFor<InverseOp> contains an InverseCancel-classified
//       rule — i.e., the explicit inverse-law rule
//       (InverseOp(x, Form(x)) -> 0).
//   (3) ProgramFor<Form's outer op> contains a double-negation rule
//       (Form(Form(x)) -> x).
//
// For EmlTheory: Form = Shape<Sub, Exactly<CanonRatZero>, Var<0>>,
// InverseOp = Add. The audit checks:
//   - ProgramFor<Add> has InverseCancel<Add, Sub, _, _> (add_inverse).
//   - ProgramFor<Sub> has Shape<Sub, Exactly<CanonRatZero>,
//     Shape<Sub, Exactly<CanonRatZero>, Var<0>>> -> Return<Ref<0>>
//     (sub_zero_sub_zero_x).

namespace detail {

template <class Op> struct is_inverse_cancel_with_op {
    template <class C> struct pred : std::false_type {};
    template <class Inner, class Side, class Seed>
    struct pred<classification::InverseCancel<Op, Inner, Side, Seed>> : std::true_type {};
};

// Extract outer op from Form = Shape<Op, ...>.
template <class Form> struct form_outer_op;
template <class Op, class... Ps>
struct form_outer_op<match::Shape<Op, Ps...>> { using type = Op; };

// Double-negation: rule whose match is the Form pattern applied TWICE
// with the same Var position. For Form = Shape<FormOp, Exactly<Seed>,
// Var<0>>, the pattern is Shape<FormOp, Exactly<Seed>, Shape<FormOp,
// Exactly<Seed>, Var<0>>> and action Return<Ref<0>>.
template <class Form, class Rule_> struct is_double_neg : std::false_type {};

template <class FormOp, class Seed, class Me>
struct is_double_neg<
    match::Shape<FormOp, match::Exactly<Seed>, match::Var<0>>,
    Rule<
        match::Shape<FormOp, match::Exactly<Seed>,
            match::Shape<FormOp, match::Exactly<Seed>, match::Var<0>>>,
        action::Return<expr::Ref<0>>,
        Me>>
    : std::true_type {};

template <class Form, class Program> struct has_double_neg_rule : std::false_type {};
template <class Form, class M, class A, class Me>
struct has_double_neg_rule<Form, Rule<M, A, Me>>
    : is_double_neg<Form, Rule<M, A, Me>> {};
template <class Form, class Op>
struct has_double_neg_rule<Form, Terminal<Op>> : std::false_type {};
template <class Form, class D, class Inner>
struct has_double_neg_rule<Form, Scoped<D, Inner>>
    : has_double_neg_rule<Form, Inner> {};
template <class Form, class G, class Inner>
struct has_double_neg_rule<Form, Guarded<G, Inner>>
    : has_double_neg_rule<Form, Inner> {};
template <class Form, class... Rs>
struct has_double_neg_rule<Form, Seq<Rs...>>
    : std::bool_constant<(has_double_neg_rule<Form, Rs>::value || ...)> {};

template <class Theory, bool HasEnc> struct neg_consistent_impl : std::true_type {};
template <class Theory>
struct neg_consistent_impl<Theory, true> {
    using enc    = typename Theory::NegationEncoding;
    using inv_op = typename enc::inverse_op;
    using form   = typename enc::form;
    using form_op_t = typename form_outer_op<form>::type;

    static constexpr bool has_inv_op_program = has_program_for<Theory, inv_op>::value;

    using inv_classes = classifications_for_op_t<Theory, inv_op>;
    template <class C>
    using has_inverse_cancel =
        typename is_inverse_cancel_with_op<inv_op>::template pred<C>;
    static constexpr bool has_inverse_law =
        any_is<has_inverse_cancel, inv_classes>::value;

    // (3) Double-negation rule in ProgramFor<form's outer op>.
    static constexpr bool has_form_program =
        has_program_for<Theory, form_op_t>::value;

    static constexpr bool has_double_neg = [] {
        if constexpr (has_program_for<Theory, form_op_t>::value) {
            using form_prog = CanonicalProgramFor_t<Theory, form_op_t>;
            return has_double_neg_rule<form, form_prog>::value;
        } else {
            return false;
        }
    }();

    static constexpr bool value =
        has_inv_op_program && has_inverse_law &&
        has_form_program && has_double_neg;
};

}  // namespace detail

namespace detail {
// Route NegationEncodingConsistent's diagnostic to the first failing
// sub-condition. Order follows DESIGN §"Negation encoding §2"
// numbering: (1) InverseOp has a program, (2) inverse-cancel rule
// present, (3) double-negation rule present. The AnyDomain / NeverDomain
// choice here just gives us a "has encoding yes/no" branch without
// class-scope explicit specialization.
template <class Theory, bool HasEnc, class Impl>
struct neg_consistent_diagnostic { using type = void; };

template <class Theory, class Impl>
struct neg_consistent_diagnostic<Theory, true, Impl> {
    using type = std::conditional_t<!Impl::has_inv_op_program,
        errors::NegationEncodingInverseOpMissingProgram<Theory>,
        std::conditional_t<!Impl::has_inverse_law,
            errors::NegationEncodingInverseLawMissing<Theory>,
            std::conditional_t<!Impl::has_double_neg,
                errors::NegationEncodingDoubleNegationMissing<Theory>,
                void>>>;
};
}  // namespace detail

template <class Theory>
struct NegationEncodingConsistent {
private:
    static constexpr bool has_enc = detail::has_neg_encoding<Theory>::value;
    using impl = detail::neg_consistent_impl<Theory, has_enc>;
public:
    static constexpr bool value = impl::value;
    using diagnostic = typename detail::neg_consistent_diagnostic<
        Theory, has_enc, impl>::type;
};

template <class Theory>
inline constexpr bool NegationEncodingConsistent_v =
    NegationEncodingConsistent<Theory>::value;

// ---------- MeasureConsistency<Theory> ----------
//
// Per DESIGN §"MeasureConsistency audit" (lines 2489-2525). For each
// rule, the classification implies an expected reduction measure; the
// audit verifies the (Match, Action) AST node-count delta is
// consistent with the expected class.
//
// Measure class tags (StrictDecrease etc.) are public so consumers can
// attach their own expected-class specializations. ExpectedMeasureClass
// defaults to Unknown (audit skipped) for unrecognized classifications.
//
// This initial drop only enforces StrictDecrease. PreserveWithSecondary
// requires a secondary measure (e.g. depth) not yet implemented;
// PreserveEncoding likewise. Those classifications return Unknown.

namespace measure {
// action_nodes < match_nodes.
struct StrictDecrease {};
// action_nodes <= match_nodes. Secondary measure (depth / encoding
// size) should strictly decrease, but current implementation only
// checks the primary `<=` bound. Full secondary-measure tracking is
// deferred.
struct PreserveWithSecondary {};
// Rewrite preserves the encoding (no structural-complexity claim).
// Treated like PreserveWithSecondary for the primary check.
struct PreserveEncoding {};
// No structural claim — audit skips.
struct Unknown {};
}  // namespace measure

template <class Classification>
struct ExpectedMeasureClass { using type = measure::Unknown; };

template <class Op, class Side, class Seed>
struct ExpectedMeasureClass<classification::Identity<Op, Side, Seed>> {
    using type = measure::StrictDecrease;
};
template <class Op, class Side, class MS, class RS>
struct ExpectedMeasureClass<classification::Absorber<Op, Side, MS, RS>> {
    using type = measure::StrictDecrease;
};
template <class Op, class Seed>
struct ExpectedMeasureClass<classification::SelfResult<Op, Seed>> {
    using type = measure::StrictDecrease;
};
template <class Op, class Inv, class Side, class Seed>
struct ExpectedMeasureClass<classification::InverseCancel<Op, Inv, Side, Seed>> {
    using type = measure::StrictDecrease;
};
template <class Outer, class Inner>
struct ExpectedMeasureClass<classification::InversePair<Outer, Inner>> {
    using type = measure::StrictDecrease;
};
template <class Op, class F>
struct ExpectedMeasureClass<classification::ConstantEval<Op, F>> {
    using type = measure::StrictDecrease;
};
template <class Op, class TriggerKind, class ResultSeed>
struct ExpectedMeasureClass<classification::Propagation<Op, TriggerKind, ResultSeed>> {
    using type = measure::StrictDecrease;
};
template <class Op, class ResultSeed>
struct ExpectedMeasureClass<classification::ConstantReturn<Op, ResultSeed>> {
    using type = measure::StrictDecrease;
};
template <class Op, class LT, class RT, class RS>
struct ExpectedMeasureClass<classification::BinaryPropagation<Op, LT, RT, RS>> {
    using type = measure::StrictDecrease;
};
template <class Op, class Pred, class ResultSeed>
struct ExpectedMeasureClass<
    classification::UnaryPredicateReturn<Op, Pred, ResultSeed>> {
    using type = measure::StrictDecrease;
};
template <class Op, class Pred>
struct ExpectedMeasureClass<classification::UnaryPredicateIdentity<Op, Pred>> {
    using type = measure::StrictDecrease;
};

// Homomorphism / Distribution / NegationInteraction: PreserveWithSecondary.
// The primary node-count may stay equal or decrease; a secondary
// measure (encoding depth, negation nesting) should decrease. Current
// audit enforces only action_nodes <= match_nodes — the secondary
// measure is declared but not yet tracked.
template <class Outer, class Inner, class Wrap, class Direction>
struct ExpectedMeasureClass<
    classification::Homomorphism<Outer, Inner, Wrap, Direction>> {
    using type = measure::PreserveWithSecondary;
};
template <class Outer, class Inner, class Wrap, class Inv>
struct ExpectedMeasureClass<
    classification::HomomorphismWithInv<Outer, Inner, Wrap, Inv>> {
    using type = measure::PreserveWithSecondary;
};
template <class Outer, class Inner>
struct ExpectedMeasureClass<classification::Distribution<Outer, Inner>> {
    using type = measure::PreserveWithSecondary;
};
template <class Enc, class OuterOp, class Rewrite>
struct ExpectedMeasureClass<
    classification::NegationInteraction<Enc, OuterOp, Rewrite>> {
    using type = measure::PreserveEncoding;
};
template <class Enc, class OuterOp>
struct ExpectedMeasureClass<classification::NegationCompose<Enc, OuterOp>> {
    using type = measure::PreserveEncoding;
};

template <class Classification>
using ExpectedMeasureClass_t = typename ExpectedMeasureClass<Classification>::type;

namespace detail {

// Count nodes in a Match AST. Every leaf counts as 1; Shape adds 1 + sum of children.
template <class M> struct match_nodes : std::integral_constant<size_t, 1> {};
template <class Op, class... Ps>
struct match_nodes<match::Shape<Op, Ps...>>
    : std::integral_constant<size_t, 1 + (match_nodes<Ps>::value + ... + 0)> {};

// Count nodes in an Action's result AST. Return/Normalize wrappers
// don't count. Ref doesn't count (bound from match). Canonical, Build,
// Compute count 1 plus children.
template <class E> struct expr_nodes : std::integral_constant<size_t, 1> {};
template <int N>   struct expr_nodes<expr::Ref<N>> : std::integral_constant<size_t, 0> {};
template <class S> struct expr_nodes<expr::Canonical<S>> : std::integral_constant<size_t, 1> {};
template <class Op, class... Cs>
struct expr_nodes<expr::Build<Op, Cs...>>
    : std::integral_constant<size_t, 1 + (expr_nodes<Cs>::value + ... + 0)> {};
template <class F, class... As>
struct expr_nodes<expr::Compute<F, As...>>
    : std::integral_constant<size_t, 1 + (expr_nodes<As>::value + ... + 0)> {};

template <class A> struct action_nodes;
template <class E> struct action_nodes<action::Return<E>>    : expr_nodes<E> {};
template <class E> struct action_nodes<action::Normalize<E>> : expr_nodes<E> {};

// ---------- Secondary measure: AST depth ----------
//
// Tree-depth metric. Leaves have depth 0; Shape/Build/Compute have
// depth = 1 + max(child depths). Used by PreserveWithSecondary which
// tolerates equal node counts when depth strictly decreases.

template <class M> struct match_depth : std::integral_constant<size_t, 0> {};
template <class Op> struct match_depth<match::Shape<Op>>
    : std::integral_constant<size_t, 1> {};
template <class Op, class P, class... Ps>
struct match_depth<match::Shape<Op, P, Ps...>> {
private:
    static constexpr size_t _max(size_t a, size_t b) { return a > b ? a : b; }
    static constexpr size_t child_max = [] {
        size_t m = match_depth<P>::value;
        ((m = _max(m, match_depth<Ps>::value)), ...);
        return m;
    }();
public:
    static constexpr size_t value = 1 + child_max;
};

template <class E> struct expr_depth : std::integral_constant<size_t, 0> {};
template <int N>   struct expr_depth<expr::Ref<N>> : std::integral_constant<size_t, 0> {};
template <class S> struct expr_depth<expr::Canonical<S>> : std::integral_constant<size_t, 0> {};
template <class Op> struct expr_depth<expr::Build<Op>>
    : std::integral_constant<size_t, 1> {};
template <class Op, class C, class... Cs>
struct expr_depth<expr::Build<Op, C, Cs...>> {
private:
    static constexpr size_t _max(size_t a, size_t b) { return a > b ? a : b; }
    static constexpr size_t child_max = [] {
        size_t m = expr_depth<C>::value;
        ((m = _max(m, expr_depth<Cs>::value)), ...);
        return m;
    }();
public:
    static constexpr size_t value = 1 + child_max;
};
template <class F> struct expr_depth<expr::Compute<F>>
    : std::integral_constant<size_t, 1> {};
template <class F, class A, class... As>
struct expr_depth<expr::Compute<F, A, As...>> {
private:
    static constexpr size_t _max(size_t a, size_t b) { return a > b ? a : b; }
    static constexpr size_t child_max = [] {
        size_t m = expr_depth<A>::value;
        ((m = _max(m, expr_depth<As>::value)), ...);
        return m;
    }();
public:
    static constexpr size_t value = 1 + child_max;
};

template <class A> struct action_depth;
template <class E> struct action_depth<action::Return<E>>    : expr_depth<E> {};
template <class E> struct action_depth<action::Normalize<E>> : expr_depth<E> {};

// Apply ExpectedMeasureClass and compare to actual node-count delta.
template <class Rule_, class Expected> struct rule_measure_ok : std::true_type {};

template <class M, class A, class Me>
struct rule_measure_ok<Rule<M, A, Me>, measure::StrictDecrease> {
    static constexpr size_t m_nodes = match_nodes<M>::value;
    static constexpr size_t a_nodes = action_nodes<A>::value;
    static constexpr bool value = a_nodes < m_nodes;
};

// PreserveWithSecondary: primary bound is action_nodes <= match_nodes,
// AND secondary (tree depth) strictly decreases when primary is equal.
// For strict primary decrease, secondary can stay equal.
template <class M, class A, class Me>
struct rule_measure_ok<Rule<M, A, Me>, measure::PreserveWithSecondary> {
    static constexpr size_t m_nodes = match_nodes<M>::value;
    static constexpr size_t a_nodes = action_nodes<A>::value;
    static constexpr size_t m_depth = match_depth<M>::value;
    static constexpr size_t a_depth = action_depth<A>::value;
    static constexpr bool primary_ok = a_nodes <= m_nodes;
    static constexpr bool strict_primary = a_nodes < m_nodes;
    static constexpr bool secondary_ok = a_depth < m_depth;
    static constexpr bool value = primary_ok && (strict_primary || secondary_ok);
};

// PreserveEncoding: action_nodes <= match_nodes. Encoding-cycle check
// (non-cyclic through negation encoding) is deferred — checking
// cyclicity requires NegationEncoding analysis that goes beyond
// per-rule measure.
template <class M, class A, class Me>
struct rule_measure_ok<Rule<M, A, Me>, measure::PreserveEncoding> {
    static constexpr size_t m_nodes = match_nodes<M>::value;
    static constexpr size_t a_nodes = action_nodes<A>::value;
    static constexpr bool value = a_nodes <= m_nodes;
};

// Unknown: skip (vacuously true).
template <class Rule_>
struct rule_measure_ok<Rule_, measure::Unknown> : std::true_type {};

template <class Theory, class P> struct measure_ok_walk : std::true_type {};

template <class Theory, class M, class A, class Me>
struct measure_ok_walk<Theory, Rule<M, A, Me>> {
    using classif = ClassifyRule_t<Theory, Rule<M, A, Me>>;
    using expected = ExpectedMeasureClass_t<classif>;
    static constexpr bool value = rule_measure_ok<Rule<M, A, Me>, expected>::value;
};

template <class Theory, class Op>
struct measure_ok_walk<Theory, Terminal<Op>> : std::true_type {};

template <class Theory, class D, class Inner>
struct measure_ok_walk<Theory, Scoped<D, Inner>> : measure_ok_walk<Theory, Inner> {};

template <class Theory, class G, class Inner>
struct measure_ok_walk<Theory, Guarded<G, Inner>> : measure_ok_walk<Theory, Inner> {};

template <class Theory, class... Rs>
struct measure_ok_walk<Theory, Seq<Rs...>>
    : std::bool_constant<(measure_ok_walk<Theory, Rs>::value && ...)> {};

template <class Theory, class OpsTuple> struct measure_ok_across_ops;
template <class Theory>
struct measure_ok_across_ops<Theory, std::tuple<>> : std::true_type {};
template <class Theory, class Op, class... Rest>
struct measure_ok_across_ops<Theory, std::tuple<Op, Rest...>>
    : std::bool_constant<
        measure_ok_walk<Theory, CanonicalProgramFor_t<Theory, Op>>::value
        && measure_ok_across_ops<Theory, std::tuple<Rest...>>::value> {};

}  // namespace detail

namespace detail {

// Walk a Program finding the first rule whose declared measure class
// is violated; instantiate errors::MeasureMismatch<Rule, Expected,
// Actual> to surface the failing rule in template traces. Called only
// when MeasureConsistency::value is false.
template <class Theory, class P> struct first_measure_violation {
    using found = void;
};

template <class Theory, class M, class A, class Me>
struct first_measure_violation<Theory, Rule<M, A, Me>> {
private:
    using classif = ClassifyRule_t<Theory, Rule<M, A, Me>>;
    using expected = ExpectedMeasureClass_t<classif>;
    static constexpr bool ok = rule_measure_ok<Rule<M, A, Me>, expected>::value;
public:
    using found = std::conditional_t<ok, void,
        errors::MeasureMismatch<Rule<M, A, Me>, expected, /*Actual=*/classif>>;
};

template <class Theory, class D, class Inner>
struct first_measure_violation<Theory, Scoped<D, Inner>>
    : first_measure_violation<Theory, Inner> {};

template <class Theory, class G, class Inner>
struct first_measure_violation<Theory, Guarded<G, Inner>>
    : first_measure_violation<Theory, Inner> {};

template <class Theory, class Op>
struct first_measure_violation<Theory, Terminal<Op>> { using found = void; };

template <class Theory, class First, class... Rest>
struct first_measure_violation<Theory, Seq<First, Rest...>> {
private:
    using head_found = typename first_measure_violation<Theory, First>::found;
    using tail_found = typename first_measure_violation<Theory, Seq<Rest...>>::found;
public:
    using found = std::conditional_t<std::is_same_v<head_found, void>,
        tail_found, head_found>;
};

template <class Theory>
struct first_measure_violation<Theory, Seq<>> { using found = void; };

// Fold first_measure_violation across every op's canonical program.
// Yields either `void` (clean) or the first MeasureMismatch error
// template encountered across the theory.
template <class Theory, class OpsTuple>
struct first_measure_violation_across_ops { using type = void; };

template <class Theory, class Op, class... Rest>
struct first_measure_violation_across_ops<Theory, std::tuple<Op, Rest...>> {
private:
    using head = typename first_measure_violation<
        Theory, CanonicalProgramFor_t<Theory, Op>>::found;
    using tail = typename first_measure_violation_across_ops<
        Theory, std::tuple<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};

}  // namespace detail

template <class Theory, class Sig>
    requires SignatureC<Sig> && TheoryC<Theory>
struct MeasureConsistency {
    static constexpr bool value =
        detail::measure_ok_across_ops<Theory, typename Sig::ops>::value;
    using diagnostic = typename detail::first_measure_violation_across_ops<
        Theory, typename Sig::ops>::type;
};

template <class Theory, class Sig>
inline constexpr bool MeasureConsistency_v = MeasureConsistency<Theory, Sig>::value;

// ---------- NoDuplicateShapes<SupportedShapes> ----------
// Checks that `SupportedShapes` contains no pair of structurally
// identical shapes. Catches accidental duplicates (a hand-spec plan +
// a metaprogram-derived plan that ended up identical) which would
// inflate the TreeKont registry and the runtime dispatch tables.
//
// A semantic-equivalence check (two structurally-different Plans that
// behave identically at runtime, e.g., Identity BuildOp vs Op
// BuildOp) is deferred — the static_asserts in supported_shapes.cuh
// that compare hand-specs to metaprogram output serve the concrete
// case.

namespace detail {

// Pairwise distinctness: fold over the tail for each head. Avoids the
// O(N²) tuple_cat running-seen accumulator — each prefix/suffix split
// is resolved by a pack expansion, which the compiler instantiates
// flatly.
template <class Head, class... Rest>
inline constexpr bool head_distinct_from_rest_v =
    (!std::is_same_v<Head, Rest> && ...);

template <class Tuple> struct shape_dedupe_check;
template <>
struct shape_dedupe_check<std::tuple<>> : std::true_type {};
template <class Head, class... Rest>
struct shape_dedupe_check<std::tuple<Head, Rest...>>
    : std::bool_constant<head_distinct_from_rest_v<Head, Rest...>
                         && shape_dedupe_check<std::tuple<Rest...>>::value> {};

// Find the first Shape in `Tuple` that equals some later Shape. Used
// by NoDuplicateShapes::diagnostic to name the offender in the trace.
template <class Tuple> struct find_duplicate_shape { using type = void; };
template <>
struct find_duplicate_shape<std::tuple<>> { using type = void; };
template <class Head, class... Rest>
struct find_duplicate_shape<std::tuple<Head, Rest...>> {
    static constexpr bool head_has_dup =
        !head_distinct_from_rest_v<Head, Rest...>;
    using type = std::conditional_t<head_has_dup,
        errors::DuplicateSupportedShape<Head>,
        typename find_duplicate_shape<std::tuple<Rest...>>::type>;
};

}  // namespace detail

template <class SupportedShapes> struct NoDuplicateShapes;
template <class... Shapes>
struct NoDuplicateShapes<std::tuple<Shapes...>> {
    static constexpr bool value =
        detail::shape_dedupe_check<std::tuple<Shapes...>>::value;
    using diagnostic = typename detail::find_duplicate_shape<
        std::tuple<Shapes...>>::type;
};

template <class SupportedShapes>
inline constexpr bool NoDuplicateShapes_v =
    NoDuplicateShapes<SupportedShapes>::value;

// ---------- NoCircularHomomorphisms<Theory> ----------
// Detects (Inward, Outward) classification pairs over the same
// (Outer, Inner, Wrap) triple — a structural fixed-point cycle, since
// one rule builds the form and the other tears it apart.

namespace detail {

template <class Theory> struct collect_homs;
template <class Theory>
struct collect_homs_helper {
    using all_classes = classifications_theory_t<Theory, typename Theory::Sig>;
};

template <class C> struct is_hom_inward : std::false_type {};
template <class O, class I, class W>
struct is_hom_inward<classification::Homomorphism<O, I, W, classification::Inward>>
    : std::true_type {};

template <class C> struct is_hom_outward : std::false_type {};
template <class O, class I, class W>
struct is_hom_outward<classification::Homomorphism<O, I, W, classification::Outward>>
    : std::true_type {};

// Does Tuple contain Homomorphism<O, I, W, Dir>?
template <class O, class I, class W, class Dir, class Tuple>
struct contains_hom : std::false_type {};
template <class O, class I, class W, class Dir, class Head, class... Rest>
struct contains_hom<O, I, W, Dir, std::tuple<Head, Rest...>>
    : std::conditional_t<
        std::is_same_v<Head, classification::Homomorphism<O, I, W, Dir>>,
        std::true_type,
        contains_hom<O, I, W, Dir, std::tuple<Rest...>>> {};

// For each Inward hom in Tuple, check that the matching Outward is NOT
// also present. Returns true if no circular pair exists. The generic
// template just recurses — it only fires for non-Inward heads (which
// can't form a circular pair on their own). The specialization below
// handles the Inward case with the actual check.
template <class AllClasses, class Scan> struct no_circular_impl;
template <class AllClasses>
struct no_circular_impl<AllClasses, std::tuple<>> : std::true_type {};
template <class AllClasses, class Head, class... Rest>
struct no_circular_impl<AllClasses, std::tuple<Head, Rest...>>
    : no_circular_impl<AllClasses, std::tuple<Rest...>> {};

// Specialization: when Head is an Inward Homomorphism, check the
// corresponding Outward is NOT in AllClasses. Partial-ordering picks
// this over the generic template for Inward heads.
template <class AllClasses, class O, class I, class W, class... Rest>
struct no_circular_impl<AllClasses,
    std::tuple<classification::Homomorphism<O, I, W, classification::Inward>, Rest...>>
{
    static constexpr bool no_outward =
        !contains_hom<O, I, W, classification::Outward, AllClasses>::value;
    static constexpr bool value =
        no_outward && no_circular_impl<AllClasses, std::tuple<Rest...>>::value;
};

}  // namespace detail

template <class Theory>
struct NoCircularHomomorphisms {
private:
    using all_classes = detail::classifications_theory_t<Theory, typename Theory::Sig>;

    // Diagnostic walker: for the first Inward hom whose Outward mate
    // is also present, emit CircularHomomorphism<Outer, Inner, Wrap>.
    template <class Tup> struct find_cycle { using type = void; };
    template <class Head, class... Rest>
    struct find_cycle<std::tuple<Head, Rest...>> {
        using type = typename find_cycle<std::tuple<Rest...>>::type;
    };
    template <class O, class I, class W, class... Rest>
    struct find_cycle<
        std::tuple<classification::Homomorphism<O, I, W, classification::Inward>, Rest...>>
    {
        static constexpr bool has_outward =
            detail::contains_hom<O, I, W, classification::Outward, all_classes>::value;
        using type = std::conditional_t<has_outward,
            errors::CircularHomomorphism<O, I, W>,
            typename find_cycle<std::tuple<Rest...>>::type>;
    };
public:
    static constexpr bool value =
        detail::no_circular_impl<all_classes, all_classes>::value;
    using diagnostic = typename find_cycle<all_classes>::type;
};

template <class Theory>
inline constexpr bool NoCircularHomomorphisms_v =
    NoCircularHomomorphisms<Theory>::value;

// ---------- UnwrapRuleConsistent<Theory, Sig> ----------
//
// For every Op in Sig, the `rewrite::plan::has_unwrap_rule<Op>` trait
// must agree with ProgramFor<Op>: true iff the program contains a
// self-inverse rule classified `InversePair<Op, Op>` (a rule like
// `Op(Op(x)) -> x`). This is the exact case the plan metaprogram cares
// about — outer-Op-equals-BuildOp collision during combine — per
// `plan.cuh`'s has_unwrap_rule docstring. Asymmetric InversePair rules
// (e.g., Ln(Exp(x)) → x classified `InversePair<Ln, Exp>`) are
// irrelevant: they match the INNER op, so pre-building an Ln of an
// unrelated Expr in the outer stage does not trigger the unwrap.
//
// Diagnostic: `errors::UnwrapRuleMismatch<Theory, Op, DeclaredUnwrap,
// HasSelfInverseRule>` naming the first Op where the trait and the
// program disagree. The two bools disambiguate the direction of the
// mismatch (missing specialization vs. missing rule).

namespace detail {

// Partial-specialization on `InversePair<F, G>` with a bool_constant
// body — avoids the explicit-specialization-inside-class-template
// restriction while still pinning F == G == Op.
template <class Op> struct is_self_inverse_pair_of {
    template <class C> struct pred : std::false_type {};
    template <class F, class G>
    struct pred<classification::InversePair<F, G>>
        : std::bool_constant<std::is_same_v<F, Op> && std::is_same_v<G, Op>> {};
};

template <class Theory, class Op>
struct program_has_self_inverse {
private:
    using classes = classifications_for_op_t<Theory, Op>;
    template <class C>
    using pred = typename is_self_inverse_pair_of<Op>::template pred<C>;
public:
    static constexpr bool value = any_is<pred, classes>::value;
};

template <class Theory, class Op>
struct op_unwrap_consistent
    : std::bool_constant<
        rewrite::plan::has_unwrap_rule_v<Op>
        == program_has_self_inverse<Theory, Op>::value> {};

template <class Theory, class OpsTuple> struct unwrap_consistent_across_ops;
template <class Theory>
struct unwrap_consistent_across_ops<Theory, std::tuple<>> : std::true_type {};
template <class Theory, class Op, class... Rest>
struct unwrap_consistent_across_ops<Theory, std::tuple<Op, Rest...>>
    : std::bool_constant<
        op_unwrap_consistent<Theory, Op>::value
        && unwrap_consistent_across_ops<Theory, std::tuple<Rest...>>::value> {};

}  // namespace detail

template <class Theory, class Sig>
    requires SignatureC<Sig> && TheoryC<Theory>
struct UnwrapRuleConsistent {
    static constexpr bool value =
        detail::unwrap_consistent_across_ops<Theory, typename Sig::ops>::value;

private:
    // Emit UnwrapRuleMismatch for the first Op whose trait and program
    // disagree. Both bools are encoded in the error template so the
    // compile trace shows the direction of the mismatch.
    template <class OpsTuple> struct find_mismatch { using type = void; };
    template <class Op, class... Rest>
    struct find_mismatch<std::tuple<Op, Rest...>> {
        static constexpr bool declared =
            rewrite::plan::has_unwrap_rule_v<Op>;
        static constexpr bool has_rule =
            detail::program_has_self_inverse<Theory, Op>::value;
        using type = std::conditional_t<declared == has_rule,
            typename find_mismatch<std::tuple<Rest...>>::type,
            errors::UnwrapRuleMismatch<Theory, Op, declared, has_rule>>;
    };
public:
    using diagnostic = typename find_mismatch<typename Sig::ops>::type;
};

template <class Theory, class Sig>
inline constexpr bool UnwrapRuleConsistent_v =
    UnwrapRuleConsistent<Theory, Sig>::value;

// ---------- BuildArityConsistent<Theory, Sig> ----------
//
// For every `expr::Build<Op, Args...>` node appearing in a rule's
// Action, `sizeof...(Args)` must equal the arg-count implied by
// `ArityOf<Op>`. Catches typos like `Build<Ln, a, b>` (unary Ln with
// two args) or `Build<Add, a>` (binary Add with one arg) that would
// otherwise surface as a silent backend dispatch mismatch. Diagnostic
// is `errors::InvalidBuildArity<Op, Args...>`.

namespace detail {

template <class AT> struct expected_arg_count;
template <>
struct expected_arg_count<nullary_t> : std::integral_constant<size_t, 0> {};
template <>
struct expected_arg_count<unary_t>   : std::integral_constant<size_t, 1> {};
template <>
struct expected_arg_count<binary_t>  : std::integral_constant<size_t, 2> {};

// Walk a rule-RHS expression; yield the first InvalidBuildArity<Op,
// Args...> encountered, or `void` if every Build node matches its
// declared arity. Non-Build leaves (Ref, Canonical) and Compute nodes
// recurse into their arg lists without imposing arity constraints of
// their own.
template <class E> struct build_arity_check_expr { using type = void; };

namespace helper {
// Fold find-first over a pack of expressions.
template <class...> struct first_nonvoid { using type = void; };
template <class First, class... Rest>
struct first_nonvoid<First, Rest...> {
    using type = std::conditional_t<std::is_same_v<First, void>,
        typename first_nonvoid<Rest...>::type, First>;
};
}  // namespace helper

template <class Op, class... Args>
struct build_arity_check_expr<rewrite::expr::Build<Op, Args...>> {
private:
    static constexpr size_t expected =
        expected_arg_count<arity_of_t<Op>>::value;
    static constexpr size_t actual = sizeof...(Args);
    using self_error = std::conditional_t<expected == actual, void,
        errors::InvalidBuildArity<Op, Args...>>;
    using children_error = typename helper::first_nonvoid<
        typename build_arity_check_expr<Args>::type...>::type;
public:
    using type = std::conditional_t<std::is_same_v<self_error, void>,
        children_error, self_error>;
};

template <class F, class... Args>
struct build_arity_check_expr<rewrite::expr::Compute<F, Args...>> {
    using type = typename helper::first_nonvoid<
        typename build_arity_check_expr<Args>::type...>::type;
};

template <class A> struct build_arity_check_action { using type = void; };
template <class E>
struct build_arity_check_action<rewrite::action::Return<E>>
    : build_arity_check_expr<E> {};
template <class E>
struct build_arity_check_action<rewrite::action::Normalize<E>>
    : build_arity_check_expr<E> {};

template <class P> struct build_arity_check_program { using type = void; };

template <class M, class A, class Me>
struct build_arity_check_program<Rule<M, A, Me>>
    : build_arity_check_action<A> {};

template <class Op>
struct build_arity_check_program<Terminal<Op>> { using type = void; };

template <class D, class Inner>
struct build_arity_check_program<Scoped<D, Inner>>
    : build_arity_check_program<Inner> {};

template <class G, class Inner>
struct build_arity_check_program<Guarded<G, Inner>>
    : build_arity_check_program<Inner> {};

template <>
struct build_arity_check_program<Seq<>> { using type = void; };

template <class First, class... Rest>
struct build_arity_check_program<Seq<First, Rest...>> {
    using head = typename build_arity_check_program<First>::type;
    using tail = typename build_arity_check_program<Seq<Rest...>>::type;
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};

template <class Theory, class OpsTuple>
struct build_arity_check_across_ops { using type = void; };

template <class Theory, class Op, class... Rest>
struct build_arity_check_across_ops<Theory, std::tuple<Op, Rest...>> {
    using head = typename build_arity_check_program<
        CanonicalProgramFor_t<Theory, Op>>::type;
    using tail = typename build_arity_check_across_ops<
        Theory, std::tuple<Rest...>>::type;
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};

}  // namespace detail

template <class Theory, class Sig>
    requires SignatureC<Sig> && TheoryC<Theory>
struct BuildArityConsistent {
    using diagnostic = typename detail::build_arity_check_across_ops<
        Theory, typename Sig::ops>::type;
    static constexpr bool value = std::is_same_v<diagnostic, void>;
};

template <class Theory, class Sig>
inline constexpr bool BuildArityConsistent_v =
    BuildArityConsistent<Theory, Sig>::value;

// ---------- PlanInvariants<SupportedShapes> ----------
//
// For every `CallTree<Plan>` in SupportedShapes, verify that each
// Stage's BArgs and CarrySaved reference SavedFrame indices within
// `|Saved|`. Catches off-by-one bugs in hand-written canonical_plan
// specs and regressions in derive::build_to_plan's output. DESIGN
// §"CPS transform: Plan and Stage" specifies the Saved/BArgs/
// CarrySaved grammar; this audit enforces the bounds invariant
// those definitions imply.
//
// Diagnostic: `errors::PlanSavedRefOutOfBounds<Stage, I, SavedSize>`
// naming the first violating Stage in any CallTree plan.

namespace detail {

template <class Stage, size_t Saved, class A>
struct saved_bounds_check { using type = void; };

template <class Stage, size_t Saved, size_t I>
struct saved_bounds_check<Stage, Saved, rewrite::plan::SavedRef<I>> {
    using type = std::conditional_t<(I < Saved), void,
        errors::PlanSavedRefOutOfBounds<Stage, I, Saved>>;
};

template <class Stage, size_t Saved>
struct saved_bounds_check<Stage, Saved, rewrite::plan::Result> {
    using type = void;
};

template <class Stage, size_t Saved, class S>
struct saved_bounds_check<Stage, Saved, rewrite::expr::Canonical<S>> {
    using type = void;
};

template <class Stage, size_t Saved, class Op, class... Cs>
struct saved_bounds_check<Stage, Saved, rewrite::expr::Build<Op, Cs...>> {
    using type = typename helper::first_nonvoid<
        typename saved_bounds_check<Stage, Saved, Cs>::type...>::type;
};

// Fold a pack of args; the two list-wrappers in the Plan grammar are
// `BuildArgs<...>` (for BArgs) and `std::tuple<...>` (for CarrySaved).
template <class Stage, size_t Saved, class T>
struct saved_bounds_check_list { using type = void; };

template <class Stage, size_t Saved, class... Args>
struct saved_bounds_check_list<Stage, Saved, std::tuple<Args...>> {
    using type = typename helper::first_nonvoid<
        typename saved_bounds_check<Stage, Saved, Args>::type...>::type;
};

template <class Stage, size_t Saved, class... Args>
struct saved_bounds_check_list<Stage, Saved,
                               rewrite::plan::BuildArgs<Args...>> {
    using type = typename helper::first_nonvoid<
        typename saved_bounds_check<Stage, Saved, Args>::type...>::type;
};

// Walk a Plan's stages with a running `FrameSize` accumulator — the
// effective size of the current stage's SavedFrame. Stage 0's frame
// comes from its own Saved (populated by fill_saved from bindings);
// Stage N > 0's frame comes from Stage N-1's CarrySaved (populated by
// fill_carry from the previous stage's own frame + its result).
//
// SavedRef<I> in Stage N's BArgs or CarrySaved reads from Stage N's
// frame, so the bounds check uses FrameSize, not Stage N's own Saved.
// (Stage N's Saved only matters when N=0; for N>0 it's unused at
// runtime.)
template <class Seq_, size_t FrameSize>
struct plan_walk_stages { using type = void; };

template <size_t FrameSize>
struct plan_walk_stages<rewrite::plan::Seq<>, FrameSize> {
    using type = void;
};

template <class Alg, class Head, class Saved_t,
          class BO, class BArgs_t, class CS_t,
          class... Rest, size_t FrameSize>
struct plan_walk_stages<
    rewrite::plan::Seq<
        rewrite::plan::Stage<Alg, Head, Saved_t, BO, BArgs_t, CS_t>,
        Rest...>,
    FrameSize>
{
private:
    using Stage_ = rewrite::plan::Stage<
        Alg, Head, Saved_t, BO, BArgs_t, CS_t>;
    using barg_check  = typename saved_bounds_check_list<
        Stage_, FrameSize, BArgs_t>::type;
    using carry_check = typename saved_bounds_check_list<
        Stage_, FrameSize, CS_t>::type;
    using here_err = std::conditional_t<std::is_same_v<barg_check, void>,
        carry_check, barg_check>;
    // Next stage's frame is populated by THIS stage's CarrySaved.
    static constexpr size_t next_frame_size = std::tuple_size_v<CS_t>;
    using rest_err = typename plan_walk_stages<
        rewrite::plan::Seq<Rest...>, next_frame_size>::type;
public:
    using type = std::conditional_t<std::is_same_v<here_err, void>,
        rest_err, here_err>;
};

// Tails carry neither BArgs nor CarrySaved — nothing to bound-check.
template <class Alg, class Head, class Saved_t, class... Rest,
          size_t FrameSize>
struct plan_walk_stages<
    rewrite::plan::Seq<
        rewrite::plan::Tail<Alg, Head, Saved_t>,
        Rest...>,
    FrameSize>
    : plan_walk_stages<rewrite::plan::Seq<Rest...>, FrameSize> {};

// Top-level Plan check: start walking with Stage 0's Saved size as
// the initial frame size.
template <class P> struct plan_invariants_check { using type = void; };

template <>
struct plan_invariants_check<rewrite::plan::Seq<>> { using type = void; };

template <class First, class... Rest>
struct plan_invariants_check<rewrite::plan::Seq<First, Rest...>> {
private:
    // Stage 0's initial frame size is its own Saved tuple size.
    // (For a Plan that starts with a Tail — degenerate — use 0.)
    static constexpr size_t init_frame_size = std::tuple_size_v<
        typename First::saved>;
public:
    using type = typename plan_walk_stages<
        rewrite::plan::Seq<First, Rest...>, init_frame_size>::type;
};

// Walk SupportedShapes, running the plan check on each CallTree<Plan>.
template <class T>
struct plan_invariants_if_calltree { using type = void; };

template <class Plan>
struct plan_invariants_if_calltree<rewrite::shapes::CallTree<Plan>>
    : plan_invariants_check<Plan> {};

template <class Shapes>
struct plan_invariants_across_shapes { using type = void; };

template <>
struct plan_invariants_across_shapes<std::tuple<>> { using type = void; };

template <class H, class... Rest>
struct plan_invariants_across_shapes<std::tuple<H, Rest...>> {
private:
    using head = typename plan_invariants_if_calltree<H>::type;
    using tail = typename plan_invariants_across_shapes<
        std::tuple<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};

}  // namespace detail

template <class SupportedShapes>
struct PlanInvariants {
    using diagnostic = typename detail::plan_invariants_across_shapes<
        SupportedShapes>::type;
    static constexpr bool value = std::is_same_v<diagnostic, void>;
};

template <class SupportedShapes>
inline constexpr bool PlanInvariants_v =
    PlanInvariants<SupportedShapes>::value;

// ---------- AllRulesNamed<Theory, Sig> ----------
//
// Every Rule<M, A, Meta> should carry a descriptive meta::Tag<"..">.
// Rules left with the implicit `meta::DefaultMeta` default print
// `<anonymous>` when a rule-tracing build emits per-rule printfs,
// and are unattributable in profiling output. Catches drift where
// a refactor drops the Meta argument from a rule declaration.
//
// Diagnostic: `errors::RuleMissingName<Rule>` naming the first
// anonymous rule in any ProgramFor.

namespace detail {

template <class P> struct first_anon_rule { using type = void; };

template <class M, class A, class Me>
struct first_anon_rule<Rule<M, A, Me>> {
    using type = std::conditional_t<
        std::is_same_v<Me, rewrite::meta::DefaultMeta>,
        errors::RuleMissingName<Rule<M, A, Me>>,
        void>;
};

template <class Op>
struct first_anon_rule<Terminal<Op>> { using type = void; };

template <class D, class Inner>
struct first_anon_rule<Scoped<D, Inner>> : first_anon_rule<Inner> {};

template <class G, class Inner>
struct first_anon_rule<Guarded<G, Inner>> : first_anon_rule<Inner> {};

template <>
struct first_anon_rule<Seq<>> { using type = void; };

template <class First, class... Rest>
struct first_anon_rule<Seq<First, Rest...>> {
private:
    using head = typename first_anon_rule<First>::type;
    using tail = typename first_anon_rule<Seq<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};

template <class Theory, class OpsTuple>
struct anon_check_across_ops { using type = void; };

template <class Theory, class Op, class... Rest>
struct anon_check_across_ops<Theory, std::tuple<Op, Rest...>> {
private:
    using head = typename first_anon_rule<
        CanonicalProgramFor_t<Theory, Op>>::type;
    using tail = typename anon_check_across_ops<
        Theory, std::tuple<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};

}  // namespace detail

template <class Theory, class Sig>
    requires SignatureC<Sig> && TheoryC<Theory>
struct AllRulesNamed {
    using diagnostic = typename detail::anon_check_across_ops<
        Theory, typename Sig::ops>::type;
    static constexpr bool value = std::is_same_v<diagnostic, void>;
};

template <class Theory, class Sig>
inline constexpr bool AllRulesNamed_v =
    AllRulesNamed<Theory, Sig>::value;

// ---------- NoUnclassifiedRules<Theory, Sig, AllowList = std::tuple<>> ----------
//
// DESIGN Part VIII: "Theory-side zero Rearrangement proof". Every rule
// in every ProgramFor<Op> should classify to a named structural tag
// (Identity / Absorber / InverseCancel / Homomorphism / …); Rearrangement
// is the generic catch-all for rules the classifier does not know how
// to name. Zero-Rearrangement is a useful lint: it catches drift where
// a refactor drops a rule into the catch-all silently.
//
// `AllowList` is a `std::tuple<Meta...>` — each entry is a rule's
// Meta type (typically `meta::Tag<"..">`). Rules whose Meta appears in
// the list are excused from the audit even if they classify as
// Rearrangement. This lets a theory opt specific exotic rules out of
// the lint without requiring classifier extensions for every
// idiosyncratic pattern. Shrinking the allow-list is the
// zero-Rearrangement milestone: each removal requires either extending
// the classifier or reshaping the rule.
//
// Diagnostic: `errors::UnclassifiedRule<Rule>` naming the first
// unclassified rule found in any ProgramFor.

namespace detail {

template <class Meta_, class AllowList> struct meta_in_allow_list;
template <class Meta_>
struct meta_in_allow_list<Meta_, std::tuple<>> : std::false_type {};
template <class Meta_, class Head, class... Rest>
struct meta_in_allow_list<Meta_, std::tuple<Head, Rest...>>
    : std::conditional_t<std::is_same_v<Meta_, Head>,
                         std::true_type,
                         meta_in_allow_list<Meta_, std::tuple<Rest...>>> {};

template <class T> struct is_rearrangement : std::false_type {};
template <class M, class A>
struct is_rearrangement<classification::Rearrangement<M, A>>
    : std::true_type {};

template <class Theory, class P, class AllowList>
struct first_unclassified_rule { using type = void; };

template <class Theory, class M, class A, class Me, class AllowList>
struct first_unclassified_rule<Theory, Rule<M, A, Me>, AllowList> {
private:
    using classif = ClassifyRule_t<Theory, Rule<M, A, Me>>;
    static constexpr bool is_rear = is_rearrangement<classif>::value;
    static constexpr bool excused =
        meta_in_allow_list<Me, AllowList>::value;
public:
    using type = std::conditional_t<(is_rear && !excused),
        errors::UnclassifiedRule<Rule<M, A, Me>>,
        void>;
};

template <class Theory, class Op, class AllowList>
struct first_unclassified_rule<Theory, Terminal<Op>, AllowList> {
    using type = void;
};

template <class Theory, class D, class Inner, class AllowList>
struct first_unclassified_rule<Theory, Scoped<D, Inner>, AllowList>
    : first_unclassified_rule<Theory, Inner, AllowList> {};

template <class Theory, class G, class Inner, class AllowList>
struct first_unclassified_rule<Theory, Guarded<G, Inner>, AllowList>
    : first_unclassified_rule<Theory, Inner, AllowList> {};

template <class Theory, class AllowList>
struct first_unclassified_rule<Theory, Seq<>, AllowList> {
    using type = void;
};

template <class Theory, class First, class... Rest, class AllowList>
struct first_unclassified_rule<Theory, Seq<First, Rest...>, AllowList> {
private:
    using head = typename first_unclassified_rule<Theory, First, AllowList>::type;
    using tail = typename first_unclassified_rule<
        Theory, Seq<Rest...>, AllowList>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};

template <class Theory, class OpsTuple, class AllowList>
struct unclassified_check_across_ops { using type = void; };

template <class Theory, class Op, class... Rest, class AllowList>
struct unclassified_check_across_ops<Theory, std::tuple<Op, Rest...>, AllowList> {
private:
    using head = typename first_unclassified_rule<
        Theory, CanonicalProgramFor_t<Theory, Op>, AllowList>::type;
    using tail = typename unclassified_check_across_ops<
        Theory, std::tuple<Rest...>, AllowList>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};

}  // namespace detail

template <class Theory, class Sig, class AllowList = std::tuple<>>
    requires SignatureC<Sig> && TheoryC<Theory>
struct NoUnclassifiedRules {
    using diagnostic = typename detail::unclassified_check_across_ops<
        Theory, typename Sig::ops, AllowList>::type;
    static constexpr bool value = std::is_same_v<diagnostic, void>;
};

template <class Theory, class Sig, class AllowList = std::tuple<>>
inline constexpr bool NoUnclassifiedRules_v =
    NoUnclassifiedRules<Theory, Sig, AllowList>::value;

// ---------- RuleNamedUnique<Theory, Sig> ----------
//
// Every rule's `Meta::name` should be unique across the theory. Tag
// names are the only identity used by rule-tracing output and the
// NoUnclassifiedRules allow-list, so duplicates make those mechanisms
// ambiguous (a "fired: foo" line could refer to either rule, and an
// allow-list entry matching one tag silently excuses both).
//
// Implementation: walks every (rule_in_op_a, rule_in_op_b) pair where
// the rules' Meta types are the same; emits the first such collision
// as `errors::DuplicateRuleName<RuleA, RuleB>`. Comparison key is the
// Meta type itself — `meta::Tag<"foo">` and `meta::Tag<"foo">` are
// the same type by NTTP value-identity.

namespace detail {

// Collect every rule (as Rule<M, A, Me>) reachable from a Program.
template <class P> struct collect_rules { using type = std::tuple<>; };
template <class M, class A, class Me>
struct collect_rules<Rule<M, A, Me>> {
    using type = std::tuple<Rule<M, A, Me>>;
};
template <class Op>
struct collect_rules<Terminal<Op>> { using type = std::tuple<>; };
template <class D, class Inner>
struct collect_rules<Scoped<D, Inner>> : collect_rules<Inner> {};
template <class G, class Inner>
struct collect_rules<Guarded<G, Inner>> : collect_rules<Inner> {};
template <>
struct collect_rules<Seq<>> { using type = std::tuple<>; };
template <class First, class... Rest>
struct collect_rules<Seq<First, Rest...>> {
    using type = decltype(std::tuple_cat(
        std::declval<typename collect_rules<First>::type>(),
        std::declval<typename collect_rules<Seq<Rest...>>::type>()));
};

template <class Theory, class OpsTuple> struct collect_all_rules;
template <class Theory>
struct collect_all_rules<Theory, std::tuple<>> { using type = std::tuple<>; };
template <class Theory, class Op, class... Rest>
struct collect_all_rules<Theory, std::tuple<Op, Rest...>> {
    using type = decltype(std::tuple_cat(
        std::declval<typename collect_rules<
            CanonicalProgramFor_t<Theory, Op>>::type>(),
        std::declval<typename collect_all_rules<
            Theory, std::tuple<Rest...>>::type>()));
};

template <class R> struct meta_of;
template <class M, class A, class Me>
struct meta_of<Rule<M, A, Me>> { using type = Me; };

// Find the first duplicate-Meta pair in a tuple of rules. Yields
// errors::DuplicateRuleName<RuleA, RuleB> on the first collision; void
// otherwise.
template <class Rules> struct first_duplicate_name { using type = void; };
template <>
struct first_duplicate_name<std::tuple<>> { using type = void; };
template <class R> struct first_duplicate_name<std::tuple<R>> { using type = void; };
template <class Head, class Next, class... Rest>
struct first_duplicate_name<std::tuple<Head, Next, Rest...>> {
private:
    template <class Probe, class... Cs> struct find_against {
        using type = void;
    };
    template <class Probe, class C, class... Cs>
    struct find_against<Probe, C, Cs...> {
        using type = std::conditional_t<
            std::is_same_v<typename meta_of<Probe>::type,
                           typename meta_of<C>::type>,
            errors::DuplicateRuleName<Probe, C>,
            typename find_against<Probe, Cs...>::type>;
    };
    using head_match = typename find_against<Head, Next, Rest...>::type;
    using tail_match = typename first_duplicate_name<
        std::tuple<Next, Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head_match, void>,
        tail_match, head_match>;
};

}  // namespace detail

template <class Theory, class Sig>
    requires SignatureC<Sig> && TheoryC<Theory>
struct RuleNamedUnique {
    using all_rules = typename detail::collect_all_rules<
        Theory, typename Sig::ops>::type;
    using diagnostic = typename detail::first_duplicate_name<all_rules>::type;
    static constexpr bool value = std::is_same_v<diagnostic, void>;
};

template <class Theory, class Sig>
inline constexpr bool RuleNamedUnique_v = RuleNamedUnique<Theory, Sig>::value;

// ---------- AllowListMembersExist<Theory, Sig, AllowList> ----------
//
// Every Meta in `AllowList` must match at least one rule's Meta in some
// ProgramFor<Op>. Catches stale allow-list entries left behind after a
// rule was renamed or removed — those entries silently mask future
// drift into Rearrangement (because the audit excuses them while no
// rule actually exists).
//
// Diagnostic: `errors::AllowListEntryUnused<Meta>` naming the first
// stale entry.

namespace detail {

template <class Probe, class Rules> struct any_rule_has_meta;
template <class Probe>
struct any_rule_has_meta<Probe, std::tuple<>> : std::false_type {};
template <class Probe, class R, class... Rest>
struct any_rule_has_meta<Probe, std::tuple<R, Rest...>>
    : std::conditional_t<
        std::is_same_v<Probe, typename meta_of<R>::type>,
        std::true_type,
        any_rule_has_meta<Probe, std::tuple<Rest...>>> {};

template <class AllowList, class Rules> struct first_unused_entry {
    using type = void;
};
template <class Rules>
struct first_unused_entry<std::tuple<>, Rules> { using type = void; };
template <class Head, class... Rest, class Rules>
struct first_unused_entry<std::tuple<Head, Rest...>, Rules> {
private:
    using rest_diag = typename first_unused_entry<
        std::tuple<Rest...>, Rules>::type;
public:
    using type = std::conditional_t<
        any_rule_has_meta<Head, Rules>::value,
        rest_diag,
        errors::AllowListEntryUnused<Head>>;
};

}  // namespace detail

template <class Theory, class Sig, class AllowList>
    requires SignatureC<Sig> && TheoryC<Theory>
struct AllowListMembersExist {
    using all_rules = typename detail::collect_all_rules<
        Theory, typename Sig::ops>::type;
    using diagnostic = typename detail::first_unused_entry<
        AllowList, all_rules>::type;
    static constexpr bool value = std::is_same_v<diagnostic, void>;
};

template <class Theory, class Sig, class AllowList>
inline constexpr bool AllowListMembersExist_v =
    AllowListMembersExist<Theory, Sig, AllowList>::value;

// ---------- EveryClassificationHasMeasure<Theory, Sig> ----------
//
// For every rule classified as something other than Rearrangement /
// TerminalConstructor, `ExpectedMeasureClass<classif>::type` must be
// defined to a concrete `measure::*` tag (not the default
// `measure::Unknown`). Catches new classifications that would silently
// be skipped by `MeasureConsistency`.
//
// Rearrangement and TerminalConstructor are intentionally Unknown:
// Rearrangement skips because it has no algebraic role; Terminal
// just interns. Both are excused.

namespace detail {

template <class T> struct is_terminal_classification : std::false_type {};
template <class Op>
struct is_terminal_classification<classification::TerminalConstructor<Op>>
    : std::true_type {};

template <class Theory, class P> struct first_unmeasured_classification {
    using type = void;
};
template <class Theory, class M, class A, class Me>
struct first_unmeasured_classification<Theory, Rule<M, A, Me>> {
private:
    using classif = ClassifyRule_t<Theory, Rule<M, A, Me>>;
    using expected = ExpectedMeasureClass_t<classif>;
    static constexpr bool excused =
        is_rearrangement<classif>::value
        || is_terminal_classification<classif>::value;
    static constexpr bool unmeasured =
        std::is_same_v<expected, measure::Unknown>;
public:
    using type = std::conditional_t<(!excused && unmeasured),
        errors::MissingExpectedMeasureClass<Theory, Rule<M, A, Me>, classif>,
        void>;
};
template <class Theory, class Op>
struct first_unmeasured_classification<Theory, Terminal<Op>> {
    using type = void;
};
template <class Theory, class D, class Inner>
struct first_unmeasured_classification<Theory, Scoped<D, Inner>>
    : first_unmeasured_classification<Theory, Inner> {};
template <class Theory, class G, class Inner>
struct first_unmeasured_classification<Theory, Guarded<G, Inner>>
    : first_unmeasured_classification<Theory, Inner> {};
template <class Theory>
struct first_unmeasured_classification<Theory, Seq<>> { using type = void; };
template <class Theory, class First, class... Rest>
struct first_unmeasured_classification<Theory, Seq<First, Rest...>> {
private:
    using head = typename first_unmeasured_classification<Theory, First>::type;
    using tail = typename first_unmeasured_classification<
        Theory, Seq<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};

template <class Theory, class OpsTuple>
struct unmeasured_check_across_ops { using type = void; };
template <class Theory, class Op, class... Rest>
struct unmeasured_check_across_ops<Theory, std::tuple<Op, Rest...>> {
private:
    using head = typename first_unmeasured_classification<
        Theory, CanonicalProgramFor_t<Theory, Op>>::type;
    using tail = typename unmeasured_check_across_ops<
        Theory, std::tuple<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};

}  // namespace detail

template <class Theory, class Sig>
    requires SignatureC<Sig> && TheoryC<Theory>
struct EveryClassificationHasMeasure {
    using diagnostic = typename detail::unmeasured_check_across_ops<
        Theory, typename Sig::ops>::type;
    static constexpr bool value = std::is_same_v<diagnostic, void>;
};

template <class Theory, class Sig>
inline constexpr bool EveryClassificationHasMeasure_v =
    EveryClassificationHasMeasure<Theory, Sig>::value;

// ---------- PlanInternBoundByOpArity<SupportedShapes> ----------
//
// For every Stage in every CallTree<Plan>: when BuildOp != Identity,
// |BArgs| must equal `ArityOf<BuildOp>`. (Identity BuildOps accept
// exactly one arg, forwarded raw — that's checked separately by
// `stage_combines_to_prebuilt_v` and the Stage::combine signature.)
//
// Catches plan authoring errors where a Stage tries to Build a unary
// Op with two BArgs or a binary Op with one — the resolver would
// runtime-crash on the wrong arity.
//
// Diagnostic: `errors::PlanBuildArityMismatch<Stage, BuildOp,
// Expected, Actual>`.

namespace detail {

template <class T> struct is_identity_buildop : std::false_type {};
template <>
struct is_identity_buildop<rewrite::plan::Identity> : std::true_type {};

template <class BArgs> struct bargs_size;
template <class... Es>
struct bargs_size<rewrite::plan::BuildArgs<Es...>>
    : std::integral_constant<size_t, sizeof...(Es)> {};

template <class Arity> struct arity_value;
template <> struct arity_value<rewrite::nullary_t>
    : std::integral_constant<size_t, 0> {};
template <> struct arity_value<rewrite::unary_t>
    : std::integral_constant<size_t, 1> {};
template <> struct arity_value<rewrite::binary_t>
    : std::integral_constant<size_t, 2> {};

// Lazy expected-arity helper: dispatch on `IsIdentity` to a
// specialization that returns 1 for Identity (without touching
// ArityOf, which is undefined for the Identity sentinel) and to the
// concrete ArityOf-derived value for real Ops.
template <bool IsIdentity, class BO_> struct expected_arity_of;
template <class BO_>
struct expected_arity_of<true, BO_>
    : std::integral_constant<size_t, 1> {};
template <class BO_>
struct expected_arity_of<false, BO_>
    : arity_value<typename rewrite::ArityOf<BO_>::type> {};

template <class Stage_> struct stage_arity_check { using type = void; };

template <class Alg_, class H_, class S_, class BO_, class BA_, class CS_>
struct stage_arity_check<rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>> {
private:
    static constexpr bool identity = is_identity_buildop<BO_>::value;
    static constexpr size_t expected =
        expected_arity_of<identity, BO_>::value;
    static constexpr size_t actual = bargs_size<BA_>::value;
public:
    using type = std::conditional_t<expected == actual, void,
        errors::PlanBuildArityMismatch<
            rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>,
            BO_, std::integral_constant<size_t, expected>,
            std::integral_constant<size_t, actual>>>;
};

template <class P> struct plan_arity_walk { using type = void; };
template <class Alg_, class H_, class S_, class BO_, class BA_, class CS_,
          class... Rest>
struct plan_arity_walk<
    rewrite::plan::Seq<rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>,
                       Rest...>> {
private:
    using head = typename stage_arity_check<
        rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>>::type;
    using tail = typename plan_arity_walk<
        rewrite::plan::Seq<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};
template <class Alg_, class H_, class S_, class... Rest>
struct plan_arity_walk<
    rewrite::plan::Seq<rewrite::plan::Tail<Alg_, H_, S_>, Rest...>>
    : plan_arity_walk<rewrite::plan::Seq<Rest...>> {};
template <>
struct plan_arity_walk<rewrite::plan::Seq<>> { using type = void; };

template <class Shapes> struct plan_arity_across { using type = void; };
template <class H, class... Rest>
struct plan_arity_across<std::tuple<H, Rest...>>
    : plan_arity_across<std::tuple<Rest...>> {};
template <class Plan, class... Rest>
struct plan_arity_across<std::tuple<rewrite::shapes::CallTree<Plan>, Rest...>> {
private:
    using head = typename plan_arity_walk<Plan>::type;
    using tail = typename plan_arity_across<std::tuple<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};
template <>
struct plan_arity_across<std::tuple<>> { using type = void; };

}  // namespace detail

template <class SupportedShapes>
struct PlanInternBoundByOpArity {
    using diagnostic = typename detail::plan_arity_across<
        SupportedShapes>::type;
    static constexpr bool value = std::is_same_v<diagnostic, void>;
};
template <class SupportedShapes>
inline constexpr bool PlanInternBoundByOpArity_v =
    PlanInternBoundByOpArity<SupportedShapes>::value;

// ---------- PlanSavedCanonicalFreeness<SupportedShapes> ----------
//
// Every `Stage::Saved` and `Stage::CarrySaved` (and `Tail::Saved`)
// tuple must contain only `Slot<N>` placeholders. The grammar
// requires it (plan.cuh §"Placeholder grammar") because `fill_saved`
// only specializes for `Slot<N>` — a non-Slot element silently
// fills with whatever the resolver's primary template returns.
//
// Diagnostic: `errors::CanonicalInPlanSaved<Stage>` naming the
// offending Stage.

namespace detail {

template <class T> struct is_slot : std::false_type {};
template <size_t N>
struct is_slot<rewrite::plan::Slot<N>> : std::true_type {};

// Primary is undefined — only std::tuple<Ts...> satisfies the audit
// (mirrors all_carrysaved_legal below). A non-tuple Saved field is a
// refactor error caught as an incomplete type.
template <class Tup> struct all_slots;
template <class... Ts>
struct all_slots<std::tuple<Ts...>>
    : std::bool_constant<(is_slot<Ts>::value && ...)> {};

// CarrySaved grammar (plan.cuh §"Placeholder grammar", lines 100-104):
//   CarrySaved ::= std::tuple<(SavedRef<I> | Result | Canonical<Seed>)...>
// Slot<N> is NOT permitted in CarrySaved — fill_carry uses
// `resolve_barg`, which has no Slot specialization. A Slot<N> in
// CarrySaved would SFINAE-fail at fill_carry instantiation; surfacing
// it via this audit is earlier and more targeted.
template <class T> struct is_carrysaved_legal : std::false_type {};
template <size_t I>
struct is_carrysaved_legal<rewrite::plan::SavedRef<I>> : std::true_type {};
template <>
struct is_carrysaved_legal<rewrite::plan::Result> : std::true_type {};
template <class Seed>
struct is_carrysaved_legal<rewrite::expr::Canonical<Seed>> : std::true_type {};

// Primary is undefined — the only way to satisfy the audit is to
// pass a std::tuple<Ts...>. A non-tuple Saved/CarrySaved field is a
// structural refactor error and surfaces as a hard "incomplete type"
// diagnostic on all_carrysaved_legal instantiation. (Earlier revisions
// accepted non-tuples via a loose primary; tightened here per
// review.)
template <class Tup> struct all_carrysaved_legal;
template <class... Ts>
struct all_carrysaved_legal<std::tuple<Ts...>>
    : std::bool_constant<(is_carrysaved_legal<Ts>::value && ...)> {};

template <class Stage_> struct stage_saved_check { using type = void; };
template <class Alg_, class H_, class S_, class BO_, class BA_, class CS_>
struct stage_saved_check<rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>> {
private:
    // Saved must be slots-only (fill_saved restriction).
    static constexpr bool saved_ok = all_slots<S_>::value;
    // CarrySaved may include SavedRef / Result / Canonical (fill_carry uses
    // resolve_barg, which handles these).
    static constexpr bool carry_ok = all_carrysaved_legal<CS_>::value;
public:
    using type = std::conditional_t<saved_ok && carry_ok, void,
        errors::CanonicalInPlanSaved<
            rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>>>;
};
template <class Alg_, class H_, class S_>
struct stage_saved_check<rewrite::plan::Tail<Alg_, H_, S_>> {
    using type = std::conditional_t<all_slots<S_>::value, void,
        errors::CanonicalInPlanSaved<rewrite::plan::Tail<Alg_, H_, S_>>>;
};

template <class P> struct plan_saved_walk { using type = void; };
template <class Alg_, class H_, class S_, class BO_, class BA_, class CS_,
          class... Rest>
struct plan_saved_walk<
    rewrite::plan::Seq<rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>,
                       Rest...>> {
private:
    using head = typename stage_saved_check<
        rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>>::type;
    using tail = typename plan_saved_walk<
        rewrite::plan::Seq<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};
template <class Alg_, class H_, class S_, class... Rest>
struct plan_saved_walk<
    rewrite::plan::Seq<rewrite::plan::Tail<Alg_, H_, S_>, Rest...>> {
private:
    using head = typename stage_saved_check<
        rewrite::plan::Tail<Alg_, H_, S_>>::type;
    using tail = typename plan_saved_walk<
        rewrite::plan::Seq<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};
template <>
struct plan_saved_walk<rewrite::plan::Seq<>> { using type = void; };

template <class Shapes> struct plan_saved_across { using type = void; };
template <class H, class... Rest>
struct plan_saved_across<std::tuple<H, Rest...>>
    : plan_saved_across<std::tuple<Rest...>> {};
template <class Plan, class... Rest>
struct plan_saved_across<std::tuple<rewrite::shapes::CallTree<Plan>, Rest...>> {
private:
    using head = typename plan_saved_walk<Plan>::type;
    using tail = typename plan_saved_across<std::tuple<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};
template <>
struct plan_saved_across<std::tuple<>> { using type = void; };

}  // namespace detail

template <class SupportedShapes>
struct PlanSavedCanonicalFreeness {
    using diagnostic = typename detail::plan_saved_across<
        SupportedShapes>::type;
    static constexpr bool value = std::is_same_v<diagnostic, void>;
};
template <class SupportedShapes>
inline constexpr bool PlanSavedCanonicalFreeness_v =
    PlanSavedCanonicalFreeness<SupportedShapes>::value;

// ---------- UnwrapRulePlanSafety<SupportedShapes> ----------
//
// Every `Stage::BuildOp` that declares
// `rewrite::plan::has_unwrap_rule<BuildOp>::value == true` must be
// `rewrite::plan::Identity` instead. Pre-building such a node would
// trigger the InversePair unwrap rule on the next stage's alg
// dispatch, stripping a level. PlanRecipMul's Identity + CarrySaved
// pattern is the canonical workaround.
//
// Diagnostic: `errors::UnsafeUnwrapBuildOpInPlan<Stage, Op>`.

namespace detail {

template <class T> struct unwrap_check { using type = void; };

// Probe a non-Identity BuildOp via plan::has_unwrap_rule. Identity is
// excused (it's a sentinel, not an Op).
template <class Stage_, class BuildOp,
          bool IsIdentity = is_identity_buildop<BuildOp>::value>
struct unwrap_buildop_check { using type = void; };

template <class Stage_, class BuildOp>
struct unwrap_buildop_check<Stage_, BuildOp, false> {
    using type = std::conditional_t<
        rewrite::plan::has_unwrap_rule<BuildOp>::value,
        errors::UnsafeUnwrapBuildOpInPlan<Stage_, BuildOp>,
        void>;
};

template <class Alg_, class H_, class S_, class BO_, class BA_, class CS_>
struct unwrap_check<rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>>
    : unwrap_buildop_check<
          rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>, BO_> {};

template <class P> struct unwrap_walk { using type = void; };
template <class Alg_, class H_, class S_, class BO_, class BA_, class CS_,
          class... Rest>
struct unwrap_walk<
    rewrite::plan::Seq<rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>,
                       Rest...>> {
private:
    using head = typename unwrap_check<
        rewrite::plan::Stage<Alg_, H_, S_, BO_, BA_, CS_>>::type;
    using tail = typename unwrap_walk<
        rewrite::plan::Seq<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};
template <class Alg_, class H_, class S_, class... Rest>
struct unwrap_walk<
    rewrite::plan::Seq<rewrite::plan::Tail<Alg_, H_, S_>, Rest...>>
    : unwrap_walk<rewrite::plan::Seq<Rest...>> {};
template <>
struct unwrap_walk<rewrite::plan::Seq<>> { using type = void; };

template <class Shapes> struct unwrap_across { using type = void; };
template <class H, class... Rest>
struct unwrap_across<std::tuple<H, Rest...>>
    : unwrap_across<std::tuple<Rest...>> {};
template <class Plan, class... Rest>
struct unwrap_across<std::tuple<rewrite::shapes::CallTree<Plan>, Rest...>> {
private:
    using head = typename unwrap_walk<Plan>::type;
    using tail = typename unwrap_across<std::tuple<Rest...>>::type;
public:
    using type = std::conditional_t<std::is_same_v<head, void>, tail, head>;
};
template <>
struct unwrap_across<std::tuple<>> { using type = void; };

}  // namespace detail

template <class SupportedShapes>
struct UnwrapRulePlanSafety {
    using diagnostic = typename detail::unwrap_across<SupportedShapes>::type;
    static constexpr bool value = std::is_same_v<diagnostic, void>;
};
template <class SupportedShapes>
inline constexpr bool UnwrapRulePlanSafety_v =
    UnwrapRulePlanSafety<SupportedShapes>::value;

}  // namespace rewrite
