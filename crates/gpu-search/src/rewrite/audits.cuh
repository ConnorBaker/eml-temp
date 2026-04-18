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
template <class Sig, class Theory>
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
// every operator's canonical program.
template <class Backend, class Theory, class Sig>
struct BackendCoversTheory {
    static constexpr bool value = detail::backend_covers_ops<
        Theory, typename Backend::SupportedShapes, typename Sig::ops>::value;

private:
    // Walk ops/shapes; at the first uncovered shape, emit
    // errors::BackendDoesNotSupportShape<Op, void, MissingShape>.
    // The middle Rule template arg is void — this audit doesn't
    // pinpoint which rule produced the uncovered shape (would
    // require threading rule identity through CollectShapes_t).
    template <class Ops> struct find_missing { using type = void; };
    template <class Op, class... Rest>
    struct find_missing<std::tuple<Op, Rest...>> {
        using shapes = CollectShapes_t<CanonicalProgramFor_t<Theory, Op>>;
        template <class ShapesTup> struct first_uncovered { using type = void; };
        template <class S, class... Ss>
        struct first_uncovered<std::tuple<S, Ss...>> {
            using type = std::conditional_t<
                detail::tuple_contains_v<S, typename Backend::SupportedShapes>,
                typename first_uncovered<std::tuple<Ss...>>::type,
                errors::BackendDoesNotSupportShape<Op, void, S>>;
        };
        using this_op = typename first_uncovered<shapes>::type;
        using type = std::conditional_t<std::is_same_v<this_op, void>,
            typename find_missing<std::tuple<Rest...>>::type,
            this_op>;
    };
public:
    using diagnostic = typename find_missing<typename Sig::ops>::type;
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

template <class Theory>
struct NegationEncodingConsistent {
    static constexpr bool value = detail::neg_consistent_impl<
        Theory, detail::has_neg_encoding<Theory>::value>::value;
    using diagnostic = std::conditional_t<value, void,
        errors::NegationEncodingInverseLawMissing<Theory>>;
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

template <class Theory, class Sig>
struct MeasureConsistency {
    static constexpr bool value =
        detail::measure_ok_across_ops<Theory, typename Sig::ops>::value;
};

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

}  // namespace detail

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

template <class Seen, class Rest> struct shape_dedupe_check;
template <class Seen>
struct shape_dedupe_check<Seen, std::tuple<>> : std::true_type {};
template <class Seen, class Head, class... Rest>
struct shape_dedupe_check<Seen, std::tuple<Head, Rest...>> {
    static constexpr bool head_fresh = !tuple_contains_v<Head, Seen>;
    static constexpr bool value = head_fresh && shape_dedupe_check<
        decltype(std::tuple_cat(std::declval<Seen>(),
                                std::declval<std::tuple<Head>>())),
        std::tuple<Rest...>>::value;
};

}  // namespace detail

template <class SupportedShapes> struct NoDuplicateShapes;
template <class... Shapes>
struct NoDuplicateShapes<std::tuple<Shapes...>> {
    static constexpr bool value =
        detail::shape_dedupe_check<std::tuple<>, std::tuple<Shapes...>>::value;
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

}  // namespace rewrite
