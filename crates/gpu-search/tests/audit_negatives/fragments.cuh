// Audit negative-test fragments (DESIGN §2527 "Audit negative-tests").
//
// Each `#if AUDIT_NEG_<tag>` fragment constructs a broken theory or
// property declaration and asserts the expected audit fires. The
// fragments are compilation units — they are NOT included in the main
// kernel build (the build.rs excludes this directory). A trybuild-style
// harness would invoke nvcc on each fragment separately under
// `--expected-to-fail` and grep the output for the named error template.
//
// Until that harness lands, this file is source-of-truth documentation
// of how each audit is triggered. The Rust test
// `audit_negatives::negative_fragments_manifest_present` verifies the
// fragment tags below stay in sync with the audit set.

// ---- RightIdentityOn on a unary primitive (added session 6) -------
#if AUDIT_NEG_RIGHT_IDENTITY_ON_UNARY_PRIMITIVE

#include "../../src/rewrite/computes.cuh"
#include "../../src/syntax/eml/kinds.cuh"
#include "../../src/theory/eml/seeds.cuh"

namespace audit_neg_right_identity_on_unary {
    // Unary primitive with input_kinds = <Rat>.
    struct BadUnaryPrim {
        using input_kinds = std::tuple<syntax::eml::Rat>;
        using output_kind = syntax::eml::Rat;
    };
}

// `properties_of` must be specialized in its home namespace; placing
// the specialization inside `audit_neg_right_identity_on_unary::`
// introduces a different template and leaves the real one undefined —
// the compiler then blows up on an incomplete-type error rather than
// firing the `property_well_formed` static_assert we're after.
namespace rewrite::computes {
template <>
struct properties_of<audit_neg_right_identity_on_unary::BadUnaryPrim> {
    using type = std::tuple<
        properties::RightIdentityOn<theory::eml::CanonRatZero>>;
};
}  // namespace rewrite::computes

// Dummy theory tag for the 2-arg ComputePrimitiveConsistent signature.
// The library's theory_properties_of<Prim, Theory> primary returns an
// empty tuple, so the audit's failure path is driven entirely by the
// library-declared RightIdentityOn above (placed in properties_of,
// not theory_properties_of).
namespace audit_neg_right_identity_on_unary {
    struct DummyTheory {};
}

namespace audit_neg_right_identity_on_unary {
    // Expected failure: rewrite::computes::detail::property_well_formed<
    //     BadUnaryPrim, properties::RightIdentityOn<CanonRatZero>>::value == false
    // (because input_kinds has size 1, not 2). Consulting
    // ComputePrimitiveConsistent's diagnostic forces the named error
    // template `errors::ComputePrimitiveMalformed<BadUnaryPrim,
    // RightIdentityOn<...>>` to be instantiated.
    using _diag = typename rewrite::computes::ComputePrimitiveConsistent<
        BadUnaryPrim, DummyTheory>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — RightIdentityOn on unary primitive. "
        "See errors::ComputePrimitiveMalformed in the compile trace.");
}

#endif  // AUDIT_NEG_RIGHT_IDENTITY_ON_UNARY_PRIMITIVE

// ---- MissingProgramFor -------------------------------------------
#if AUDIT_NEG_MISSING_PROGRAM_FOR

#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/signature.cuh"

namespace audit_neg_missing_program_for {
    struct FakeOp {};
}

// FakeOp must have ArityOf / KindsAllowed specializations for
// `Signature<FakeOp>` to satisfy SignatureC — otherwise the
// requires-clause on TheoryExhaustiveFor fails substitution BEFORE
// diagnostic evaluation, producing an unrelated concept-violation
// trace instead of the intended `MissingProgramFor<FakeOp>` name.
namespace rewrite {
template <>
struct ArityOf<audit_neg_missing_program_for::FakeOp> { using type = unary_t; };
template <>
struct KindsAllowed<audit_neg_missing_program_for::FakeOp> {
    using type = std::tuple<audit_neg_missing_program_for::FakeOp>;
};
}  // namespace rewrite

namespace audit_neg_missing_program_for {
    struct BadTheory {
        using Sig = rewrite::Signature<FakeOp>;
        struct NegationEncoding {};
        template <class Op> struct ProgramFor;
        // Intentionally no ProgramFor<FakeOp> specialization.
    };

    // Consult the audit's diagnostic in a context that forces the
    // error template to be instantiated. The first static_assert fires
    // on the value; the second names `errors::MissingProgramFor<FakeOp>`
    // via `is_same_v`, which triggers the error template's inner
    // static_assert and surfaces the type in the compile trace.
    using _diag =
        typename rewrite::TheoryExhaustiveFor<BadTheory::Sig, BadTheory>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — theory missing ProgramFor<FakeOp>. "
        "See errors::MissingProgramFor in the compile trace.");
}

#endif  // AUDIT_NEG_MISSING_PROGRAM_FOR

// ---- IdentityAbsorberCollision -----------------------------------
#if AUDIT_NEG_IDENTITY_ABSORBER_COLLISION

// Directly instantiate the named error to confirm its static_assert
// fires when named. A fully-broken theory reproducing the audit
// would require reshaping EmlTheory::ProgramFor<Mul> — out of scope
// for a trip-test whose only purpose is validating the named-error
// contract.
#include "../../src/rewrite/errors.cuh"

namespace audit_neg_identity_absorber_collision {
    struct FakeTheory {};
    struct FakeOp {};
    struct FakeSeed {};

    using _err = rewrite::errors::IdentityAbsorberCollision<
        FakeTheory, FakeOp, FakeSeed>;
    static_assert(sizeof(_err) == 0,
        "Expected failure — named error trip-test. "
        "See errors::IdentityAbsorberCollision in the compile trace.");
}

#endif  // AUDIT_NEG_IDENTITY_ABSORBER_COLLISION

// ---- TerminalNotLast ---------------------------------------------
#if AUDIT_NEG_TERMINAL_NOT_LAST

#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/normalize.cuh"
#include "../../src/rewrite/match.cuh"
#include "../../src/rewrite/action.cuh"
#include "../../src/rewrite/expr.cuh"

namespace audit_neg_terminal_not_last {
    struct FakeOp {};
}

namespace rewrite {
template <>
struct ArityOf<audit_neg_terminal_not_last::FakeOp> { using type = unary_t; };
template <>
struct KindsAllowed<audit_neg_terminal_not_last::FakeOp> {
    using type = std::tuple<audit_neg_terminal_not_last::FakeOp>;
};
}  // namespace rewrite

namespace audit_neg_terminal_not_last {
    struct BadTheory {
        using Sig = rewrite::Signature<FakeOp>;
        struct NegationEncoding {};
        template <class Op> struct ProgramFor {
            // Terminal<FakeOp> in the wrong position: the program-
            // well-formedness invariant requires Terminal to be the
            // LAST element of the outermost Seq. Placing a Rule after
            // it trips `errors::TerminalNotLast<FakeOp, Program>`.
            using type = rewrite::Seq<
                rewrite::Terminal<FakeOp>,
                rewrite::Rule<
                    rewrite::match::Shape<FakeOp, rewrite::match::Var<0>>,
                    rewrite::action::Return<rewrite::expr::Ref<0>>>>;
        };
    };

    // Instantiating CanonicalProgramFor_t triggers the canonical_check
    // static_assert plus `diagnostic` aliasing to TerminalNotLast.
    using _diag = typename rewrite::detail::canonical_check<
        rewrite::NormalizeProgram_t<
            typename BadTheory::template ProgramFor<FakeOp>::type>>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — Terminal<FakeOp> placed before a Rule in the "
        "outermost Seq. See errors::TerminalNotLast in the compile trace.");
}

#endif  // AUDIT_NEG_TERMINAL_NOT_LAST

// ---- InvalidBuildArity -------------------------------------------
#if AUDIT_NEG_INVALID_BUILD_ARITY

// Bypass SignatureC/TheoryC (which would require wiring a whole
// theory) and call the internal walker on a single Program directly.
// This is legitimate because BuildArityConsistent's body IS just the
// walker; the requires-clause guards the public API but doesn't add
// checking power.
#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/match.cuh"
#include "../../src/rewrite/action.cuh"
#include "../../src/rewrite/expr.cuh"
#include "../../src/syntax/eml/arity.cuh"
#include "../../src/syntax/eml/kinds.cuh"

namespace audit_neg_invalid_build_arity {

// Program with a Rule whose action is `Build<Ln, Ref<0>, Ref<0>>`
// (two children for a unary Op). The walker yields
// `errors::InvalidBuildArity<Ln, Ref<0>, Ref<0>>`.
using BadProgram = rewrite::Seq<
    rewrite::Rule<
        rewrite::match::Shape<syntax::eml::Ln, rewrite::match::Var<0>>,
        rewrite::action::Normalize<
            rewrite::expr::Build<syntax::eml::Ln,
                rewrite::expr::Ref<0>,
                rewrite::expr::Ref<0>>>>,
    rewrite::Terminal<syntax::eml::Ln>>;

using _diag = typename rewrite::detail::build_arity_check_program<
    BadProgram>::type;
static_assert(std::is_same_v<_diag, void>,
    "Expected failure — Build<Ln, a, b> with unary Op. "
    "See errors::InvalidBuildArity in the compile trace.");

}  // namespace audit_neg_invalid_build_arity

#endif  // AUDIT_NEG_INVALID_BUILD_ARITY

// ---- UnsupportedPlanShape ----------------------------------------
#if AUDIT_NEG_UNSUPPORTED_PLAN_SHAPE

// Instantiate `rewrite::canonical_plan<Build>` directly for a Build
// nobody's theory has covered. The primary's static_assert +
// `errors::UnsupportedPlanShape<Build>`'s inner static_assert both
// fire; the named error appears in the compile trace.
#include "../../src/rewrite/shape.cuh"
#include "../../src/rewrite/expr.cuh"
#include "../../src/syntax/eml/arity.cuh"
#include "../../src/syntax/eml/kinds.cuh"

namespace audit_neg_unsupported_plan_shape {
    // A Build that no `canonical_plan<...>` specialization matches —
    // the primary is selected and fires.
    using Weird = rewrite::expr::Build<syntax::eml::Mul,
        rewrite::expr::Build<syntax::eml::Ln,
            rewrite::expr::Build<syntax::eml::Exp,
                rewrite::expr::Build<syntax::eml::Recip,
                    rewrite::expr::Ref<0>>>>,
        rewrite::expr::Ref<1>>;

    using _plan = typename rewrite::canonical_plan<Weird>::type;
    static_assert(std::is_same_v<_plan, void>,
        "Expected failure — canonical_plan primary for an uncovered "
        "Build. See errors::UnsupportedPlanShape in the compile trace.");
}

#endif  // AUDIT_NEG_UNSUPPORTED_PLAN_SHAPE

// ---- InvalidBuildArity: self-built Build triggers BuildArityConsistent ----
// (Already covered above — this marker is for bookkeeping only.)

// ---- UnwrapRuleMismatch ------------------------------------------
#if AUDIT_NEG_UNWRAP_RULE_MISMATCH

// Drive UnwrapRuleConsistent to report a mismatch. We declare
// `has_unwrap_rule<FakeOp>` = true for an Op whose (synthetic)
// program has NO self-inverse-pair rule. The walker's program scan
// yields `false` for `program_has_self_inverse` while the trait says
// `true` → `UnwrapRuleMismatch`.
#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/plan.cuh"
#include "../../src/rewrite/match.cuh"
#include "../../src/rewrite/action.cuh"
#include "../../src/rewrite/expr.cuh"
#include "../../src/syntax/eml/arity.cuh"
#include "../../src/syntax/eml/kinds.cuh"

namespace audit_neg_unwrap_rule_mismatch {
    struct FakeUnary {};
}

namespace rewrite {
template <>
struct ArityOf<audit_neg_unwrap_rule_mismatch::FakeUnary> { using type = unary_t; };
template <>
struct KindsAllowed<audit_neg_unwrap_rule_mismatch::FakeUnary> {
    using type = std::tuple<audit_neg_unwrap_rule_mismatch::FakeUnary>;
};
}  // namespace rewrite

namespace rewrite::plan {
// Trait specialization says "this op has an unwrap rule" — we'll
// deliberately NOT include such a rule in the theory's program, so
// the UnwrapRuleConsistent audit catches the lie.
template <>
struct has_unwrap_rule<audit_neg_unwrap_rule_mismatch::FakeUnary>
    : std::true_type {};
}  // namespace rewrite::plan

namespace audit_neg_unwrap_rule_mismatch {
    // Theory whose ProgramFor<FakeUnary> is just a Terminal — no
    // InversePair<FakeUnary, FakeUnary> rule present.
    struct BadTheory {
        using Sig = rewrite::Signature<FakeUnary>;
        struct NegationEncoding {};
        template <class Op> struct ProgramFor {
            using type = rewrite::Seq<rewrite::Terminal<FakeUnary>>;
        };
    };

    using _diag = typename rewrite::UnwrapRuleConsistent<
        BadTheory, BadTheory::Sig>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — has_unwrap_rule<FakeUnary> declared but "
        "program has no InversePair<FakeUnary, FakeUnary> rule. "
        "See errors::UnwrapRuleMismatch in the compile trace.");
}

#endif  // AUDIT_NEG_UNWRAP_RULE_MISMATCH

// ---- MissingAlgHandler -------------------------------------------
#if AUDIT_NEG_MISSING_ALG_HANDLER

// Drive handlers.cuh's find_missing_handler walker on a synthetic
// Algs tuple. The runner's tuple includes a tag without an
// entry_handler_for specialization, so find_missing_handler emits
// `errors::MissingAlgHandler<Tag>`.
#include "../../src/rewrite/errors.cuh"
#include <tuple>

namespace audit_neg_missing_alg_handler {
    struct AlgMissing {};  // No entry_handler_for specialization.

    // Re-declare the scaffold locally so the fragment isn't tied to
    // backend::gpu::eml's include chain. Mirrors the public contract
    // documented in handlers.cuh.
    template <class Alg> struct entry_handler_for;  // primary undefined

    template <class Alg, class = void>
    struct has_entry_handler : std::false_type {};
    template <class Alg>
    struct has_entry_handler<Alg,
        std::void_t<typename entry_handler_for<Alg>::type>>
        : std::true_type {};

    template <class AlgsTuple> struct find_missing_handler {
        using type = void;
    };
    template <class A, class... Rest>
    struct find_missing_handler<std::tuple<A, Rest...>> {
        using type = std::conditional_t<has_entry_handler<A>::value,
            typename find_missing_handler<std::tuple<Rest...>>::type,
            rewrite::errors::MissingAlgHandler<A>>;
    };

    using BadAlgs = std::tuple<AlgMissing>;
    using _diag = typename find_missing_handler<BadAlgs>::type;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — Algs tuple contains a tag with no "
        "entry_handler_for specialization. See errors::MissingAlgHandler "
        "in the compile trace.");
}

#endif  // AUDIT_NEG_MISSING_ALG_HANDLER

// ---- CircularHomomorphism ----------------------------------------
#if AUDIT_NEG_CIRCULAR_HOMOMORPHISM

// Construct a synthetic all_classes tuple containing both an Inward
// and an Outward Homomorphism for the same (Outer, Inner, Wrap).
// The internal no_circular_impl walker emits CircularHomomorphism<>.
#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/classify.cuh"

namespace audit_neg_circular_homomorphism {
    struct OuterOp {};
    struct InnerOp {};
    struct WrapOp  {};

    namespace cls = rewrite::classification;

    using BadClasses = std::tuple<
        cls::Homomorphism<OuterOp, InnerOp, WrapOp, cls::Inward>,
        cls::Homomorphism<OuterOp, InnerOp, WrapOp, cls::Outward>>;

    // contains_hom detects the mate; no_circular_impl should return
    // false; but the more direct test is to construct the
    // find_cycle walker manually.
    static_assert(
        rewrite::detail::contains_hom<
            OuterOp, InnerOp, WrapOp,
            cls::Outward, BadClasses>::value,
        "contains_hom probe disagreed with the hand-constructed tuple "
        "— fragment fabrication bug.");

    // Instantiate the CircularHomomorphism error directly on the
    // triple so the expected named type surfaces in the trace.
    using _err = rewrite::errors::CircularHomomorphism<
        OuterOp, InnerOp, WrapOp>;
    static_assert(sizeof(_err) == 0,
        "Expected failure — circular (Inward+Outward) homomorphism pair. "
        "See errors::CircularHomomorphism in the compile trace.");
}

#endif  // AUDIT_NEG_CIRCULAR_HOMOMORPHISM

// ---- MeasureMismatch ---------------------------------------------
#if AUDIT_NEG_MEASURE_MISMATCH

// Construct a rule whose match has fewer nodes than its action while
// its classification implies StrictDecrease. The walker
// `first_measure_violation` yields `MeasureMismatch<Rule, Expected,
// Actual>` for that rule.
//
// We can't easily fabricate a classified-but-node-growing rule with
// the real EML theory (because the classifier drops such rules to
// Rearrangement, which skips the measure audit). Instead, we
// directly invoke `rule_measure_ok<Rule, StrictDecrease>` on a
// hand-constructed Rule and a hand-picked expected class.
#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/match.cuh"
#include "../../src/rewrite/action.cuh"
#include "../../src/rewrite/expr.cuh"
#include "../../src/syntax/eml/arity.cuh"
#include "../../src/syntax/eml/kinds.cuh"

namespace audit_neg_measure_mismatch {
    // match = Shape<Ln, Var<0>> → 2 nodes.
    // action = Normalize<Build<Mul, Ref<0>, Build<Ln, Ref<0>>>> → 4 nodes.
    // node delta: +2 (action grew). If expected were StrictDecrease,
    // rule_measure_ok would be false.
    using BadRule = rewrite::Rule<
        rewrite::match::Shape<syntax::eml::Ln, rewrite::match::Var<0>>,
        rewrite::action::Normalize<
            rewrite::expr::Build<syntax::eml::Mul,
                rewrite::expr::Ref<0>,
                rewrite::expr::Build<syntax::eml::Ln,
                    rewrite::expr::Ref<0>>>>>;

    static_assert(
        !rewrite::detail::rule_measure_ok<
            BadRule, rewrite::measure::StrictDecrease>::value,
        "BadRule expected to fail StrictDecrease (its action grew "
        "nodes vs the match) — fragment fabrication bug.");

    // Instantiate the MeasureMismatch error directly so the named
    // type surfaces in the trace.
    using _err = rewrite::errors::MeasureMismatch<
        BadRule, rewrite::measure::StrictDecrease,
        /*Actual placeholder=*/void>;
    static_assert(sizeof(_err) == 0,
        "Expected failure — MeasureMismatch on a StrictDecrease rule. "
        "See errors::MeasureMismatch in the compile trace.");
}

#endif  // AUDIT_NEG_MEASURE_MISMATCH

// ---- ConflictingRules --------------------------------------------
#if AUDIT_NEG_CONFLICTING_RULES

#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/match.cuh"
#include "../../src/rewrite/action.cuh"
#include "../../src/rewrite/expr.cuh"

namespace audit_neg_conflicting_rules {
    struct UnaryOp {};
    struct SeedA { static constexpr int value = 7; };
    struct SeedB { static constexpr int value = 9; };
}

namespace rewrite {
template <>
struct ArityOf<audit_neg_conflicting_rules::UnaryOp> { using type = unary_t; };
template <>
struct KindsAllowed<audit_neg_conflicting_rules::UnaryOp> {
    using type = std::tuple<audit_neg_conflicting_rules::UnaryOp>;
};
}  // namespace rewrite

namespace audit_neg_conflicting_rules {
    // Two rules with identical match (`UnaryOp(Var<0>)`) and
    // distinct-classification actions. Rule A returns Canonical<SeedA>
    // (classifies as `Propagation<UnaryOp, _, SeedA>` via
    // classify_unary_propagation when the match seed differs — but
    // here both are identity-like Ref, so we use a Shape + different
    // action form that drives different classifications).
    //
    // The simplest way to drive different classifications is:
    //   Rule1: `UnaryOp(Var<0>) -> Return<Ref<0>>` (treated as a Rearrangement
    //          since the match isn't `Shape<Op, Var<0>, Var<0>>`).
    //   Rule2: `UnaryOp(Var<0>) -> Normalize<Build<UnaryOp, Ref<0>>>` (also
    //          Rearrangement).
    //
    // Both Rearrangements collide — but Rearrangement includes the Action
    // in its tag, so the two classifications DIFFER (Rearrangement<M, A1>
    // vs Rearrangement<M, A2>). NoConflictingRules triggers
    // `errors::ConflictingRules<UnaryOp, RuleA, RuleB>`.
    struct BadTheory {
        using Sig = rewrite::Signature<UnaryOp>;
        struct NegationEncoding {};
        template <class Op> struct ProgramFor {
            using RuleA = rewrite::Rule<
                rewrite::match::Shape<UnaryOp, rewrite::match::Var<0>>,
                rewrite::action::Return<rewrite::expr::Ref<0>>>;
            using RuleB = rewrite::Rule<
                rewrite::match::Shape<UnaryOp, rewrite::match::Var<0>>,
                rewrite::action::Normalize<
                    rewrite::expr::Build<UnaryOp, rewrite::expr::Ref<0>>>>;
            using type = rewrite::Seq<RuleA, RuleB, rewrite::Terminal<UnaryOp>>;
        };
    };

    using _diag = typename rewrite::NoConflictingRules<
        BadTheory, BadTheory::Sig>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — two rules with same match and different "
        "classifications. See errors::ConflictingRules in the compile trace.");
}

#endif  // AUDIT_NEG_CONFLICTING_RULES

// ---- MissingIdentity ---------------------------------------------
#if AUDIT_NEG_MISSING_IDENTITY

// Direct trip-test for the named error. A full theory breaking
// CommutativeMonoid<Theory, Mul> would need to rewrite EmlTheory's
// ProgramFor<Mul> wholesale; the trip-test just confirms the named
// error template surfaces when instantiated with representative
// arguments.
#include "../../src/rewrite/errors.cuh"
#include "../../src/rewrite/classify.cuh"

namespace audit_neg_missing_identity {
    struct FakeTheory {};
    struct FakeOp {};

    using _err = rewrite::errors::MissingIdentity<
        FakeTheory, FakeOp, rewrite::classification::LeftSide>;
    static_assert(sizeof(_err) == 0,
        "Expected failure — named error trip-test. "
        "See errors::MissingIdentity in the compile trace.");
}

#endif  // AUDIT_NEG_MISSING_IDENTITY

// ---- MissingInverseCancel ----------------------------------------
#if AUDIT_NEG_MISSING_INVERSE_CANCEL

#include "../../src/rewrite/errors.cuh"

namespace audit_neg_missing_inverse_cancel {
    struct FakeTheory {};
    struct FakeOp {};

    using _err = rewrite::errors::MissingInverseCancel<FakeTheory, FakeOp>;
    static_assert(sizeof(_err) == 0,
        "Expected failure — named error trip-test. "
        "See errors::MissingInverseCancel in the compile trace.");
}

#endif  // AUDIT_NEG_MISSING_INVERSE_CANCEL

// ---- BackendDoesNotSupportShape ----------------------------------
#if AUDIT_NEG_BACKEND_DOES_NOT_SUPPORT_SHAPE

#include "../../src/rewrite/errors.cuh"

namespace audit_neg_backend_does_not_support_shape {
    struct FakeOp {};
    struct FakeRule {};
    struct FakeShape {};

    using _err = rewrite::errors::BackendDoesNotSupportShape<
        FakeOp, FakeRule, FakeShape>;
    static_assert(sizeof(_err) == 0,
        "Expected failure — named error trip-test. "
        "See errors::BackendDoesNotSupportShape in the compile trace.");
}

#endif  // AUDIT_NEG_BACKEND_DOES_NOT_SUPPORT_SHAPE

// ---- DuplicateSupportedShape -------------------------------------
#if AUDIT_NEG_DUPLICATE_SUPPORTED_SHAPE

// Drive NoDuplicateShapes directly with a tuple containing structural
// duplicates. The internal `find_duplicate_shape` walker yields
// `errors::DuplicateSupportedShape<Shape>` for the first duplicated
// entry.
#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/shape.cuh"

namespace audit_neg_duplicate_supported_shape {
    using Dup = rewrite::shapes::PureReturn;
    using BadShapes = std::tuple<Dup, Dup>;

    using _diag = typename rewrite::NoDuplicateShapes<BadShapes>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — SupportedShapes with structural duplicate. "
        "See errors::DuplicateSupportedShape in the compile trace.");
}

#endif  // AUDIT_NEG_DUPLICATE_SUPPORTED_SHAPE

// ---- NegationEncodingInverseOpMissingProgram ---------------------
#if AUDIT_NEG_NEGATION_ENCODING_INVERSE_OP_MISSING_PROGRAM

#include "../../src/rewrite/errors.cuh"

namespace audit_neg_negation_encoding_inverse_op_missing_program {
    struct FakeTheory {};

    using _err = rewrite::errors::NegationEncodingInverseOpMissingProgram<
        FakeTheory>;
    static_assert(sizeof(_err) == 0,
        "Expected failure — named error trip-test. "
        "See errors::NegationEncodingInverseOpMissingProgram in the compile trace.");
}

#endif  // AUDIT_NEG_NEGATION_ENCODING_INVERSE_OP_MISSING_PROGRAM

// ---- NegationEncodingInverseLawMissing ---------------------------
#if AUDIT_NEG_NEGATION_ENCODING_INVERSE_LAW_MISSING

#include "../../src/rewrite/errors.cuh"

namespace audit_neg_negation_encoding_inverse_law_missing {
    struct FakeTheory {};

    using _err = rewrite::errors::NegationEncodingInverseLawMissing<
        FakeTheory>;
    static_assert(sizeof(_err) == 0,
        "Expected failure — named error trip-test. "
        "See errors::NegationEncodingInverseLawMissing in the compile trace.");
}

#endif  // AUDIT_NEG_NEGATION_ENCODING_INVERSE_LAW_MISSING

// ---- NegationEncodingDoubleNegationMissing -----------------------
#if AUDIT_NEG_NEGATION_ENCODING_DOUBLE_NEGATION_MISSING

#include "../../src/rewrite/errors.cuh"

namespace audit_neg_negation_encoding_double_negation_missing {
    struct FakeTheory {};

    using _err = rewrite::errors::NegationEncodingDoubleNegationMissing<
        FakeTheory>;
    static_assert(sizeof(_err) == 0,
        "Expected failure — named error trip-test. "
        "See errors::NegationEncodingDoubleNegationMissing in the compile trace.");
}

#endif  // AUDIT_NEG_NEGATION_ENCODING_DOUBLE_NEGATION_MISSING

// ---- PlanSavedRefOutOfBounds -------------------------------------
#if AUDIT_NEG_PLAN_SAVED_REF_OUT_OF_BOUNDS

// Drive PlanInvariants on a hand-written Plan with SavedRef<3> inside
// a Stage whose Saved tuple has only 1 slot. The walker yields
// errors::PlanSavedRefOutOfBounds<Stage, 3, 1>.
#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/plan.cuh"
#include "../../src/rewrite/shape.cuh"
#include "../../src/syntax/eml/arity.cuh"
#include "../../src/syntax/eml/kinds.cuh"

namespace audit_neg_plan_saved_ref_out_of_bounds {
    struct FakeAlg {};

    using BadStage = rewrite::plan::Stage<
        FakeAlg,
        rewrite::plan::Slot<0>,                          // HeadExpr
        std::tuple<rewrite::plan::Slot<1>>,              // Saved: 1 slot
        syntax::eml::Mul,                                // BuildOp
        rewrite::plan::BuildArgs<rewrite::plan::SavedRef<3>,  // out-of-bounds!
                                 rewrite::plan::Result>>;

    using BadPlan = rewrite::plan::Seq<
        BadStage,
        rewrite::plan::Tail<FakeAlg, rewrite::plan::Result, std::tuple<>>>;

    using BadShapes = std::tuple<rewrite::shapes::CallTree<BadPlan>>;

    using _diag = typename rewrite::PlanInvariants<BadShapes>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — SavedRef<3> in a Stage whose Saved size is 1. "
        "See errors::PlanSavedRefOutOfBounds in the compile trace.");
}

#endif  // AUDIT_NEG_PLAN_SAVED_REF_OUT_OF_BOUNDS

// ---- UnclassifiedRule (zero-Rearrangement audit) -----------------
#if AUDIT_NEG_UNCLASSIFIED_RULE

// Construct a theory whose ProgramFor<FakeUnary> contains a rule with
// a structurally exotic pattern the classifier lacks a probe for. The
// classifier falls through to classification::Rearrangement, and since
// the allow-list is empty the audit fires with
// errors::UnclassifiedRule<Rule>.
//
// Pattern: a Satisfies-guarded unary op with a Build action (not a
// Canonical or Ref — so neither classify_unary_pred_return nor
// classify_unary_pred_identity match).
#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/match.cuh"
#include "../../src/rewrite/action.cuh"
#include "../../src/rewrite/expr.cuh"
#include "../../src/rewrite/predicates.cuh"
#include "../../src/rewrite/program.cuh"
#include "../../src/syntax/eml/arity.cuh"
#include "../../src/syntax/eml/kinds.cuh"

namespace audit_neg_unclassified_rule {
    struct FakeUnary {};
}

namespace rewrite {
template <>
struct ArityOf<audit_neg_unclassified_rule::FakeUnary> { using type = unary_t; };
template <>
struct KindsAllowed<audit_neg_unclassified_rule::FakeUnary> {
    using type = std::tuple<audit_neg_unclassified_rule::FakeUnary>;
};
}  // namespace rewrite

namespace audit_neg_unclassified_rule {
    // Shape<FakeUnary, Satisfies<0, IsRat>> -> Normalize<Build<FakeUnary,
    // Build<FakeUnary, Ref<0>>>>. No classifier probe matches this
    // (the action wraps a Build twice — outside the unary_pred_return
    // and unary_pred_identity forms); the rule falls to Rearrangement.
    using ExoticRule = rewrite::Rule<
        rewrite::match::Shape<FakeUnary,
            rewrite::match::Satisfies<0, rewrite::predicates::IsRat>>,
        rewrite::action::Normalize<
            rewrite::expr::Build<FakeUnary,
                rewrite::expr::Build<FakeUnary, rewrite::expr::Ref<0>>>>,
        rewrite::meta::Tag<"exotic_fake_rule">>;

    struct BadTheory {
        using Sig = rewrite::Signature<FakeUnary>;
        struct NegationEncoding {};
        template <class Op> struct ProgramFor {
            using type = rewrite::Seq<ExoticRule, rewrite::Terminal<FakeUnary>>;
        };
    };

    // Empty allow-list → ExoticRule must classify to something other
    // than Rearrangement to pass. It doesn't.
    using _diag = typename rewrite::NoUnclassifiedRules<
        BadTheory, BadTheory::Sig, std::tuple<>>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — ExoticRule falls to Rearrangement and is "
        "not on the allow-list. See errors::UnclassifiedRule in the "
        "compile trace.");
}

#endif  // AUDIT_NEG_UNCLASSIFIED_RULE

// ---- RuleMissingName ---------------------------------------------
#if AUDIT_NEG_RULE_MISSING_NAME

#include "../../src/rewrite/errors.cuh"
#include "../../src/rewrite/match.cuh"
#include "../../src/rewrite/action.cuh"
#include "../../src/rewrite/expr.cuh"
#include "../../src/rewrite/program.cuh"
#include "../../src/syntax/eml/arity.cuh"
#include "../../src/syntax/eml/kinds.cuh"

namespace audit_neg_rule_missing_name {
    // A rule declared without an explicit Meta tag defaults to
    // meta::DefaultMeta. Instantiating RuleMissingName directly
    // surfaces the named error template.
    using AnonRule = rewrite::Rule<
        rewrite::match::Shape<syntax::eml::Ln, rewrite::match::Var<0>>,
        rewrite::action::Return<rewrite::expr::Ref<0>>>;

    using _err = rewrite::errors::RuleMissingName<AnonRule>;
    static_assert(sizeof(_err) == 0,
        "Expected failure — named error trip-test. "
        "See errors::RuleMissingName in the compile trace.");
}

#endif  // AUDIT_NEG_RULE_MISSING_NAME

// ---- DuplicateRuleName -------------------------------------------
#if AUDIT_NEG_DUPLICATE_RULE_NAME

// Construct a theory whose ProgramFor<FakeUnary> contains two rules
// sharing meta::Tag<"dup_tag">. RuleNamedUnique's walker detects the
// collision and emits errors::DuplicateRuleName<RuleA, RuleB>.
#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/match.cuh"
#include "../../src/rewrite/action.cuh"
#include "../../src/rewrite/expr.cuh"
#include "../../src/rewrite/meta.cuh"
#include "../../src/rewrite/program.cuh"

namespace audit_neg_duplicate_rule_name {
    struct FakeUnary {};
}

namespace rewrite {
template <>
struct ArityOf<audit_neg_duplicate_rule_name::FakeUnary> { using type = unary_t; };
template <>
struct KindsAllowed<audit_neg_duplicate_rule_name::FakeUnary> {
    using type = std::tuple<audit_neg_duplicate_rule_name::FakeUnary>;
};
}  // namespace rewrite

namespace audit_neg_duplicate_rule_name {
    // Two rules with identical meta::Tag<"dup_tag"> — the Meta
    // type-identity makes them collide at RuleNamedUnique.
    using RuleA = rewrite::Rule<
        rewrite::match::Shape<FakeUnary, rewrite::match::Var<0>>,
        rewrite::action::Return<rewrite::expr::Ref<0>>,
        rewrite::meta::Tag<"dup_tag">>;
    using RuleB = rewrite::Rule<
        rewrite::match::Shape<FakeUnary, rewrite::match::Var<0>>,
        rewrite::action::Normalize<
            rewrite::expr::Build<FakeUnary, rewrite::expr::Ref<0>>>,
        rewrite::meta::Tag<"dup_tag">>;

    struct BadTheory {
        using Sig = rewrite::Signature<FakeUnary>;
        struct NegationEncoding {};
        template <class Op> struct ProgramFor {
            using type = rewrite::Seq<RuleA, RuleB, rewrite::Terminal<FakeUnary>>;
        };
    };

    using _diag = typename rewrite::RuleNamedUnique<
        BadTheory, BadTheory::Sig>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — two rules share meta::Tag<\"dup_tag\">. "
        "See errors::DuplicateRuleName in the compile trace.");
}

#endif  // AUDIT_NEG_DUPLICATE_RULE_NAME

// ---- AllowListEntryUnused ----------------------------------------
#if AUDIT_NEG_ALLOW_LIST_ENTRY_UNUSED

// Construct a theory plus an allow-list containing a Meta tag no rule
// in ProgramFor<FakeUnary> uses. AllowListMembersExist's walker emits
// errors::AllowListEntryUnused<Meta> for the stale entry.
#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/match.cuh"
#include "../../src/rewrite/action.cuh"
#include "../../src/rewrite/expr.cuh"
#include "../../src/rewrite/meta.cuh"
#include "../../src/rewrite/program.cuh"

namespace audit_neg_allow_list_entry_unused {
    struct FakeUnary {};
}

namespace rewrite {
template <>
struct ArityOf<audit_neg_allow_list_entry_unused::FakeUnary> { using type = unary_t; };
template <>
struct KindsAllowed<audit_neg_allow_list_entry_unused::FakeUnary> {
    using type = std::tuple<audit_neg_allow_list_entry_unused::FakeUnary>;
};
}  // namespace rewrite

namespace audit_neg_allow_list_entry_unused {
    // Theory contains a rule tagged "real_rule". The allow-list below
    // names a different tag "stale_rule" — nothing in the theory uses
    // it, so the walker reports it as unused.
    using RealRule = rewrite::Rule<
        rewrite::match::Shape<FakeUnary, rewrite::match::Var<0>>,
        rewrite::action::Return<rewrite::expr::Ref<0>>,
        rewrite::meta::Tag<"real_rule">>;

    struct BadTheory {
        using Sig = rewrite::Signature<FakeUnary>;
        struct NegationEncoding {};
        template <class Op> struct ProgramFor {
            using type = rewrite::Seq<RealRule, rewrite::Terminal<FakeUnary>>;
        };
    };

    using BadAllowList = std::tuple<rewrite::meta::Tag<"stale_rule">>;

    using _diag = typename rewrite::AllowListMembersExist<
        BadTheory, BadTheory::Sig, BadAllowList>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — allow-list contains a Meta tag no rule "
        "uses. See errors::AllowListEntryUnused in the compile trace.");
}

#endif  // AUDIT_NEG_ALLOW_LIST_ENTRY_UNUSED

// ---- MissingExpectedMeasureClass ---------------------------------
#if AUDIT_NEG_MISSING_EXPECTED_MEASURE_CLASS

// Trip-test for the named error. Constructing a theory whose rule
// classifies to a fresh (unmeasured) classification tag is infeasible
// from this fragment's scope: extending rewrite::classification would
// leak into the rest of the kernel, and the EML theory's classifier
// is closed. Instead, we instantiate the error template directly with
// synthetic Theory/Rule/Classification placeholders — the same
// trip-test pattern used by MissingIdentity / BackendDoesNotSupportShape.
#include "../../src/rewrite/errors.cuh"

namespace audit_neg_missing_expected_measure_class {
    struct FakeTheory {};
    struct FakeRule {};
    struct FakeClassif {};

    using _err = rewrite::errors::MissingExpectedMeasureClass<
        FakeTheory, FakeRule, FakeClassif>;
    static_assert(sizeof(_err) == 0,
        "Expected failure — named error trip-test. "
        "See errors::MissingExpectedMeasureClass in the compile trace.");
}

#endif  // AUDIT_NEG_MISSING_EXPECTED_MEASURE_CLASS

// ---- PlanBuildArityMismatch --------------------------------------
#if AUDIT_NEG_PLAN_BUILD_ARITY_MISMATCH

// Hand-construct a CallTree<Plan> whose Stage's BuildOp is a unary Op
// (syntax::eml::Ln, arity=1) but whose BArgs carries two entries.
// PlanInternBoundByOpArity's walker emits
// errors::PlanBuildArityMismatch<Stage, BuildOp, Expected=1, Actual=2>.
#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/plan.cuh"
#include "../../src/rewrite/shape.cuh"
#include "../../src/syntax/eml/arity.cuh"
#include "../../src/syntax/eml/kinds.cuh"

namespace audit_neg_plan_build_arity_mismatch {
    struct FakeAlg {};

    // BuildOp = Ln (unary), BArgs = {Result, Result} (2 entries) — the
    // arity expected by ArityOf<Ln> is 1, so the walker reports a
    // mismatch.
    using BadStage = rewrite::plan::Stage<
        FakeAlg,
        rewrite::plan::Slot<0>,
        std::tuple<>,
        syntax::eml::Ln,
        rewrite::plan::BuildArgs<rewrite::plan::Result, rewrite::plan::Result>>;

    using BadPlan = rewrite::plan::Seq<
        BadStage,
        rewrite::plan::Tail<FakeAlg, rewrite::plan::Result, std::tuple<>>>;

    using BadShapes = std::tuple<rewrite::shapes::CallTree<BadPlan>>;

    using _diag = typename rewrite::PlanInternBoundByOpArity<BadShapes>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — unary BuildOp Ln paired with 2-entry BArgs. "
        "See errors::PlanBuildArityMismatch in the compile trace.");
}

#endif  // AUDIT_NEG_PLAN_BUILD_ARITY_MISMATCH

// ---- CanonicalInPlanSaved ----------------------------------------
#if AUDIT_NEG_CANONICAL_IN_PLAN_SAVED

// Hand-construct a CallTree<Plan> whose Stage's Saved tuple contains
// a Canonical<Seed> instead of a pure Slot<N>. The Saved grammar
// forbids this (fill_saved only specializes for Slot<N>), so
// PlanSavedCanonicalFreeness emits errors::CanonicalInPlanSaved<Stage>.
#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/plan.cuh"
#include "../../src/rewrite/shape.cuh"
#include "../../src/rewrite/expr.cuh"
#include "../../src/syntax/eml/arity.cuh"
#include "../../src/syntax/eml/kinds.cuh"
#include "../../src/theory/eml/seeds.cuh"

namespace audit_neg_canonical_in_plan_saved {
    struct FakeAlg {};

    // Saved = (Canonical<CanonRatZero>) — not a Slot<N>. The audit
    // catches this; the grammar requires Saved to be slots-only.
    using BadStage = rewrite::plan::Stage<
        FakeAlg,
        rewrite::plan::Slot<0>,
        std::tuple<rewrite::expr::Canonical<theory::eml::CanonRatZero>>,
        syntax::eml::Mul,
        rewrite::plan::BuildArgs<rewrite::plan::SavedRef<0>, rewrite::plan::Result>>;

    using BadPlan = rewrite::plan::Seq<
        BadStage,
        rewrite::plan::Tail<FakeAlg, rewrite::plan::Result, std::tuple<>>>;

    using BadShapes = std::tuple<rewrite::shapes::CallTree<BadPlan>>;

    using _diag = typename rewrite::PlanSavedCanonicalFreeness<BadShapes>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — Canonical<Seed> in a Stage's Saved tuple. "
        "See errors::CanonicalInPlanSaved in the compile trace.");
}

#endif  // AUDIT_NEG_CANONICAL_IN_PLAN_SAVED

// ---- UnsafeUnwrapBuildOpInPlan -----------------------------------
#if AUDIT_NEG_UNSAFE_UNWRAP_BUILDOP_IN_PLAN

// Hand-construct a CallTree<Plan> whose Stage uses syntax::eml::Recip
// as BuildOp. Recip declares has_unwrap_rule<Recip> = true (see
// theory/eml/plan_properties.cuh), so pre-building a Recip node in the
// Stage would trigger the recip_recip unwrap rule. UnwrapRulePlanSafety
// emits errors::UnsafeUnwrapBuildOpInPlan<Stage, Recip>.
#include "../../src/rewrite/audits.cuh"
#include "../../src/rewrite/plan.cuh"
#include "../../src/rewrite/shape.cuh"
#include "../../src/syntax/eml/arity.cuh"
#include "../../src/syntax/eml/kinds.cuh"
// Pull in the theory's has_unwrap_rule<Recip> specialization.
#include "../../src/theory/eml/plan_properties.cuh"

namespace audit_neg_unsafe_unwrap_buildop_in_plan {
    struct FakeAlg {};

    // BuildOp = Recip (unary, has_unwrap_rule=true). A proper plan
    // would use plan::Identity + CarrySaved to thread the raw value.
    using BadStage = rewrite::plan::Stage<
        FakeAlg,
        rewrite::plan::Slot<0>,
        std::tuple<>,
        syntax::eml::Recip,
        rewrite::plan::BuildArgs<rewrite::plan::Result>>;

    using BadPlan = rewrite::plan::Seq<
        BadStage,
        rewrite::plan::Tail<FakeAlg, rewrite::plan::Result, std::tuple<>>>;

    using BadShapes = std::tuple<rewrite::shapes::CallTree<BadPlan>>;

    using _diag = typename rewrite::UnwrapRulePlanSafety<BadShapes>::diagnostic;
    static_assert(std::is_same_v<_diag, void>,
        "Expected failure — Recip BuildOp in a Stage (has_unwrap_rule=true). "
        "See errors::UnsafeUnwrapBuildOpInPlan in the compile trace.");
}

#endif  // AUDIT_NEG_UNSAFE_UNWRAP_BUILDOP_IN_PLAN

// ---- UnsupportedPlanShape (forced via trip-test) -----------------
#if AUDIT_NEG_UNSUPPORTED_PLAN_SHAPE_AT_LOWER

// The existing `unsupported_plan_shape` fragment exercises the error
// path through the canonical_plan primary template. This fragment
// complements it by forcing the error template itself — verifying the
// named template's static_assert is well-formed when instantiated
// directly. Matches the trip-test pattern used by MissingIdentity /
// BackendDoesNotSupportShape.
#include "../../src/rewrite/errors.cuh"

namespace audit_neg_unsupported_plan_shape_at_lower {
    struct FakeBuild {};

    using _err = rewrite::errors::UnsupportedPlanShape<FakeBuild>;
    static_assert(sizeof(_err) == 0,
        "Expected failure — named error trip-test. "
        "See errors::UnsupportedPlanShape in the compile trace.");
}

#endif  // AUDIT_NEG_UNSUPPORTED_PLAN_SHAPE_AT_LOWER

// ---- has_unwrap_rule_plan_safety (recursive_two_right_deep) ------
#if AUDIT_NEG_HAS_UNWRAP_RULE_PLAN_SAFETY

// Feed derive::build_to_plan a binary Build whose right-hand subtree
// is a two-level unary chain (right-deep) whose outer op is
// syntax::eml::Recip. Because Recip declares has_unwrap_rule, the
// static_assert inside supported_shapes.cuh's recursive_two_right_deep
// fires — its message contains the literal "recursive_two_right_deep"
// substring that the runner asserts on.
//
// Build<Mul, Build<Ln, Ref<0>>, Build<Recip, Build<Ln, Ref<1>>>>:
//   - A0 is a unary Build with a flat inner (unary_inner_flat_v=true).
//   - A1 is a unary Build whose inner is itself a unary Build with a
//     flat inner (is_two_level_unary_v=true, unary_inner_flat_v=false).
// Dispatches to recursive_two_right_deep with op2_outer = Recip.
#include "../../src/backend/gpu/eml/supported_shapes.cuh"
#include "../../src/rewrite/expr.cuh"
#include "../../src/syntax/eml/arity.cuh"
#include "../../src/syntax/eml/kinds.cuh"

namespace audit_neg_has_unwrap_rule_plan_safety {
    using SyntheticRightDeepUnwrap = rewrite::expr::Build<
        syntax::eml::Mul,
        rewrite::expr::Build<syntax::eml::Ln, rewrite::expr::Ref<0>>,
        rewrite::expr::Build<syntax::eml::Recip,
            rewrite::expr::Build<syntax::eml::Ln, rewrite::expr::Ref<1>>>>;

    using _plan = typename backend::gpu::eml::derive::build_to_plan<
        SyntheticRightDeepUnwrap>::type;
    static_assert(std::is_same_v<_plan, void>,
        "Expected failure — right-deep plan with Recip as op2_outer "
        "trips the has_unwrap_rule gate inside recursive_two_right_deep. "
        "See the `recursive_two_right_deep:` static_assert message.");
}

#endif  // AUDIT_NEG_HAS_UNWRAP_RULE_PLAN_SAFETY
