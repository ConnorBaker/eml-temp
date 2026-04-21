#pragma once

// rewrite::errors  — named error types surfaced by the library's audits.
// Each error is a template whose class name is searchable in instantiation
// traces and whose template arguments spell out the failing context.

namespace rewrite::errors {

template <class Op, class Rule, class MissingShape>
struct BackendDoesNotSupportShape {
    static_assert(sizeof(MissingShape) == 0,
        "BACKEND COVERAGE ERROR: this backend is missing a Lower "
        "specialization. See Op, Rule, and MissingShape in the trace.");
};

template <class Op, class RuleA, class RuleB>
struct ConflictingRules {
    static_assert(sizeof(RuleA) == 0,
        "RULE CONFLICT ERROR: two rules in the same program have "
        "equivalent normalized matches with overlapping scopes but "
        "different classifications.");
};

template <class Op>
struct MissingProgramFor {
    static_assert(sizeof(Op) == 0,
        "THEORY EXHAUSTIVENESS ERROR: the signature declares this "
        "operator but the theory lacks a ProgramFor<Op> specialization.");
};

template <class Op, class Program>
struct TerminalNotLast {
    static_assert(sizeof(Program) == 0,
        "PROGRAM STRUCTURE ERROR: Terminal<Op> must be the last "
        "element of the outermost Seq, and appear exactly once.");
};

template <class Theory>
struct NegationEncodingInverseLawMissing {
    static_assert(sizeof(Theory) == 0,
        "NEGATION ENCODING ERROR: the theory declares a "
        "NegationEncoding but the InverseOp's ProgramFor lacks an "
        "InverseCancel-classified rule (e.g., Add(x, Sub(0, x)) -> 0). "
        "See DESIGN §Negation encoding §2, criterion (2).");
};

template <class Theory>
struct NegationEncodingDoubleNegationMissing {
    static_assert(sizeof(Theory) == 0,
        "NEGATION ENCODING ERROR: the theory declares a "
        "NegationEncoding but the Form's outer-op ProgramFor lacks the "
        "double-negation rule (e.g., Sub(0, Sub(0, x)) -> x). See "
        "DESIGN §Negation encoding §2, criterion (3).");
};

template <class Theory>
struct NegationEncodingInverseOpMissingProgram {
    static_assert(sizeof(Theory) == 0,
        "NEGATION ENCODING ERROR: the theory declares a "
        "NegationEncoding but the declared InverseOp has no "
        "ProgramFor. See DESIGN §Negation encoding §2, criterion (1).");
};

template <class Rule, class Expected, class Actual>
struct MeasureMismatch {
    static_assert(sizeof(Rule) == 0,
        "MEASURE CONSISTENCY ERROR: classification-implied reduction "
        "measure disagrees with the actual node-count delta.");
};

template <class Theory, class Op, class Side>
struct MissingIdentity {
    static_assert(sizeof(Theory) == 0,
        "COMMUTATIVE MONOID ERROR: identity rule is missing on this "
        "side for this operator.");
};

template <class Theory, class Op>
struct MissingInverseCancel {
    static_assert(sizeof(Theory) == 0,
        "ABELIAN GROUP ERROR: inverse-cancellation rule is missing.");
};

template <class Theory, class Op, class Seed>
struct IdentityAbsorberCollision {
    static_assert(sizeof(Theory) == 0,
        "STRUCTURAL ERROR: the identity seed equals the absorber seed "
        "for this operator.");
};

template <class Outer, class Inner, class Wrap>
struct CircularHomomorphism {
    static_assert(sizeof(Outer) == 0,
        "HOMOMORPHISM CIRCULARITY ERROR: an Inward and an Outward "
        "homomorphism rule both exist for the same (Outer, Inner, Wrap).");
};

template <class Prim, class Property>
struct ComputePrimitiveMalformed {
    static_assert(sizeof(Prim) == 0,
        "COMPUTE PRIMITIVE ERROR: a declared property is structurally "
        "incompatible with the primitive's input_kinds / output_kind. "
        "See Prim and Property in the trace for specifics.");
};

template <class Prim, class TestCase>
struct ComputeTestVectorFailed {
    static_assert(sizeof(Prim) == 0,
        "COMPUTE TEST ERROR: the primitive's `apply` returned a value "
        "that disagrees with the declared property for this test vector. "
        "See Prim and TestCase in the trace for specifics.");
};

template <class Shape>
struct DuplicateSupportedShape {
    static_assert(sizeof(Shape) == 0,
        "SUPPORTED-SHAPES DUPLICATION ERROR: the backend's "
        "SupportedShapes tuple contains two structurally identical "
        "entries. Common cause: a hand-written Plan spec plus a "
        "metaprogram-derived spec that reduced to the same type. "
        "Remove the duplicate to deflate the TreeKont registry.");
};

template <class Theory, class Op, bool DeclaredUnwrap, bool HasSelfInverseRule>
struct UnwrapRuleMismatch {
    static_assert(sizeof(Theory) == 0,
        "UNWRAP RULE CONSISTENCY ERROR: `rewrite::plan::has_unwrap_rule<Op>` "
        "disagrees with the ProgramFor<Op>. The trait must be `true` iff "
        "ProgramFor<Op> contains a rule classified `InversePair<Op, Op>` "
        "(a self-inverse rule like `Op(Op(x)) -> x`). See the DeclaredUnwrap "
        "and HasSelfInverseRule booleans in the trace to identify which "
        "side is wrong: add the specialization, remove it, or fix the rule. "
        "Contract documented in plan.cuh's has_unwrap_rule docstring.");
};

template <class Alg>
struct MissingAlgHandler {
    static_assert(sizeof(Alg) == 0,
        "ALG DISPATCH ERROR: an entry in the backend's Algs tuple has no "
        "`entry_handler_for<Alg>` specialization. Every algorithm tag used "
        "by the plan metaprogram must have a concrete handler (e.g., a "
        "`backend::gpu::eml::AlgEntry<Op>`). Add one, or remove the tag "
        "from Algs.");
};

template <class Build>
struct UnsupportedPlanShape {
    static_assert(sizeof(Build) == 0,
        "PLAN SHAPE ERROR: the theory's `rewrite::canonical_plan<Build>` "
        "primary was instantiated for this action tree — no specialization "
        "covers it. Add a specialization in the theory's supported_shapes "
        "layer delegating to that theory's `derive::build_to_plan` "
        "metaprogram, or extend the metaprogram to cover this Build "
        "shape. See shape.cuh's canonical_plan docstring.");
};

template <class Op, class... Args>
struct InvalidBuildArity {
    static_assert(sizeof(Op) == 0,
        "BUILD ARITY ERROR: a `rewrite::expr::Build<Op, Args...>` node "
        "inside a rule's Action has a child count that disagrees with "
        "`rewrite::ArityOf<Op>`. Typical causes: a unary Op (Ln/Exp/Recip) "
        "built with two args, or a binary Op (Mul/Add/Sub) built with one. "
        "Fix the action tree to match the declared arity.");
};

template <class Stage, size_t Index, size_t SavedSize>
struct PlanSavedRefOutOfBounds {
    static_assert(sizeof(Stage) == 0,
        "PLAN INVARIANT ERROR: a `SavedRef<I>` in a Stage's BArgs or "
        "CarrySaved references an index I >= the Stage's |Saved| size. "
        "The Saved tuple is loaded into the SavedFrame at CALL time, so "
        "SavedRef<I> with I >= |Saved| would read past the frame. Check "
        "the hand-written canonical_plan spec, or derive::build_to_plan's "
        "output for this plan.");
};

template <class Rule>
struct RuleMissingName {
    static_assert(sizeof(Rule) == 0,
        "RULE NAMING ERROR: a rule in a ProgramFor<Op> carries "
        "`meta::DefaultMeta` (Meta::name = \"<anonymous>\"). Every rule "
        "should declare a Tag<\"..\"> with a human-readable name — the "
        "rule-tracing build path emits `printf(\"rule fired: %s\", "
        "Meta::name)` and anonymous firings are unattributable. Add a "
        "meta::Tag<\"some_descriptive_name\"> as the Rule's third "
        "template argument.");
};

template <class Rule>
struct UnclassifiedRule {
    static_assert(sizeof(Rule) == 0,
        "CLASSIFICATION ERROR: a rule in a ProgramFor<Op> classified as "
        "`Rearrangement<Match, Action>` — the generic catch-all for "
        "rules whose (Match, Action) does not match any named structural "
        "category. Options: (1) restructure the rule to fit an existing "
        "classification (Identity / Absorber / InverseCancel / Homomorphism / "
        "etc.); (2) extend `rewrite::detail::structural_classify` with a "
        "probe for this pattern; (3) explicitly allow-list the rule's "
        "meta::Tag in the theory's NoUnclassifiedRules call. See the "
        "Rule template argument in the trace for the specific (match, "
        "action) that fell through.");
};

template <class RuleA, class RuleB>
struct DuplicateRuleName {
    static_assert(sizeof(RuleA) == 0,
        "RULE NAMING ERROR: two rules in the theory share the same "
        "`meta::Tag<\"..\">`. Tag names are the only identity used by "
        "rule-tracing output and the NoUnclassifiedRules allow-list, so "
        "duplicates make those mechanisms ambiguous. Rename one of the "
        "two rules; the conflicting Rule types are named in the trace.");
};

template <class Meta>
struct AllowListEntryUnused {
    static_assert(sizeof(Meta) == 0,
        "ALLOW-LIST DRIFT ERROR: an entry in the NoUnclassifiedRules "
        "allow-list does not match any rule in any ProgramFor<Op>. "
        "Either the rule was renamed/removed and the allow-list is "
        "stale, or the entry was added in error. Remove the entry. "
        "The offending Meta tag is named in the trace.");
};

template <class Theory, class Rule, class Classification>
struct MissingExpectedMeasureClass {
    static_assert(sizeof(Theory) == 0,
        "MEASURE-CLASS COVERAGE ERROR: a rule classifies to a "
        "structural tag (not Rearrangement, not TerminalConstructor) "
        "whose `ExpectedMeasureClass` specialization is the default "
        "`measure::Unknown`. Add an explicit "
        "`ExpectedMeasureClass<Classification>` specialization in "
        "audits.cuh so MeasureConsistency exercises it. The Rule and "
        "Classification are named in the trace.");
};

template <class Stage_, class BuildOp, class ExpectedArityIC, class ActualBArgsIC>
struct PlanBuildArityMismatch {
    // ExpectedArityIC / ActualBArgsIC are std::integral_constant<size_t, N>
    // — the value lives in the type so it shows up in the instantiation
    // trace alongside the Stage and BuildOp.
    static_assert(sizeof(Stage_) == 0,
        "PLAN ARITY ERROR: a Stage's BuildOp expects a different number "
        "of arguments than the BArgs tuple supplies. For non-Identity "
        "BuildOps, |BArgs| must equal `ArityOf<BuildOp>`. Identity "
        "BuildOp accepts exactly one arg (forwarded raw). Check the "
        "Stage's BuildOp / BArgs declaration; the offending Stage and "
        "the (expected, actual) counts are named in the trace.");
};

template <class Stage_>
struct CanonicalInPlanSaved {
    static_assert(sizeof(Stage_) == 0,
        "PLAN GRAMMAR ERROR: a Stage's `Saved` (or `CarrySaved`) tuple "
        "contains a non-Slot element (e.g., `Canonical<Seed>` or a "
        "Build). The Saved/CarrySaved grammar (plan.cuh) requires "
        "`std::tuple<Slot<N>...>` only — flat values populate the "
        "SavedFrame from Bindings via `fill_saved`, which only "
        "specializes for `Slot<N>`. Reshape the Stage so non-Slot "
        "elements appear in `BArgs` (where SavedRef / Canonical / "
        "Result are all valid placeholders) instead.");
};

template <class Stage_, class Op>
struct UnsafeUnwrapBuildOpInPlan {
    static_assert(sizeof(Stage_) == 0,
        "PLAN-NORMALIZATION SAFETY ERROR: a Stage's BuildOp declares "
        "`rewrite::plan::has_unwrap_rule<Op>::value == true`, meaning "
        "pre-building this Op as a fresh node would trigger the "
        "associated InversePair rule and strip a level "
        "(see plan.cuh's has_unwrap_rule docstring). The plan must "
        "use `Identity` BuildOp + `CarrySaved` to forward the inner "
        "value raw, dispatching the outer Op's alg only after the "
        "next stage has consumed the raw value. PlanRecipMul is the "
        "canonical example.");
};

// BasisTraits<Tag> member missing. Surfaced by BasisTraitsComplete's
// diagnostic-typing when the named member is absent from the basis's
// specialization.
template <class Tag, class MemberMarker>
struct BasisTraitsMissingMember {
    static_assert(sizeof(Tag) == 0,
        "BASIS TRAITS ERROR: the BasisTraits<Tag> specialization is "
        "missing a required member. See Tag and MemberMarker in the "
        "trace. Required members: expr, node, state, kinds, algs, "
        "undef_expr(), init_state(state*), witness_leaf_expr(uint8_t).");
};

}  // namespace rewrite::errors
