#pragma once

// theory::eml  — the static_assert audit block binding the theory to the
// backend. The presence of each audit at compile time locks the theory's
// invariants in place.

#include "../../rewrite/audits.cuh"
#include "../../rewrite/interpret_static.cuh"
#include "../../rewrite/plan.cuh"
#include "../../rewrite/renderers.cuh"
#include "../../rewrite/renderers_egglog.cuh"
#include "../../rewrite/shape.cuh"
#include "../../rewrite/algebra_laws.cuh"
#include "../../backend/gpu/eml/handlers.cuh"
#include "../../backend/gpu/eml/traits.cuh"
#include "../../rewrite_kernel_config.cuh"
#include "theory.cuh"
#include "compute_properties.cuh"

namespace theory::eml {

// BasisTraitsComplete audit: EML's specialization of
// `backend::gpu::BasisTraits<eml_tag>` must expose every member the
// generic runtime layer expects. Fires a clean concept-constraint
// error if a member is missing or has the wrong type.
static_assert(backend::gpu::BasisTraitsComplete<backend::gpu::eml::eml_tag>,
              "backend::gpu::BasisTraits<eml_tag> specialization is "
              "incomplete — see backend/gpu/basis_traits.cuh for the "
              "required member list.");

static_assert(
    backend::gpu::BasisTraits<backend::gpu::eml::eml_tag>::sort_commutative_before_hylo,
    "EML commutative rules are authored in canonical child order; pre-hylo "
    "sorting must stay enabled unless every operand-order-sensitive rule "
    "is mirrored.");

// Each audit here is double-asserted: once on `::value` (human-readable
// pass/fail), once on `std::is_same_v<diagnostic, void>` which, on
// failure, surfaces the specific named error type (rewrite::errors::X)
// in NVCC's compile trace per DESIGN Part VIII's grep-friendly
// diagnostics.

static_assert(rewrite::TheoryExhaustiveFor<EmlTheory::Sig, EmlTheory>::value,
              "Every op in EmlTheory::Sig must have a ProgramFor specialization.");
static_assert(std::is_same_v<
    typename rewrite::TheoryExhaustiveFor<EmlTheory::Sig, EmlTheory>::diagnostic,
    void>, "See errors::MissingProgramFor in the compile trace");

static_assert(rewrite::NoConflictingRules<EmlTheory, EmlTheory::Sig>::value,
              "No two rules may conflict under equivalent normalized match + overlapping scope.");
static_assert(std::is_same_v<
    typename rewrite::NoConflictingRules<EmlTheory, EmlTheory::Sig>::diagnostic,
    void>, "See errors::ConflictingRules in the compile trace");

static_assert(rewrite::NegationEncodingConsistent<EmlTheory>::value,
              "Negation encoding must have a consistent inverse-law rule.");
static_assert(std::is_same_v<
    typename rewrite::NegationEncodingConsistent<EmlTheory>::diagnostic,
    void>, "See errors::NegationEncodingInverseLawMissing in the compile trace");

static_assert(rewrite::CommutativeMonoid<EmlTheory, Mul>::value);
static_assert(std::is_same_v<
    typename rewrite::CommutativeMonoid<EmlTheory, Mul>::diagnostic,
    void>, "See errors::MissingIdentity<_, Mul, _> in the compile trace");
static_assert(rewrite::CommutativeMonoid<EmlTheory, Add>::value);
static_assert(std::is_same_v<
    typename rewrite::CommutativeMonoid<EmlTheory, Add>::diagnostic,
    void>, "See errors::MissingIdentity<_, Add, _> in the compile trace");

static_assert(rewrite::AbelianGroup<EmlTheory, Mul>::value);
static_assert(std::is_same_v<
    typename rewrite::AbelianGroup<EmlTheory, Mul>::diagnostic,
    void>, "See errors::MissingInverseCancel<_, Mul> in the compile trace");
static_assert(rewrite::AbelianGroup<EmlTheory, Add>::value);
static_assert(std::is_same_v<
    typename rewrite::AbelianGroup<EmlTheory, Add>::diagnostic,
    void>, "See errors::MissingInverseCancel<_, Add> in the compile trace");

static_assert(rewrite::DistinctIdentityAbsorber<EmlTheory, Mul>::value);
static_assert(std::is_same_v<
    typename rewrite::DistinctIdentityAbsorber<EmlTheory, Mul>::diagnostic,
    void>, "See errors::IdentityAbsorberCollision<_, Mul, _> in the compile trace");

// UnconditionalCommutativeMonoid: stricter than CommutativeMonoid —
// the Identity rule's scope must be AnyDomain (total-domain guarantee).
// EML's mul_identity and add_identity are written outside any Scoped
// wrapper, so both should hold unconditionally.
static_assert(rewrite::UnconditionalCommutativeMonoid<EmlTheory, Mul>::value,
              "Mul's identity rule must be unconditional (AnyDomain scope).");
static_assert(rewrite::UnconditionalCommutativeMonoid<EmlTheory, Add>::value,
              "Add's identity rule must be unconditional (AnyDomain scope).");

// ---------- Per-rule classification pins ----------
//
// Pinning the expected classification per rule turns the classifier
// into a tested contract. Reordering classifier probes or reshaping
// a rule's Action breaks the match here first, which names the
// offending rule in the template trace. Every rule that classifies
// to something structural (non-Rearrangement) is listed; rules
// classified as Rearrangement are omitted (they participate in no
// algebraic-role audit).

namespace detail_classify_pins {

namespace cls = rewrite::classification;
namespace eml_syn = syntax::eml;

// Walk into Scoped<D, Inner> — pins target the inner rule regardless
// of scoping.
template <class R> struct unwrap { using type = R; };
template <class D, class Inner>
struct unwrap<rewrite::Scoped<D, Inner>> : unwrap<Inner> {};
template <class R> using unwrap_t = typename unwrap<R>::type;

template <class R>
using classify = rewrite::ClassifyRule_t<EmlTheory, unwrap_t<R>>;

template <class Rule_, class Expected>
constexpr bool classifies_as_v = std::is_same_v<classify<Rule_>, Expected>;

}  // namespace detail_classify_pins

// Shorthand: extract the Nth rule from ProgramFor<Op>::type (Seq).
// The UndefPropagation rule is always index 0 in each binary op.
namespace detail_pin_select {
template <size_t N, class Seq_> struct seq_at;
template <size_t N, class... Rs>
struct seq_at<N, rewrite::Seq<Rs...>> {
    using type = std::tuple_element_t<N, std::tuple<Rs...>>;
};
template <size_t N, class P>
using rule_at_t = typename seq_at<N, typename EmlTheory::template ProgramFor<P>::type>::type;
}  // namespace detail_pin_select

namespace cpin = detail_classify_pins;
namespace psel = detail_pin_select;

// Mul: mul_identity (index 13) classifies as Identity<Mul, LeftSide, CanonRatOne>.
static_assert(cpin::classifies_as_v<psel::rule_at_t<13, Mul>,
    cpin::cls::Identity<Mul, cpin::cls::LeftSide, CanonRatOne>>,
    "mul_identity classification drifted");

// Mul: mul_inverse_cancel classifies as InverseCancel<Mul, Recip, LeftSide, CanonRatOne>.
static_assert(cpin::classifies_as_v<psel::rule_at_t<16, Mul>,
    cpin::cls::InverseCancel<Mul, syntax::eml::Recip, cpin::cls::LeftSide, CanonRatOne>>,
    "mul_inverse_cancel classification drifted");

// Add: add_identity (index 5) classifies as Identity<Add, LeftSide, CanonRatZero>.
static_assert(cpin::classifies_as_v<psel::rule_at_t<5, Add>,
    cpin::cls::Identity<Add, cpin::cls::LeftSide, CanonRatZero>>,
    "add_identity classification drifted");

// Add: add_ln_ln (last body rule, index 9) classifies as
// Homomorphism<Add, Mul, Ln, Inward>.
static_assert(cpin::classifies_as_v<psel::rule_at_t<9, Add>,
    cpin::cls::Homomorphism<Add, syntax::eml::Mul, syntax::eml::Ln, cpin::cls::Inward>>,
    "add_ln_ln classification drifted");

// Sub: sub_ln_ln (last body rule) classifies as
// HomomorphismWithInv<Sub, Mul, Ln, Recip>.
static_assert(cpin::classifies_as_v<psel::rule_at_t<17, Sub>,
    cpin::cls::HomomorphismWithInv<Sub, syntax::eml::Mul, syntax::eml::Ln, syntax::eml::Recip>>,
    "sub_ln_ln classification drifted");

// Sub: sub_x_sub_zero_y classifies as NegationCompose<NegEnc, Sub>.
static_assert(cpin::classifies_as_v<psel::rule_at_t<12, Sub>,
    cpin::cls::NegationCompose<typename EmlTheory::NegationEncoding, Sub>>,
    "sub_x_sub_zero_y classification drifted");

// Recip: recip_recip classifies as InversePair<Recip, Recip>.
static_assert(cpin::classifies_as_v<psel::rule_at_t<0, syntax::eml::Recip>,
    cpin::cls::InversePair<syntax::eml::Recip, syntax::eml::Recip>>,
    "recip_recip classification drifted");

// Recip: recip_mul (index 7) classifies as Distribution<Recip, Mul>.
static_assert(cpin::classifies_as_v<psel::rule_at_t<7, syntax::eml::Recip>,
    cpin::cls::Distribution<syntax::eml::Recip, syntax::eml::Mul>>,
    "recip_mul classification drifted");

// Ln: ln_exp classifies as InversePair<Ln, Exp>.
static_assert(cpin::classifies_as_v<psel::rule_at_t<0, syntax::eml::Ln>,
    cpin::cls::InversePair<syntax::eml::Ln, syntax::eml::Exp>>,
    "ln_exp classification drifted");

// Exp: exp_ln classifies as InversePair<Exp, Ln>.
static_assert(cpin::classifies_as_v<psel::rule_at_t<0, syntax::eml::Exp>,
    cpin::cls::InversePair<syntax::eml::Exp, syntax::eml::Ln>>,
    "exp_ln classification drifted");

static_assert(rewrite::NoCircularHomomorphisms<EmlTheory>::value);
static_assert(std::is_same_v<
    typename rewrite::NoCircularHomomorphisms<EmlTheory>::diagnostic,
    void>, "See errors::CircularHomomorphism in the compile trace");

static_assert(rewrite::BackendCoversTheory_v<
                  backend::gpu::eml::EmlBackend, EmlTheory, EmlTheory::Sig>,
              "Backend must cover every shape used by the theory's rules.");
static_assert(std::is_same_v<
    typename rewrite::BackendCoversTheory<
        backend::gpu::eml::EmlBackend, EmlTheory, EmlTheory::Sig>::diagnostic,
    void>, "See errors::BackendDoesNotSupportShape in the compile trace");

// SupportedShapes must not contain structural duplicates. Catches
// accidental hand-spec + metaprogram collisions that would bloat the
// TreeKont registry.
static_assert(rewrite::NoDuplicateShapes_v<
                  backend::gpu::eml::EmlBackend::SupportedShapes>,
              "SupportedShapes contains a duplicate shape.");
static_assert(std::is_same_v<
    typename rewrite::NoDuplicateShapes<
        backend::gpu::eml::EmlBackend::SupportedShapes>::diagnostic,
    void>, "See errors::DuplicateSupportedShape in the compile trace");

// Each rule's classification-implied reduction measure must be
// consistent with its (Match, Action) AST node-count delta. Enforces
// StrictDecrease for Identity / Absorber / SelfResult / InverseCancel /
// InversePair / ConstantEval / Propagation. Other classifications
// (Rearrangement, Homomorphism, Terminal) skip.
static_assert(rewrite::MeasureConsistency<EmlTheory, EmlTheory::Sig>::value,
              "A rule's AST node-count delta contradicts its classification's expected reduction measure.");
static_assert(std::is_same_v<
    typename rewrite::MeasureConsistency<EmlTheory, EmlTheory::Sig>::diagnostic,
    void>, "See errors::MeasureMismatch in the compile trace");

// InterpretForStatic scaffold check: instantiate the template with
// two separate Renderer consumers to prove the abstraction supports
// more than one shape of walker. Doesn't run any code — ensures the
// scaffold compiles cleanly for this theory.
#ifndef __CUDA_ARCH__
using StaticDumpProbe =
    rewrite::InterpretForStatic<
        rewrite::renderers::RuleNameDumper,
        EmlTheory,
        EmlTheory::ProgramFor<syntax::eml::Mul>::type>;
static_assert(std::is_same_v<
                  decltype(StaticDumpProbe::run()),
                  std::string>,
              "RuleNameDumper InterpretForStatic::run must return std::string");

using StaticClassifyProbe =
    rewrite::InterpretForStatic<
        rewrite::renderers::ClassificationReport,
        EmlTheory,
        EmlTheory::ProgramFor<syntax::eml::Mul>::type>;
static_assert(std::is_same_v<
                  decltype(StaticClassifyProbe::run()),
                  std::string>,
              "ClassificationReport InterpretForStatic::run must return std::string");

// Measure + cost renderers (DESIGN Part VII "Future interpreters").
// These instantiate the scaffold on the Mul program and prove that
// the scaffold hosts the MeasureReport / CostReport renderers —
// each renderer is a `InterpretForStatic` consumer that folds over
// the canonical program without requiring runtime state.
using StaticMeasureProbe =
    rewrite::InterpretForStatic<
        rewrite::renderers::MeasureReport,
        EmlTheory,
        EmlTheory::ProgramFor<syntax::eml::Mul>::type>;
static_assert(std::is_same_v<
                  decltype(StaticMeasureProbe::run()),
                  std::string>,
              "MeasureReport InterpretForStatic::run must return std::string");

using StaticCostProbe =
    rewrite::InterpretForStatic<
        rewrite::renderers::CostReport,
        EmlTheory,
        EmlTheory::ProgramFor<syntax::eml::Mul>::type>;
static_assert(std::is_same_v<
                  decltype(StaticCostProbe::run()),
                  std::string>,
              "CostReport InterpretForStatic::run must return std::string");

// Egglog renderer probes (Implementation 1): the rule and fidelity
// renderers are `InterpretForStatic` consumers that emit `.egg` text
// and fidelity JSON respectively. These probes only prove they
// compile for this theory — the actual `.egg` artifact is emitted by
// a standalone host binary outside the kernel build.
using StaticEgglogRuleProbe =
    rewrite::InterpretForStatic<
        rewrite::renderers::EgglogRuleRenderer,
        EmlTheory,
        EmlTheory::ProgramFor<syntax::eml::Mul>::type>;
static_assert(std::is_same_v<
                  decltype(StaticEgglogRuleProbe::run()),
                  std::string>,
              "EgglogRuleRenderer InterpretForStatic::run must return std::string");

using StaticEgglogFidelityProbe =
    rewrite::InterpretForStatic<
        rewrite::renderers::EgglogFidelityRenderer,
        EmlTheory,
        EmlTheory::ProgramFor<syntax::eml::Mul>::type>;
static_assert(std::is_same_v<
                  decltype(StaticEgglogFidelityProbe::run()),
                  std::string>,
              "EgglogFidelityRenderer InterpretForStatic::run must return std::string");
#endif

// Plan-stack audit: HYLO_STACK_SIZE must accommodate the deepest plan
// in SupportedShapes. Uses the library-level aggregator from plan.cuh.
static_assert(rewrite::max_plan_stages_v<
                  backend::gpu::eml::EmlBackend::SupportedShapes>
              <= static_cast<size_t>(HYLO_STACK_SIZE),
              "HYLO_STACK_SIZE is smaller than the deepest plan's Stage count. "
              "Either widen HYLO_STACK_SIZE in rewrite_kernel_config.cuh or "
              "trim the Plan.");

// Saved-frame size consistency (DESIGN §1700-1718). `kMaxSavedSlots`
// is now DERIVED from the library aggregator in rewrite_logic.cuh; this
// static_assert is a self-check against the public accessor on
// EmlBackend. If the aggregator's output and the constant disagree,
// one of them is stale — likely a copy/paste regression.
static_assert(rewrite::max_saved_slots_v<
                  backend::gpu::eml::EmlBackend::SupportedShapes>
              == backend::gpu::eml::kMaxSavedSlots,
              "kMaxSavedSlots and max_saved_slots_v<SupportedShapes> "
              "must be in sync — they're derived from the same input.");

// UnwrapRuleConsistent: the `has_unwrap_rule<Op>` customization point
// in plan_properties.cuh must agree with each ProgramFor<Op>. For EML,
// only Recip declares the trait (recip_recip → InversePair<Recip, Recip>).
// Mul/Add/Sub/Ln/Exp don't, and none of their programs contain a
// self-inverse-pair. The audit catches drift if a rule is added/removed
// without updating the trait (or vice versa).
static_assert(rewrite::UnwrapRuleConsistent<EmlTheory, EmlTheory::Sig>::value,
              "has_unwrap_rule<Op> must match whether ProgramFor<Op> "
              "contains a rule classified InversePair<Op, Op>.");
static_assert(std::is_same_v<
    typename rewrite::UnwrapRuleConsistent<EmlTheory, EmlTheory::Sig>::diagnostic,
    void>, "See errors::UnwrapRuleMismatch in the compile trace");

// BuildArityConsistent: every `expr::Build<Op, Args...>` in every rule
// action must have `sizeof...(Args)` equal to `ArityOf<Op>`. Catches
// action-tree typos the existing `expr::Build` 1-or-2-arg static_assert
// doesn't (e.g., a unary Op applied with two args).
static_assert(rewrite::BuildArityConsistent<EmlTheory, EmlTheory::Sig>::value,
              "Some Build<Op, Args...> in a rule action has the wrong "
              "number of args for its Op's declared arity.");
static_assert(std::is_same_v<
    typename rewrite::BuildArityConsistent<EmlTheory, EmlTheory::Sig>::diagnostic,
    void>, "See errors::InvalidBuildArity in the compile trace");

// NormalizeProgram idempotence: applying normalization twice must
// yield the same type as applying it once. Catches regressions where
// a refactor introduces non-idempotent transformations (e.g., an
// off-by-one in Scoped flattening that leaves a dangling wrapper
// which would then get flattened on a second pass). DESIGN Part VIII
// §2597-2599 treats Scoped as a functor — associativity follows
// directly from Intersect being associative, but idempotence is the
// load-bearing property callers actually depend on.
namespace detail_normalize_idempotent {

template <class Op>
constexpr bool is_idempotent_for_op =
    std::is_same_v<
        rewrite::NormalizeProgram_t<
            rewrite::NormalizeProgram_t<
                typename EmlTheory::template ProgramFor<Op>::type>>,
        rewrite::NormalizeProgram_t<
            typename EmlTheory::template ProgramFor<Op>::type>>;

}  // namespace detail_normalize_idempotent

static_assert(detail_normalize_idempotent::is_idempotent_for_op<Mul>,
              "NormalizeProgram is not idempotent for Mul.");
static_assert(detail_normalize_idempotent::is_idempotent_for_op<Sub>,
              "NormalizeProgram is not idempotent for Sub.");
static_assert(detail_normalize_idempotent::is_idempotent_for_op<Add>,
              "NormalizeProgram is not idempotent for Add.");
static_assert(detail_normalize_idempotent::is_idempotent_for_op<syntax::eml::Ln>,
              "NormalizeProgram is not idempotent for Ln.");
static_assert(detail_normalize_idempotent::is_idempotent_for_op<syntax::eml::Exp>,
              "NormalizeProgram is not idempotent for Exp.");
static_assert(detail_normalize_idempotent::is_idempotent_for_op<syntax::eml::Recip>,
              "NormalizeProgram is not idempotent for Recip.");

// PlanInvariants: every SavedRef<I> in every CallTree<Plan>'s Stage
// BArgs/CarrySaved must have I < |Stage::saved|. Catches off-by-one
// bugs in hand-written canonical_plan specs or derive::build_to_plan
// output without requiring a runtime check.
static_assert(rewrite::PlanInvariants_v<
                  backend::gpu::eml::EmlBackend::SupportedShapes>,
              "Some Stage in a canonical_plan has a SavedRef<I> with "
              "I >= |Saved|.");
static_assert(std::is_same_v<
    typename rewrite::PlanInvariants<
        backend::gpu::eml::EmlBackend::SupportedShapes>::diagnostic,
    void>, "See errors::PlanSavedRefOutOfBounds in the compile trace");

// AllRulesNamed: every rule carries a descriptive meta::Tag<"..">
// rather than defaulting to meta::DefaultMeta (which prints
// "<anonymous>" in rule-tracing output). Catches rules that forget to
// declare a Meta in a refactor.
static_assert(rewrite::AllRulesNamed<EmlTheory, EmlTheory::Sig>::value,
              "Some rule in EmlTheory left Meta as DefaultMeta "
              "(meta::Tag<\"..\"> is required).");
static_assert(std::is_same_v<
    typename rewrite::AllRulesNamed<EmlTheory, EmlTheory::Sig>::diagnostic,
    void>, "See errors::RuleMissingName in the compile trace");

// ---------- NoUnclassifiedRules (zero-Rearrangement proof) ----------
//
// DESIGN Part VIII: every rule in EmlTheory should classify to a named
// structural tag (Identity / Absorber / Homomorphism / BinaryPropagation /
// etc.) rather than the generic Rearrangement catch-all. Rules that
// cannot currently fit any named classification are explicitly listed
// in `EmlRearrangementAllowList` below — each entry is paired with a
// comment noting why classification is non-trivial for that rule.
//
// Shrinking this list is the zero-Rearrangement milestone. Each
// removal requires either (a) extending `rewrite::detail::structural_classify`
// with a probe for the rule's pattern, or (b) reshaping the rule into
// an existing classification form.

namespace detail_rearrangement_allow {

namespace met = rewrite::meta;

// Rules whose (Match, Action) structure is genuinely outside the
// library's current classification vocabulary. Each tag below refers
// to a rule in theory.cuh; the comment explains what makes the rule
// structurally exotic.
using EmlRearrangementAllowList = std::tuple<
    // Sub(0, Sub(0, x)) -> x — nested Sub with Exactly-constrained
    // outer AND inner position. The classifier has patterns for
    // Shape<Op, Exactly, Var> (Absorber / Propagation) but not for
    // Shape<Op, Exactly, Shape<Op, Exactly, Var>>. Would need a
    // "nested-shape identity" classifier to promote from Rearrangement.
    met::Tag<"sub_zero_sub_zero_x">,
    // Sub(0, Ln(x)) -> Ln(Recip(x)) — Exactly × Shape<Ln, Var> with
    // Normalize action. Part of the HomomorphismWithInv family
    // structurally but with one operand fixed to 0 rather than a Var.
    met::Tag<"sub_zero_ln">,
    // Sub(x, Sub(x, y)) -> y — non-linear binding (Var<0> appears
    // twice in the match). The classifier's SelfResult probe only
    // handles the flat `Op(Var<0>, Var<0>)` case, not the nested
    // form with mixed Var<0> / Var<1>.
    met::Tag<"sub_x_sub_x_y">,
    // Sub(Sub(x, y), Sub(x, z)) -> Sub(z, y) — deeply nested
    // non-linear binding. Exotic enough that a structural
    // classification is not obviously valuable.
    met::Tag<"sub_sub_xy_sub_xz">,
    // Sub(Sub(x, y), x) -> Sub(0, y) — nested non-linear. Similar
    // shape family as sub_sub_xy_sub_xz; same rationale.
    met::Tag<"sub_sub_x_y_x">,
    // Sub(Sub(0, y), c) -> Sub(0, Add(y, c)) — nested encoding
    // interaction; combines the negation encoding with an Add step.
    // Could potentially be classified as a NegationInteraction
    // variant if the classifier grew a "nested-encoding" probe.
    met::Tag<"sub_sub_zero_y_c">>;

}  // namespace detail_rearrangement_allow

static_assert(rewrite::NoUnclassifiedRules<
                  EmlTheory, EmlTheory::Sig,
                  detail_rearrangement_allow::EmlRearrangementAllowList>::value,
              "Some rule in EmlTheory classifies as Rearrangement but "
              "isn't on the allow-list. Either extend the classifier, "
              "reshape the rule, or add the rule's meta::Tag to the "
              "allow list above with a comment explaining why.");
static_assert(std::is_same_v<
    typename rewrite::NoUnclassifiedRules<
        EmlTheory, EmlTheory::Sig,
        detail_rearrangement_allow::EmlRearrangementAllowList>::diagnostic,
    void>, "See errors::UnclassifiedRule in the compile trace");

// ---------- New audits (review pass) ----------
//
// RuleNamedUnique — every rule's meta::Tag must be unique across the
// theory. Closes the cross-op tag collision that NoUnclassifiedRules's
// allow-list inherits.
static_assert(rewrite::RuleNamedUnique<EmlTheory, EmlTheory::Sig>::value,
              "Two rules in EmlTheory share a meta::Tag. Tag names "
              "must be unique across the theory.");
static_assert(std::is_same_v<
    typename rewrite::RuleNamedUnique<EmlTheory, EmlTheory::Sig>::diagnostic,
    void>, "See errors::DuplicateRuleName in the compile trace");

// AllowListMembersExist — every entry in the EmlRearrangementAllowList
// must correspond to an actual rule. Catches stale entries left
// behind after a rule rename / removal.
static_assert(rewrite::AllowListMembersExist<
                  EmlTheory, EmlTheory::Sig,
                  detail_rearrangement_allow::EmlRearrangementAllowList>::value,
              "An entry in EmlRearrangementAllowList does not match "
              "any rule's meta::Tag. Remove the stale entry.");
static_assert(std::is_same_v<
    typename rewrite::AllowListMembersExist<
        EmlTheory, EmlTheory::Sig,
        detail_rearrangement_allow::EmlRearrangementAllowList>::diagnostic,
    void>, "See errors::AllowListEntryUnused in the compile trace");

// EveryClassificationHasMeasure — for every rule whose classification
// is not Rearrangement / TerminalConstructor, there must be an
// `ExpectedMeasureClass` specialization that returns a concrete
// measure tag (not the default `Unknown`). Catches the case where a
// new classification tag is added but its measure semantics aren't
// declared, leaving MeasureConsistency to silently skip the rule.
static_assert(rewrite::EveryClassificationHasMeasure<
                  EmlTheory, EmlTheory::Sig>::value,
              "A rule's classification has no ExpectedMeasureClass "
              "specialization. Add one in audits.cuh.");
static_assert(std::is_same_v<
    typename rewrite::EveryClassificationHasMeasure<
        EmlTheory, EmlTheory::Sig>::diagnostic,
    void>, "See errors::MissingExpectedMeasureClass in the compile trace");

// PlanInternBoundByOpArity — every Stage's BuildOp BArgs count
// equals the BuildOp's arity (or 1 for Identity). Catches plan
// authoring errors where a unary Op is built with two BArgs etc.
static_assert(rewrite::PlanInternBoundByOpArity_v<
                  backend::gpu::eml::EmlBackend::SupportedShapes>,
              "A Stage's BuildOp arity does not match its BArgs count.");
static_assert(std::is_same_v<
    typename rewrite::PlanInternBoundByOpArity<
        backend::gpu::eml::EmlBackend::SupportedShapes>::diagnostic,
    void>, "See errors::PlanBuildArityMismatch in the compile trace");

// PlanSavedCanonicalFreeness — Saved/CarrySaved tuples must contain
// only Slot<N> placeholders. Catches the latent issue where a
// Canonical<Seed> placed in Saved would silently miscompile via
// fill_saved (which only specializes for Slot).
static_assert(rewrite::PlanSavedCanonicalFreeness_v<
                  backend::gpu::eml::EmlBackend::SupportedShapes>,
              "A Stage's Saved or CarrySaved contains a non-Slot element.");
static_assert(std::is_same_v<
    typename rewrite::PlanSavedCanonicalFreeness<
        backend::gpu::eml::EmlBackend::SupportedShapes>::diagnostic,
    void>, "See errors::CanonicalInPlanSaved in the compile trace");

// UnwrapRulePlanSafety — no Stage's BuildOp may declare
// has_unwrap_rule; pre-built nodes for unwrap-eligible ops trigger
// the InversePair rule on the next stage's dispatch. PlanRecipMul's
// Identity + CarrySaved trick is the workaround.
static_assert(rewrite::UnwrapRulePlanSafety_v<
                  backend::gpu::eml::EmlBackend::SupportedShapes>,
              "A Stage's BuildOp declares has_unwrap_rule; use "
              "Identity + CarrySaved instead.");
static_assert(std::is_same_v<
    typename rewrite::UnwrapRulePlanSafety<
        backend::gpu::eml::EmlBackend::SupportedShapes>::diagnostic,
    void>, "See errors::UnsafeUnwrapBuildOpInPlan in the compile trace");

}  // namespace theory::eml
