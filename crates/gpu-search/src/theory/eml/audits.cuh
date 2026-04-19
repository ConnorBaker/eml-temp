#pragma once

// theory::eml  — the static_assert audit block binding the theory to the
// backend. The presence of each audit at compile time locks the theory's
// invariants in place.

#include "../../rewrite/audits.cuh"
#include "../../rewrite/interpret_static.cuh"
#include "../../rewrite/plan.cuh"
#include "../../rewrite/renderers.cuh"
#include "../../rewrite/shape.cuh"
#include "../../rewrite/algebra_laws.cuh"
#include "../../backend/gpu/eml/handlers.cuh"
#include "../../rewrite_kernel_config.cuh"
#include "theory.cuh"
#include "compute_properties.cuh"

namespace theory::eml {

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

}  // namespace theory::eml
