#pragma once

// theory::tt  — static_assert audit block for the TT theory.
//
// Mirror of theory::eml::audits, scoped to audits that don't require a
// GPU backend. Backend-side audits (BackendCoversTheory,
// NoDuplicateShapes, PlanSavedCanonicalFreeness, PlanInternBoundByOpArity,
// UnwrapRulePlanSafety) are deferred — they run against a
// backend's SupportedShapes tuple, which TT doesn't yet have. When a
// TT backend lands, wire those audits in parallel to EML's.

#include "../../rewrite/audits.cuh"
#include "../../rewrite/algebra_laws.cuh"
#include "theory.cuh"

namespace theory::tt {

static_assert(rewrite::TheoryExhaustiveFor<TtTheory::Sig, TtTheory>::value,
              "Every op in TtTheory::Sig must have a ProgramFor specialization.");
static_assert(std::is_same_v<
    typename rewrite::TheoryExhaustiveFor<TtTheory::Sig, TtTheory>::diagnostic,
    void>, "See errors::MissingProgramFor in the compile trace");

static_assert(rewrite::NoConflictingRules<TtTheory, TtTheory::Sig>::value,
              "No two rules in TtTheory may conflict.");
static_assert(std::is_same_v<
    typename rewrite::NoConflictingRules<TtTheory, TtTheory::Sig>::diagnostic,
    void>, "See errors::ConflictingRules in the compile trace");

static_assert(rewrite::NegationEncodingConsistent<TtTheory>::value,
              "Negation encoding must have a consistent inverse-law rule.");
static_assert(std::is_same_v<
    typename rewrite::NegationEncodingConsistent<TtTheory>::diagnostic,
    void>, "See errors::NegationEncoding* in the compile trace");

// Algebraic audits. Sub/Recip/Ln/Exp aren't commutative monoids.
static_assert(rewrite::CommutativeMonoid<TtTheory, Mul>::value);
static_assert(rewrite::CommutativeMonoid<TtTheory, Add>::value);
static_assert(rewrite::AbelianGroup<TtTheory, Mul>::value);
static_assert(rewrite::AbelianGroup<TtTheory, Add>::value);
static_assert(rewrite::DistinctIdentityAbsorber<TtTheory, Mul>::value);
static_assert(rewrite::UnconditionalCommutativeMonoid<TtTheory, Mul>::value);
static_assert(rewrite::UnconditionalCommutativeMonoid<TtTheory, Add>::value);

static_assert(rewrite::NoCircularHomomorphisms<TtTheory>::value);
static_assert(std::is_same_v<
    typename rewrite::NoCircularHomomorphisms<TtTheory>::diagnostic,
    void>, "See errors::CircularHomomorphism in the compile trace");

// Measure audits — every rule's classification-implied measure must be
// consistent with its AST node-count delta.
static_assert(rewrite::MeasureConsistency<TtTheory, TtTheory::Sig>::value,
              "A rule's measure disagrees with its classification.");
static_assert(std::is_same_v<
    typename rewrite::MeasureConsistency<TtTheory, TtTheory::Sig>::diagnostic,
    void>, "See errors::MeasureMismatch in the compile trace");

// Rule-naming hygiene.
static_assert(rewrite::AllRulesNamed<TtTheory, TtTheory::Sig>::value);
static_assert(std::is_same_v<
    typename rewrite::AllRulesNamed<TtTheory, TtTheory::Sig>::diagnostic,
    void>, "See errors::RuleMissingName in the compile trace");

static_assert(rewrite::RuleNamedUnique<TtTheory, TtTheory::Sig>::value);
static_assert(std::is_same_v<
    typename rewrite::RuleNamedUnique<TtTheory, TtTheory::Sig>::diagnostic,
    void>, "See errors::DuplicateRuleName in the compile trace");

// Structural audits — every Build has the right arity for its Op.
static_assert(rewrite::BuildArityConsistent<TtTheory, TtTheory::Sig>::value);

// UnwrapRuleConsistent — `has_unwrap_rule<Recip>` declared in
// plan_properties.cuh must match TtTheory's ProgramFor<Recip>
// containing an `InversePair<Recip, Recip>`-classified rule.
static_assert(rewrite::UnwrapRuleConsistent<TtTheory, TtTheory::Sig>::value);

// Zero-Rearrangement audit with allow-list. TT inherits the same
// nested-Exactly double-negation pattern from EML
// (sub_zero_sub_zero_x), which the current classifier doesn't
// name — required structurally by NegationEncodingConsistent. The
// rule template is imported from `theory::common::standard_rules`,
// so the tag matches EML's unprefixed form.
namespace detail_tt_rearrangement_allow {

namespace met = rewrite::meta;

// Same rationale as EML's list in theory/eml/audits.cuh.
using TtRearrangementAllowList = std::tuple<
    met::Tag<"sub_zero_sub_zero_x">>;

}  // namespace detail_tt_rearrangement_allow

static_assert(rewrite::NoUnclassifiedRules<
                  TtTheory, TtTheory::Sig,
                  detail_tt_rearrangement_allow::TtRearrangementAllowList>::value,
              "Every TT rule must classify to a named tag (or be on "
              "the allow-list).");
static_assert(std::is_same_v<
    typename rewrite::NoUnclassifiedRules<
        TtTheory, TtTheory::Sig,
        detail_tt_rearrangement_allow::TtRearrangementAllowList>::diagnostic,
    void>, "See errors::UnclassifiedRule in the compile trace");

static_assert(rewrite::AllowListMembersExist<
                  TtTheory, TtTheory::Sig,
                  detail_tt_rearrangement_allow::TtRearrangementAllowList>::value,
              "An entry in TtRearrangementAllowList does not match a rule.");
static_assert(std::is_same_v<
    typename rewrite::AllowListMembersExist<
        TtTheory, TtTheory::Sig,
        detail_tt_rearrangement_allow::TtRearrangementAllowList>::diagnostic,
    void>, "See errors::AllowListEntryUnused in the compile trace");

// NormalizeProgram idempotence per op.
namespace detail_tt_idempotent {

template <class Op>
constexpr bool is_idempotent_for_op =
    std::is_same_v<
        rewrite::NormalizeProgram_t<
            rewrite::NormalizeProgram_t<
                typename TtTheory::template ProgramFor<Op>::type>>,
        rewrite::NormalizeProgram_t<
            typename TtTheory::template ProgramFor<Op>::type>>;

}  // namespace detail_tt_idempotent

static_assert(detail_tt_idempotent::is_idempotent_for_op<Mul>);
static_assert(detail_tt_idempotent::is_idempotent_for_op<Sub>);
static_assert(detail_tt_idempotent::is_idempotent_for_op<Add>);
static_assert(detail_tt_idempotent::is_idempotent_for_op<Ln>);
static_assert(detail_tt_idempotent::is_idempotent_for_op<Exp>);
static_assert(detail_tt_idempotent::is_idempotent_for_op<Recip>);

// EveryClassificationHasMeasure — every non-Rearrangement,
// non-Terminal classification TT uses must have a declared
// ExpectedMeasureClass specialization.
static_assert(rewrite::EveryClassificationHasMeasure<
                  TtTheory, TtTheory::Sig>::value);

}  // namespace theory::tt
