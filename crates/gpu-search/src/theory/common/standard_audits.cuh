#pragma once

// Common compile-time audit block for standard elementary theories.
//
// The basis-specific audit headers instantiate this template with their
// Theory, Backend, BasisTraits tag, and derived saved-frame size. Keeping the
// assertions here prevents EML and TT from drifting to different trust bases.

#include <cstddef>
#include <string>
#include <tuple>
#include <type_traits>

#include "../../backend/gpu/basis_traits.cuh"
#include "../../rewrite/audits.cuh"
#include "../../rewrite/algebra_laws.cuh"
#include "../../rewrite/interpret_static.cuh"
#include "../../rewrite/plan.cuh"
#include "../../rewrite/renderers.cuh"
#include "../../rewrite/renderers_egglog.cuh"
#include "../../rewrite/shape.cuh"
#include "../../rewrite_kernel_config.cuh"

namespace theory::common::audits {

namespace detail {

namespace cls = rewrite::classification;
namespace met = rewrite::meta;

template <class R> struct unwrap { using type = R; };
template <class D, class Inner>
struct unwrap<rewrite::Scoped<D, Inner>> : unwrap<Inner> {};
template <class R> using unwrap_t = typename unwrap<R>::type;

template <class Theory, class R>
using classify_t = rewrite::ClassifyRule_t<Theory, unwrap_t<R>>;

template <class Theory, class Rule_, class Expected>
inline constexpr bool classifies_as_v =
    std::is_same_v<classify_t<Theory, Rule_>, Expected>;

template <size_t N, class Seq_> struct seq_at;
template <size_t N, class... Rs>
struct seq_at<N, rewrite::Seq<Rs...>> {
    using type = std::tuple_element_t<N, std::tuple<Rs...>>;
};

template <class Theory, size_t N, class Op>
using rule_at_t =
    typename seq_at<N, typename Theory::template ProgramFor<Op>::type>::type;

template <class Theory, class Op>
inline constexpr bool normalize_idempotent_v =
    std::is_same_v<
        rewrite::NormalizeProgram_t<
            rewrite::NormalizeProgram_t<
                typename Theory::template ProgramFor<Op>::type>>,
        rewrite::NormalizeProgram_t<
            typename Theory::template ProgramFor<Op>::type>>;

using StandardRearrangementAllowList = std::tuple<
    met::Tag<"sub_zero_sub_zero_x">,
    met::Tag<"sub_zero_ln">,
    met::Tag<"sub_x_sub_x_y">,
    met::Tag<"sub_sub_xy_sub_xz">,
    met::Tag<"sub_sub_x_y_x">,
    met::Tag<"sub_sub_zero_y_c">>;

}  // namespace detail

template <class Theory, class Backend, class Tag, size_t MaxSavedSlots>
struct StandardAudit {
private:
    using Sig = typename Theory::Sig;
    using SupportedShapes = typename Backend::SupportedShapes;

    using Mul = typename Theory::Mul;
    using Sub = typename Theory::Sub;
    using Add = typename Theory::Add;
    using Ln = typename Theory::Ln;
    using Exp = typename Theory::Exp;
    using Recip = typename Theory::Recip;
    using CanonRatZero = typename Theory::CanonRatZero;
    using CanonRatOne = typename Theory::CanonRatOne;

public:
    static constexpr bool value = true;

    static_assert(backend::gpu::BasisTraitsComplete<Tag>,
                  "BasisTraits specialization is incomplete.");

    static_assert(
        backend::gpu::BasisTraits<Tag>::sort_commutative_before_hylo,
        "Standard commutative rules are authored in canonical child order; "
        "pre-hylo sorting must stay enabled unless mirrored rules are added.");

    static_assert(rewrite::TheoryExhaustiveFor<Sig, Theory>::value,
                  "Every op in Theory::Sig must have a ProgramFor specialization.");
    static_assert(std::is_same_v<
        typename rewrite::TheoryExhaustiveFor<Sig, Theory>::diagnostic,
        void>, "See errors::MissingProgramFor in the compile trace");

    static_assert(rewrite::NoConflictingRules<Theory, Sig>::value,
                  "No two rules may conflict under equivalent normalized match "
                  "and overlapping scope.");
    static_assert(std::is_same_v<
        typename rewrite::NoConflictingRules<Theory, Sig>::diagnostic,
        void>, "See errors::ConflictingRules in the compile trace");

    static_assert(rewrite::NegationEncodingConsistent<Theory>::value,
                  "Negation encoding must have a consistent inverse-law rule.");
    static_assert(std::is_same_v<
        typename rewrite::NegationEncodingConsistent<Theory>::diagnostic,
        void>, "See errors::NegationEncoding* in the compile trace");

    static_assert(rewrite::CommutativeMonoid<Theory, Mul>::value);
    static_assert(std::is_same_v<
        typename rewrite::CommutativeMonoid<Theory, Mul>::diagnostic,
        void>, "See errors::MissingIdentity<_, Mul, _> in the compile trace");
    static_assert(rewrite::CommutativeMonoid<Theory, Add>::value);
    static_assert(std::is_same_v<
        typename rewrite::CommutativeMonoid<Theory, Add>::diagnostic,
        void>, "See errors::MissingIdentity<_, Add, _> in the compile trace");

    static_assert(rewrite::AbelianGroup<Theory, Mul>::value);
    static_assert(std::is_same_v<
        typename rewrite::AbelianGroup<Theory, Mul>::diagnostic,
        void>, "See errors::MissingInverseCancel<_, Mul> in the compile trace");
    static_assert(rewrite::AbelianGroup<Theory, Add>::value);
    static_assert(std::is_same_v<
        typename rewrite::AbelianGroup<Theory, Add>::diagnostic,
        void>, "See errors::MissingInverseCancel<_, Add> in the compile trace");

    static_assert(rewrite::DistinctIdentityAbsorber<Theory, Mul>::value);
    static_assert(std::is_same_v<
        typename rewrite::DistinctIdentityAbsorber<Theory, Mul>::diagnostic,
        void>, "See errors::IdentityAbsorberCollision<_, Mul, _> in the compile trace");

    static_assert(rewrite::UnconditionalCommutativeMonoid<Theory, Mul>::value,
                  "Mul's identity rule must be unconditional.");
    static_assert(rewrite::UnconditionalCommutativeMonoid<Theory, Add>::value,
                  "Add's identity rule must be unconditional.");

    static_assert(detail::classifies_as_v<
        Theory, detail::rule_at_t<Theory, 13, Mul>,
        detail::cls::Identity<Mul, detail::cls::LeftSide, CanonRatOne>>,
        "mul_identity classification drifted");
    static_assert(detail::classifies_as_v<
        Theory, detail::rule_at_t<Theory, 16, Mul>,
        detail::cls::InverseCancel<Mul, Recip, detail::cls::LeftSide, CanonRatOne>>,
        "mul_inverse_cancel classification drifted");
    static_assert(detail::classifies_as_v<
        Theory, detail::rule_at_t<Theory, 5, Add>,
        detail::cls::Identity<Add, detail::cls::LeftSide, CanonRatZero>>,
        "add_identity classification drifted");
    static_assert(detail::classifies_as_v<
        Theory, detail::rule_at_t<Theory, 9, Add>,
        detail::cls::Homomorphism<Add, Mul, Ln, detail::cls::Inward>>,
        "add_ln_ln classification drifted");
    static_assert(detail::classifies_as_v<
        Theory, detail::rule_at_t<Theory, 17, Sub>,
        detail::cls::HomomorphismWithInv<Sub, Mul, Ln, Recip>>,
        "sub_ln_ln classification drifted");
    static_assert(detail::classifies_as_v<
        Theory, detail::rule_at_t<Theory, 12, Sub>,
        detail::cls::NegationCompose<typename Theory::NegationEncoding, Sub>>,
        "sub_x_sub_zero_y classification drifted");
    static_assert(detail::classifies_as_v<
        Theory, detail::rule_at_t<Theory, 0, Recip>,
        detail::cls::InversePair<Recip, Recip>>,
        "recip_recip classification drifted");
    static_assert(detail::classifies_as_v<
        Theory, detail::rule_at_t<Theory, 7, Recip>,
        detail::cls::Distribution<Recip, Mul>>,
        "recip_mul classification drifted");
    static_assert(detail::classifies_as_v<
        Theory, detail::rule_at_t<Theory, 0, Ln>,
        detail::cls::InversePair<Ln, Exp>>,
        "ln_exp classification drifted");
    static_assert(detail::classifies_as_v<
        Theory, detail::rule_at_t<Theory, 0, Exp>,
        detail::cls::InversePair<Exp, Ln>>,
        "exp_ln classification drifted");

    static_assert(rewrite::NoCircularHomomorphisms<Theory>::value);
    static_assert(std::is_same_v<
        typename rewrite::NoCircularHomomorphisms<Theory>::diagnostic,
        void>, "See errors::CircularHomomorphism in the compile trace");

    static_assert(rewrite::BackendCoversTheory_v<Backend, Theory, Sig>,
                  "Backend must cover every shape used by the theory's rules.");
    static_assert(std::is_same_v<
        typename rewrite::BackendCoversTheory<Backend, Theory, Sig>::diagnostic,
        void>, "See errors::BackendDoesNotSupportShape in the compile trace");

    static_assert(rewrite::NoDuplicateShapes_v<SupportedShapes>,
                  "SupportedShapes contains a duplicate shape.");
    static_assert(std::is_same_v<
        typename rewrite::NoDuplicateShapes<SupportedShapes>::diagnostic,
        void>, "See errors::DuplicateSupportedShape in the compile trace");

    static_assert(rewrite::MeasureConsistency<Theory, Sig>::value,
                  "A rule's AST node-count delta contradicts its classification.");
    static_assert(std::is_same_v<
        typename rewrite::MeasureConsistency<Theory, Sig>::diagnostic,
        void>, "See errors::MeasureMismatch in the compile trace");

    static_assert(rewrite::UnwrapRuleConsistent<Theory, Sig>::value,
                  "has_unwrap_rule<Op> must match ProgramFor<Op>.");
    static_assert(std::is_same_v<
        typename rewrite::UnwrapRuleConsistent<Theory, Sig>::diagnostic,
        void>, "See errors::UnwrapRuleMismatch in the compile trace");

    static_assert(rewrite::BuildArityConsistent<Theory, Sig>::value,
                  "Some Build<Op, Args...> has the wrong arity.");
    static_assert(std::is_same_v<
        typename rewrite::BuildArityConsistent<Theory, Sig>::diagnostic,
        void>, "See errors::InvalidBuildArity in the compile trace");

    static_assert(detail::normalize_idempotent_v<Theory, Mul>);
    static_assert(detail::normalize_idempotent_v<Theory, Sub>);
    static_assert(detail::normalize_idempotent_v<Theory, Add>);
    static_assert(detail::normalize_idempotent_v<Theory, Ln>);
    static_assert(detail::normalize_idempotent_v<Theory, Exp>);
    static_assert(detail::normalize_idempotent_v<Theory, Recip>);

    static_assert(rewrite::AllRulesNamed<Theory, Sig>::value);
    static_assert(std::is_same_v<
        typename rewrite::AllRulesNamed<Theory, Sig>::diagnostic,
        void>, "See errors::RuleMissingName in the compile trace");

    static_assert(rewrite::RuleNamedUnique<Theory, Sig>::value);
    static_assert(std::is_same_v<
        typename rewrite::RuleNamedUnique<Theory, Sig>::diagnostic,
        void>, "See errors::DuplicateRuleName in the compile trace");

    static_assert(rewrite::NoUnclassifiedRules<
                      Theory, Sig,
                      detail::StandardRearrangementAllowList>::value,
                  "Every standard rule must classify or appear on the allow-list.");
    static_assert(std::is_same_v<
        typename rewrite::NoUnclassifiedRules<
            Theory, Sig, detail::StandardRearrangementAllowList>::diagnostic,
        void>, "See errors::UnclassifiedRule in the compile trace");

    static_assert(rewrite::AllowListMembersExist<
                      Theory, Sig,
                      detail::StandardRearrangementAllowList>::value,
                  "A standard rearrangement allow-list entry is stale.");
    static_assert(std::is_same_v<
        typename rewrite::AllowListMembersExist<
            Theory, Sig, detail::StandardRearrangementAllowList>::diagnostic,
        void>, "See errors::AllowListEntryUnused in the compile trace");

    static_assert(rewrite::EveryClassificationHasMeasure<Theory, Sig>::value);
    static_assert(std::is_same_v<
        typename rewrite::EveryClassificationHasMeasure<Theory, Sig>::diagnostic,
        void>, "See errors::MissingExpectedMeasureClass in the compile trace");

    static_assert(rewrite::max_plan_stages_v<SupportedShapes>
                  <= static_cast<size_t>(HYLO_STACK_SIZE),
                  "HYLO_STACK_SIZE is smaller than the deepest plan.");
    static_assert(rewrite::max_saved_slots_v<SupportedShapes> == MaxSavedSlots,
                  "kMaxSavedSlots must match max_saved_slots_v<SupportedShapes>.");

    static_assert(rewrite::PlanInvariants_v<SupportedShapes>,
                  "Some Stage has an out-of-bounds SavedRef.");
    static_assert(std::is_same_v<
        typename rewrite::PlanInvariants<SupportedShapes>::diagnostic,
        void>, "See errors::PlanSavedRefOutOfBounds in the compile trace");

    static_assert(rewrite::PlanInternBoundByOpArity_v<SupportedShapes>,
                  "A Stage's BuildOp arity does not match its BArgs count.");
    static_assert(std::is_same_v<
        typename rewrite::PlanInternBoundByOpArity<SupportedShapes>::diagnostic,
        void>, "See errors::PlanBuildArityMismatch in the compile trace");

    static_assert(rewrite::PlanSavedCanonicalFreeness_v<SupportedShapes>,
                  "A Stage's Saved or CarrySaved contains a non-Slot element.");
    static_assert(std::is_same_v<
        typename rewrite::PlanSavedCanonicalFreeness<SupportedShapes>::diagnostic,
        void>, "See errors::CanonicalInPlanSaved in the compile trace");

    static_assert(rewrite::UnwrapRulePlanSafety_v<SupportedShapes>,
                  "A Stage's BuildOp declares has_unwrap_rule.");
    static_assert(std::is_same_v<
        typename rewrite::UnwrapRulePlanSafety<SupportedShapes>::diagnostic,
        void>, "See errors::UnsafeUnwrapBuildOpInPlan in the compile trace");

#ifndef __CUDA_ARCH__
    using StaticDumpProbe =
        rewrite::InterpretForStatic<
            rewrite::renderers::RuleNameDumper,
            Theory,
            typename Theory::template ProgramFor<Mul>::type>;
    static_assert(std::is_same_v<decltype(StaticDumpProbe::run()), std::string>,
                  "RuleNameDumper InterpretForStatic::run must return std::string");

    using StaticClassifyProbe =
        rewrite::InterpretForStatic<
            rewrite::renderers::ClassificationReport,
            Theory,
            typename Theory::template ProgramFor<Mul>::type>;
    static_assert(std::is_same_v<decltype(StaticClassifyProbe::run()), std::string>,
                  "ClassificationReport InterpretForStatic::run must return std::string");

    using StaticMeasureProbe =
        rewrite::InterpretForStatic<
            rewrite::renderers::MeasureReport,
            Theory,
            typename Theory::template ProgramFor<Mul>::type>;
    static_assert(std::is_same_v<decltype(StaticMeasureProbe::run()), std::string>,
                  "MeasureReport InterpretForStatic::run must return std::string");

    using StaticCostProbe =
        rewrite::InterpretForStatic<
            rewrite::renderers::CostReport,
            Theory,
            typename Theory::template ProgramFor<Mul>::type>;
    static_assert(std::is_same_v<decltype(StaticCostProbe::run()), std::string>,
                  "CostReport InterpretForStatic::run must return std::string");

    using StaticEgglogRuleProbe =
        rewrite::InterpretForStatic<
            rewrite::renderers::EgglogRuleRenderer,
            Theory,
            typename Theory::template ProgramFor<Mul>::type>;
    static_assert(std::is_same_v<decltype(StaticEgglogRuleProbe::run()), std::string>,
                  "EgglogRuleRenderer InterpretForStatic::run must return std::string");

    using StaticEgglogFidelityProbe =
        rewrite::InterpretForStatic<
            rewrite::renderers::EgglogFidelityRenderer,
            Theory,
            typename Theory::template ProgramFor<Mul>::type>;
    static_assert(std::is_same_v<decltype(StaticEgglogFidelityProbe::run()), std::string>,
                  "EgglogFidelityRenderer InterpretForStatic::run must return std::string");
#endif
};

}  // namespace theory::common::audits
