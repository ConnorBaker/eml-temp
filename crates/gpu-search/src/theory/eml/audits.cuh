#pragma once

// theory::eml  — the static_assert audit block binding the theory to the
// backend. The presence of each audit at compile time locks the theory's
// invariants in place.

#include "../../rewrite/audits.cuh"
#include "../../rewrite/interpret_static.cuh"
#include "../../rewrite/renderers.cuh"
#include "../../backend/gpu/eml/handlers.cuh"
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

// Each rule's classification-implied reduction measure must be
// consistent with its (Match, Action) AST node-count delta. Enforces
// StrictDecrease for Identity / Absorber / SelfResult / InverseCancel /
// InversePair / ConstantEval / Propagation. Other classifications
// (Rearrangement, Homomorphism, Terminal) skip.
static_assert(rewrite::MeasureConsistency<EmlTheory, EmlTheory::Sig>::value,
              "A rule's AST node-count delta contradicts its classification's expected reduction measure.");

// InterpretForStatic scaffold check: instantiate the template with the
// library-provided RuleNameDumper renderer for one concrete op, and
// verify the return type is std::string. This doesn't run any code —
// it ensures the scaffold compiles cleanly for this theory. Full
// consumers (docs emitter, egglog generator) are host-only and
// exercise this scaffold at invocation time.
#ifndef __CUDA_ARCH__
using StaticRenderProbe =
    rewrite::InterpretForStatic<
        rewrite::renderers::RuleNameDumper,
        EmlTheory,
        EmlTheory::ProgramFor<syntax::eml::Mul>::type>;
static_assert(std::is_same_v<
                  decltype(StaticRenderProbe::run()),
                  std::string>,
              "InterpretForStatic::run must return std::string");
#endif

}  // namespace theory::eml
