#pragma once

// theory::eml  — the static_assert audit block binding the theory to the
// backend. The presence of each audit at compile time locks the theory's
// invariants in place.

#include "../../rewrite/audits.cuh"
#include "../../backend/gpu/eml/handlers.cuh"
#include "theory.cuh"
#include "compute_properties.cuh"

namespace theory::eml {

static_assert(rewrite::TheoryExhaustiveFor<EmlTheory::Sig, EmlTheory>::value,
              "Every op in EmlTheory::Sig must have a ProgramFor specialization.");
static_assert(rewrite::NoConflictingRules<EmlTheory, EmlTheory::Sig>::value,
              "No two rules may conflict under equivalent normalized match + overlapping scope.");
static_assert(rewrite::NegationEncodingConsistent<EmlTheory>::value,
              "Negation encoding must have a consistent inverse-law rule.");

static_assert(rewrite::CommutativeMonoid<EmlTheory, Mul>::value);
static_assert(rewrite::CommutativeMonoid<EmlTheory, Add>::value);
static_assert(rewrite::AbelianGroup<EmlTheory, Mul>::value);
static_assert(rewrite::AbelianGroup<EmlTheory, Add>::value);
static_assert(rewrite::DistinctIdentityAbsorber<EmlTheory, Mul>::value);
static_assert(rewrite::NoCircularHomomorphisms<EmlTheory>::value);

static_assert(rewrite::BackendCoversTheory_v<
                  backend::gpu::eml::EmlBackend, EmlTheory, EmlTheory::Sig>,
              "Backend must cover every shape used by the theory's rules.");

// Each rule's classification-implied reduction measure must be
// consistent with its (Match, Action) AST node-count delta. Enforces
// StrictDecrease for Identity / Absorber / SelfResult / InverseCancel /
// InversePair / ConstantEval / Propagation. Other classifications
// (Rearrangement, Homomorphism, Terminal) skip.
static_assert(rewrite::MeasureConsistency<EmlTheory, EmlTheory::Sig>::value,
              "A rule's AST node-count delta contradicts its classification's expected reduction measure.");

}  // namespace theory::eml
