// Verifies that the TT (ternary-T basis) theory's full audit block
// compiles. Every `static_assert` in `theory/tt/audits.cuh` must pass
// for this TU to produce PTX.
//
// This is the standalone counterpart to the audit block compiled by
// TT's search kernel TU. It keeps the TT theory + backend-shape audits
// directly testable without compiling the full search kernel.

#include "../../src/theory/tt/audits.cuh"

// Forces a minimal __global__ so nvcc produces PTX output.
extern "C" __global__ void tt_audits_smoke() {}
