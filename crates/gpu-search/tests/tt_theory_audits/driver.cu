// Verifies that the TT (ternary-T basis) theory's full audit block
// compiles. Every `static_assert` in `theory/tt/audits.cuh` must pass
// for this TU to produce PTX.
//
// This is the TT counterpart of EML's audit block (which gets compiled
// as part of the kernel build). TT still has no kernel TU, so this
// driver forces compilation of the TT theory + backend-shape audits in
// isolation.

#include "../../src/theory/tt/audits.cuh"

// Forces a minimal __global__ so nvcc produces PTX output even though
// nothing in TT today generates device code.
extern "C" __global__ void tt_audits_smoke() {}
