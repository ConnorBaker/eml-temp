// Host driver for the MeasureReport / CostReport renderer regression.
//
// The Rust test (`renderer_witness::renderer_output_contains_expected`)
// invokes `nvcc` on this file to produce a host executable, runs it,
// and greps stdout for known-good substrings. The point is to exercise
// the two renderers at runtime — the production audits in
// `theory/common/standard_audits.cuh` already static_asserts the scaffold instantiates
// to `std::string`, but they never call `::run()`. Without this driver,
// a regression that made `render_rule` emit an empty string or garbled
// format would silently compile.
//
// Intentionally a single translation unit: the renderers are pure host
// code, and EML theory instantiation is header-only, so no link step
// beyond `nvcc driver.cu` is needed.

#include <iostream>
#include <string>

#include "../../src/rewrite/interpret_static.cuh"
#include "../../src/rewrite/renderers.cuh"
#include "../../src/syntax/eml/kinds.cuh"
#include "../../src/theory/eml/seeds.cuh"
#include "../../src/theory/eml/theory.cuh"
// CostReport consumes `ShapeOf_t<Action>`, which resolves CallTree
// plans via the per-theory `rewrite::canonical_plan<Raw*>`
// specializations declared in `supported_shapes.cuh`. Without this
// include, ShapeOf_t falls through to `canonical_plan`'s primary
// template and trips `errors::UnsupportedPlanShape<Build>` for every
// Normalize-action rule in the theory.
//
// supported_shapes.cuh transitively pulls in `backend/gpu/konts.cuh`,
// whose `TreeKont::handle` references `backend::gpu::eml::alg_index_v`.
// Even though that use is inside a template, C++ two-phase lookup
// requires the *namespace* `backend::gpu::eml` to exist at parse time.
// alg.cuh opens the namespace and defines `alg_index_v`, so it must
// precede any inclusion of konts.cuh. `handlers.cuh` imposes the same
// ordering (alg.cuh before supported_shapes.cuh).
#include "../../src/backend/gpu/eml/alg.cuh"
#include "../../src/backend/gpu/eml/supported_shapes.cuh"

int main() {
    using theory::eml::EmlTheory;
    using syntax::eml::Add;
    using syntax::eml::Mul;
    using syntax::eml::Sub;

    // MeasureReport on Mul: exercises StrictDecrease classifications
    // (mul_identity, mul_inverse_cancel) plus the full Seq walk.
    auto m_mul = rewrite::InterpretForStatic<
        rewrite::renderers::MeasureReport,
        EmlTheory,
        EmlTheory::ProgramFor<Mul>::type>::run();
    std::cout << "=== MeasureReport<Mul> ===\n" << m_mul << "\n";

    // MeasureReport on Add: adds Homomorphism coverage (add_ln_ln ->
    // PreserveWithSecondary), which Mul's program does not exercise.
    auto m_add = rewrite::InterpretForStatic<
        rewrite::renderers::MeasureReport,
        EmlTheory,
        EmlTheory::ProgramFor<Add>::type>::run();
    std::cout << "=== MeasureReport<Add> ===\n" << m_add << "\n";

    // CostReport on Mul: PureReturn coverage (mul_identity /
    // mul_inverse_cancel both emit `cost=0`).
    auto c_mul = rewrite::InterpretForStatic<
        rewrite::renderers::CostReport,
        EmlTheory,
        EmlTheory::ProgramFor<Mul>::type>::run();
    std::cout << "=== CostReport<Mul> ===\n" << c_mul << "\n";

    // CostReport on Sub: covers CallTree shape (sub_ln_ln's nested
    // Build emits `shape=CallTree`).
    auto c_sub = rewrite::InterpretForStatic<
        rewrite::renderers::CostReport,
        EmlTheory,
        EmlTheory::ProgramFor<Sub>::type>::run();
    std::cout << "=== CostReport<Sub> ===\n" << c_sub << "\n";

    return 0;
}
