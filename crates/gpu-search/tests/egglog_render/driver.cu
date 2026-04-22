// Host driver for the EgglogRuleRenderer / EgglogFidelityRenderer
// regression (Implementation 1).
//
// Emits to stdout three sections, one preamble plus the rendered
// rules and fidelity JSON per operator. The Rust harness
// (`tests/egglog_render.rs`) greps stdout for expected substrings —
// preamble-level declarations (the `(datatype Expr …)` block,
// rulesets), per-rule textual patterns (`mul_identity → ?v0`,
// `mul_absorber` with `finite-kind` side condition, `sub_ln_ln`'s
// Ln/Mul/Recip nesting), and fidelity tags. Together these prove
// the renderer can actually run end-to-end and produce the shape of
// output the downstream audit consumer expects.

#include <iostream>
#include <string>

#include "../../src/rewrite/interpret_static.cuh"
#include "../../src/rewrite/renderers_egglog.cuh"
#include "../../src/syntax/eml/kinds.cuh"
#include "../../src/theory/eml/seeds.cuh"
#include "../../src/theory/eml/theory.cuh"
// CallTree-shape rules in the theory (sub_ln_ln, add_ln_ln, recip_mul)
// require the backend's canonical_plan specializations; see
// `renderer_witness/driver.cu` for the same include ordering
// constraint.
#include "../../src/backend/gpu/eml/alg.cuh"
#include "../../src/backend/gpu/eml/supported_shapes.cuh"

int main() {
    using theory::eml::EmlTheory;
    using syntax::eml::Add;
    using syntax::eml::Mul;
    using syntax::eml::Sub;
    using syntax::eml::Ln;
    using syntax::eml::Exp;
    using syntax::eml::Recip;

    // Emit the theory preamble once (datatype declarations, analysis
    // relations, rulesets). Kernel-only audits pair this with the
    // per-op rule emissions and feed the concatenation into egglog.
    std::cout << "=== Preamble<EmlTheory> ===\n"
              << rewrite::renderers::egglog_preamble<EmlTheory>()
              << "\n";

    // Rule-renderer per operator. The output is `.egg` text that
    // egglog's parser (via `expr_dag::egglog_runner`) must accept.
    auto rules_mul = rewrite::InterpretForStatic<
        rewrite::renderers::EgglogRuleRenderer,
        EmlTheory,
        EmlTheory::ProgramFor<Mul>::type>::run();
    std::cout << "=== Rules<Mul> ===\n" << rules_mul << "\n";

    auto rules_add = rewrite::InterpretForStatic<
        rewrite::renderers::EgglogRuleRenderer,
        EmlTheory,
        EmlTheory::ProgramFor<Add>::type>::run();
    std::cout << "=== Rules<Add> ===\n" << rules_add << "\n";

    auto rules_sub = rewrite::InterpretForStatic<
        rewrite::renderers::EgglogRuleRenderer,
        EmlTheory,
        EmlTheory::ProgramFor<Sub>::type>::run();
    std::cout << "=== Rules<Sub> ===\n" << rules_sub << "\n";

    auto rules_ln = rewrite::InterpretForStatic<
        rewrite::renderers::EgglogRuleRenderer,
        EmlTheory,
        EmlTheory::ProgramFor<Ln>::type>::run();
    std::cout << "=== Rules<Ln> ===\n" << rules_ln << "\n";

    auto rules_exp = rewrite::InterpretForStatic<
        rewrite::renderers::EgglogRuleRenderer,
        EmlTheory,
        EmlTheory::ProgramFor<Exp>::type>::run();
    std::cout << "=== Rules<Exp> ===\n" << rules_exp << "\n";

    auto rules_recip = rewrite::InterpretForStatic<
        rewrite::renderers::EgglogRuleRenderer,
        EmlTheory,
        EmlTheory::ProgramFor<Recip>::type>::run();
    std::cout << "=== Rules<Recip> ===\n" << rules_recip << "\n";

    // Combined section: preamble + every op's rules concatenated.
    // This is the shape egglog would actually load — test driver
    // uses it as the round-trip check.
    std::cout << "=== Combined<EmlTheory> ===\n";
    std::cout << rewrite::renderers::egglog_preamble<EmlTheory>();
    std::cout << rules_mul;
    std::cout << rules_add;
    std::cout << rules_sub;
    std::cout << rules_ln;
    std::cout << rules_exp;
    std::cout << rules_recip;
    std::cout << "=== End Combined ===\n";

    // Fidelity sidecar: per-rule classification. The Rust consumer
    // loads this (with JSON parsing) to bucket missed merges.
    auto fid_mul = rewrite::InterpretForStatic<
        rewrite::renderers::EgglogFidelityRenderer,
        EmlTheory,
        EmlTheory::ProgramFor<Mul>::type>::run();
    std::cout << "=== Fidelity<Mul> ===\n[" << fid_mul << "]\n";

    auto fid_sub = rewrite::InterpretForStatic<
        rewrite::renderers::EgglogFidelityRenderer,
        EmlTheory,
        EmlTheory::ProgramFor<Sub>::type>::run();
    std::cout << "=== Fidelity<Sub> ===\n[" << fid_sub << "]\n";

    auto fid_recip = rewrite::InterpretForStatic<
        rewrite::renderers::EgglogFidelityRenderer,
        EmlTheory,
        EmlTheory::ProgramFor<Recip>::type>::run();
    std::cout << "=== Fidelity<Recip> ===\n[" << fid_recip << "]\n";

    return 0;
}
