// Host generator for checked-in kernel egglog rule files.
//
// Usage:
//   nvcc ... driver.cu -o egglog_emit
//   ./egglog_emit eml > bases/eml/kernel_rules.egg
//   ./egglog_emit tt > bases/tt/rules.egg
//
// The output is intentionally just the egglog program for the selected
// theory: preamble plus every canonical ProgramFor<Op> rendered through
// EgglogRuleRenderer. Rust tests compare this stdout byte-for-byte against
// the checked-in file so theory edits cannot silently drift from the host
// oracle.

#include <iostream>
#include <string_view>

#include "../../src/rewrite/interpret_static.cuh"
#include "../../src/rewrite/renderers_egglog.cuh"

#include "../../src/theory/eml/theory.cuh"
#include "../../src/theory/tt/theory.cuh"

// CallTree-shape rules require backend plan specializations to be visible.
#include "../../src/backend/gpu/eml/alg.cuh"
#include "../../src/backend/gpu/eml/supported_shapes.cuh"
#include "../../src/backend/gpu/tt/alg.cuh"
#include "../../src/backend/gpu/tt/supported_shapes.cuh"

template <class Theory>
std::string render_rules() {
    std::string out = rewrite::renderers::egglog_preamble<Theory>();
    out += rewrite::render_theory<
        rewrite::renderers::EgglogRuleRenderer,
        Theory,
        typename Theory::Sig>();
    return out;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: egglog_emit <eml|tt>\n";
        return 2;
    }

    const std::string_view basis{argv[1]};
    if (basis == "eml") {
        std::cout << render_rules<theory::eml::EmlTheory>();
        return 0;
    }
    if (basis == "tt") {
        std::cout << render_rules<theory::tt::TtTheory>();
        return 0;
    }

    std::cerr << "unknown basis: " << basis << "\n";
    return 2;
}
