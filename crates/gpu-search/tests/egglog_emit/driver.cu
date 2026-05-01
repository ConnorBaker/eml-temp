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

#include "generated_egglog_emit_dispatch.cuh"

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: egglog_emit <"
                  << gpu_search_generated::expected_basis_names << ">\n";
        return 2;
    }

    return gpu_search_generated::emit_egglog_rules(std::string_view{argv[1]});
}
