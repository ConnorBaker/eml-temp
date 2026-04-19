#pragma once

// rewrite::renderers — concrete Renderer types consumed by
// InterpretForStatic. Each renderer is host-side and produces a
// std::string via template-visited walks of the Program AST.
//
// RuleNameDumper: minimalist renderer that emits one line per Meta
// tag name — useful for smoke tests and verifying the scaffolding
// walks the full AST. Serves as the DESIGN §Part VIII "first
// consumer" demonstration.

#include <string>

#include "classify.cuh"
#include "program.cuh"
#include "meta.cuh"
#include "normalize.cuh"

namespace rewrite::renderers {

struct RuleNameDumper {
    template <class Op>
    static std::string render_op_header() {
        return std::string{"op "} + type_name_of<Op>() + ":\n";
    }
    template <class Op>
    static std::string render_op_footer() { return {}; }

    template <class Theory, class M, class A, class Me>
    static std::string render_rule() {
        return std::string{"  "} + Me::name + "\n";
    }

    template <class Op>
    static std::string render_terminal() {
        return std::string{"  <terminal>\n"};
    }

    template <class D>
    static std::string render_scoped_open() {
        return std::string{"  scoped<"} + type_name_of<D>() + "> {\n";
    }
    template <class D>
    static std::string render_scoped_close() { return "  }\n"; }

    template <class G>
    static std::string render_guarded_open() {
        return std::string{"  guarded<"} + type_name_of<G>() + "> {\n";
    }
    template <class G>
    static std::string render_guarded_close() { return "  }\n"; }

    template <class... Rs>
    static std::string render_seq_open() { return {}; }
    template <class... Rs>
    static std::string render_seq_close() { return {}; }
    static std::string render_seq_sep() { return {}; }

private:
    // Minimal type-name helper: uses __PRETTY_FUNCTION__ to pull a
    // substring. NVCC's __PRETTY_FUNCTION__ differs from clang/gcc's,
    // so this is host-only and intentionally crude.
    template <class T>
    static std::string type_name_of() {
        const char* n = __PRETTY_FUNCTION__;
        return std::string{n};
    }
};

// ---------- ClassificationReport ----------
//
// Second `InterpretForStatic` consumer (DESIGN §977-983 promised
// multiple: docs / egglog / measure-checker). This one formats a
// per-rule classification report —
//   op <TypeName>:
//     <rule_name> -> <classification_tag>
//     ...
//     <terminal>
// — useful for audit diffs and as a proof that the scaffold supports
// more than one shape of walker. Keeping the output plain-text lets
// it double as a stable textual signature of a theory's classification
// surface (regression witness).

struct ClassificationReport {
    template <class Op>
    static std::string render_op_header() {
        return std::string{"op "} + type_name_of<Op>() + ":\n";
    }
    template <class Op>
    static std::string render_op_footer() { return {}; }

    template <class Theory, class M, class A, class Me>
    static std::string render_rule() {
        using classif = ClassifyRule_t<Theory, Rule<M, A, Me>>;
        return std::string{"  "} + Me::name + " -> "
             + type_name_of<classif>() + "\n";
    }

    template <class Op>
    static std::string render_terminal() {
        return std::string{"  <terminal>\n"};
    }

    template <class D>
    static std::string render_scoped_open() {
        return std::string{"  [scoped "} + type_name_of<D>() + "]\n";
    }
    template <class D>
    static std::string render_scoped_close() { return {}; }

    template <class G>
    static std::string render_guarded_open() {
        return std::string{"  [guarded "} + type_name_of<G>() + "]\n";
    }
    template <class G>
    static std::string render_guarded_close() { return {}; }

    template <class... Rs>
    static std::string render_seq_open() { return {}; }
    template <class... Rs>
    static std::string render_seq_close() { return {}; }
    static std::string render_seq_sep() { return {}; }

private:
    template <class T>
    static std::string type_name_of() {
        return std::string{__PRETTY_FUNCTION__};
    }
};

}  // namespace rewrite::renderers
