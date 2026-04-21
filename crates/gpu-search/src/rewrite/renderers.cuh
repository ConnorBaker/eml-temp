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
#include <type_traits>

#include "classify.cuh"
#include "program.cuh"
#include "meta.cuh"
#include "normalize.cuh"
#include "audits.cuh"
#include "shape.cuh"
#include "plan.cuh"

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

// ---------- MeasureReport ----------
//
// Renderer that emits each rule's reduction-measure data:
//   op <TypeName>:
//     <rule_name>  class=<MeasureClass> match=<N> action=<M> delta=<±K>
//     ...
//     <terminal>
//
// Consumes `ExpectedMeasureClass_t<Classification>` (from audits.cuh)
// plus the `match_nodes` / `action_nodes` helpers the measure audit
// uses. The output is an auditable companion to `MeasureConsistency`
// — if the audit fails, this renderer shows exactly which rule(s)
// have unexpected node-count deltas.
//
// Available measure classes (see audits.cuh): `StrictDecrease`,
// `PreserveWithSecondary`, `PreserveEncoding`, `Unknown`. A delta of
// exactly 0 under `StrictDecrease` or a positive delta under any
// non-Unknown class surfaces as an inconsistency.

struct MeasureReport {
    template <class Op>
    static std::string render_op_header() {
        return std::string{"op "} + type_name_of<Op>() + ":\n";
    }
    template <class Op>
    static std::string render_op_footer() { return {}; }

    template <class Theory, class M, class A, class Me>
    static std::string render_rule() {
        using classif = ClassifyRule_t<Theory, Rule<M, A, Me>>;
        using expected = rewrite::ExpectedMeasureClass_t<classif>;
        constexpr size_t m_nodes = rewrite::detail::match_nodes<M>::value;
        constexpr size_t a_nodes = rewrite::detail::action_nodes<A>::value;
        // delta = action_nodes - match_nodes; negative means shrinking.
        constexpr long long delta =
            static_cast<long long>(a_nodes) - static_cast<long long>(m_nodes);
        return std::string{"  "} + Me::name
             + "  class=" + measure_class_name<expected>()
             + " match=" + unsigned_to_str(m_nodes)
             + " action=" + unsigned_to_str(a_nodes)
             + " delta=" + signed_to_str(delta) + "\n";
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

    template <class MeasureClass>
    static const char* measure_class_name() {
        if constexpr (std::is_same_v<MeasureClass, rewrite::measure::StrictDecrease>)
            return "StrictDecrease";
        else if constexpr (std::is_same_v<MeasureClass,
                               rewrite::measure::PreserveWithSecondary>)
            return "PreserveWithSecondary";
        else if constexpr (std::is_same_v<MeasureClass,
                               rewrite::measure::PreserveEncoding>)
            return "PreserveEncoding";
        else
            return "Unknown";
    }

    // Minimal host-side uint/int to string without <charconv> / <sstream>
    // to keep the renderer includes tight.
    static std::string unsigned_to_str(size_t v) {
        if (v == 0) return "0";
        char buf[32]; size_t i = 0;
        while (v > 0) { buf[i++] = '0' + (v % 10); v /= 10; }
        std::string out; out.reserve(i);
        while (i > 0) out.push_back(buf[--i]);
        return out;
    }
    static std::string signed_to_str(long long v) {
        if (v >= 0) return std::string{"+"} + unsigned_to_str(static_cast<size_t>(v));
        return std::string{"-"} + unsigned_to_str(static_cast<size_t>(-v));
    }
};

// ---------- CostReport ----------
//
// Renderer that emits a synthetic cost per rule, driven by the
// shape-extraction machinery:
//   * `PureReturn`    → cost 0 (no interning, no CALL).
//   * `ReturnCompute` → cost 1 (one Compute primitive evaluation).
//   * `TailInto<Op>`  → cost 2 (one intern + one tail-redispatch).
//   * `CallTree<Plan>` → cost 2 + (#stages in Plan) (one CALL per
//                        stage + intern per combine + final tail).
// These weights approximate the runtime dispatch cost in units of
// "alg invocations per firing" and are useful for the CPU-side
// planner to prefer flat-shape rules over CallTree rules when both
// apply.
//
// The output is a plain-text table:
//   op <TypeName>:
//     <rule_name>  shape=<ShapeTag> cost=<N>
//     ...

struct CostReport {
    template <class Op>
    static std::string render_op_header() {
        return std::string{"op "} + type_name_of<Op>() + ":\n";
    }
    template <class Op>
    static std::string render_op_footer() { return {}; }

    template <class Theory, class M, class A, class Me>
    static std::string render_rule() {
        // ShapeOf_t consumes Actions directly — InterpretForRuntime uses the
        // same pattern (`using Shape = ShapeOf_t<A>;` in
        // interpret_runtime.cuh). No pre-normalization needed: the Action
        // here comes from `CanonicalProgramFor_t<Theory, Op>`, which
        // `InterpretForStatic` already traverses after NormalizeProgram.
        using shape_tag = rewrite::ShapeOf_t<A>;
        return std::string{"  "} + Me::name
             + "  shape=" + shape_name<shape_tag>()
             + " cost=" + unsigned_to_str(cost_of<shape_tag>())
             + "\n";
    }

    template <class Op>
    static std::string render_terminal() {
        return std::string{"  <terminal> cost=1\n"};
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

    // ---- Cost model per shape tag ----
    //
    // PureReturn: 0 — a `Return<Ref>` or `Return<Canonical>` resolves
    //                 with no intern and no redispatch.
    // ReturnCompute: 1 — one `Compute` primitive evaluation + one intern
    //                    of the returned Rat.
    // TailInto<Op>: 2 — one intern of the built node + one tail
    //                   redispatch through the trampoline.
    // CallTree<Plan>: 2 + (#stages in Plan). Each Stage issues one
    //                 CALL (push frame + alg invocation) plus one
    //                 combine-step intern; the final Tail issues one
    //                 redispatch.
    //
    // Expressed as `if constexpr` chain since C++ forbids explicit
    // specializations of a class template inside a class definition.
    template <class Shape>
    static constexpr size_t cost_of() {
        if constexpr (std::is_same_v<Shape, rewrite::shapes::PureReturn>)
            return 0;
        else if constexpr (is_return_compute_v<Shape>)
            return 1;
        else if constexpr (is_tail_into_v<Shape>)
            return 2;
        else if constexpr (is_call_tree_v<Shape>)
            return 2 + call_tree_stages_v<Shape>;
        else
            return 0;
    }

    // Extract the stage count from a CallTree<Plan>. Nullary primary
    // keeps cost_of<Shape> well-formed for non-CallTree shapes.
    template <class Shape> struct call_tree_stages
        : std::integral_constant<size_t, 0> {};
    template <class Plan>
    struct call_tree_stages<rewrite::shapes::CallTree<Plan>>
        : std::integral_constant<size_t,
            rewrite::plan::detail::stage_count_v<Plan>> {};
    template <class Shape>
    static constexpr size_t call_tree_stages_v = call_tree_stages<Shape>::value;

    template <class Shape> static const char* shape_name() {
        if constexpr (std::is_same_v<Shape, rewrite::shapes::PureReturn>)
            return "PureReturn";
        else if constexpr (is_return_compute_v<Shape>)
            return "ReturnCompute";
        else if constexpr (is_tail_into_v<Shape>)
            return "TailInto";
        else if constexpr (is_call_tree_v<Shape>)
            return "CallTree";
        else
            return "<unknown>";
    }

    // Shape-tag discriminators.
    template <class T> struct is_return_compute : std::false_type {};
    template <class F>
    struct is_return_compute<rewrite::shapes::ReturnCompute<F>> : std::true_type {};
    template <class T>
    static constexpr bool is_return_compute_v = is_return_compute<T>::value;

    template <class T> struct is_tail_into : std::false_type {};
    template <class Op>
    struct is_tail_into<rewrite::shapes::TailInto<Op>> : std::true_type {};
    template <class T>
    static constexpr bool is_tail_into_v = is_tail_into<T>::value;

    template <class T> struct is_call_tree : std::false_type {};
    template <class Plan>
    struct is_call_tree<rewrite::shapes::CallTree<Plan>> : std::true_type {};
    template <class T>
    static constexpr bool is_call_tree_v = is_call_tree<T>::value;

    // Local uint → string; kept independent of MeasureReport so the
    // two renderers are single-header, self-contained consumers of
    // InterpretForStatic.
    static std::string unsigned_to_str(size_t v) {
        if (v == 0) return "0";
        char buf[32]; size_t i = 0;
        while (v > 0) { buf[i++] = '0' + (v % 10); v /= 10; }
        std::string out; out.reserve(i);
        while (i > 0) out.push_back(buf[--i]);
        return out;
    }
};

}  // namespace rewrite::renderers
