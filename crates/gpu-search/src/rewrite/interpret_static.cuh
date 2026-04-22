#pragma once

// rewrite::InterpretForStatic — catamorphism over Program AST that
// delegates to a Renderer trait for the leaf nodes. Per DESIGN lines
// 977-983, this parallels InterpretForRuntime but produces data
// (strings, AST snapshots, measures) instead of Decisions.
//
// The scaffold walks Seq / Scoped / Guarded / Rule / Terminal; leaf
// visits go through the Renderer. Hosts can define custom Renderers:
// DocsRenderer for Markdown, EgglogRenderer for .egg output,
// MeasureRenderer for reduction-measure tables, CostRenderer for
// cost estimates.
//
// The walker is host-side (std::string). GPU device code has no need
// for static interpretation — the runtime catamorphism is in
// interpret_runtime.cuh.

#include <string>
#include <type_traits>

#include "program.cuh"
#include "normalize.cuh"

namespace rewrite {

template <class Renderer, class Theory, class Program>
struct InterpretForStatic;

// Rule: delegate to Renderer::render_rule, which can inspect Match /
// Action / Meta via additional Renderer hooks if needed.
template <class Renderer, class Theory, class M, class A, class Me>
struct InterpretForStatic<Renderer, Theory, Rule<M, A, Me>> {
    static std::string run() {
        return Renderer::template render_rule<Theory, M, A, Me>();
    }
};

// Terminal: render as the operator's terminal constructor.
template <class Renderer, class Theory, class Op>
struct InterpretForStatic<Renderer, Theory, Terminal<Op>> {
    static std::string run() {
        return Renderer::template render_terminal<Op>();
    }
};

// Scoped / Guarded: render the wrapper plus the inner walk.
//
// Sequencing is explicit (statement-at-a-time) so renderers that
// track state across `render_scoped_open` / `render_scoped_close`
// (e.g. EgglogRuleRenderer's thread-local scope stack) observe
// open-before-inner-before-close. An earlier `a + b + c` form
// left argument order unspecified, so a compiler that evaluated
// the trailing `close` call before `open` would corrupt the
// state — a real miscompile surface on g++/clang for calls with
// side effects in the `+` operands.
template <class Renderer, class Theory, class D, class Inner>
struct InterpretForStatic<Renderer, Theory, Scoped<D, Inner>> {
    static std::string run() {
        std::string out = Renderer::template render_scoped_open<D>();
        out += InterpretForStatic<Renderer, Theory, Inner>::run();
        out += Renderer::template render_scoped_close<D>();
        return out;
    }
};

template <class Renderer, class Theory, class G, class Inner>
struct InterpretForStatic<Renderer, Theory, Guarded<G, Inner>> {
    static std::string run() {
        std::string out = Renderer::template render_guarded_open<G>();
        out += InterpretForStatic<Renderer, Theory, Inner>::run();
        out += Renderer::template render_guarded_close<G>();
        return out;
    }
};

// Seq: concatenate renders with Renderer-provided separator.
template <class Renderer, class Theory, class... Rs>
struct InterpretForStatic<Renderer, Theory, Seq<Rs...>> {
    static std::string run() {
        std::string out = Renderer::template render_seq_open<Rs...>();
        bool first = true;
        auto append_one = [&](auto program_tag) {
            using P = typename decltype(program_tag)::type;
            if (!first) out += Renderer::render_seq_sep();
            out += InterpretForStatic<Renderer, Theory, P>::run();
            first = false;
        };
        (append_one(std::type_identity<Rs>{}), ...);
        out += Renderer::template render_seq_close<Rs...>();
        return out;
    }
};

// ---------- Entry point: render a theory op's canonical program ----------

template <class Renderer, class Theory, class Op>
std::string render_op() {
    using Program = CanonicalProgramFor_t<Theory, Op>;
    return Renderer::template render_op_header<Op>()
         + InterpretForStatic<Renderer, Theory, Program>::run()
         + Renderer::template render_op_footer<Op>();
}

// Render every op in a theory's signature.
namespace detail {
template <class Renderer, class Theory, class OpsTuple> struct render_ops;

template <class Renderer, class Theory>
struct render_ops<Renderer, Theory, std::tuple<>> {
    static std::string run() { return {}; }
};
template <class Renderer, class Theory, class Op, class... Rest>
struct render_ops<Renderer, Theory, std::tuple<Op, Rest...>> {
    static std::string run() {
        return render_op<Renderer, Theory, Op>()
             + render_ops<Renderer, Theory, std::tuple<Rest...>>::run();
    }
};
}  // namespace detail

template <class Renderer, class Theory, class Sig>
std::string render_theory() {
    return detail::render_ops<Renderer, Theory, typename Sig::ops>::run();
}

}  // namespace rewrite
