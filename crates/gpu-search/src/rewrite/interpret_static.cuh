#pragma once

// rewrite::InterpretForStatic  — API-reserved scaffold for docs / egglog /
// measure-checker interpreters. No consumer at the initial drop; the
// signature is fixed so future interpreters are additive.

namespace rewrite {

template <class Renderer, class Theory, class Op>
struct InterpretForStatic;

}  // namespace rewrite
