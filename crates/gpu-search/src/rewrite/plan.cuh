#pragma once

// rewrite::plan  — CPS-transformed plan types and structural resolvers.
//
// A `CallTree<Plan>` action lowering is represented by `plan::Seq<Stages...,
// Tail>` where each stage names the algorithm it calls, the head expr to
// normalize, the saved bindings, and the post-operation to build when the
// continuation fires.

#include <cstddef>
#include <tuple>
#include <type_traits>

#include "expr.cuh"

namespace rewrite::plan {

template <size_t N> struct Slot     {};
template <size_t I> struct SavedRef {};
struct Result {};

template <class... Elems> struct BuildArgs {};

template <class Alg, class HeadExpr, class Saved, class BuildOp, class BArgs>
struct Stage {};

template <class Alg, class HeadExpr, class Saved>
struct Tail {};

template <class... Elems> struct Seq {};

}  // namespace rewrite::plan
