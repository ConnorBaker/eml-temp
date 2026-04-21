#pragma once

// syntax::tt  — handle-type aliases into the library's generic
// `syntax::BasicExpr<Kinds>` / `BasicId<Kinds, K>` / `Node<Kinds>`
// templates (defined in `syntax/expr.cuh`). The Kinds tuple lives
// one level up in `syntax/tt/kinds.cuh`.

#include "../expr.cuh"
#include "kinds.cuh"

namespace syntax::tt {

using Expr = syntax::BasicExpr<Kinds>;

template <Kind K>
using Id = syntax::BasicId<Kinds, K>;

using Node = syntax::Node<Kinds>;

}  // namespace syntax::tt
