#pragma once

// syntax::tt  — pull the generic `syntax::visit_expr` into the TT
// namespace. The implementation lives in `syntax/dispatch.cuh`; ADL
// already routes unadorned `visit_expr(e, v)` calls through the
// library (since `e` has type `syntax::BasicExpr<Kinds>`), but the
// `using` declaration keeps qualified `syntax::tt::visit_expr`
// spellings working too.

#include "../dispatch.cuh"
#include "expr.cuh"

namespace syntax::tt {

using syntax::visit_expr;

}  // namespace syntax::tt
