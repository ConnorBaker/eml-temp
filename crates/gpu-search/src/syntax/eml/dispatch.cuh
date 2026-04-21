#pragma once

// syntax::eml  — pull the generic `syntax::visit_expr` into the EML
// namespace. The implementation lives in `syntax/dispatch.cuh`; ADL
// would already route unadorned `visit_expr(e, v)` calls through the
// library (since `e` has type `syntax::BasicExpr<Kinds>`), but the
// `using` declaration keeps qualified `syntax::eml::visit_expr`
// spellings working too.

#include "../dispatch.cuh"
#include "expr.cuh"

namespace syntax::eml {

using syntax::visit_expr;

}  // namespace syntax::eml
