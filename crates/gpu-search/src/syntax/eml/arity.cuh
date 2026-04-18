#pragma once

// Specializations of `rewrite::ArityOf<Op>` and `rewrite::KindsAllowed<Op>`
// for the EML basis.

#include "kinds.cuh"
#include "../../rewrite/signature.cuh"

namespace rewrite {

template <> struct ArityOf<syntax::eml::Mul>   { using type = binary_t; };
template <> struct ArityOf<syntax::eml::Sub>   { using type = binary_t; };
template <> struct ArityOf<syntax::eml::Add>   { using type = binary_t; };
template <> struct ArityOf<syntax::eml::Ln>    { using type = unary_t;  };
template <> struct ArityOf<syntax::eml::Exp>   { using type = unary_t;  };
template <> struct ArityOf<syntax::eml::Recip> { using type = unary_t;  };

// Every operator can take a child of every EML kind. Per-op narrowing is a
// future refinement; the library audits tolerate the broad universe.
template <class Op>
struct KindsAllowed {
    using type = std::tuple<
        syntax::eml::Rat, syntax::eml::Var0, syntax::eml::Var1,
        syntax::eml::Undef, syntax::eml::NegInf, syntax::eml::PosInf,
        syntax::eml::Mul, syntax::eml::Sub, syntax::eml::Add,
        syntax::eml::Ln,  syntax::eml::Exp, syntax::eml::Recip>;
};

}  // namespace rewrite
