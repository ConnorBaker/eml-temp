#pragma once

// Specializations of `rewrite::ArityOf<Op>`, `rewrite::IsCommutative<Op>`,
// and `rewrite::KindsAllowed<Op>` for the TT basis.

#include "kinds.cuh"
#include "../../rewrite/signature.cuh"

namespace rewrite {

template <> struct ArityOf<syntax::tt::Mul>   { using type = binary_t; };
template <> struct ArityOf<syntax::tt::Sub>   { using type = binary_t; };
template <> struct ArityOf<syntax::tt::Add>   { using type = binary_t; };
template <> struct ArityOf<syntax::tt::Ln>    { using type = unary_t;  };
template <> struct ArityOf<syntax::tt::Exp>   { using type = unary_t;  };
template <> struct ArityOf<syntax::tt::Recip> { using type = unary_t;  };

template <> struct IsCommutative<syntax::tt::Mul> : std::true_type {};
template <> struct IsCommutative<syntax::tt::Add> : std::true_type {};

// KindsAllowed for TT canonical-form Ops. Parallel to EML, with Var2
// added — the TT basis searches over three free variables, so Var2
// participates in every kind position the same way Var0 / Var1 do.
//
// Per-Op narrowing is a future refinement (currently the library
// audits tolerate the broad universe; per-Op narrowing would require
// the auditor to compute the realized child-kind set per Op rather
// than the declared one). For now KindsAllowed names every kind for
// every Op.
template <class Op>
struct KindsAllowed_TT {
    using type = std::tuple<
        syntax::tt::Rat,
        syntax::tt::Var0, syntax::tt::Var1, syntax::tt::Var2,
        syntax::tt::Undef, syntax::tt::NegInf, syntax::tt::PosInf,
        syntax::tt::Mul, syntax::tt::Sub, syntax::tt::Add,
        syntax::tt::Ln,  syntax::tt::Exp, syntax::tt::Recip>;
};

// We can't have two `KindsAllowed<Op>` primary specializations covering
// disjoint Op sets without specializing per Op (the EML version uses a
// catch-all primary). Specialize each TT op individually so EML's
// catch-all primary continues to handle EML ops and TT's specializations
// handle TT ops. Both coexist in the same `rewrite` namespace.

template <> struct KindsAllowed<syntax::tt::Mul>   : KindsAllowed_TT<syntax::tt::Mul> {};
template <> struct KindsAllowed<syntax::tt::Sub>   : KindsAllowed_TT<syntax::tt::Sub> {};
template <> struct KindsAllowed<syntax::tt::Add>   : KindsAllowed_TT<syntax::tt::Add> {};
template <> struct KindsAllowed<syntax::tt::Ln>    : KindsAllowed_TT<syntax::tt::Ln> {};
template <> struct KindsAllowed<syntax::tt::Exp>   : KindsAllowed_TT<syntax::tt::Exp> {};
template <> struct KindsAllowed<syntax::tt::Recip> : KindsAllowed_TT<syntax::tt::Recip> {};

}  // namespace rewrite
