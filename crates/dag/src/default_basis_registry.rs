basis_registry! {
    expected: "eml | tt";
    entries: [
        (
            Eml,
            0,
            name: "eml",
            sexp_tag: "EML",
            arity: 2,
            max_vars: 2,
            c_template: "eml({0}, {1})",
            c_header: "#pragma once\n#include <math.h>\n\nstatic inline double eml(double a, double b) {\n  return exp(a) - log(b);\n}\n",
            egglog_constructor_args: " Expr Expr",
            default_basis_ops: ["EML"],
            default_basis_leaves: ["One", "NegInf"],
            search_kernel_target_vars: [1, 2],
            pilot_kernel_target_vars: [1, 2],
            operator: BasisExpr::Sub(&BasisExpr::Exp(&BasisExpr::Arg(0)), &BasisExpr::Ln(&BasisExpr::Arg(1))),
            undef_propagates_left: true,
            profile_k: 17,
        ),
        (
            Tt,
            1,
            name: "tt",
            sexp_tag: "T",
            arity: 3,
            max_vars: 3,
            c_template: "tt({0}, {1}, {2})",
            c_header: "#pragma once\n#include <math.h>\n\nstatic inline double tt(double a, double b, double c) {\n  return exp(a) * log(c) / (log(a) * exp(b));\n}\n",
            egglog_constructor_args: " Expr Expr Expr",
            default_basis_ops: ["T"],
            default_basis_leaves: ["One", "NegInf"],
            search_kernel_target_vars: [1, 2],
            pilot_kernel_target_vars: [1, 2, 3],
            operator: BasisExpr::Mul(
                &BasisExpr::Mul(
                    &BasisExpr::Exp(&BasisExpr::Arg(0)),
                    &BasisExpr::Recip(&BasisExpr::Exp(&BasisExpr::Arg(1))),
                ),
                &BasisExpr::Mul(
                    &BasisExpr::Ln(&BasisExpr::Arg(2)),
                    &BasisExpr::Recip(&BasisExpr::Ln(&BasisExpr::Arg(0))),
                ),
            ),
            undef_propagates_left: true,
            profile_k: 13,
        ),
    ];
}
