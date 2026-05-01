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
            search_kernel_target_vars: [1, 2],
            pilot_kernel_target_vars: [1, 2],
            operator: (Sub (Exp (Arg 0)) (Ln (Arg 1))),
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
            search_kernel_target_vars: [1, 2],
            pilot_kernel_target_vars: [1, 2, 3],
            operator: (Mul
                (Mul (Exp (Arg 0)) (Recip (Exp (Arg 1))))
                (Mul (Ln (Arg 2)) (Recip (Ln (Arg 0))))
            ),
            undef_propagates_left: true,
            profile_k: 13,
        ),
    ];
}
