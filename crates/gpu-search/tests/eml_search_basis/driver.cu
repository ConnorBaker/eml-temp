#include "../../src/eml_search_basis.cuh"

extern "C" __global__ void eml_search_basis_correctness(uint32_t* out) {
    using Basis = EmlSearchBasis;
    using Runtime = typename Basis::runtime;
    using State = typename Runtime::state_type;
    using Expr = typename Runtime::expr_type;
    using Leaf = typename Basis::Leaf;
    using Traits = backend::gpu::BasisTraits<typename Basis::tag>;

    State s;
    uint32_t i = 0;

    out[i++] = (Basis::template num_leaf_types<TargetVars::Vars1>() == 3
                && Basis::template leaf_at<TargetVars::Vars1>(0) == Leaf::ONE
                && Basis::template leaf_at<TargetVars::Vars1>(1) == Leaf::VAR0
                && Basis::template leaf_at<TargetVars::Vars1>(2) == Leaf::NEGINF);

    Runtime::init(&s);
    out[i++] = (Basis::leaf_expr(&s, Basis::template leaf_at<TargetVars::Vars1>(0))
                    == theory::eml::EXPR_RAT_ONE
                && Basis::leaf_expr(&s, Basis::template leaf_at<TargetVars::Vars1>(1))
                    == theory::eml::EXPR_VAR0
                && Basis::leaf_expr(&s, Basis::template leaf_at<TargetVars::Vars1>(2))
                    == theory::eml::EXPR_NEGINF)
               && !Runtime::overflowed(s);

    out[i++] = (Basis::template num_leaf_types<TargetVars::Vars2>() == 4
                && Basis::template leaf_at<TargetVars::Vars2>(0) == Leaf::ONE
                && Basis::template leaf_at<TargetVars::Vars2>(1) == Leaf::VAR0
                && Basis::template leaf_at<TargetVars::Vars2>(2) == Leaf::VAR1
                && Basis::template leaf_at<TargetVars::Vars2>(3) == Leaf::NEGINF);

    out[i++] = (Traits::witness_leaf_expr(0) == theory::eml::EXPR_RAT_ONE
                && Traits::witness_leaf_expr(1) == theory::eml::EXPR_VAR0
                && Traits::witness_leaf_expr(2) == theory::eml::EXPR_VAR1
                && Traits::witness_leaf_expr(3) == theory::eml::EXPR_NEGINF
                && Traits::witness_leaf_expr(4) == theory::eml::EXPR_UNDEF);

    out[i++] = (Basis::template num_leaf_types<TargetVars::Vars2, LeafPolicy::FullExtendedReal>()
                    == 6
                && Basis::template leaf_at<TargetVars::Vars2, LeafPolicy::FullExtendedReal>(0)
                    == Leaf::NEGINF
                && Basis::template leaf_at<TargetVars::Vars2, LeafPolicy::FullExtendedReal>(1)
                    == Leaf::ZERO
                && Basis::template leaf_at<TargetVars::Vars2, LeafPolicy::FullExtendedReal>(2)
                    == Leaf::ONE
                && Basis::template leaf_at<TargetVars::Vars2, LeafPolicy::FullExtendedReal>(3)
                    == Leaf::POSINF
                && Basis::template leaf_at<TargetVars::Vars2, LeafPolicy::FullExtendedReal>(4)
                    == Leaf::VAR0
                && Basis::template leaf_at<TargetVars::Vars2, LeafPolicy::FullExtendedReal>(5)
                    == Leaf::VAR1);

    out[i++] = (Basis::template num_leaf_types<TargetVars::Vars1, LeafPolicy::FullExtendedReal>()
                    == 5
                && Basis::template leaf_at<TargetVars::Vars1, LeafPolicy::FullExtendedReal>(0)
                    == Leaf::NEGINF
                && Basis::template leaf_at<TargetVars::Vars1, LeafPolicy::FullExtendedReal>(1)
                    == Leaf::ZERO
                && Basis::template leaf_at<TargetVars::Vars1, LeafPolicy::FullExtendedReal>(2)
                    == Leaf::ONE
                && Basis::template leaf_at<TargetVars::Vars1, LeafPolicy::FullExtendedReal>(3)
                    == Leaf::POSINF
                && Basis::template leaf_at<TargetVars::Vars1, LeafPolicy::FullExtendedReal>(4)
                    == Leaf::VAR0);

    Runtime::init(&s);
    out[i++] = (Basis::template leaf_expr<LeafPolicy::FullExtendedReal>(
                    &s, Basis::template leaf_at<TargetVars::Vars2, LeafPolicy::FullExtendedReal>(1))
                    == theory::eml::EXPR_RAT_ZERO
                && Basis::template leaf_expr<LeafPolicy::FullExtendedReal>(
                    &s, Basis::template leaf_at<TargetVars::Vars2, LeafPolicy::FullExtendedReal>(3))
                    == theory::eml::EXPR_POSINF)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 0) == Runtime::exp(&s, theory::eml::EXPR_VAR0))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 1) == Runtime::ln(&s, theory::eml::EXPR_VAR0))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 2)
                == Runtime::sub(&s, theory::eml::EXPR_RAT_ZERO, theory::eml::EXPR_VAR0))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 3) == Runtime::recip(&s, theory::eml::EXPR_VAR0))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 4)
                == Runtime::sub(&s, theory::eml::EXPR_VAR0, theory::eml::EXPR_VAR1))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 5)
                == Runtime::add(&s, theory::eml::EXPR_VAR0, theory::eml::EXPR_VAR1))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 6)
                == Runtime::mul(&s, theory::eml::EXPR_VAR0, theory::eml::EXPR_VAR1))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 7)
                == Runtime::mul(&s, theory::eml::EXPR_VAR0,
                                Runtime::recip(&s, theory::eml::EXPR_VAR1)))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 8)
                == Runtime::mul(&s, theory::eml::EXPR_VAR0, theory::eml::EXPR_VAR0))
               && !Runtime::overflowed(s);

    out[i++] = (Basis::max_target_id() == 8);

    Runtime::init(&s);
    out[i++] = (Runtime::mul(&s, theory::eml::EXPR_VAR0, theory::eml::EXPR_RAT_ONE)
                == theory::eml::EXPR_VAR0)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Runtime::mul(&s, theory::eml::EXPR_RAT_ONE, theory::eml::EXPR_VAR0)
                == theory::eml::EXPR_VAR0)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Runtime::mul(&s, theory::eml::EXPR_VAR0, theory::eml::EXPR_RAT_ZERO)
                == theory::eml::EXPR_RAT_ZERO)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Runtime::mul(&s, theory::eml::EXPR_RAT_ZERO, theory::eml::EXPR_VAR0)
                == theory::eml::EXPR_RAT_ZERO)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Runtime::add(&s, theory::eml::EXPR_VAR0, theory::eml::EXPR_RAT_ZERO)
                == theory::eml::EXPR_VAR0)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Runtime::add(&s, theory::eml::EXPR_RAT_ZERO, theory::eml::EXPR_VAR0)
                == theory::eml::EXPR_VAR0)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Runtime::mul(&s, theory::eml::EXPR_VAR0, theory::eml::EXPR_NEGINF)
                == theory::eml::EXPR_NEGINF)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    Expr exp_x = Runtime::exp(&s, theory::eml::EXPR_VAR0);
    out[i++] = (Runtime::add(&s, exp_x, theory::eml::EXPR_RAT_ZERO) == exp_x)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    Expr ln_x = Runtime::ln(&s, theory::eml::EXPR_VAR0);
    out[i++] = (Runtime::mul(&s, Runtime::recip(&s, ln_x), ln_x)
                == theory::eml::EXPR_RAT_ONE)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    Expr mul_10 = Runtime::mul(&s, theory::eml::EXPR_VAR1, theory::eml::EXPR_VAR0);
    Expr mul_01 = Runtime::mul(&s, theory::eml::EXPR_VAR0, theory::eml::EXPR_VAR1);
    auto mul_children = backend::gpu::eml::binary_children<syntax::eml::Mul>(
        s, mul_10.as<syntax::eml::Mul>());
    out[i++] = (mul_10.holds<syntax::eml::Mul>()
                && mul_10 == mul_01
                && mul_children.lhs == theory::eml::EXPR_VAR0.idx()
                && mul_children.rhs == theory::eml::EXPR_VAR1.idx())
               && !Runtime::overflowed(s);
}
