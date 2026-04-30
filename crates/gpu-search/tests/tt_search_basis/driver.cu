#include "../../src/tt_search_basis.cuh"

extern "C" __global__ void tt_search_basis_correctness(uint32_t* out) {
    using Basis = TtSearchBasis;
    using Runtime = typename Basis::runtime;
    using State = typename Runtime::state_type;
    using Expr = typename Runtime::expr_type;
    using Leaf = typename Basis::Leaf;
    using Traits = backend::gpu::BasisTraits<typename Basis::tag>;

    State s;
    Expr children[3];
    uint32_t i = 0;

    Runtime::init(&s);
    children[0] = theory::tt::EXPR_VAR0;
    children[1] = theory::tt::EXPR_RAT_ZERO;
    children[2] = theory::tt::EXPR_VAR0;
    out[i++] = (Basis::combine(&s, children) == Runtime::exp(&s, theory::tt::EXPR_VAR0))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    children[0] = theory::tt::EXPR_VAR0;
    children[1] = theory::tt::EXPR_VAR0;
    children[2] = theory::tt::EXPR_VAR0;
    out[i++] = (Basis::combine(&s, children) == theory::tt::EXPR_RAT_ONE)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    children[0] = theory::tt::EXPR_VAR0;
    children[1] = theory::tt::EXPR_RAT_ZERO;
    children[2] = theory::tt::EXPR_RAT_ONE;
    out[i++] = (Basis::combine(&s, children) == theory::tt::EXPR_RAT_ZERO)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    children[0] = theory::tt::EXPR_RAT_ONE;
    children[1] = theory::tt::EXPR_RAT_ZERO;
    children[2] = theory::tt::EXPR_VAR0;
    out[i++] = Runtime::is_undef(Basis::combine(&s, children))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 0) == Runtime::exp(&s, theory::tt::EXPR_VAR0))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 1) == Runtime::ln(&s, theory::tt::EXPR_VAR0))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 2)
                == Runtime::sub(&s, theory::tt::EXPR_RAT_ZERO, theory::tt::EXPR_VAR0))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 3) == Runtime::recip(&s, theory::tt::EXPR_VAR0))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 4)
                == Runtime::sub(&s, theory::tt::EXPR_VAR0, theory::tt::EXPR_VAR1))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 5)
                == Runtime::add(&s, theory::tt::EXPR_VAR0, theory::tt::EXPR_VAR1))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 6)
                == Runtime::mul(&s, theory::tt::EXPR_VAR0, theory::tt::EXPR_VAR1))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 7)
                == Runtime::mul(&s, theory::tt::EXPR_VAR0,
                                Runtime::recip(&s, theory::tt::EXPR_VAR1)))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::build_target(&s, 8)
                == Runtime::mul(&s, theory::tt::EXPR_VAR0, theory::tt::EXPR_VAR0))
               && !Runtime::overflowed(s);

    out[i++] = (Basis::max_target_id() == 8);

    out[i++] = (Basis::template num_leaf_types<TargetVars::Vars1>() == 3
                && Basis::template leaf_at<TargetVars::Vars1>(0) == Leaf::ONE
                && Basis::template leaf_at<TargetVars::Vars1>(1) == Leaf::VAR0
                && Basis::template leaf_at<TargetVars::Vars1>(2) == Leaf::NEGINF);

    Runtime::init(&s);
    out[i++] = (Basis::leaf_expr(&s, Basis::template leaf_at<TargetVars::Vars1>(0))
                    == theory::tt::EXPR_RAT_ONE
                && Basis::leaf_expr(&s, Basis::template leaf_at<TargetVars::Vars1>(1))
                    == theory::tt::EXPR_VAR0
                && Basis::leaf_expr(&s, Basis::template leaf_at<TargetVars::Vars1>(2))
                    == theory::tt::EXPR_NEGINF)
               && !Runtime::overflowed(s);

    out[i++] = (Basis::template num_leaf_types<TargetVars::Vars2>() == 4
                && Basis::template leaf_at<TargetVars::Vars2>(0) == Leaf::ONE
                && Basis::template leaf_at<TargetVars::Vars2>(1) == Leaf::VAR0
                && Basis::template leaf_at<TargetVars::Vars2>(2) == Leaf::VAR1
                && Basis::template leaf_at<TargetVars::Vars2>(3) == Leaf::NEGINF);

    Runtime::init(&s);
    out[i++] = (Basis::leaf_expr(&s, Basis::template leaf_at<TargetVars::Vars2>(0))
                    == theory::tt::EXPR_RAT_ONE
                && Basis::leaf_expr(&s, Basis::template leaf_at<TargetVars::Vars2>(1))
                    == theory::tt::EXPR_VAR0
                && Basis::leaf_expr(&s, Basis::template leaf_at<TargetVars::Vars2>(2))
                    == theory::tt::EXPR_VAR1
                && Basis::leaf_expr(&s, Basis::template leaf_at<TargetVars::Vars2>(3))
                    == theory::tt::EXPR_NEGINF)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Basis::leaf_expr(&s, Basis::template leaf_at<TargetVars::Vars2>(3))
                    == theory::tt::EXPR_NEGINF
                && Traits::witness_leaf_expr(3) == theory::tt::EXPR_VAR2
                && Traits::witness_leaf_expr(4) == theory::tt::EXPR_NEGINF)
               && !Runtime::overflowed(s);

    out[i++] = (Basis::template num_leaf_types<TargetVars::Vars3>() == 5
                && Basis::template leaf_at<TargetVars::Vars3>(0) == Leaf::ONE
                && Basis::template leaf_at<TargetVars::Vars3>(1) == Leaf::VAR0
                && Basis::template leaf_at<TargetVars::Vars3>(2) == Leaf::VAR1
                && Basis::template leaf_at<TargetVars::Vars3>(3) == Leaf::VAR2
                && Basis::template leaf_at<TargetVars::Vars3>(4) == Leaf::NEGINF);

    out[i++] = (Basis::template num_leaf_types<TargetVars::Vars3, LeafPolicy::FullExtendedReal>() == 7
                && Basis::template leaf_at<TargetVars::Vars3, LeafPolicy::FullExtendedReal>(0)
                    == Leaf::NEGINF
                && Basis::template leaf_at<TargetVars::Vars3, LeafPolicy::FullExtendedReal>(1)
                    == Leaf::ZERO
                && Basis::template leaf_at<TargetVars::Vars3, LeafPolicy::FullExtendedReal>(2)
                    == Leaf::ONE
                && Basis::template leaf_at<TargetVars::Vars3, LeafPolicy::FullExtendedReal>(3)
                    == Leaf::POSINF
                && Basis::template leaf_at<TargetVars::Vars3, LeafPolicy::FullExtendedReal>(4)
                    == Leaf::VAR0
                && Basis::template leaf_at<TargetVars::Vars3, LeafPolicy::FullExtendedReal>(5)
                    == Leaf::VAR1
                && Basis::template leaf_at<TargetVars::Vars3, LeafPolicy::FullExtendedReal>(6)
                    == Leaf::VAR2);

    out[i++] = (Basis::template num_leaf_types<TargetVars::Vars1, LeafPolicy::FullExtendedReal>() == 5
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

    out[i++] = (Basis::template num_leaf_types<TargetVars::Vars2, LeafPolicy::FullExtendedReal>() == 6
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

    Runtime::init(&s);
    out[i++] = (Basis::template leaf_expr<LeafPolicy::FullExtendedReal>(
                    &s, Basis::template leaf_at<TargetVars::Vars3, LeafPolicy::FullExtendedReal>(1))
                    == theory::tt::EXPR_RAT_ZERO
                && Basis::template leaf_expr<LeafPolicy::FullExtendedReal>(
                    &s, Basis::template leaf_at<TargetVars::Vars3, LeafPolicy::FullExtendedReal>(3))
                    == theory::tt::EXPR_POSINF)
               && !Runtime::overflowed(s);

    out[i++] = (Traits::witness_leaf_expr(0) == theory::tt::EXPR_RAT_ONE
                && Traits::witness_leaf_expr(1) == theory::tt::EXPR_VAR0
                && Traits::witness_leaf_expr(2) == theory::tt::EXPR_VAR1
                && Traits::witness_leaf_expr(3) == theory::tt::EXPR_VAR2
                && Traits::witness_leaf_expr(4) == theory::tt::EXPR_NEGINF
                && Traits::witness_leaf_expr(5) == theory::tt::EXPR_UNDEF);

    Runtime::init(&s);
    Expr exp_x = Runtime::exp(&s, theory::tt::EXPR_VAR0);
    out[i++] = (Runtime::mul(&s, exp_x, theory::tt::EXPR_RAT_ONE) == exp_x)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    exp_x = Runtime::exp(&s, theory::tt::EXPR_VAR0);
    out[i++] = (Runtime::mul(&s, theory::tt::EXPR_RAT_ONE, exp_x) == exp_x)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    exp_x = Runtime::exp(&s, theory::tt::EXPR_VAR0);
    out[i++] = (Runtime::mul(&s, theory::tt::EXPR_RAT_ZERO, exp_x)
                == theory::tt::EXPR_RAT_ZERO)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    exp_x = Runtime::exp(&s, theory::tt::EXPR_VAR0);
    out[i++] = (Runtime::mul(&s, exp_x, theory::tt::EXPR_RAT_ZERO)
                == theory::tt::EXPR_RAT_ZERO)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Runtime::exp(&s, theory::tt::EXPR_RAT_ZERO)
                == theory::tt::EXPR_RAT_ONE)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    out[i++] = (Runtime::ln(&s, theory::tt::EXPR_RAT_ONE)
                == theory::tt::EXPR_RAT_ZERO)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    Expr ln_x = Runtime::ln(&s, theory::tt::EXPR_VAR0);
    out[i++] = (Runtime::mul(&s, ln_x, Runtime::recip(&s, ln_x))
                == theory::tt::EXPR_RAT_ONE)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    ln_x = Runtime::ln(&s, theory::tt::EXPR_VAR0);
    out[i++] = (Runtime::mul(&s, Runtime::recip(&s, ln_x), ln_x)
                == theory::tt::EXPR_RAT_ONE)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    Expr mul_20 = Runtime::mul(&s, theory::tt::EXPR_VAR2, theory::tt::EXPR_VAR0);
    Expr mul_02 = Runtime::mul(&s, theory::tt::EXPR_VAR0, theory::tt::EXPR_VAR2);
    auto mul_children = backend::gpu::tt::binary_children<syntax::tt::Mul>(
        s, mul_20.as<syntax::tt::Mul>());
    out[i++] = (mul_20.holds<syntax::tt::Mul>()
                && mul_20 == mul_02
                && mul_children.lhs == theory::tt::EXPR_VAR0.idx()
                && mul_children.rhs == theory::tt::EXPR_VAR2.idx())
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    Expr mul_n1 = Runtime::mul(&s, theory::tt::EXPR_NEGINF, theory::tt::EXPR_VAR1);
    Expr mul_1n = Runtime::mul(&s, theory::tt::EXPR_VAR1, theory::tt::EXPR_NEGINF);
    out[i++] = (mul_n1 == mul_1n && mul_n1 == theory::tt::EXPR_NEGINF)
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    Expr mul_v2n = Runtime::mul(&s, theory::tt::EXPR_VAR2, theory::tt::EXPR_NEGINF);
    Expr mul_nv2 = Runtime::mul(&s, theory::tt::EXPR_NEGINF, theory::tt::EXPR_VAR2);
    out[i++] = (mul_v2n == mul_nv2
                && mul_v2n == theory::tt::EXPR_NEGINF
                && syntax::tt::commutative_needs_swap(
                    syntax::tt::disc_v<syntax::tt::Var2>, 7,
                    syntax::tt::disc_v<syntax::tt::NegInf>, 1))
               && !Runtime::overflowed(s);

    Runtime::init(&s);
    Expr add_20 = Runtime::add(&s, theory::tt::EXPR_VAR2, theory::tt::EXPR_VAR0);
    Expr add_02 = Runtime::add(&s, theory::tt::EXPR_VAR0, theory::tt::EXPR_VAR2);
    auto add_children = backend::gpu::tt::binary_children<syntax::tt::Add>(
        s, add_20.as<syntax::tt::Add>());
    out[i++] = (add_20.holds<syntax::tt::Add>()
                && add_20 == add_02
                && add_children.lhs == theory::tt::EXPR_VAR0.idx()
                && add_children.rhs == theory::tt::EXPR_VAR2.idx())
               && !Runtime::overflowed(s);
}
