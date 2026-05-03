# Function Expressibility Hypergraph

Updated: 2026-05-02.

## Scope

This note classifies the functions in `survey/cost_models.json` by exact
finite expressibility over the complex numbers. "Exact" means a finite term
using field operations, complex constants, composition, and whichever primitive
functions are present in the basis. The right abstraction is a directed
hypergraph, not an ordinary graph: some expressions require a set of primitives,
for example `{Exp, Log} -> Pow` and `{Log, Sqrt} -> Arcsin`.

All branch-sensitive identities below are branch-local. In complex analysis,
`Log`, inverse trig functions, and roots are multivalued or branch-dependent;
DLMF explicitly treats inverse trig principal values by cuts in the complex
plane and compares them with the principal logarithm
([DLMF 4.23(ii)](https://dlmf.nist.gov/4.23.ii)).

## Cost-Model Operators

The canonical model entries currently include:

```text
Add, Arccos, Arccosh, Arcsin, Arcsinh, Arctan, Arctanh, Atan2,
Cbrt, Copysign, Cos, Cosh, Div, E, Erf, Erfc, Exp, Exp2, Expm1,
Fabs, Fma, Fmax, Fmin, Lift, Ln, Log, Log1p, Log2, Mul, Neg,
NegInf, Num, One, PI, PosInf, Pow, Rat, Recip, Remainder, Sin,
Sinh, Sqrt, Sub, Tan, Tanh, Undef, Var, Zero
```

`ceil`, `floor`, `round`, `trunc`, `rint`, `nearbyint`, `fmod`, `fdim`,
`hypot`, `rsqrt`, `sincos`, `log10`, `tgamma`, and `lgamma` are measured by
the survey but are not canonical cost-model entries today.

## Field Core

These add no mathematical expressivity beyond the ambient field language:

```text
Add, Sub, Mul, Div, Recip, Neg, Fma, Var, Num, Rat, Zero, One,
E, PI, Lift
```

`Fma(a,b,c) = a*b + c`, so `Fma` is hardware-significant but redundant in
the exact-function hypergraph. The field core can express rational functions.
Adding algebraic root operations extends this to algebraic functions; an
algebraic function is one satisfying a polynomial relation in the independent
and dependent variables
([Encyclopedia of Mathematics, "Algebraic function"](https://encyclopediaofmath.org/wiki/Algebraic_function)).

`NegInf`, `PosInf`, and `Undef` are extended-real/sentinel values, not complex
analytic functions.

## Exp-Generator SCC

Over the complex numbers, the following are mutually expressible up to field
operations and constants:

```text
Exp, Expm1, Sin, Cos, Tan, Sinh, Cosh, Tanh
```

Representative edges:

```text
Exp -> Sin, Cos, Tan, Sinh, Cosh, Tanh, Expm1
Sin -> Exp
Tan -> Exp
Tanh -> Exp
Sinh -> Exp
Cosh -> Exp
```

Examples:

```text
sin(z)  = (exp(i*z) - exp(-i*z)) / (2*i)
cos(z)  = (exp(i*z) + exp(-i*z)) / 2
tan(z)  = sin(z) / cos(z)
expm1(z) = exp(z) - 1
sinh(z) = (exp(z) - exp(-z)) / 2
cosh(z) = (exp(z) + exp(-z)) / 2
tanh(z) = sinh(z) / cosh(z)
```

DLMF defines the trigonometric functions by exponential formulas over complex
`z` ([DLMF 4.14](https://dlmf.nist.gov/4.14)) and defines hyperbolic functions
by exponential formulas and relations to trigonometric functions
([DLMF 4.28](https://dlmf.nist.gov/4.28)).

Conversely, one trig/hyperbolic generator can recover `Exp` branch-locally.
For example:

```text
exp(z) = sin(i*z + pi/2) - i*sin(i*z)
exp(z) = (1 + tanh(z/2)) / (1 - tanh(z/2))
```

`Exp2` joins this SCC when the scaling constant `ln(2)` or `log2(e)` is
available:

```text
exp2(z) = exp(ln(2) * z)
exp(z)  = exp2(log2(e) * z)
```

Without the needed scale constant, `Exp2` is an exp-like generator with a
different normalization.

## Log-Generator SCC

The following are mutually expressible, branch-locally:

```text
Ln, Log, Log1p, Log2, Arctan, Arctanh
```

Representative edges:

```text
Log -> Log1p, Log2, Arctanh, Arctan
Log1p -> Log
Arctanh -> Log
Arctan -> Log
```

Examples:

```text
log1p(z) = log(1 + z)
log(z)   = log1p(z - 1)
log2(z)  = log(z) / log(2)
atanh(z) = 0.5 * (log(1 + z) - log(1 - z))
log(z)   = 2 * atanh((z - 1) / (z + 1))
atan(z)  = -i * atanh(i*z)
```

DLMF gives logarithmic forms for inverse trigonometric functions and treats
their branch behavior explicitly
([DLMF 4.23(iv)](https://dlmf.nist.gov/4.23.iv)). This SCC does not generate
the exp SCC by finite field operations and composition; inverse functions are
not automatically available from a primitive.

## Inverse Trig/Hyperbolic With Roots

These are mutually expressible among themselves:

```text
Arcsin, Arccos, Arcsinh, Arccosh
```

Representative edges:

```text
Arcsin -> Arccos, Arcsinh
Arccos -> Arcsin, Arccosh
Arcsinh -> Arcsin
Arccosh -> Arccos
```

Examples:

```text
arccos(z)  = pi/2 - arcsin(z)
arcsinh(z) = -i * arcsin(i*z)
arccosh(z) = +/- i * arccos(z)   branch-locally
```

This SCC can generate logarithm branch-locally:

```text
log(z) = i * arcsin((z - 1/z) / (2*i))
log(z) = arccosh((z + 1/z) / 2)
```

The reverse direction from `Log` requires `Sqrt`:

```text
arcsin(z)  = -i * log(i*z + sqrt(1 - z^2))
arccos(z)  = log-form using sqrt(1 - z^2)
arccosh(z) = log(z + sqrt(z + 1) * sqrt(z - 1))
arcsinh(z) = log(z + sqrt(z^2 + 1))
```

DLMF's inverse trigonometric chapter gives logarithmic forms and branch-cut
conditions for these functions
([DLMF 4.23(iv)](https://dlmf.nist.gov/4.23.iv)).

## Power And Algebraic Roots

`Pow` is a connector rather than a simple exp-like node:

```text
{Exp, Log} -> Pow
Pow -> Exp
Pow -> Sqrt
Pow -> Cbrt
```

Examples:

```text
pow(a,b) = exp(b * log(a))
exp(z)   = pow(e, z)
sqrt(z)  = pow(z, 1/2)
cbrt(z)  = pow(z, 1/3)
```

`Pow` alone does not generate `Log` by finite field operations and composition.
`Sqrt` and `Cbrt` are algebraic root primitives; neither gives the other by
field operations alone. With `{Exp, Log}` both roots are generated by `Pow`.

## Special-Function SCC

`Erf` and `Erfc` are mutually expressible:

```text
erfc(z) = 1 - erf(z)
erf(z)  = 1 - erfc(z)
```

DLMF defines `erf` and `erfc` by integrals involving `exp(-t^2)`
([DLMF 7.2(i)](https://dlmf.nist.gov/7.2.i)). They are not generated by finite
field operations plus `Exp` and `Log`; `erf` is the standard example arising
from a non-elementary antiderivative of `exp(-z^2)`. This is the classical
Liouville/Risch differential-algebra boundary: elementary fields are not closed
under integration in finite terms; Ritt's account is a standard reference for
Liouville's theory of finite elementary construction and integration
([Ritt, Integration in Finite Terms](https://www.degruyterbrill.com/document/doi/10.7312/ritt91596/html?lang=en)).
Exact coverage therefore needs an `Erf`/`Erfc` primitive or a broader
special-function basis.

## Real/Ordering And Discrete Operations

These are not complex analytic operations and do not fit the complex
finite-composition hypergraph:

```text
Fabs, Copysign, Fmin, Fmax, Remainder, Atan2
```

Over ordered real domains:

```text
max(a,b) = (a + b + abs(a - b)) / 2
min(a,b) = (a + b - abs(a - b)) / 2
abs(x)   = max(x, -x)
```

`Copysign` needs sign/branch information. `Atan2(y,x)` is `atan(y/x)` plus
quadrant/sign correction. `Remainder` needs quotient selection/rounding. These
are piecewise/order/discrete operations, not holomorphic complex functions.

## Survey-Only Functions

The survey records additional functions that are not currently canonical
cost-model entries:

- `ceil`, `floor`, `round`, `trunc`, `rint`, `nearbyint`: real rounding
  operations; not complex analytic.
- `fmod`, `fdim`: real piecewise/discrete operations.
- `hypot`: over complex algebra, generated by `Sqrt` as
  `sqrt(x^2 + y^2)`; over real `hypot`, the implementation has overflow and
  scaling semantics beyond that identity.
- `rsqrt`: generated by `{Sqrt, Recip}` as `1/sqrt(z)`.
- `sincos`: generated by any exp/trig generator as the pair `(sin(z), cos(z))`.
- `log10`: same log SCC as `Log`, via `log10(z) = log(z)/log(10)`.
- `tgamma`, `lgamma`: gamma-family special functions. They are related to
  factorials and logarithms, but not generated by finite field operations plus
  `Exp` and `Log`; exact support needs a gamma-family primitive.

## Basis-Design Implications

For exact complex elementary coverage, a minimal high-level shape is:

```text
field core + one exp-generator + one log-generator
```

Examples:

```text
{Fma/Add/Mul/Recip, Exp2, Log2}
{Fma/Add/Mul/Recip, Sin, Arctanh}
{Fma/Add/Mul/Recip, Tanh, Arctan}
```

Adding `Pow` or `Sqrt` changes which inverse trig/hyperbolic functions are
cheap to generate, but `{Exp, Log}` already generates `Pow`, `Sqrt`, and
`Cbrt` branch-locally through `pow(a,b) = exp(b*log(a))`.

This still does not cover `Erf`/`Erfc`, gamma-family functions, or the real
ordering/discrete operations exactly. Those require additional primitives or an
explicit decision that the basis is for approximation/search rather than exact
finite representation.

## Implemented Exploration Bases

`rewrite-tools basis-explore` now exposes several AOT candidates selected from
the current cost model and the expressibility hypergraph. They deliberately use
only the generated kernel vocabulary `{Exp, Ln, Recip, Add, Sub, Mul}`; faster
surveyed primitives such as `Sin`, `Cos`, `Exp2`, `Tan`, and `Pow` require a
kernel-vocabulary expansion before they can become basis operators directly.
Control shapes with fewer than two transcendental generator families are not
expressive candidates for broad exact coverage. Algebraic-only shapes stay
inside the algebraic/rational-function class. Exp-only shapes can reach the
exp/trig/hyperbolic SCC but not the log/inverse-function SCC. Log-only shapes
can reach the log/inverse-tangent SCC but not the exp/trig SCC.

The costs below are static expression-body costs from `survey/cost_models.json`
after schema 4 regeneration. They are useful for ranking candidates before
compilation, but they are not wall-clock timings and do not replace NCU/gungraun
profiling.

| Candidate | Operator | GPU f32-fast | GPU f64 | CPU | Rationale |
|-----------|----------|-------------:|--------:|----:|-----------|
| `exp_log_sum` | `exp(a) + ln(b)` | 11 | 104 | 222 | EML-like additive bridge with the opposite sign. |
| `exp_log_product` | `exp(a) * ln(b)` | 11 | 104 | 222 | Multiplicative bridge between exp and log SCCs. |
| `exp_log_ratio` | `exp(a) / ln(b)` | 17 | 168 | 224 | Quotient bridge retained from earlier basis experiments. |
| `pow_bridge` | `exp(a * ln(b))` | 11 | 104 | 222 | Exact power connector generated from `{Exp, Log}`. |
| `log_sum_exp` | `ln(exp(a) + exp(b))` | 16 | 144 | 327 | Common stable-analysis shape coupling two exp terms through log. |
| `pow_ratio` | `exp(a * ln(b)) / c` | 18 | 169 | 225 | Ternary power bridge plus cheap field scaling. |
| `expm1_log1p_sum` | `(exp(a) - 1) + ln(1 + b)` | 13 | 106 | 224 | Uses the `Expm1` and `Log1p` family members without requiring new kernel primitives. |
| `expm1_log1p_product` | `(exp(a) - 1) * ln(1 + b)` | 13 | 106 | 224 | Multiplicative variant of the expm1/log1p bridge. |
| `sinh_atanh_product` | `sinh(a) * atanh(b)` | 45 | 405 | 455 | Hyperbolic exp-family member with inverse-hyperbolic log-family member. |
| `tanh_log1p_product` | `tanh(a) * ln(1 + b)` | 28 | 214 | 335 | Cheap exp-family hyperbolic ratio paired with log1p. |
| `softplus_log_ratio` | `ln(1 + exp(a)) / ln(b)` | 23 | 232 | 341 | Softplus contains both `Exp` and `Log`, then bridges to a log quotient. |
| `pow_log1p_bridge` | `exp(a * ln(1 + b))` | 12 | 105 | 223 | Power bridge over a log1p argument. |

The following remain available in `basis-explore` only as explicit controls for
the AOT/kernel machinery. They are not part of `--candidate all` or the default
registry because they lack both generator families:

| Control | Operator | GPU f32-fast | GPU f64 | CPU | Limitation |
|---------|----------|-------------:|--------:|----:|------------|
| `cheap_ratio` | `a / b` | 7 | 65 | 3 | No transcendental generator. |
| `exp_delta` | `exp(a - b)` | 6 | 41 | 106 | Exp-generator only. |
| `log_ratio` | `ln(a) / ln(b)` | 17 | 191 | 235 | Log-generator only. |

The checked-in baselines remain available in the same command:

| Candidate | Operator | GPU f32-fast | GPU f64 | CPU |
|-----------|----------|-------------:|--------:|----:|
| `eml` | `exp(a) - ln(b)` | 11 | 104 | 222 |
| `tt` | `(exp(a) / exp(b)) * (ln(c) / ln(a))` | 35 | 337 | 449 |
