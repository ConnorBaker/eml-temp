# Kernel-approximate rule inversion for narrowing

**Spike date:** 2026-05-24
**Status:** DROP (structural obstacle on every approximate rule; one
SAT-explore mirror bug found and fixed independently)
**Cross-references:** `crates/sat-explore/src/narrowing.rs`,
`crates/sat-explore/tests/narrowing_k17_mul.rs`,
`crates/gpu-search/src/theory/common/standard_rules.cuh`,
`crates/dag/src/kernel_syntax.rs:1086-1167` (rendered rules)

## TL;DR

The current `narrow_split_canons` inverts the SAT-explore mirror's
`canonical_*` rules — every one of them is **kernel-faithful**. The
question of this spike: can the same structural inversion extend to
the GPU kernel's **kernel-approximate** rules, unlocking K=17 Mul/Div
narrowing?

**Answer:** No. Every approximate rule that could produce a useful
new pre-image either (a) introduces an **unbounded free variable**
that the inverse would need to choose without guidance, or (b) only
fires at constant `Zero`/`One`/`Undef` targets that narrowing already
handles via enumeration.

**Side finding:** the SAT-explore `canonical_recip` formerly omitted
the `recip_mul` rule (`Recip(Mul(a,b)) → Mul(Recip(a), Recip(b))`)
even though that rule IS kernel-faithful. That mirror bug has since
been fixed in `crates/sat-explore/src/k5.rs`; it was independent of
the approximate-rule question and did not shift measured K<=15 counts.

## Rule census

The kernel-approximate set rendered by
`crates/dag/src/kernel_syntax.rs` (egglog emission, lines 1086-1167)
contains exactly 12 rules. Pattern, classification reason, and
structural-inversion outcome:

| # | Rule | LHS pattern | RHS | Approximate reason | Inversion outcome |
|---|------|-------------|-----|--------------------|-------------------|
| 1 | `mul_undef_propagation` | `Mul(?v0, ?v1)` where `has-undef ?v0` AND `has-undef ?v1` | `Undef` | Domain disjunction not expressible in egglog `:when` | **TRIVIAL-NEW:** target `Undef` already enumerable, no narrowing benefit |
| 2 | `mul_rat_rat` | `Mul(Rat, Rat)` | `Rat` (computed product) | `OverflowSensitiveCompute` (egglog `bigrat *` is exact, kernel uses checked machine arithmetic) | **DROP:** target must be Rat; SAT-explore's leaf alphabet excludes general Rat values |
| 3 | `mul_inverse_cancel` | `Mul(?v0, Recip(?v0))` (Scoped under `FiniteDomain`) | `RatOne` | `NonLinearVar` (`?v0` appears twice) | **DROP:** target must be `One`; preimage admits ANY `x`, free variable in K-cost choice |
| 4 | `sub_undef_propagation` | `Sub(?v0, ?v1)` where both undef | `Undef` | Disjunction domain | **DROP:** same as #1 |
| 5 | `sub_rat_rat` | `Sub(Rat, Rat)` | `Rat` (computed) | `OverflowSensitiveCompute` | **DROP:** same as #2 |
| 6 | `sub_self` | `Sub(?v0, ?v0)` | `RatZero` | `NonLinearVar` | **DROP:** target must be `Zero`; preimage admits ANY `x`, free variable in K-cost choice |
| 7 | `sub_x_sub_x_y` | `Sub(?v0, Sub(?v0, ?v1))` | `?v1` | `NonLinearVar` (outer `?v0` duplicated) | **DROP:** target `T` admits preimage `Sub(x, Sub(x, T))` for ANY `x`; free variable |
| 8 | `sub_sub_xy_sub_xz` | `Sub(Sub(?v0, ?v1), Sub(?v0, ?v2))` | `Sub(?v2, ?v1)` | `NonLinearVar` | **DROP:** target `Sub(z, y)` admits preimage with ANY `x`; free variable |
| 9 | `sub_sub_x_y_x` | `Sub(Sub(?v0, ?v1), ?v0)` | `Sub(0, ?v1)` | `NonLinearVar` | **DROP:** target `Sub(0, y)` admits preimage with ANY `x`; free variable |
| 10 | `add_undef_propagation` | `Add(?, ?)` (both undef) | `Undef` | Disjunction domain | **DROP:** same as #1 |
| 11 | `add_rat_rat` | `Add(Rat, Rat)` | `Rat` (computed) | `OverflowSensitiveCompute` | **DROP:** same as #2 |
| 12 | `add_inverse` | `Add(?v0, Sub(0, ?v0))` | `RatZero` | `NonLinearVar` | **DROP:** target must be `Zero`; preimage admits ANY `x`, free variable in K-cost choice |

## The structural obstacle, in one sentence

Every kernel-approximate rule with a non-trivial RHS contains a free
variable on the left that does not appear on the right (the
`NonLinearVar` annotation is the classifier's way of flagging this).
**Inverting such a rule structurally requires choosing the free
variable from the infinite term universe; narrowing has no signal to
guide that choice.**

Concrete worked example for the K=17 Mul reference tree
(`bases/eml/reductions.csv:7`):

```
Tree:      (EML (EML (NegInf) (EML ... (Var 0) ... (Var 1) ...)) (One))
Faithful:  (Recip (Exp (Sub (Exp (Sub (Exp 1) (Sub (Exp 1) (Ln (Ln (Recip V0))))))
                           (Ln V1))))
Approximate: (Mul V0 V1)
```

The faithful → approximate reduction hinges on the inner
`Sub(Exp(1), Sub(Exp(1), Ln(Ln(Recip(V0)))))` matching
`sub_x_sub_x_y` with `x = Exp(1)` and `y = Ln(Ln(Recip(V0)))`. To
invert this for narrowing, we'd need to:

1. Receive target `Mul(V0, V1)` at K=17.
2. Decompose via Mul→Ln→SubLnLn etc. (already in narrowing).
3. At the K=13 sub-step that lands on `Ln(Ln(Recip(V0)))`, recognize
   that the syntactic preimage doubles in size unless we deploy the
   `sub_x_sub_x_y` trick with `x = Exp(1)`.
4. Step 3 is the obstacle: nothing in the target tells us to pick
   `x = Exp(1)` specifically. Enumerating all K≤... candidates for
   `x` reintroduces the exponential blow-up narrowing was designed to
   eliminate.

## Why the inverse-pair rules are insufficient

`sub_x_sub_x_y`, `sub_sub_xy_sub_xz`, `sub_sub_x_y_x`,
`mul_inverse_cancel`, `sub_self`, and `add_inverse` all admit a free
variable on the preimage side. Even at constant-target inverses
(`sub_self` ← target=Zero, `mul_inverse_cancel` ← target=One,
`add_inverse` ← target=Zero), the preimage is `OP(x, ...x...)` for
some sub-expression `x` whose K is constrained only by the budget
sum — every K ∈ {1, 3, 5, ...} is a candidate. The narrowing memo
explodes back to enumeration-equivalent cost in that branch.

## Side finding: SAT-explore mirror omits kernel-faithful `recip_mul`

`crates/sat-explore/src/k5.rs:495-502` reads:

```rust
fn canonical_recip(x: Canon) -> Canon {
    match x {
        Canon::Recip(y) => *y,           // RecipRecip
        Canon::Undef => Canon::Undef,
        other => Canon::Recip(Box::new(other)),
    }
}
```

This is **incomplete** versus the egglog kernel-faithful rule set
(`crates/dag/src/kernel_syntax.rs:1165`):

```
(rule ((= e (Recip (Mul ?v0 ?v1))))
      ((union e (Mul (Recip ?v0) (Recip ?v1))))
      :ruleset kernel-faithful :name "recip_mul")
```

Empirical confirmation via `expr-dag::egglog_runner::reduce_kernel`
on `(Recip (Mul (Recip (Var0)) (Recip (Var1))))`:

* `include_approximate = false`: `(Mul (Var0) (Var1))`
* `include_approximate = true`: `(Mul (Var0) (Var1))`

Same canon in both cases — proves the merge is kernel-faithful, not
approximate. The SAT-explore mirror's omission means
`canon_size_class` reports `Recip(Mul(V0,V1))` and `Mul(Recip(V0), Recip(V1))`
as distinct K-classes, when the canonicalizer-of-record treats them as
equal. This is a soundness bug for the size-class fast-fail (the bug
direction is "too permissive": the mirror tells narrowing that a
target IS distinct when the kernel has already merged it; narrowing
might therefore search for a kernel-distinct form that doesn't exist).

This finding is **orthogonal to the approximate-inversion question**.
Fixing it does NOT extend narrowing to K=17 Mul/Div, because the
K=17 Mul reference tree's reduction route goes through
`sub_x_sub_x_y` (approximate), not `recip_mul` (faithful).

## Verdict

**DROP** the approximate-inversion extension. Every approximate rule
has either a free variable or a degenerate constant target. The
narrowing framework's structural-inversion invariant — "inverse of
each canonicalization step is uniquely determined by the target" —
fails on all 12 approximate rules.

The narrowing scope is therefore precisely characterized as:

> **Narrowing applies iff target is kernel-faithful-K-feasible.**

K=17 Mul/Div from `reductions.csv` lie **outside** kernel-faithful
K-feasibility (their `K_min` under faithful rules is 21+ per the
analysis in `tests/narrowing_k17_mul.rs:24-37`), so they remain a
true negative for narrowing.

## Side-finding resolution

The `RecipMul` fix is now present in `canonical_recip`:

```rust
fn canonical_recip(x: Canon) -> Canon {
    match x {
        Canon::Recip(y) => *y,
        Canon::Undef => Canon::Undef,
        // RecipMul (kernel-faithful):
        // Recip(Mul(a, b)) → Mul(Recip(a), Recip(b)).
        Canon::Mul(a, b) => canonical_mul(canonical_recip(*a), canonical_recip(*b)),
        other => Canon::Recip(Box::new(other)),
    }
}
```

Regression coverage: `tests/narrowing_k17_mul_approximate.rs` pins
that `Recip(Mul(Recip(x), Recip(y)))` reduces through the faithful
`recip_mul` rule, not an approximate rule. The broader K=17 Mul target
still requires `sub_x_sub_x_y`, which remains approximate and
free-variable-bearing.

This brings the SAT-explore mirror up to parity with the
kernel-faithful rule set and removes one source of size_class drift
from narrowing. **Expected impact:** the `canon_size_class_through_k15`
map will lose some "Recip(Mul(...))" entries (merged into "Mul(Recip,
Recip)" entries), which slightly tightens the fast-fail check. No
impact on the K=15 Add / K=11 Sub / K=11 Ln narrowing wall-clocks.

The K=17 Mul/Div narrowing extension is **closed as structurally
impossible** under the current narrowing architecture. To re-open
would require generalizing the framework from "structural inversion"
to "search with bounded free-variable enumeration," which is
qualitatively equivalent to the existing pruned-SAT pipeline. Not a
class-change.
