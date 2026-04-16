# Abstract symbolic trace: mul K=17 hit (Z=One variant)

Tree: `(EML (EML (NegInf) (EML (EML (EML (One) (EML (EML (One) (EML (NegInf) (Var 0))) (One))) (Var 1)) (One))) (One))`

Leaves are abstract: One=Rat(1,1), Var0=Var(0), Var1=Var(1), NegInf=NegInf.

## Step A: eml(NegInf, Var(0))
exp(NegInf) = Rat(0,1)
ln(Var(0)) = Ln(Var(0))
Sub(Rat(0,1), Ln(Var(0))) → ???

Rule "0 - ln(a) → ln(1/a) for positive rational a": Var(0) is NOT a Rat.
So this does NOT fire. Result = Sub(Rat(0), Ln(Var(0))).

PROBLEM: With concrete x=2, this would fire because ln(Rat(2,1)) is Ln(Rat(2,1))
and 0 - Ln(Rat(2,1)) → Ln(Rat(1,2)).

With abstract Var(0), the rule can't fire because it doesn't know Var(0) is positive.

## Impact

Without this rule, the chain that produces ln(1/x) never starts. The entire
normalization chain that produces x*y depends on:

1. 0 - Ln(Var(0)) → Ln(1/Var(0))   ← NEEDS "Var(0) is positive" assumption
2. Later: Ln(1/x) and Ln(y) combine via Ln(a)-Ln(b)→Ln(a/b) ← NEEDS both to be Ln of positive

Without step 1, the tree stays as Sub(0, Ln(Var(0))), which is opaque and
never simplifies further. The tree does NOT reduce to x*y abstractly.

## Root cause

The normalization rules are CONDITIONAL on properties of the variables:
- "0 - ln(a) → ln(1/a)" requires a to be a positive rational
- "ln(a) - ln(b) → ln(a/b)" requires a,b to be positive rationals
- "ln(negative) → Undef" requires knowing the sign

With abstract variables, we don't know the sign of Var(0). The rules
that fire with concrete positive test points CANNOT fire abstractly.

## What this means

Pure structural rewriting WITHOUT test point substitution cannot determine
whether most trees are hits. The normalization rules encode domain
constraints (positivity, finiteness) that require SOME knowledge about
the variable values.

The minimum needed: a "positive real" predicate on variables. If we
ASSUME all variables are positive reals (which the search does — the
test points are positive integers), then:
- ln(Var(0)) produces a well-defined Ln node
- 0 - Ln(Var(0)) can fire the reciprocal rule IF we generalize it to
  "0 - ln(a) → ln(1/a) for positive a" (not just positive rationals)

But "positive" is not enough. The Ln-combining rule needs the arguments
to be positive RATIONALS, not just positive. Ln(Var(0)) and Ln(Var(1))
are Ln of positive values, but not Ln of rationals — they can't combine.

## Conclusion

The rational test-point approach isn't just an implementation detail —
it's load-bearing. The normalization rules REQUIRE concrete values to
determine which simplifications are valid. Abstract symbolic evaluation
would need a richer type system (tracking "positive", "rational",
"ln of positive rational", etc.) that essentially reconstructs the
concrete evaluation in a more complex form.
