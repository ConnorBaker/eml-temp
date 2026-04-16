# Trace: mul K=17 hit with Z=NegInf

Tree: `(EML (EML (NegInf) (EML (EML (EML (NegInf) (EML (EML (NegInf) (EML (NegInf) (Var 0))) (One))) (Var 1)) (One))) (One))`

At (x=2, y=3), target = 6.

## Step 1: EML(NegInf, Var0) = eml(-∞, 2)
exp(-∞) = 0, ln(2) = Ln(2)
0 - Ln(2) → Ln(1/2)

## Step 2: EML(NegInf, step1) = eml(-∞, Ln(1/2))
exp(-∞) = 0, ln(Ln(1/2)) = Ln(Ln(1/2))
0 - Ln(Ln(1/2)) → ???

Here 0 - Ln(X) only fires when X is a positive rational. Ln(1/2) is not a rational,
it's a Ln node. So 0 - ln(a) → ln(1/a) does NOT fire.

Result: Sub(Rat(0,1), Ln(Ln(Rat(1,2)))) — this is just an opaque Sub.

Hmm wait, let me re-check. The rule is:
```rust
(Expr::Rat(0, _), Expr::Ln(inner)) => {
    let inner_expr = self.get(*inner).clone();
    if let Expr::Rat(p, q) = inner_expr {
        if p > 0 { ... }
    }
    self.intern_sub(a, b)
}
```

The inner of Ln is Ln(Rat(1,2)), which is NOT a Rat. So the rule doesn't fire.
Result = Sub(Rat(0), Ln(Ln(1/2)))

## Step 3: EML(step2, One) = eml(Sub(0, Ln(Ln(1/2))), 1)
exp(Sub(0, Ln(Ln(1/2)))) = Exp(Sub(0, Ln(Ln(1/2))))  [no rule fires]
ln(1) = 0
Exp(Sub(...)) - 0 = Exp(Sub(0, Ln(Ln(1/2))))

## Step 4: EML(NegInf, step3) = eml(-∞, Exp(Sub(0, Ln(Ln(1/2)))))
exp(-∞) = 0
ln(Exp(Sub(0, Ln(Ln(1/2))))) = Sub(0, Ln(Ln(1/2)))   [ln(exp(x))=x]
0 - Sub(0, Ln(Ln(1/2))) = ???

Now: a=0, b=Sub(0, Ln(Ln(1/2)))
Check rules:
- Rat-Rat? No, b is Sub.
- a-0? No, b is not 0.
- 0-Ln(...)? No, b is Sub, not Ln.
- a-(a-b)? b is Sub(0, Ln(Ln(1/2))). a=0, inner_a=0. a==inner_a? YES!
  → result = inner_b = Ln(Ln(1/2))

So: 0 - (0 - Ln(Ln(1/2))) = Ln(Ln(1/2))  [a-(a-b)=b with a=Rat(0,1)]

## Step 5: EML(step4, Var1) = eml(Ln(Ln(1/2)), 3)
exp(Ln(Ln(1/2))) = Ln(1/2)   [exp(ln(x))=x]
ln(3) = Ln(3)
Ln(1/2) - Ln(3) → Ln((1/2)/3) = Ln(1/6)  [ln(a)-ln(b)→ln(a/b)]

## Step 6: EML(step5, One) = eml(Ln(1/6), 1)
exp(Ln(1/6)) = 1/6   [exp(ln(x))=x]
ln(1) = 0
1/6 - 0 = 1/6

## Step 7: EML(NegInf, step6) = eml(-∞, 1/6)
exp(-∞) = 0
ln(1/6) = Ln(1/6)
0 - Ln(1/6) → Ln(6)  [0-ln(a)→ln(1/a)]

## Step 8: EML(step7, One) = eml(Ln(6), 1)
exp(Ln(6)) = 6   [exp(ln(x))=x]
ln(1) = 0
6 - 0 = 6 ✓

## Rules used:
- exp(-∞)=0: 4 times
- ln(1)=0: 3 times
- 0-ln(a)→ln(1/a): 2 times (steps 1, 7)
- exp(ln(x))=x: 3 times
- ln(exp(x))=x: 1 time (step 4)
- **a-(a-b)=b with a=Rat(0,1)**: 1 time (step 4)
- ln(a)-ln(b)→ln(a/b): 1 time

KEY FINDING: a-(a-b)=b fires with a=Rat(0,1) here, NOT with a=Exp(1).
So identity comparison on non-rational nodes is NOT needed for this variant!
a=0 is a rational, and all rationals with the same value get the same interned ID.
