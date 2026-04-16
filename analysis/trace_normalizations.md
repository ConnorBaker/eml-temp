# Normalization trace: mul K=17 hit

Tree: `(EML (EML (NegInf) (EML (EML (EML (One) (EML (EML (One) (EML (NegInf) (Var 0))) (One))) (Var 1)) (One))) (One))`

Parsed structure:
```
EML(
  EML(
    NegInf,                              -- A
    EML(                                 -- F
      EML(                               -- E
        EML(                             -- D
          One,                           -- leaf
          EML(                           -- C
            EML(One, EML(NegInf, Var0)), -- B = eml(1, eml(-∞, x))
            One                          -- leaf
          )
        ),
        Var1                             -- leaf
      ),
      One                                -- leaf
    )
  ),
  One                                    -- leaf
)
```

## Evaluation at test point (x=2, y=3), target=6

### Step A: EML(NegInf, Var0)
```
exp(-∞) = 0          [rule: exp(NegInf) → Rat(0,1)]
ln(2)   = Ln(2)      [no rule fires]
0 - Ln(2) = Ln(1/2)  [rule: 0 - ln(a) → ln(1/a) for positive rational a]
```
Result A = Ln(Rat(1,2))

### Step B: EML(One, A) = EML(Rat(1,1), Ln(1/2))
```
exp(1)     = Exp(1)       [no rule fires, 1≠0, not Ln, not NegInf]
ln(Ln(1/2)) = Ln(Ln(1/2)) [Ln(1/2) is not Rat(1,1), not Exp, etc.]
Exp(1) - Ln(Ln(1/2))      [no sub rule fires → Sub(Exp(1), Ln(Ln(1/2)))]
```
Result B = Sub(Exp(1), Ln(Ln(1/2)))
Node IDs: Exp(1) gets interned as, say, id=5

### Step C: EML(B, One) = EML(Sub(Exp(1), Ln(Ln(1/2))), Rat(1,1))
```
exp(Sub(Exp(1),Ln(Ln(1/2)))) = Exp(B)  [no rule fires on Sub]
ln(1)                         = 0       [rule: ln(Rat(1,1)) → Rat(0,1)]
Exp(B) - 0                   = Exp(B)  [rule: a - Rat(0,_) → a]
```
Result C = Exp(B) = Exp(Sub(Exp(1), Ln(Ln(1/2))))

### Step D: EML(One, C) = EML(Rat(1,1), Exp(B))
```
exp(1)      = Exp(1)   [same interned node as before — id=5]
ln(Exp(B))  = B        [rule: ln(Exp(x)) → x] ← CRITICAL
Exp(1) - B  = ?
```
B = Sub(Exp(1), Ln(Ln(1/2)))
So: Exp(1) - Sub(Exp(1), Ln(Ln(1/2)))
```
rule: a - (a - b) = b, where a=Exp(1), inner_a=Exp(1)  ← CRITICAL
a == inner_a? YES — same interned node id=5!
→ result = inner_b = Ln(Ln(1/2))
```
Result D = Ln(Ln(Rat(1,2)))

### Step E: EML(D, Var1) = EML(Ln(Ln(1/2)), Rat(3,1))
```
exp(Ln(Ln(1/2))) = Ln(1/2)  [rule: exp(Ln(x)) → x] ← CRITICAL
ln(3)             = Ln(3)    [no rule fires]
Ln(1/2) - Ln(3)  = ?
```
Both are Ln of positive rationals:
```
rule: Ln(a) - Ln(b) → Ln(a/b) for positive rationals
a = Rat(1,2), b = Rat(3,1)
a/b = (1*1)/(2*3) = 1/6
→ Ln(Rat(1,6))
```
Result E = Ln(Rat(1,6))

### Step F: EML(E, One) = EML(Ln(1/6), Rat(1,1))
```
exp(Ln(1/6)) = Rat(1,6)  [rule: exp(Ln(x)) → x]
ln(1)        = Rat(0,1)  [rule: ln(1) → 0]
Rat(1,6) - Rat(0,1) = Rat(1,6)  [rational arithmetic]
```
Result F = Rat(1,6)

### Step G: EML(NegInf, F) = EML(NegInf, Rat(1,6))
```
exp(-∞)   = Rat(0,1)     [rule: exp(NegInf) → 0]
ln(1/6)   = Ln(Rat(1,6)) [no rule fires]
0 - Ln(1/6) = Ln(6/1) = Ln(6)  [rule: 0 - ln(a) → ln(1/a)]
```
Result G = Ln(Rat(6,1))

### Step H (top): EML(G, One) = EML(Ln(6), Rat(1,1))
```
exp(Ln(6)) = Rat(6,1)  [rule: exp(Ln(x)) → x]
ln(1)      = Rat(0,1)  [rule: ln(1) → 0]
Rat(6,1) - Rat(0,1) = Rat(6,1)
```
**Final result = Rat(6,1) = 6 = 2*3 ✓**

## Normalizations used (complete list)

| Rule | Times used | Critical? |
|------|-----------|-----------|
| exp(NegInf) → 0 | 2 | yes |
| exp(Ln(x)) → x | 4 | **yes** |
| ln(1) → 0 | 3 | yes |
| ln(Exp(x)) → x | 1 | **yes** |
| 0 - ln(a) → ln(1/a) | 2 | yes |
| a - 0 → a | 1 | yes |
| a - (a-b) → b | 1 | **yes** (requires identity on Exp(1)) |
| Ln(a) - Ln(b) → Ln(a/b) | 1 | yes |
| Rat - Rat → Rat | 2 | yes |

## Key finding

The **a - (a-b) = b** rule fires with `a = Exp(Rat(1,1))`. This requires
recognizing that two Exp(Rat(1,1)) nodes are the **same expression**. In
ExprDag, this works via hash-consing: identical expressions get the same
NodeId, so `a == inner_a` is a pointer comparison.

A GPU symbolic evaluator MUST implement interning (hash-consing) for this
to work. Without it, this mul K=17 hit would be missed.
