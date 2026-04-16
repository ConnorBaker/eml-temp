# GPU False Positive Analysis

## Root Cause

The GPU f32 filter produces ~38% false positive rate at K=15+ for mul.
The **entire** false positive problem stems from **exponential amplification
of 1 ULP rounding differences** between CUDA `expf()`/`logf()` and CPU
libm `expf()`/`logf()`.

### Measured ULP divergence (analysis/ulp_divergence.cu)

| Function | Max ULP diff (leaf values) |
|----------|--------------------------|
| expf(x)  | 1 ULP                    |
| logf(x)  | 0 ULP (excluding NaN)    |
| eml(a,b) | 1 ULP (single operation) |

### Why 1 ULP becomes catastrophic

eml(a, b) = exp(a) - ln(b). Trees are compositions of eml, so nested
exp/ln is the dominant pattern. exp amplifies input differences:

```
Level 0: 1 ULP diff in expf(0.7) = 2.38e-7 absolute
Level 1: exp(2.01) * 2.38e-7     ≈ 1.78e-6
Level 2: exp(7.49) * 1.78e-6     ≈ 3.19e-3
Level 3: exp(1791)               → overflow
```

After just 3 nested exp operations, a 1 ULP seed difference at the leaf
exceeds any reasonable epsilon. At K=9 (4 internal nodes), most trees have
at least 2-3 nested exps, so the divergence routinely exceeds 1e-5.

### Quantification (analyze subcommand)

CPU f32 simulation shows 0 false positives at all K values tested (1-15).
GPU produces millions. The discrepancy is entirely from ULP amplification.

```
K=9:  CPU FPs = 0,  GPU candidates = 4,528  / 14,336  (31.6%)
K=15: CPU FPs = 0,  GPU candidates = 10.7M  / 28.1M   (38.0%)
K=17: CPU FPs = 0,  GPU candidates = 147M   / 375M    (39.2%)
```

## Why "tighter epsilon" cannot fix this

The ULP amplification is exponential in tree depth. For any fixed epsilon:
- Small trees (K≤7): few nested exps, divergence < epsilon. Filter works.
- Medium trees (K=9-13): divergence crosses epsilon for ~30% of trees.
- Large trees (K≥15): nearly all trees with nested exps diverge past epsilon.

Making epsilon smaller doesn't help — it just shifts the crossover point
down by 1-2 K levels. More test points also don't help because the
divergence is systematic (same trees diverge at every test point).

## Analytical resolution on GPU: the structural approach

### Observation: most trees are symbolically degenerate

At K=15, 11.5M/28.1M trees (41%) evaluate to NaN/Inf in f32. These are
trees whose intermediate values overflow. Among the remaining 16.6M finite
trees, 10.7M (64%!) pass the GPU filter but are false positives.

The key insight: **eml trees with specific structural patterns can be
resolved analytically without floating-point evaluation at all**.

### Structural identities in eml

The ExprDag's normalization rules (which make CPU exact search work) are:

1. **exp(ln(x)) = x**: `eml(eml(1, x), 1) = exp(exp(1)-ln(x)) - ln(1)`
   This doesn't simplify to x in general. But specific subtrees DO cancel.

2. **a - a = 0**: If left and right subtrees of a Sub are identical,
   the result is 0. Since eml(a,b) = exp(a) - ln(b), two eml operations
   can cancel if their exp/ln parts align.

3. **exp(-∞) = 0**: NegInf leaves turn exp into 0, collapsing subtrees.
   `eml(-∞, x) = exp(-∞) - ln(x) = 0 - ln(x) = -ln(x)`

4. **ln(1) = 0**: One leaves turn ln into 0.
   `eml(x, 1) = exp(x) - ln(1) = exp(x) - 0 = exp(x)`

### Proposed: symbolic evaluation on GPU

Instead of f32 evaluation, represent each tree's output as a symbolic
expression in a small algebra:

```
Value = Rational(p, q)
      | Exp(Value)
      | Ln(Value)
      | Sub(Value, Value)
      | NegInf | PosInf | Undef
```

This is exactly what ExprDag does on CPU. The question is whether it
can be done efficiently on GPU.

### Challenge: GPU memory model vs symbolic evaluation

ExprDag uses hash-consing (interning) which requires:
- Dynamic memory allocation (growing arrays)
- Hash lookups or linear scans
- Normalization rule evaluation (pattern matching)

None of these map well to GPU SIMT execution. However:

### Feasible alternative: bounded symbolic evaluation

Since we know the tree depth (num_leaves ≤ 16), we can represent the
symbolic value as a fixed-size struct that tracks:

```c
struct SymVal {
    int8_t tag;       // RAT, EXP, LN, SUB, NEGINF, POSINF, UNDEF
    int32_t rat_p;    // numerator (if tag == RAT)
    uint32_t rat_q;   // denominator (if tag == RAT)
    // For non-rational: indices into a fixed-size node pool
    uint8_t child1;   // index into thread-local pool
    uint8_t child2;   // index into thread-local pool
};
```

With a per-thread pool of ~32 nodes (max 16 leaves + 15 internal nodes),
the entire symbolic evaluation fits in registers/local memory.

The normalization rules become if-else chains:
```c
SymVal eml_sym(SymVal left, SymVal right, SymVal* pool, int* pool_size) {
    SymVal exp_l = sym_exp(left, pool, pool_size);
    SymVal ln_r = sym_ln(right, pool, pool_size);
    return sym_sub(exp_l, ln_r, pool, pool_size);
}

SymVal sym_exp(SymVal x, ...) {
    if (x.tag == RAT && x.rat_p == 0) return RAT(1, 1);   // exp(0) = 1
    if (x.tag == LN) return pool[x.child1];                 // exp(ln(x)) = x
    if (x.tag == NEGINF) return RAT(0, 1);                  // exp(-∞) = 0
    // Otherwise: create Exp node
    ...
}
```

### Rational arithmetic on GPU

The critical operation is rational comparison: does the tree evaluate to
the target rational at each test point? This requires:

1. Substitute integer test points for variables
2. Propagate rationals through exp/ln/sub
3. exp(rational) and ln(rational) are irrational in general, so they stay
   as symbolic Exp/Ln nodes
4. Normalization rules collapse many Exp(Ln(...)) chains

The check becomes: is the final SymVal a Rational matching the target?
If the tree can't be simplified to a rational, it's not a hit — no epsilon
needed.

### Expected impact

- **Zero false positives**: symbolic evaluation is exact
- **No CPU verification needed**: GPU results are authoritative
- **Potential GPU speedup**: symbolic operations (integer comparisons,
  small struct copies) are cheaper than transcendental math (expf/logf)
- **Uniform execution**: all threads in a warp do the same operations
  on different data (no NaN/Inf divergence)

### Risk: rational arithmetic overflow

Rational numerators/denominators grow through subtraction:
`p1/q1 - p2/q2 = (p1*q2 - p2*q1) / (q1*q2)`

At K=17 (8 internal nodes), worst case denominators could reach q^8 where
q starts at 1 or the test point denominator. With integer test points
(p=2, q=1), this stays bounded. But sub chains can create large numerators.

Mitigation: use int64 for p and q (handles up to ~9.2e18). If overflow
is detected, fall back to "unknown" (treat as non-hit, verify separately
on CPU). Expected overflow rate: near zero for integer test points.

## Recommendation

Implement symbolic evaluation on GPU (the "bounded symbolic" approach).
This eliminates false positives entirely, removes CPU verification,
and may actually be faster than f32 evaluation since it avoids
transcendental math.
