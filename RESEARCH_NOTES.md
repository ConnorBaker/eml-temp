# Research: SMT-Guided E-Graph Search

## The Construction Gap Problem

Our K=25 for x+y (vs paper K=19) is an instance of the "construction gap":
the e-graph only contains terms reachable from the target via rewrite rules.
If no rule sequence constructs the K=19 tree from Add(x, y), it never enters
the e-graph, regardless of iteration count.

This is a known limitation. The egg paper (POPL 2021) doesn't name it
explicitly but it's implicit: equality saturation finds the optimal form
ONLY among terms reachable from the initial term via the provided rules.

## Approaches That Address the Construction Gap

### 1. Ruler/Enumo (UW PLSE, OOPSLA 2021/2023)

Bottom-up grammar enumeration INDEPENDENT of rewrite rules. Enumerates
all terms up to a given depth, then uses e-graph sharing to compress
and SMT/fuzzing to verify equivalences.

**Relevance:** Ruler's enumeration is exactly what we need — construct
EML trees bottom-up and check if any match x+y. The problem is scale:
with 3 leaf types at K=19, the space is ~12M trees. Ruler handles this
through e-graph sharing (equivalent trees merge), but our EML trees
mostly DON'T merge (different trees compute different functions).

**Key idea:** Ruler uses EVALUATION on sample inputs to identify
equivalent terms, then checks with SMT. This is the numerical sieve
that makes enumeration feasible.

### 2. E-Graphs Modulo Theories (Philip Zucker, ongoing)

During e-graph rebuild, query Z3 to check pairwise whether terms
must be equal under constraints. Z3 discovers equalities that
syntactic rules cannot (e.g., constant folding with modular arithmetic).

**Relevance:** Directly applicable. After enumerating EML trees, we
could query an SMT solver to check "is this EML tree's semantic
expansion equal to x+y for all positive real x, y?" The solver would
use the theory of exp/ln/real arithmetic.

**Problem:** Exp and ln are not in standard SMT theories. Z3/cvc5
support nonlinear real arithmetic but not transcendental functions.
dReal supports exp/ln but is delta-satisfiable (approximate, not exact).

### 3. Oracle-Guided Synthesis (MBA deobfuscation, 2022)

Combines e-graph with a precomputed oracle database. Sub-expressions
are numerically evaluated on sample inputs, I/O vectors are hashed
and matched against the oracle. New equivalences are merged into
the e-graph, creating new rewriting opportunities.

**Relevance:** The most pragmatic approach for our problem. Evaluate
EML trees on algebraic sample points (exact, not f64), hash the
results, and identify trees that compute the same function as x+y.
The user objects to f64 evaluation but this could be done with exact
complex arithmetic (cyclotomic numbers for roots of unity, or
symbolic evaluation).

### 4. Guided Equality Saturation (Koehler et al., POPL 2024)

Human provides intermediate "guides" (partial programs or sketches)
that decompose a complex rewrite into smaller automatic saturation
steps. Implemented in Lean 4 for theorem proving.

**Relevance:** For the trig lowering, we already use a form of this
(push/pop with assumptions = a guide). For x+y, a guide would be:
"x+y = <some intermediate form> = K=19 EML tree." But we don't
KNOW the intermediate form — that's what we're searching for.

### 5. Lakeroad/Churchroad (UW, ASPLOS 2024)

E-graph rewrites decompose designs, then SMT synthesis constructs
implementations that no rewrite rule would produce. The e-graph
identifies subexpressions to synthesize; the SMT solver fills in
the implementation.

**Relevance:** We could use a similar architecture: the e-graph
identifies "holes" in the EML lowering (places where a shorter form
might exist), and an external synthesizer searches for EML trees
that fill the hole.

## What Would This Look Like for EML?

### Option A: Ruler-style enumeration with exact evaluation

1. Enumerate EML trees bottom-up (as we started doing)
2. Evaluate each tree on EXACT test points (not f64)
3. Group trees by their evaluation signature
4. Trees with the same signature as x+y are candidates
5. Verify candidates algebraically (in the e-graph or Lean)

**Exact evaluation:** Use Lean's exact complex arithmetic (from Mathlib)
to evaluate EML trees on specific algebraic inputs. E.g., evaluate at
x=2, y=3 (exact rationals). If the EML tree gives 5 = x+y, it's a
candidate. Test on multiple inputs to filter false positives.

**Scale:** At K≤19 with 3 leaves, there are ~12M trees. Evaluating
each on 5 inputs takes ~60M evaluations. This is feasible in a compiled
Lean program or Rust, but not in egglog's interpreted rules.

### Option B: SMT-guided merge during saturation

1. Run normal equality saturation (our current approach)
2. After each iteration, query an SMT solver for pairs of e-classes
   that might be equal but haven't been merged
3. Merge pairs that the solver confirms are equal

**SMT theory:** Need a theory of exp/ln over reals. dReal handles
this with delta-satisfiability. Z3 doesn't natively support exp/ln.

**Scale:** Pairwise queries are O(n²) in the number of e-classes.
With 854 eml-node classes at 20 iterations, that's ~365K queries.
Each query checks "∀x,y > 0. eml_tree(x,y) = x+y" which is a
universally quantified formula over nonlinear transcendental functions.
This is HARD for any SMT solver.

### Option C: Lean-based evaluation oracle

1. Enumerate EML trees (in Lean, not egglog)
2. For each tree, compute its value at specific exact inputs
3. Filter candidates that match x+y at all test points
4. Feed surviving candidates into the e-graph for algebraic verification

**Advantage:** Lean's exact arithmetic avoids f64 imprecision.
**Advantage:** Enumeration in compiled Lean is much faster than egglog's interpreted rules.
**Advantage:** Candidates are verified in the e-graph (algebraically sound).
**Disadvantage:** Implementing EML tree evaluation in Lean.

### Option D: Hybrid egglog + external search

1. Use egglog for what it's good at: algebraic simplification and lowering
2. Use an external program (Rust or Lean) for enumeration + evaluation
3. The external program finds candidate trees, feeds them to egglog
4. Egglog verifies equivalence algebraically

This is the architecture used by Herbie (multi-phase) and
Lakeroad/Churchroad (egglog + SMT synthesis).

## Recommendation

Option C (Lean-based evaluation oracle) aligns best with the project:
- No f64 (uses Mathlib exact arithmetic)
- Leverages existing Lean infrastructure
- The e-graph handles algebraic verification
- The search is external and bounded

Option D (hybrid) is the production architecture — the Lean harness
orchestrates egglog for optimization and Lean for verification.
