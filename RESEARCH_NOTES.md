# Research: SMT-Guided E-Graph Search

> **Note:** This is a chronological research log. Early sections reference
> Lean 4 and Lake, which were the original implementation. The project was
> later rewritten to pure Rust (Cargo workspace). References to "Lean harness",
> "lake exe", etc. reflect the state at the time of writing, not the current
> architecture.
>
> **Current status lives in `docs/research/README.md` and
> `docs/research/ONBOARDING.md`.** Treat "most important next step" claims in
> this file as historical unless they are repeated in those current guides.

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

## Recommendation (original)

Option C (Lean-based evaluation oracle) aligns best with the project:
- No f64 (uses Mathlib exact arithmetic)
- Leverages existing Lean infrastructure
- The e-graph handles algebraic verification
- The search is external and bounded

Option D (hybrid) is the production architecture — the Lean harness
orchestrates egglog for optimization and Lean for verification.

---

# Algebraic Approaches: Deep Dive (2026-04-14)

## Key Decidability Result

**Functional equality of exp/ln expressions IS decidable.** Richardson's
undecidability theorem (1968) requires sin or abs — it does NOT apply to
pure {exp, ln, +, -, *, /} expressions. Three independent lines confirm this:

1. **Van der Hoeven (2006):** Zero-testing for exp-log formal power series
   is decidable. If an exp-log expression of size n is not identically zero,
   some Taylor coefficient of order ≤ 2^{2^{O(n)}} is nonzero. Doubly
   exponential worst-case, but practical cases need far fewer coefficients.
   Ref: "Complexity bounds for zero-test algorithms"

2. **Wilkie (1996):** (ℝ, +, *, exp) is model-complete and o-minimal.
   Quantifier elimination to existential form. No pathological sets.

3. **Macintyre-Wilkie (1996):** Th(ℝ, +, *, exp) is decidable IF Schanuel's
   conjecture holds. Schanuel is unproven but widely believed and verified
   for all known cases.

**For our problem** — "is this EML tree equal to x+y for all positive real
x, y?" — this is a functional identity, not a constant problem. It falls
squarely in van der Hoeven's decidable fragment. We do NOT need Schanuel.

## Approach 1: Formal Power Series at (0, 1) — THE KEY INSIGHT

Expand EML trees as Taylor series around (x₀, y₀) = (0, 1).

**Why (0, 1)?** Because exp(0) = 1 and ln(1) = 0 are RATIONAL. This means:
- Leaf "1" → constant 1 (rational)
- Leaf "x" → 0 + 1·x (rational coefficients)
- Leaf "y" → 1 + 1·(y-1) (rational coefficients)
- exp(f) → rational coefficients via recurrence: c_n = (1/n) Σ k·f_k·c_{n-k}
- ln(g) → rational coefficients via recurrence: c_n = (1/g₀)(g_n - (1/n) Σ k·c_k·g_{n-k})

**ALL coefficients of every EML tree at (0,1) lie in ℚ.**
No transcendentals. Exact rational arithmetic. No f64.

**For target x+y**, the series is: 1 + x + (y-1), meaning:
- Constant term = 1
- ∂/∂x = 1
- ∂/∂y = 1
- ALL second-order and higher coefficients = 0

**Pruning power:** Each coefficient checked eliminates a huge fraction
of candidates. Most EML trees fail at the constant term. Checking through
degree 3-4 (~15 coefficients in two variables) eliminates virtually all.

**Soundness:** Two analytic functions agreeing on a convergent power series
in a neighborhood are identical on their common domain. Convergence radius
of ln around y=1 is finite but irrelevant for identity testing.

**Coefficient bound:** For EML trees of size K, checking ~K coefficients
should suffice in practice. The doubly-exponential worst case from van der
Hoeven is for pathological expressions, not structured EML trees.

### Implementation plan

```
for each EML tree T of size K:
  compute Taylor coefficients of T at (0,1) using ℚ arithmetic:
    c₀₀ = T(0, 1)                    # must equal 1
    c₁₀ = ∂T/∂x(0, 1)               # must equal 1
    c₀₁ = ∂T/∂y(0, 1)               # must equal 1
    c₂₀ = ∂²T/∂x²(0, 1) / 2         # must equal 0
    c₁₁ = ∂²T/∂x∂y(0, 1)            # must equal 0
    c₀₂ = ∂²T/∂y²(0, 1) / 2         # must equal 0
    ...
  if all match → candidate (verify algebraically)
```

The recurrences are compositional: compute bottom-up from leaves to root.
Each node combines its children's coefficient vectors.

## Approach 2: Transseries as Asymptotic Algebraic Sieve

Every EML tree defines an element of the Hardy field of exp/log germs at
infinity, with a unique transseries expansion. Key facts:

- **Comparison** is determined by the leading transmonomial — you don't
  need the full infinite series.
- x+y grows linearly (as x, for x >> y). Most EML trees grow as
  exp(exp(…)) or log(log(…)).
- Computing the leading transmonomial is O(K) per tree.
- **This eliminates ~99% of candidates** before any coefficient work.

### Two-phase sieve

**Phase 1 (asymptotic):** Compute leading transmonomial of each candidate.
Reject anything not asymptotic to x as x→∞ with y fixed. Cost: O(K) per
tree, symbolic, exact.

**Phase 2 (Taylor):** For survivors, compute Taylor coefficients at (0,1)
through degree 3-4. Exact ℚ arithmetic. Eliminates nearly all remaining.

**Phase 3 (verification):** For the handful of survivors, verify equality
using Gröbner bases (Approach 3) or the e-graph.

## Approach 3: Gröbner Basis Verification

For each candidate EML tree, encode exp/ln as polynomial constraints:

- Fresh variable E_a for exp(a) with relation E_a · E_{-a} = 1
- Fresh variable L_b for ln(b) with relation E_{L_b} = b
- eml(a, b) = E_a - L_b
- Target: T(x, y) - (x + y) = 0

Then "does T = x+y?" becomes polynomial ideal membership, solvable via
Gröbner bases in SageMath, Singular, or Macaulay2.

**Completeness:** Under Schanuel's conjecture, for generic x, y the only
algebraic relations among {x, y, exp(x), exp(y), ln(x), ln(y)} are the
defining ones. So the Gröbner basis approach is complete: it catches all
true equalities.

**Soundness:** Unconditional. Every equality derived this way is a
consequence of the defining properties of exp and ln.

This serves as the VERIFIER for candidates found by the FPS sieve.

## Approach 4: Tree Automata Intersection

E-graphs are deterministic finite tree automata (DFTAs). This enables:

1. Build automaton A accepting "all EML trees with K ≤ 19 leaves"
   (a regular tree language — bound the size)
2. Build automaton B from the e-graph's e-class for x+y
3. Compute L(A) ∩ L(B) via standard product construction
4. Non-emptiness is decidable in polynomial time

**Key insight:** This reframes our problem as a language intersection
problem with well-known polynomial algorithms. Nobody has implemented
this for equality saturation — it would be a research contribution.

**Limitation:** Automaton B only contains terms the e-graph has discovered.
If the K=19 tree was never constructed by rewrites, it won't be in B.
Tree automata intersection helps EXTRACT known-equivalent small trees,
but doesn't DISCOVER new equivalences. Must be combined with other
approaches that grow the e-graph (e.g., adding FPS-verified candidates).

Ref: Willsey et al. egg discussion #104; Remy Wang, "E-Graphs, VSAs,
and Tree Automata Rosetta Stone"

## Approach 5: Missing Rewrite Rules

Several collapse rules are absent from the current system:

1. **Add(Log(a), Log(b)) → Log(Mul(a, b))**
   Reverse of ln(a·b) = ln(a) + ln(b). Creates sharing opportunities.

2. **Sub(Log(a), Log(b)) → Log(Div(a, b))**
   The identity ln(a) - ln(b) = ln(a/b). Missing entirely.

3. **Exp(a) - Exp(b) → Mul(Exp(b), Sub(Exp(Sub(a, b)), One))**
   Factoring exp(a) - exp(b) = exp(b)·(exp(a-b) - 1). In EML terms,
   eml(a, exp(b)) = exp(b)·(exp(a-b) - 1). Creates multiplicative
   decomposition the current rules never construct.

4. **Mul(Exp(a), Exp(b)) → Exp(Add(a, b))**
   Reverse collapse direction. The expand direction exists but not this.

These should be added to the simplify/lower rulesets and tested for
whether they close or narrow the gap.

## Approach 6: Ruler/Enumo Rule Discovery

Ruler (Nandi et al., OOPSLA 2021) and Enumo (Pal et al., OOPSLA 2023)
automatically infer rewrite rules from a grammar + interpreter:

1. Enumerate terms bottom-up from the EML grammar
2. Evaluate on test inputs (exact ℚ, not f64) to identify equivalences
3. Extract rewrite rules from discovered equivalences
4. Add rules to the e-graph and re-run saturation

This could discover the missing rules that bridge K=25 → K=19.
Enumo improves on Ruler with programmable enumeration strategies.
Both are open-source.

## Approach 7: Sketch-Guided Synthesis

Create template EML trees with holes and solve via constraint propagation:

```
eml(eml(?, ?), eml(?, ?))     # depth-2 sketch, up to 4 subtrees
```

Fill holes with leaves or sub-sketches such that the result equals x+y.
The FPS coefficient matching from Approach 1 provides the constraints:
each hole's coefficients must satisfy specific rational equations.

This avoids full enumeration — we only check structured templates.
Related work: Churchroad (Smith et al., 2024), Sketch-Guided EqSat
(Koehler, 2021).

## Approach 8: Babble (Anti-Unification on E-Graphs)

Babble (Cao et al., POPL 2023) implements anti-unification directly on
e-graphs to discover common structure across e-classes. Could identify
shared patterns across existing EML trees and synthesize shorter forms.
Open-source at github.com/dcao/babble.

## Approach 9: Counterexample-Guided E-Graph Synthesis (CEGS)

CE-graphs (SMT 2025 workshop): build e-graphs from counterexamples that
prune the synthesis search space. Loop: propose candidate → verify →
if wrong, build CE-graph → intersect with search space. Directly
addresses finding terms not reachable by rewriting.

---

# Adversarial Review (2026-04-14)

## CRITICAL: "All coefficients at (0,1) lie in ℚ" is FALSE

The claim in Approach 1 is wrong for general EML trees. Trace through:

- `eml(x, y) = exp(0) - ln(1) = 1 - 0 = 1` — rational ✓
- `eml(1, y) = exp(1) - ln(1) = e` — **TRANSCENDENTAL** ✗
- `eml(y, y) = exp(1) - ln(1) = e` — transcendental ✗
- `eml(eml(1,y), y) = exp(e) - ln(1) = exp(e)` — tower of transcendentals ✗

The rationality claim holds ONLY when every subtree's constant term is 0
(in exp position) or 1 (in ln position). That's a restricted subclass.
Most K=19 candidates will have intermediate values like e, exp(e),
exp(exp(e)), etc. Coefficients live in ℚ(e, exp(e), exp(exp(e)), ...).

### Can we still compare coefficients?

YES, with care. Under Schanuel's conjecture, iterated exponentials
{e, exp(e), exp(exp(e)), ...} are algebraically independent over ℚ.
So ℚ(e, exp(e), ...) ≅ ℚ(t₁, t₂, ...) — a purely transcendental
extension. Coefficients become rational functions in formal indeterminates,
and comparison is structural (polynomial identity testing).

**Soundness of the filter:**
- If coefficients agree as formal polynomials in the t_i → tree IS equal
  to x+y (by analyticity). UNCONDITIONAL.
- If coefficients disagree as formal polynomials → tree is NOT equal,
  UNLESS there is an unknown algebraic relation among {e, exp(e), ...}
  violating Schanuel. For practical purposes this is as good as certain,
  but strictly speaking it's conditional on Schanuel.

**For PRUNING this is fine:** false negatives (wrongly discarding a valid
tree) would require Schanuel to be false for specific iterated exponentials.
If we're conservative (keep anything we can't disprove), the filter is
unconditionally sound.

### Corrected coefficient field

Replace "ℚ arithmetic" with:

```
Coefficients live in ℚ[t₁, t₂, ..., t_m] / (relations)

where t_i are formal indeterminates representing the transcendental
constants {e, exp(e), exp(exp(e)), ...} that appear in intermediate
tree evaluations at the base point.

Under Schanuel: relations = {} (empty ideal), comparison is trivial.
Without Schanuel: treat as ℚ[t₁, ..., t_m], comparison by polynomial
identity. Sound for pruning (conservative: false positives but no
false negatives).
```

## CRITICAL: ln(0) singularity at base point (0, 1)

Leaf x evaluates to 0. Any tree with x as the SECOND argument of eml
computes ln(0) = -∞ (extended-real) or undefined (strict).

- `eml(y, x) = exp(1) - ln(0)` → UNDEFINED/+∞
- `eml(1, x) = exp(1) - ln(0)` → UNDEFINED/+∞

A large fraction of trees hit this. The Taylor expansion does not exist
at points where ln has a singularity.

### Fixes

**Option A: Use base point (1, 1).** All leaves evaluate to 1.
No ln(0). But x+y = 2, and many intermediate values involve e.
Coefficients in ℚ(e, exp(e), ...) as above.

**Option B: Use base point (1, 2).** Leaves: x=1, y=2, 1=1.
x+y = 3. ln(2) is transcendental but well-defined. Coefficients
in ℚ(e, ln 2, exp(2), exp(ln 2), ...) = ℚ(e, ln 2, exp(2), 2, ...).
Note: exp(ln 2) = 2 is algebraic! So some towers collapse.

**Option C: Handle singularities per-tree.** For each tree, compute
which leaves appear in ln positions. Choose a per-tree base point
that avoids all singularities. This works but complicates the
implementation (no single precomputed target to compare against).

**Recommended: Option A (base point (1, 1)).** Avoids all singularities.
Accept that coefficients are in ℚ(e, exp(e), ...) and use structural
comparison. Still exact, still algebraic, just not as clean as "ℚ."

At (1, 1), x+y = 2. Target series:
- Constant = 2
- ∂/∂x = 1, ∂/∂y = 1
- All higher = 0

## CRITICAL: Tree automata intersection does NOT solve the construction gap

This was noted as a "limitation" but should be a disqualification.
Automaton B encodes the e-graph, which only contains terms reachable via
rewrites. The K=19 tree is NOT in the e-graph. So L(A) ∩ L(B) = ∅ even
though K=19 exists.

Tree automata intersection is useful AFTER we grow the e-graph with
externally-discovered candidates. It is NOT a discovery mechanism.

**Downgrade to: auxiliary tool, not a primary approach.**

## MODERATE: Transseries filter needs multiple regimes

"Compute leading transmonomial as x→∞ with y fixed" is one asymptotic
regime. But x+y is symmetric-ish — different EML trees might match x+y
in one regime but not another. Need at least:

1. x → ∞, y fixed → must be ~ x
2. y → ∞, x fixed → must be ~ y
3. x, y → ∞ with x = y → must be ~ 2x

Each regime independently prunes. The "99% eliminated" claim is
plausible for regime 1 alone, but not verified. Combined regimes
are strictly stronger.

## MODERATE: Gröbner basis scalability

K=19 tree → ~9 internal nodes → ~12 variables, ~9 equations.
Single verification: fast (milliseconds in SageMath).
Enumeration-scale (12M candidates): 12M × 1ms = ~3 hours.

**Verdict:** Use for VERIFICATION of FPS survivors, not as a filter.
The pipeline is: asymptotic → FPS → Gröbner, each stage reducing
the candidate count by orders of magnitude.

## MODERATE: van der Hoeven bound is doubly exponential

The worst-case bound for zero-testing is 2^{2^{O(n)}} coefficients.
For K=19, this could be astronomical. The claim "~K coefficients
should suffice in practice" is unsupported.

**Mitigation:** For FILTERING, we don't need completeness. If 10
coefficients kill 99.99% of candidates, that's good enough — the
handful of survivors get Gröbner basis verification. The doubly
exponential bound is for DECIDING identity, not for FILTERING.

## MINOR: Missing rewrite rules — uncertain impact

Rules 1-4 in Approach 5 are algebraically correct and worth testing.
But:
- They increase e-graph size, potentially causing blowup
- No guarantee they bridge the specific K=25 → K=19 gap
- The gap might require a decomposition no single rule captures

Test them, but don't expect a miracle.

## Revised Assessment

| Approach | Status | Role in pipeline |
|----------|--------|-----------------|
| Asymptotic filter (Approach 2) | Valid | Phase 1: coarse sieve, ~99% rejection |
| FPS at (1,1) (Approach 1, corrected) | Valid with caveats | Phase 2: fine sieve, coefficients in ℚ(e,...) |
| Gröbner verification (Approach 3) | Valid | Phase 3: final proof of equality |
| Missing rules (Approach 5) | Worth trying | Quick experiment, might narrow gap |
| Ruler/Enumo (Approach 6) | Valid | Systematic rule discovery |
| Sketch synthesis (Approach 7) | Valid | Reduces search space structurally |
| Tree automata (Approach 4) | DOES NOT SOLVE GAP | Auxiliary only, after e-graph grown |
| Babble (Approach 8) | Speculative | Might find patterns, unproven |
| CEGS (Approach 9) | Valid | Modern alternative to FPS pipeline |

## Corrected Recommendation

### The pipeline (in order of implementation):

**1. Add missing rules (Approach 5, ~1 hour).** Quick test. If K drops,
celebrate. If not, proceed.

**2. Asymptotic pre-filter (Approach 2, ~1 week).** Implement in Lean/Rust.
Compute growth class of each EML tree in 3 regimes. Reject non-linear.
This is O(K) per tree and purely structural.

**3. FPS coefficient sieve at (1,1) (Approach 1 corrected, ~2 weeks).**
Implement multivariate Taylor expansion with coefficients in ℚ[t₁,...,t_m].
Use structural comparison (polynomial identity in formal transcendentals).
Prune against x+y = 2 + (x-1) + (y-1). Sound under Schanuel for pruning;
unconditionally sound for confirmation.

**4. Gröbner basis verification (Approach 3, ~1 week).** SageMath script.
Verify each FPS survivor. Provides algebraic certificate.

**5. Feed into egglog.** Insert verified K=19 tree (if found) as a new
term. The e-graph then extracts it naturally.

### Risk: what if K=19 doesn't exist (for positive reals)?

The paper found K=19 via IEEE f64. What if the f64 evaluation is a false
positive? What if the K=19 tree works for f64 but not for exact reals
(e.g., relies on overflow/underflow behavior)?

This is low-probability but worth noting. If our exact pipeline finds
NO candidates at K≤19, that would be a genuine scientific result:
the paper's K=19 might be an artifact of floating-point arithmetic.

### Risk: enumeration scale at K=19

~12M trees at K≤19 with 3 leaves. Even with the asymptotic filter,
if 1% survive that's 120K trees needing FPS computation. If FPS
takes 1ms per tree (rational polynomial arithmetic), that's 2 minutes.
Manageable. But if FPS takes 100ms per tree (deep transcendental towers
in large trees), it's 3+ hours. Need to prototype early to assess.

---

# Second Pass: Deeper Analysis (2026-04-14)

## The "Target is Rational" Observation

At base point (1,1), the target x+y evaluates to 2 — a rational number.
But most EML tree values at (1,1) are TRANSCENDENTAL. Trace:

Level 0 (leaves at (1,1)): all evaluate to 1.
Level 1 (single eml): eml(1, 1) = exp(1) - ln(1) = e ≈ 2.718
Level 2: eml(e, 1) = exp(e) ≈ 15.15;  eml(1, e) = e - 1 ≈ 1.718
         eml(e, e) = exp(e) - 1 ≈ 14.15
Level 3: exp(exp(e)), exp(e-1), exp(exp(e)-1), e-ln(exp(e)), ...

Getting T(1,1) = 2 (rational) from compositions of exp/ln starting from 1
requires PRECISE CANCELLATION of transcendentals. By Schanuel's conjecture,
iterated exponentials {e, exp(e), exp(exp(e)), ...} are algebraically
independent over ℚ. This means the ONLY way to reach 2 is through
structural cancellations like:
- exp(ln(2)) = 2 — but ln(2) must itself be built from EML trees
- a - b where a, b are equal transcendentals plus a rational remainder

This makes the constant-term filter EXTREMELY powerful: out of ~12M trees
at K≤19, very few will have T(1,1) = 2 because it requires algebraic
miracles in the transcendental tower.

## Worked Example: Taylor Coefficients at (1, 1)

Notation: for a function f(x,y), its signature is the tuple
  sig(f) = (f₀, f_x, f_y, f_xx, f_xy, f_yy, ...)
evaluated at (1,1), where subscripts denote partial derivatives.

**Target:** sig(x+y) = (2, 1, 1, 0, 0, 0, ...)

**Leaves at (1,1):**
- sig(x) = (1, 1, 0, 0, 0, 0, ...)
- sig(y) = (1, 0, 1, 0, 0, 0, ...)
- sig(1) = (1, 0, 0, 0, 0, 0, ...)

Note: all three leaves have the SAME constant term (1). They differ
only in first-order derivatives. This means the constant-term filter
ALONE cannot distinguish leaf types — we need at least first-order.

**eml(L, R) = exp(L) - ln(R) derivative formulas:**

Let L₀ = L(1,1), R₀ = R(1,1). Then:

Value:    exp(L₀) - ln(R₀)
∂/∂x:    exp(L₀)·L_x - R_x/R₀
∂/∂y:    exp(L₀)·L_y - R_y/R₀
∂²/∂x²:  exp(L₀)·(L_xx + L_x²) + R_x²/R₀² - R_xx/R₀
∂²/∂x∂y: exp(L₀)·(L_xy + L_x·L_y) + R_x·R_y/R₀² - R_xy/R₀
∂²/∂y²:  exp(L₀)·(L_yy + L_y²) + R_y²/R₀² - R_yy/R₀

**Size-3 trees (one eml node, two leaves):**

All have L₀ = R₀ = 1 (all leaves are 1 at (1,1)).
Value = exp(1) - ln(1) = e for ALL size-3 trees.

But first derivatives differ:
- eml(x, y): (e, e·1 - 0/1, e·0 - 1/1) = (e, e, -1, ...)
- eml(y, x): (e, e·0 - 1/1, e·1 - 0/1) = (e, -1, e, ...)
- eml(x, x): (e, e·1 - 1/1, 0) = (e, e-1, 0, ...)
- eml(y, y): (e, 0, e·1 - 1/1) = (e, 0, e-1, ...)
- eml(x, 1): (e, e, 0, ...); eml(1, x): (e, -1, 0, ...)
- eml(y, 1): (e, 0, e, ...); eml(1, y): (e, 0, -1, ...)
- eml(1, 1): (e, 0, 0, ...)

9 distinct first-order signatures. All have constant e (transcendental).

**For size-5 roots eml(size-3, leaf) or eml(leaf, size-3):**

Case eml(size-3, leaf): L₀ = e, R₀ = 1.
Value = exp(e) - ln(1) = exp(e) ≈ 15.15. NOT 2. ✗

Case eml(leaf, size-3): L₀ = 1, R₀ = e.
Value = exp(1) - ln(e) = e - 1 ≈ 1.718. NOT 2. ✗

**No size-5 tree produces value 2.** This is already strong pruning!

For value 2 to appear, we need exp(L₀) - ln(R₀) = 2 where L₀ and R₀
are achievable EML subtree values at (1,1). The achievable values grow:

  Size 1: {1}
  Size 3: {e}
  Size 5: {exp(e), e-1}
  Size 7: {exp(exp(e)), exp(e-1), exp(e)-1, e-ln(exp(e)-1), ...}

For each size k, we get at most O(|V(k/2)|²) new values. The question
is: at what size does VALUE 2 FIRST BECOME ACHIEVABLE?

## DP Over Signatures: The Key Algorithmic Idea

Instead of enumerating all ~12M trees and filtering, enumerate SIGNATURES.

**Definition:** A degree-d signature is a tuple of Taylor coefficients
(c₀, c_{10}, c_{01}, c_{20}, c_{11}, c_{02}, ...) through total degree d,
where coefficients live in ℚ[t₁, t₂, ..., t_m] (polynomials in formal
transcendental indeterminates).

**Algorithm:**

```
S[1] = {sig(x), sig(y), sig(1)}     # 3 leaf signatures

for k = 3, 5, 7, ..., 19:           # odd sizes only (binary trees)
  S[k] = {}
  for k₁ + k₂ = k - 1:             # split into two subtrees
    for (s₁, s₂) in S[k₁] × S[k₂]:
      s_new = compose_eml(s₁, s₂)   # apply exp/ln Taylor formulas
      S[k].add(s_new)

  # Early termination: if target sig not achievable, stop
  # Pruning: remove signatures that can't possibly lead to target
```

**Complexity estimate:**
- |S[1]| = 3
- |S[3]| = 9 (3 × 3 leaf pairs)
- |S[5]| ≤ 9·3 + 3·9 = 54, probably ~30 after dedup
- |S[7]| ≤ 30·3 + 9·9 + 3·30 = 90+81+90 = 261, probably ~150
- Growth rate: roughly 3× per step if many collisions, up to 10× if few
- At K=19 (step 9): conservatively ~3⁹ ≈ 20K signatures
- DP cost at step 9: ~20K × 20K = 400M pair evaluations (feasible in Rust)

**Key advantage:** We only materialize trees for signatures matching the
target. The 12M trees never need to be enumerated. We just track which
signature achieves the target and backtrack to find the tree.

**But:** the coefficient field ℚ[t₁, ...] grows with tree depth.
At depth 5 (K≈19), polynomials might have ~10 indeterminates and
degree ~5, giving coefficient vectors with ~250 terms. This is
manageable for rational polynomial arithmetic in Rust but not trivial.

**Optimization: truncated signatures.** Use degree-2 signatures for the
initial DP (6 coefficients), then refine candidates with higher degrees.
At degree 2, the signature space is smaller, the DP is cheaper, and
we filter more aggressively later.

## Signature Collision Analysis

The DP's efficiency depends on how many distinct signatures exist at
each size. If distinct signatures grow exponentially with tree size,
the DP doesn't save much vs. full enumeration.

**Claim: signature growth is MUCH slower than tree count growth.**

Reason: many structurally different trees compute the same function
(and thus have the same signature). Examples:
- eml(x, eml(1,1)) and any other tree with the same Taylor expansion
- Trees that differ in unreachable branches

Also, the constraint that coefficients must lie in the specific
polynomial ring ℚ[t₁, ...] limits the number of possible signatures.
At degree d with m indeterminates, each coefficient is a polynomial
with at most C(m+d, d) monomials, each with a rational coefficient.
Two signatures collide when their polynomial coefficients are identical
for ALL Taylor terms through degree d.

**Empirical question:** How many distinct signatures exist at each K?
This can be computed exactly for small K and estimated for K≤19.
Even pessimistic estimates (10× growth per step) give ~10⁵ signatures
at K=19, vs. ~10⁷ trees.

## Which Missing Rules Actually Matter?

After auditing all rules:

**1. Add(Log(a), Log(b)) → Log(Mul(a, b)): GENUINELY MISSING.**
The existing direction is: Mul(a, b) → Exp(Add(Log(a), Log(b))).
The REVERSE collapse is absent. This means the e-graph can EXPAND
Mul into Exp(Add(Log, Log)) but can never COLLAPSE Add(Log, Log)
back into Log(Mul). This is a one-way street that prevents the
e-graph from discovering that Log(a) + Log(b) = Log(a·b), which
could create sharing and shorter forms.

Adding this rule should go in the `simplify` ruleset (it collapses
semantic nodes into fewer nodes). Guard: `positive(a) ∧ positive(b)`
to ensure ln(a·b) = ln(a) + ln(b) is sound.

**2. Sub(Log(a), Log(b)) → Log(Div(a, b)): GENUINELY MISSING.**
Same story. The expand direction `Div → Exp(Sub(Log, Log))` exists.
The collapse `Sub(Log(a), Log(b)) → Log(Div(a, b))` doesn't.
Guard: `positive(a) ∧ positive(b)`.

**3. Mul(Exp(a), Exp(b)) → Exp(Add(a, b)): MISSING FROM MAIN LAYERS.**
Present in bench_bottomup.egg but NOT in production layer2_arithmetic.egg.
This is the collapse direction of `Exp(Add(a,b)) → Mul(Exp(a), Exp(b))`.
Should be added to the `simplify` ruleset.

**4. Div(Exp(a), Exp(b)) → Exp(Sub(a, b)): MISSING FROM MAIN LAYERS.**
Also only in bench_bottomup.egg. Same treatment.

**5. Exp(a) - Exp(b) factoring: NOT PRESENT ANYWHERE.**
exp(a) - exp(b) = exp(b)·(exp(a-b) - 1). In EML terms:
eml(a, exp(b)) = exp(b)·(exp(a-b) - 1). This is a factoring identity
that could create new decomposition paths. But it introduces Mul, which
then requires further lowering. Net benefit is unclear — test empirically.

**Assessment:** Rules 1-4 are low-risk, correct, and should be added.
Rule 5 is speculative. The impact on K=25 for x+y is uncertain — these
rules create new PATHS through the rewrite graph but may not reach K=19.

## Base Point Choice: (1, 1) vs. Others

**At (1, 1):**
- All leaves = 1 (indistinguishable at zeroth order)
- No ln(0) singularities ✓
- Target x+y = 2 (rational, strong filter)
- Transcendentals: e, exp(e), exp(exp(e)), ... (tower grows with depth)
- Pro: transcendental target value 2 is very hard to hit → powerful pruning
- Con: leaf indistinguishability at zeroth order

**At (2, 3):**
- Leaves: x=2, y=3, 1=1 (all distinguishable!)
- Target x+y = 5 (rational)
- No ln(0) (all leaves > 0)
- Transcendentals: e², e³, ln(2), ln(3), exp(e²), ... (more varied)
- Pro: leaves are distinguishable from zeroth order → faster pruning
- Con: more transcendental indeterminates → larger polynomial ring

**Recommendation: Use (2, 3) as primary base point.** The leaf
distinguishability at zeroth order is crucial for early pruning. With
(1,1) we can't distinguish the three leaf types until first derivatives,
meaning the DP produces more spurious signatures at each level.

At (2, 3): sig(x) = (2, 1, 0, ...), sig(y) = (3, 0, 1, ...), sig(1) = (1, 0, 0, ...).
Size-3 trees now have DISTINCT constant terms:
- eml(x, y) = exp(2) - ln(3) ≈ 6.29
- eml(y, x) = exp(3) - ln(2) ≈ 19.38
- eml(x, 1) = exp(2) ≈ 7.39
- eml(1, y) = 1 - ln(3) ≈ -0.10
- etc.

ALL nine size-3 values are now distinct even at zeroth order.
With (1,1) all nine had the same value e. Much better!

**Caveat:** the polynomial ring ℚ[e², e³, ln 2, ln 3, ...] has more
generators than ℚ[e, exp(e), ...] from the (1,1) base. But under
Schanuel, {e², e³, ln 2, ln 3} are algebraically independent
(Lindemann-Weierstrass gives that e², e³ are algebraically independent;
Schanuel extends to the full set). The extra generators increase
polynomial comparison cost slightly but improve pruning significantly.

## Extended-Real Semantics in the DP

Some valid EML trees use extended-real semantics internally:
- NegInf as a leaf: ln(0) = -∞, exp(-∞) = 0
- PosInf as intermediate: exp(large) = ∞ in limit

For the DP, handle NegInf as a special symbol in signatures:
- sig(NegInf) = (-∞, 0, 0, ...) — special constant, zero derivatives
- eml(a, exp(NegInf)): eml(a, 0) involves ln(0) = -∞
  → value = exp(a₀) - (-∞) = +∞ (unless a₀ = -∞ cancels)
- eml(NegInf, b): exp(-∞) = 0, so value = 0 - ln(b₀) = -ln(b₀)

These paths produce finite results ONLY when ±∞ cancel. Such cancellations
are structural (e.g., exp(-∞) = 0 eating a term) and can be tracked
symbolically without Taylor expansion. They are a separate class from
the analytic trees and should be enumerated separately in the DP.

**In the DP:** Maintain two kinds of signatures:
1. **Analytic signatures:** Taylor coefficients in ℚ[t₁, ...]. For trees
   that are smooth at the base point.
2. **Extended-real signatures:** Symbolic expressions involving ±∞.
   Tracked with a small set of structural rules (∞ - ∞ = indeterminate, etc.).

Trees with internal ±∞ that cancel to finite values get promoted to
analytic signatures after cancellation. This keeps the DP sound.

## Can We Determine When Value 2 First Becomes Achievable?

This is a fascinating number-theoretic question. The set of EML-achievable
values at (1,1) is:

  V₁ = {1}
  V₃ = {e}   (all eml(1,1) = e)
  V₅ = {exp(e), e-1}   (eml(e,1) and eml(1,e))
  V₇ = {exp(exp(e)), exp(e-1), exp(e)-1, e-ln(exp(e)-1),
         exp(e)-ln(e), e-ln(exp(e)), ...}

At each level, new values are {exp(a)-ln(b) : a ∈ V_prev, b ∈ V_prev}.

Under Schanuel, 2 ∉ V_k for small k because it would require an algebraic
relation among independent transcendentals. But at SOME k, cancellations
like exp(ln(2)) = 2 become constructible — provided ln(2) is itself
in V_prev.

Is ln(2) achievable? We need exp(a) - ln(b) = ln(2) for some achievable
a, b. This requires exp(a) = ln(2) + ln(b) = ln(2b). So a = ln(ln(2b)).
For b = 1: a = ln(ln(2)). Need ln(ln(2)) to be achievable. And so on.

This recursive dependency makes it genuinely hard to construct ln(2)
(or any specific transcendental) from the EML basis starting at (1,1).
The minimum tree size for computing x+y at SPECIFIC inputs like (1,1)
may be different from the minimum for computing x+y as a FUNCTION.

**Important distinction:** A tree T that equals x+y AS A FUNCTION
satisfies T(1,1) = 2. But the converse is false — a tree might happen
to evaluate to 2 at (1,1) without being x+y everywhere. The value-2
constraint is necessary but not sufficient. We need MULTIPLE constraints
(value + derivatives, or value at multiple points) for filtering.

## Alternative: Multi-Point Evaluation in ℚ[transcendentals]

Instead of Taylor expansion, evaluate each tree at several exact points:
- (2, 3) → target 5
- (3, 5) → target 8
- (7, 11) → target 18

At each point, the tree value lives in ℚ[exp(2), exp(3), exp(5), exp(7),
exp(11), ln(2), ln(3), ln(5), ln(7), ln(11), ...]. Under Schanuel,
all these are independent.

**Advantage:** Simpler to implement than full Taylor expansion.
Each evaluation is just recursive composition of exp/ln on formal
polynomial expressions.

**Disadvantage:** Fewer constraints per evaluation than a full Taylor
expansion. Need ~K evaluations for the same filtering power as degree-K
Taylor coefficients. But each evaluation is cheaper.

**Hybrid:** Use 3-4 evaluation points for coarse filtering in the DP,
then switch to full Taylor expansion for fine filtering of survivors.

## Structural Analysis of K=25 vs K=19

**K counts total nodes** (internal EML + leaves). A tree with n EML
nodes has n+1 leaves, so K = 2n+1. K=25 → 12 EML nodes, 13 leaves.
K=19 → 9 EML nodes, 10 leaves. Gap: 3 fewer EML nodes, 3 fewer leaves.

**The K=25 rewrite chain:**

```
Add(x, y)
→ Sub(x, Neg(y))                         # Add → Sub(a, Neg b)
→ Sub(x, Sub(Zero, y))                   # Neg → Sub(0, ·)
→ EML(Log(x), Exp(Sub(Zero, y)))         # outer Sub → EML(Log, Exp)
```

Then each piece expands:
- Log(x) → EML(1, EML(EML(1, x), 1)):  K=7 (3 EML + 4 leaves)
- Sub(Zero, y) → EML(Log(Zero), Exp(y))
  - Log(Zero) = NegInf in extended-real, but NegInf is :unextractable
  - In pure {1,eml}, Log(Zero) requires expanding Log(Sub(1,1))
  - This expansion costs ~10 nodes
- Exp(y) → EML(y, 1): K=3

**Where the waste is:**
1. The Log witness is expensive: K=7 per invocation. Used TWICE (once
   for Log(x), once for Log(Zero)).
2. The Zero = Sub(1,1) expansion adds overhead when NegInf unavailable.
3. The double-negation path (Add = Sub(·, Neg(·)) = Sub(·, Sub(0, ·)))
   creates a deeper tree than necessary.

**What K=19 likely avoids:** The K=19 tree (6 fewer nodes) probably:
- Avoids one of the two Log expansions (saving 6-7 nodes), OR
- Uses a direct decomposition of x+y that doesn't go through Sub/Neg, OR
- Shares structure via a different factoring (e.g., the exp difference
  identity exp(a)-exp(b) = exp(b)(exp(a-b)-1))

**The 3-EML-node reduction:** Going from 12 to 9 EML nodes means
removing 3 binary operations. This is significant — it means the
K=19 tree finds a fundamentally different decomposition, not just
a minor optimization of the same chain.

**Structural hypothesis:** The K=19 tree likely does NOT follow the
Add → Sub → Neg → EML chain at all. It probably constructs x+y via a
completely different route through the eml algebra, one that the rewrite
rules starting from Add(x,y) can never reach. This is the construction
gap — the K=19 tree is algebraically equivalent but structurally
unreachable from the initial term.

## Summary of Second Pass Findings

1. **The DP-over-signatures approach is the most promising algorithmic
   strategy.** It avoids enumerating 12M trees by working with the
   (much smaller) space of Taylor coefficient signatures. Complexity
   estimate: ~10⁵ signatures at K=19, vs. ~10⁷ trees.

2. **Use base point (2, 3) instead of (1, 1).** Leaf distinguishability
   at zeroth order dramatically reduces spurious DP states.

3. **Missing rules confirmed:** 4 collapse rules genuinely absent from
   production layers. Worth adding as a quick experiment.

4. **Extended-real paths need separate handling.** Trees with internal
   ±∞ form a structurally different class and should be enumerated
   separately in the DP, with symbolic ±∞ tracking.

5. **The "target is rational" property makes filtering very powerful.**
   Under Schanuel, achieving an integer from exp/ln compositions requires
   specific cancellations, which constrains the tree structure heavily.

6. **Multi-point evaluation is a simpler alternative to full Taylor
   expansion.** Can be used for coarse filtering in the DP, with Taylor
   as a refinement pass.

---

# Experimental Results (2026-04-14)

## Log Collapse Rules: K=25 → K=24 for x+y

Added two collapse rules to `layer2_arithmetic.egg`:

```lisp
(ruleset collapse)
; Add(Log(a), Log(b)) → Log(Mul(a, b))  [positive guards]
(rewrite (Add (Log a) (Log b)) (Log (Mul a b))
  :when ((positive a) (positive b)) :ruleset collapse)
; Sub(Log(a), Log(b)) → Log(Div(a, b))
(rewrite (Sub (Log a) (Log b)) (Log (Div a b))
  :when ((positive a) (positive b)) :ruleset collapse)
```

Schedule: `(repeat 1 collapse)` in the main loop, between lower and simplify.

**Result:** K=24 for x+y (verified with individual extraction). The batch
extraction in EmlSmoke still reports K=25 — this is an egglog extraction
artifact where batch extracting multiple targets influences later results.

**Attempted but failed:**
- Mul(Exp a, Exp b) → Exp(Add a b): caused O(N²) blowup (matched ALL
  pairs of Exp nodes, 1.4 GB in 5 minutes). Even with `repeat 1` in
  separate ruleset, 20 outer iterations compound the growth.
- Div(Exp a, Exp b) → Exp(Sub a b): same issue.

These rules are algebraically correct but catastrophic for e-graph size.
Would need `:subsume` or a match-limiting mechanism to be practical.

## Bottom-Up Enumeration in Egglog: Proof of Concept

Created depth-bounded enumeration via egglog rules:

```lisp
(function eml-depth (Expr) i64 :merge (min old new))
(rule ((eml-node la) (eml-node ra)
       (= da (eml-depth la)) (= db (eml-depth ra))
       (< da BOUND) (< db BOUND))
      ((EML la ra)) :ruleset enumerate)
```

**Depth 3 (K ≤ 15):**
- Phase-separated (enumerate first, then simplify): 78K → 234K tuples
- No K improvement (expected: K=19 needs depth ≥ 4)
- Completed in ~30 seconds

**Depth 4 (K ≤ 31):**
- Timed out at >5 minutes (even phase-separated)
- ~1000 eml-nodes at baseline → ~1M pairs per enumeration iteration
- Egglog's interpreted rule matching is O(N²) per join, too slow

**Conclusion:** Egglog-based enumeration scales to depth 3 (~10K trees)
but NOT to depth 4 (~1M trees). Finding K=19 requires an external
compiled program (Rust or Lean) for enumeration, with egglog used only
for verification of the final candidates.

## Egglog as Verifier: Feasible

The verification approach works: inject a candidate EML tree into the
e-graph, run saturation, check if it merges with the target's e-class.
The simplify rules (particularly Exp(Log(x)) = x) are sufficient to
discover the equivalence IF the candidate is genuinely equal.

This was confirmed implicitly: the depth-3 enumerated trees that WERE
equivalent to existing targets merged correctly. The issue is only scale,
not soundness.

## Updated K Results

| Target | K (no collapse) | K (with collapse) | Paper Search K |
|--------|-----------------|-------------------|----------------|
| x + y  | 25              | 24                | 19             |
| x * y  | 31              | 31 (unchanged)    | 17             |

The collapse rules saved 1 node for x+y but nothing for x*y. The
remaining gap (24 → 19 = 5 nodes) requires external enumeration.

## Extraction Order Bug

When extracting multiple targets in one `runProgram` call (batch
extraction), the egglog extractor makes suboptimal choices for later
targets. Extracting each target individually gives better (lower) K.

This is likely because the Bellman-Ford extractor is created once per
`run_program` batch and reused across extractions, with earlier extractions
influencing cost computation for later ones. The EmlSmoke harness should
extract one target at a time for accurate K values.

## Egglog Performance Analysis

**Release build:** YES — `cargo build --release` confirmed.

**mimalloc:** Was NOT enabled (FFI used `default-features = false` which
excludes the `bin` feature that includes mimalloc). Fixed by adding
`mimalloc = "0.1"` to the shim's Cargo.toml and setting `#[global_allocator]`.

**Rule engine vs compiled enumeration:** The enumeration rule
`(rule ((eml-node la) (eml-node ra) ...) ((EML la ra)))` compiles to a
Generic Join query. For a cross-product (no shared variables), GJ is
still O(N²) with full datalog overhead: hashing, delta tracking, index
lookups. A compiled Rust loop doing the same cross-product is ~100x faster.

**Scale analysis for depth-bounded enumeration:**

| Depth | New Trees | Total | Max K |
|-------|-----------|-------|-------|
| 1 | 9 | 12 | 3 |
| 2 | 135 | 147 | 7 |
| 3 | 21,465 | 21,612 | 15 |
| 4 | ~467,000,000 | ~467M | 31 |

Depth 4 has ~467M syntactically distinct trees. This is too many for ANY
e-graph approach — the bottleneck is combinatorial, not performance.
Even compiled Rust generating + inserting at 1M trees/sec would take
~8 minutes for insertion alone, and the e-graph would consume tens of GB.

**Conclusion:** Egglog is a verification engine, not an enumeration engine.
Its role should be: receive 1-10 candidate trees from an external search,
run saturation, check if candidates merge with the target's e-class.
The search itself must happen in compiled code with algebraic pruning.

---

# Third Pass: Adversarial Review of Proposed Architecture (2026-04-14)

## ERROR: Tree count is ~318M, not ~12M

The "~12M trees at K≤19" estimate is wrong. Correct count:

K = 2n+1. K=19 means n=9 EML nodes, 10 leaves. Binary tree shapes with
10 leaves: Catalan number C₉ = 4,862. Leaf labelings: 3¹⁰ = 59,049.
Trees at exactly K=19: 4,862 × 59,049 ≈ 287M.

Summing K=1 through K=19 (odd only):

| K  | n  | Leaves | Catalan | × 3^leaves | Cumulative |
|----|----|--------|---------|------------|------------|
| 1  | 0  | 1      | 1       | 3          | 3          |
| 3  | 1  | 2      | 1       | 9          | 12         |
| 5  | 2  | 3      | 2       | 54         | 66         |
| 7  | 3  | 4      | 5       | 405        | 471        |
| 9  | 4  | 5      | 14      | 3,402      | 3,873      |
| 11 | 5  | 6      | 42      | 30,618     | 34,491     |
| 13 | 6  | 7      | 132     | 288,684    | 323,175    |
| 15 | 7  | 8      | 429     | 2,814,669  | 3,137,844  |
| 17 | 8  | 9      | 1,430   | 28,146,690 | 31,284,534 |
| 19 | 9  | 10     | 4,862   | 287,016,138| 318,300,672|

**Total: ~318M trees at K ≤ 19.** This is 25× the earlier estimate.
Every scale analysis in this document that used "~12M" is off by >1 order
of magnitude. The ~12M figure came from extrapolating egglog's tuple
growth rate, which counts e-graph tuples (with merging), not distinct trees.

## CRITIQUE: The DP-over-signatures approach has a polynomial ring problem

The DP stores signatures as polynomials in ℚ[t₁, ..., t_m] where t_i
are formal transcendental indeterminates for values like e, exp(e), etc.

**The feedback loop:** The number of indeterminates m grows with the
number of distinct intermediate values at the base point, which grows
with the number of distinct signatures, which is the quantity the DP is
trying to reduce. If there are N distinct signatures, there are O(N)
distinct transcendental constants, requiring O(N) indeterminates. A
polynomial in O(N) indeterminates has O(N) terms even at degree 1.
Comparing two polynomials requires O(N) rational comparisons. For N²
pairs of signatures, this is O(N³) total work.

At N = 10⁵: O(10¹⁵) operations. **Not feasible.**

**The FPS approach inherits this problem.** Taylor coefficients are
polynomials in the same growing ring. The "simple" coefficient comparison
is actually polynomial identity testing in an enormous ring.

## BETTER: Multi-point evaluation is simpler and sufficient

Evaluate each tree at a few exact points like (2, 3), (3, 5), (7, 11).
At each point, the value is a polynomial expression in a FIXED set of
base transcendentals {exp(2), exp(3), ln(2), ln(3), exp(7), ln(11), ...}.

**Key difference from FPS:** The set of transcendental indeterminates is
determined by the EVALUATION POINTS, not by the trees. With 3 points,
each involving 2-variable exp/ln evaluations, we need ~12 base
transcendentals (exp and ln of each input coordinate). This is FIXED
regardless of tree count or signature count.

At each evaluation point, we compute a value in ℚ[t₁, ..., t₁₂] and
check if it equals the target (e.g., 5 at (2,3)). With 3-5 points and
structural comparison, this filters effectively.

**Advantage over FPS:**
- Fixed ring size (~12 indeterminates vs ~N)
- Simpler computation (recursive eval vs Taylor recurrence)
- Equally powerful (~10 constraints from 5 points ≈ degree-3 Taylor)
- Parallelizable per-point

**Multi-point should be the PRIMARY sieve, not an alternative.**

## CRITIQUE: The verification gap is real

We assume egglog can verify a candidate by injecting it and checking if
it merges with x+y. But this requires the simplify rules to derive the
equivalence in reverse (from the K=19 tree back to x+y).

If the FORWARD direction (x+y → K=19) requires rules the e-graph lacks
(the construction gap), the REVERSE direction might also require rules
the e-graph lacks (the verification gap).

Evidence: the collapse rules helped (K=25 → K=24), meaning the rules
are demonstrably incomplete even for modest simplifications. A K=19 tree
might use an algebraic decomposition that requires many more rules to
verify.

**Mitigation:** Use MULTIPLE verification methods:
1. Egglog (fast, might fail due to rule incompleteness)
2. Z3 QF_NRA encoding (polynomial constraints, UNSAT = proved)
3. SageMath/Mathematica symbolic simplification
4. Lean proof (ultimate, for publication)

If egglog fails, fall back to Z3. If Z3 fails, fall back to CAS.

## CRITIQUE: The paper's K=19 tree probably already exists in their data

The paper repo (github.com/VA00/SymbolicRegressionPackage) has:
- `EML_toolkit/EmL_verification/rust_verify.log` — verification witnesses
- `EML_toolkit/EmL_recognizer/` — GPU CUDA search code and output
- `rust_autogen_search/` — Sheffer completeness checker

The K=19 tree for x+y was found by their GPU search. It is almost
certainly recorded in their verification log or search output.

**The fastest path to K=19:**
1. Read the paper's verification log or GPU output → get the tree
2. Verify it algebraically (egglog, Z3, or CAS) → confirm it's real
3. Done

This takes HOURS, not weeks. If verification succeeds, no enumeration
infrastructure is needed. If verification fails (K=19 is an f64 artifact),
that's a publishable finding and changes the research direction entirely.

## CRITIQUE: K=19 as f64 artifact is not "low probability"

The document buries this as a footnote. But it's a fundamental question
that should be answered FIRST:

**Does a K=19 EML tree for x+y exist in exact real arithmetic?**

The paper found it via f64 at transcendental test points. False positive
probability from random collision is negligible (~2⁻⁵³ per point, with
multiple points). But EML trees are NOT random — a tree that computes
x + y + ε where ε = exp(-100) would pass f64 evaluation (since
exp(-100) ≈ 10⁻⁴⁴ < f64 epsilon) but fail exact verification.

**Historical next-step claim:** at the time this section was written,
answering this exact-verification question looked like the single most
important next step. Current priorities are maintained in
`docs/research/README.md` and `docs/research/ONBOARDING.md`.

## REVISED ARCHITECTURE

### What was proposed (overengineered):

```
[Rust: transseries filter] → [Rust: FPS sieve in ℚ[t₁,...,t_m]]
  → [SageMath: Gröbner verification] → [egglog: injection]
```

Estimated effort: 4-6 weeks. Requires implementing:
- Transseries computation
- Multivariate Taylor expansion in a growing polynomial ring
- Gröbner basis verification
- Integration of 4 different systems

### What we should do (pragmatic):

**Phase 0: Get the candidate (~hours)**
Read the paper's verification log or GPU output for the K=19 tree.

**Phase 1: Verify the candidate (~1 day)**
Try all available verifiers on the K=19 tree:
- Egglog: inject + saturate + check merge
- Z3 QF_NRA: polynomial encoding, check UNSAT
- CAS: Mathematica/SageMath symbolic simplification
- If all fail: compute with high-precision mpfr to distinguish
  f64 artifact from exact equality

**Phase 2: Only if Phase 1 fails or we want K-optimal for all targets**
Build enumeration infrastructure. Use multi-point evaluation (NOT FPS)
as the primary sieve. Use Z3 QF_NRA (NOT Gröbner) as the verifier.

This is the right order because Phase 0-1 might make Phase 2 unnecessary,
and Phase 1's failure modes inform Phase 2's design.

## UPDATE: K=19 tree is NOT in the paper's repo

Phase 0 investigated. The repo contains:
- `rust_verify.log` / `mathematica_verify.log`: Sheffer completeness chains
  (compositional witnesses, NOT K-minimal pure EML trees)
- `eml_gpu_fp32_hybrid_binary.cu`: the CUDA search code that generates K=19
  at runtime. The tree is NOT stored anywhere — it must be regenerated.
- `fig2_trees.py`: trees for Fig. 2 (ln, identity, neg, inv, mul — no addition)

The GPU search algorithm: enumerate all binary tree shapes (Catalan numbers)
× all leaf assignments from {1, EulerGamma, Catalan}, evaluate each via
f64 stack eval, compare to target EulerGamma+Catalan ≈ 1.493.

**K=19 at (2,3) target:**
For exact reals, 318M trees. The paper's GPU does this in seconds.
A CPU Rust implementation takes ~6 seconds for f64 evaluation.

## REVISED REVISED ARCHITECTURE: Exact Search

The user requires exact evaluation (not f64) because the infrastructure
must support reasoning about multiple float encodings (BF16, FP16, NVFP4,
etc.) via tools like Herbie. The evaluation rules change per encoding;
the search infrastructure stays the same.

### Approach: Symbolic Expression DAG with Structural Normalization

**Core data structure:** A hash-consed DAG of symbolic expressions.
Each node represents a unique (up to normalization) real-valued expression.

```
enum ExprNode {
    Rational(BigRat),         // exact rational
    Exp(NodeId),              // exp(child)
    Ln(NodeId),               // ln(child)
    Sub(NodeId, NodeId),      // child1 - child2
    // NegInf, PosInf for extended-real paths
}
```

**Normalization rules** (applied eagerly on construction):
- exp(ln(x)) → x                    [for x > 0]
- ln(exp(x)) → x                    [for x in principal strip]
- ln(1) → Rational(0)
- exp(Rational(0)) → Rational(1)
- Rational(a) - Rational(b) → Rational(a-b)
- x - x → Rational(0)

**Hash consing:** Each normalized node gets a unique ID. Two expressions
with the same ID represent the same real number (modulo normalization
completeness). Two expressions with different IDs MIGHT represent the
same number (if deeper identities like exp(a+b) = exp(a)*exp(b) apply),
but we never claim they're different — we just fail to merge them.

**Evaluation at (2, 3):**
- Leaf 1 → Rational(1)
- Leaf x → Rational(2)
- Leaf y → Rational(3)
- eml(a, b) → Sub(Exp(eval(a)), Ln(eval(b)))

**Target check:** x+y at (2,3) = 5. A tree T is a candidate iff
eval(T) normalizes to Rational(5).

**Soundness:** If eval(T) == Rational(5), then T(2,3) = 5. This is
necessary for T = x+y but not sufficient (need more points/verification).

**Completeness risk:** If T genuinely = x+y but the normalization can't
simplify eval(T) to Rational(5), we miss it. Mitigation: the normalization
rules handle the most common case (exp(ln(x))=x chains), and any tree
computing x+y must go through such a chain to produce a rational result.
Under Schanuel's conjecture, a composition of exp/ln that evaluates to
a rational must do so via structural cancellations that our rules capture.

### Enumeration Strategy

**Option A: Flat enumeration (simplest)**
Enumerate all 318M trees at K≤19, evaluate each, filter.
Cost: 318M × ~9 DAG ops × ~100ns/op ≈ 5 minutes (1 core).
With 8 cores: ~40 seconds.

**Option B: DP over unique values (faster)**
Track the set of unique DAG node IDs achievable at each tree size.
At size k, combine size-k₁ and size-k₂ values via eml(·, ·).
Only create new DAG nodes for genuinely new expressions.
The number of unique values is MUCH smaller than 318M trees.

**Option C: DP with multi-point (most filtering power)**
Track (value_at_point1, value_at_point2, ...) tuples. Use 2-3 points:
(2,3), (3,5), (5,7). A candidate must produce (5, 8, 12) respectively.
Each additional point multiplies filtering power without changing
the DAG structure.

**Recommended: Option C.** 2-3 evaluation points, DP over unique value
tuples, hash-consed DAG for exact comparison. Verify survivors in egglog/Z3.

### Extensibility to Other Precision Models

The same DAG structure works for different evaluation semantics:
- **Exact reals:** exp/ln as symbolic nodes, rational arithmetic
- **f64:** evaluate exp/ln numerically (the paper's approach)
- **BF16:** evaluate with BF16 rounding after each operation
- **FP16/NVFP4:** same, with appropriate rounding models

For each precision model, the tree that minimizes K (or minimizes error,
or minimizes latency) may be different. The search infrastructure finds
ALL trees matching a target under a given evaluation model.

### Implementation Plan

1. **Rust crate: `eml-search`** (~500 LOC)
   - Hash-consed expression DAG with normalization
   - Catalan number tree shape enumeration
   - Leaf assignment enumeration (base-3 encoding)
   - Multi-point evaluation
   - CSV output of candidate trees (RPN form)

2. **Lean integration** (~100 LOC)
   - Read candidate RPN trees from CSV
   - Inject into egglog context
   - Run saturation, check merge with target
   - Report verified K values

3. **Z3 fallback verification** (if egglog fails)
   - QF_NRA polynomial encoding of candidate tree
   - Check UNSAT of negated equality

---

# Exact Search Results (2026-04-14)

## K=19 for x+y does NOT exist under exact symbolic evaluation

**Search:** Exhaustive enumeration of all EML trees with K ≤ 19 using
a hash-consed symbolic expression DAG. Evaluated at 3 independent
rational points: (2,3)→5, (3,5)→8, (5,7)→12.

**Leaf sets tested:**
- {1, x, y}: 318M trees at K≤19, searched in 24 seconds. **0 hits.**
- {1, x, y, NegInf}: 5.1 billion trees at K≤19, searched in 363 seconds. **0 hits.**

**Extended-real semantics:** Active in both searches. The DAG normalizes
ln(0) → NegInf, exp(NegInf) → 0, etc. Trees using extended-real paths
(e.g., neg(x) via exp(-∞) - ln(exp(x))) are covered.

**Normalization rules applied:**
- exp(ln(x)) → x
- ln(exp(x)) → x
- exp(0) → 1, ln(1) → 0
- Rational arithmetic: a/b - c/d → (ad-bc)/bd
- Extended-real: exp(-∞)→0, ln(0)→-∞, a-(-∞)→+∞, etc.
- Identity: x - x → 0

**Conclusion:** No EML tree of size K ≤ 19 with leaves from {1, x, y, -∞}
evaluates to x+y at all three test points under exact symbolic
arithmetic. Either:

1. **The paper's K=19 is an f64 false positive.** A tree that
   approximately but not exactly computes x+y. This is the most
   likely explanation — with 5 billion trees evaluated at f32
   precision, coincidental matches at a few test points are plausible.

2. **Our normalization is incomplete.** A valid K=19 tree exists but
   requires deeper algebraic identities (beyond exp/ln cancellation)
   to simplify to a rational. However, any tree computing x+y at
   rational inputs MUST produce a rational output, and the only way
   to do so from exp/ln compositions is through structural cancellations
   that our normalization captures.

3. **The paper uses a different tree model.** Different leaf set,
   different EML definition, or different K-counting convention.
   This should be verified by reading the paper carefully.

**Implication:** If K=19 doesn't exist, then K=24 (from our egglog
with collapse rules) or K=25 (without) may be closer to optimal
than previously thought. The true minimum K for x+y in exact reals
is an open question.

**UPDATE (later 2026-04-14):** Further search validated 7 of 8 paper
results exactly (exp, ln, -x, 1/x, x-y, x/y, x*y all match). x+y
remains the sole outlier — most likely a missing normalization rule,
not a paper error. The x*y K=17 result is especially important since
egglog only finds K=31 for x*y, confirming the construction gap is
real and the search infrastructure is working correctly.

---

# Elementary Functions as Software Algorithms (2026-04-14)

## Verified: exp/log/sin/cos Are NOT Hardware Instructions

Disassembled glibc 2.42 on x86-64 (GCC 15.2.0, this machine):

| Function | glibc instructions | Hardware? | Algorithm |
|----------|-------------------|-----------|-----------|
| exp | 138 | NO — `call exp@PLT` | Range reduce → 128-entry table → FMA polynomial → 2^k reconstruct |
| log | 159 | NO — `call log@PLT` | Range reduce → 128-entry table → FMA polynomial → k*ln(2) reconstruct |
| sin | 464 | NO — `call sin@PLT` | Range reduce (Cody-Waite) → polynomial |
| cos | 469 | NO — `call cos@PLT` | Range reduce (Cody-Waite) → polynomial |
| sqrt | 1 | YES — `vsqrtsd` | Hardware, IEEE-compliant |
| fma | 1 | YES — `vfmadd*` | Hardware, IEEE-compliant |

GCC at -O2: `exp(log(x))` compiles to TWO library calls (~300 instructions).
GCC at -O3 -ffast-math: optimizes `exp(log(x))` → `ret` (identity). But this
is a hardcoded pattern match, not general fusion.

## NVIDIA GPU: SFU + Software

| Operation | GPU Implementation | ~Instructions | Precision |
|-----------|-------------------|--------------|-----------|
| __expf (fast) | SFU: ex2.approx.f32 × log2(e) | 1 | ~22 bits, not IEEE |
| expf (standard) | libdevice software | ~20 | Full FP32, ≤2 ULP |
| exp (double) | libdevice software | ~40+ | Full FP64, IEEE |
| __logf (fast) | SFU: lg2.approx.f32 × ln(2) | 1 | ~22 bits |
| BF16/FP16 exp | Promote to FP32 → compute → round | ~25 | Full FP16 range |
| sinf/cosf | SFU (fast) or software (standard) | 1 or ~20 | ~21 bits or full |

SFU works in base 2 (ex2, lg2), not base e. Base conversion requires
a multiply by log2(e) or ln(2) — overhead that a term rewriting system
could fold into surrounding arithmetic.

No fused transcendental operations exist at any level (PTX, SFU, libdevice).

## Fusion Opportunities via EML Term Rewriting

**Algebraic elimination (already demonstrated in egglog):**
- exp(ln(x)) → x: ~300 CPU instructions / ~40 GPU instructions → 0
- ln(exp(x)) → x: same
- ln(a) - ln(b) → ln(a/b): eliminates one full log call

**Algorithmic fusion (new, requires opening up implementations):**
- exp(a) - ln(b): both algorithms do range reduction against powers
  of 2. A fused eml() could share exponent extraction and table lookup.
- exp(a) * exp(b) = exp(a+b): one range reduction instead of two.
  Saves ~60 CPU instructions.
- ln(a*b) = ln(a) + ln(b): if a, b already decomposed as 2^k * m,
  range reduction is free for both.

**Precision-dependent rewriting:**
- BF16 (8-bit mantissa): exp needs degree-3 polynomial vs degree-13 for f64.
  Completely different cost model for K-optimal trees.
- FP32 SFU (~22 bits): exp/log are 1 instruction. K-optimal tree
  structure changes because exp/log are "cheap" operations.
- NVFP4 (4 bits): exp/log reduce to lookup tables. "Algorithm" is
  just a table read.

**The EML term rewriting system becomes a compiler pass:**
Instead of opaque library calls, EML decomposes computations into
observable exp/ln subterms that can be rewritten, fused, and
specialized for the target precision and hardware.

This connects:
- EML paper (K-minimal decompositions)
- Herbie (~/herbie: accuracy-aware expression rewriting)
- cuda-tile (~/cuda-tile: tile-level GPU kernel generation)
- Precision models (BF16/FP16/NVFP4 for different hardware targets)
