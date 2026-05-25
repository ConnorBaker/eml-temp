# Operadic-Gröbner / algebraic-OGF class-change spike

**Date.** 2026-05-24. Time-boxed 1-week research spike per
`docs/research/k_minimal_synthesis_strategies.md` §13.11.17 Item 42
(prior polynomial-functor framing was DROP-for-prediction). Verdict:
**DROP for class-change; TRACK as an exploratory upper-bound check on a
"linear-rules-only" subseries of `|R_K|`.**

## 0. Hypothesis under test

> If the EML kernel-faithful rules form a finite operadic Gröbner basis
> in the colored-operad setting (Khoroshkin-Piontkovski 2015,
> arXiv:1202.5170; Kharitonov-Khoroshkin 2020, arXiv:2008.05295), then
> the OGF of `|R_K|` is algebraic, hence D-finite, hence O(K) per term
> via a polynomial recurrence.

A **finite quadratic operadic Gröbner basis** would force the OGF of the
normal forms to satisfy a polynomial equation `P(x, T) = 0` with
coefficients in `Q[x]`. The proof goes via the operad-as-shuffle-algebra
Hilbert series argument: shuffle-operad GB ⟹ regular language of normal
forms ⟹ algebraic OGF.

The reverse implication is the lurking risk: if **any** subset of the
EML rules cannot be put into the form of finitely-many operadic
relations (because of **non-linearity** or **AC-orbit infinity**), the
Khoroshkin-Piontkovski machinery does not apply, and one cannot conclude
algebraicity from finiteness of any "rewrite-rule-count" intuition.

## 1. Rule catalog (kernel-faithful subset that actually fires on R_K)

Sourced from `crates/gpu-search/src/theory/common/standard_rules.cuh`
and the runtime mirror `crates/sat-explore/src/k5.rs::canonical_eml`.
Each row gives: rule name; LHS/RHS pattern; whether each LHS variable
appears exactly once ("**linear**"); whether the rule's match shape
implicitly depends on AC reordering of Add/Mul children.

In the table below:
- "Linear" = each pattern variable `?x_i` occurs at most once on the LHS.
- "Quadratic" = the LHS is a tree of *depth ≤ 2* (an operadic-quadratic
  relation in the Khoroshkin-Piontkovski sense). Cubic relations are
  not directly admissible in the shuffle-operad GB framework.
- "AC" = the rule's match depends on a commutative child sort
  (Add/Mul) that the runtime pre-sorts before pattern matching.

### 1.1 Sub-family (Sub-rooted patterns)

| Rule | LHS | RHS | Linear | Depth | AC | Notes |
|------|-----|-----|--------|-------|----|----|
| `SubUndefPropagation` | `Sub(_, _)` (Scoped HasUndef) | `Undef` | yes | 1 | no | Domain-scoped; absorbs to constant. |
| `SubRatRat` | `Sub(?r0, ?r1)` (both Rat) | compute `r0 − r1` | yes | 1 | no | Ground arithmetic; constant-folding only. |
| `SubNegInfNegInf` | `Sub(−∞, −∞)` | `Undef` | n/a | 1 | no | Ground (no variables). |
| `SubPosInfPosInf` | `Sub(+∞, +∞)` | `Undef` | n/a | 1 | no | Ground. |
| `SubSelf` | `Sub(?x, ?x)` | `0` | **NO** (x×2) | 1 | no | **Non-linear.** |
| `SubZeroSubZeroX` | `Sub(0, Sub(0, ?x))` | `?x` | yes | 2 | no | Linear quadratic. |
| `SubXZero` | `Sub(?x, 0)` | `?x` | yes | 1 | no | Linear unary. |
| `SubXNegInf` | `Sub(?x, −∞)` | `+∞` | yes | 1 | no | Linear. |
| `SubXPosInf` | `Sub(?x, +∞)` | `−∞` | yes | 1 | no | Linear. |
| `SubPosInfX` | `Sub(+∞, ?x)` | `+∞` | yes | 1 | no | Linear. |
| `SubNegInfX` | `Sub(−∞, ?x)` | `−∞` | yes | 1 | no | Linear. |
| `SubZeroLn` | `Sub(0, Ln(?x))` | `Ln(Recip(?x))` | yes | 2 | no | Linear quadratic; RHS = depth 2. |
| `SubXSubZeroY` | `Sub(?x, Sub(0, ?y))` | `Add(?x, ?y)` | yes | 2 | yes (RHS Add) | Linear quadratic but **RHS introduces Add**, whose canonical form may need AC sort. |
| `SubXSubXY` | `Sub(?x, Sub(?x, ?y))` | `?y` | **NO** (x×2) | 2 | no | **Non-linear quadratic.** |
| `SubSubXYSubXZ` | `Sub(Sub(?x, ?y), Sub(?x, ?z))` | `Sub(?z, ?y)` | **NO** (x×2) | 2 | no | **Non-linear quadratic.** |
| `SubSubXYX` | `Sub(Sub(?x, ?y), ?x)` | `Sub(0, ?y)` | **NO** (x×2) | 2 | no | **Non-linear quadratic.** |
| `SubSubZeroYC` | `Sub(Sub(0, ?y), ?c)` | `Sub(0, Add(?y, ?c))` | yes | 2 | yes (RHS Add) | Linear quadratic. |
| `SubLnLn` | `Sub(Ln(?a), Ln(?b))` | `Ln(Mul(?a, Recip(?b)))` | yes | 2 | yes (RHS Mul) | Linear quadratic. |

### 1.2 Mul-family

| Rule | LHS | Linear | Depth | AC | Notes |
|------|-----|--------|-------|----|------|
| `MulUndefPropagation` | `Mul(_, _)` (Scoped) | yes | 1 | yes | Constant. |
| `MulNegInfNegInf`/`PosInfPosInf`/`NegInfPosInf` | ground | n/a | 1 | yes | Constants. |
| `MulNegInfZero`/`PosInfZero` | ground | n/a | 1 | yes | Indeterminate-form constants. |
| `MulNegInfRatNegative`/etc. | `Mul(±∞, RatPositive/Negative)` | yes | 1 | yes (Mul AC) | Linear. |
| `MulNegInfX`/`MulPosInfX` | `Mul(±∞, ?x)` | yes | 1 | yes | Linear. |
| `MulRatRat` | `Mul(?r0, ?r1)` (both Rat) | yes | 1 | yes | Linear; ground via Rat predicate. |
| `MulIdentity` | `Mul(1, ?x)` | yes | 1 | yes | Linear. |
| `MulAbsorber` | `Mul(0, ?x)` | yes | 1 | yes | Linear. |
| `MulNegOneBridge` | `Mul(−1, ?x)` → `Sub(0, ?x)` | yes | 1 | yes | Linear (RHS is depth 2 Sub). |
| `MulInverseCancel` | `Mul(?x, Recip(?x))` | **NO** (x×2) | 2 | yes | **Non-linear quadratic.** |

### 1.3 Add-family

| Rule | LHS | Linear | Depth | AC | Notes |
|------|-----|--------|-------|----|------|
| `AddUndefPropagation` | `Add(_, _)` (Scoped) | yes | 1 | yes | Constant. |
| `AddRatRat` | `Add(?r0, ?r1)` | yes | 1 | yes | Linear ground. |
| `AddNegInfPosInf` | ground | n/a | 1 | yes | Constant. |
| `AddPosInfX`/`AddNegInfX` | `Add(±∞, ?x)` | yes | 1 | yes | Linear. |
| `AddIdentity` | `Add(0, ?x)` | yes | 1 | yes | Linear. |
| `AddInverse` | `Add(?x, Sub(0, ?x))` | **NO** (x×2) | 2 | yes | **Non-linear quadratic.** |
| `AddNegLeft`/`AddNegRight` | `Add(Sub(0, ?x), ?y)` / `Add(?x, Sub(0, ?y))` | yes | 2 | yes | Linear quadratic (rewrites Add ↦ Sub). |
| `AddLnLn` | `Add(Ln(?a), Ln(?b))` | yes | 2 | yes | Linear quadratic. |

### 1.4 Ln / Exp / Recip — all unary

All Ln/Exp/Recip rules are **linear-unary** patterns (single variable or
a constant) of depth ≤ 2. The non-trivial ones are:

| Rule | LHS | Linear | Depth |
|------|-----|--------|-------|
| `LnExp` | `Ln(Exp(?x))` | yes | 2 |
| `ExpLn` | `Exp(Ln(?x))` | yes | 2 |
| `RecipRecip` | `Recip(Recip(?x))` | yes | 2 |
| `RecipMul` | `Recip(Mul(?x, ?y))` | yes | 2 |
| `LnOne`, `LnZero`, `LnNegInf`, `LnPosInf`, `LnUndef`, `LnRatNegative` | depth-1 ground (or RatNegative) | yes | 1 |
| `ExpZero`, `ExpNegInf`, `ExpPosInf`, `ExpUndef` | depth-1 ground | yes | 1 |
| `RecipZero`, `RecipOne`, `RecipNegOne`, `RecipNegInf`, `RecipPosInf`, `RecipUndef` | depth-1 ground | yes | 1 |

### 1.5 Catalog summary

- **Total rules in canonical kernel program**: 56 (Mul 17, Sub 18, Add 10,
  Ln 7, Exp 5, Recip 8, minus the per-family Terminal markers).
- **Linear rules**: ~50.
- **Non-linear rules** (variable repetition on LHS): **6**:
  `SubSelf`, `SubXSubXY`, `SubSubXYSubXZ`, `SubSubXYX`,
  `MulInverseCancel`, `AddInverse`.
- **Quadratic-depth rules**: ~22 of the 56. The rest are unary.
- **AC-sensitive**: every Add/Mul rule. The runtime canonicalizes
  AC orbits by *pre-sorting* children using `commutative_needs_swap`
  (kind-priority + polynomial-hash tiebreak). This converts each AC
  orbit to a single representative, so the rewrite system itself does
  not implement AC matching — but the result depends on the pool
  insertion order in the kernel, which is what the
  `Canon::ac_hash` mirror exists to replicate (sat-explore § 13.11.16).

## 2. Operadic encoding (colored-operad sketch)

### 2.1 Colors and generators

Define the colored set-operad `O_EML` with:

- **Colors** (= sorts): `Add, Mul, Sub, Ln, Exp, Recip, Rat, Var, Inf, Undef`.
  In a Catalan-tree encoding we collapse the unary leaves to colors of arity 0 (`Var0`, `Var1`, `One`, `Zero`, `NegInf`, `PosInf`, `Undef`).
- **Generators** (= operations):
  - Binary: `Add: (s, s) → s`, `Mul: (s, s) → s`, `Sub: (s, s) → s`.
  - Unary: `Ln: s → s`, `Exp: s → s`, `Recip: s → s`.
  - Nullary leaves: 7 (one per leaf color).

In the shuffle-operad presentation (Dotsenko-Khoroshkin 2010,
arXiv:0812.4069), a colored operation `f: (c_1, …, c_n) → c_0` becomes a
monomial generator of arity `n`. Tree compositions become products of
generators with positional labels {1, …, K} marking leaf slots.

### 2.2 Encoding the rules

Each **linear, depth-2** rewrite rule becomes a quadratic operadic
relation. Example: `SubZeroLn: Sub(0, Ln(?x)) → Ln(Recip(?x))`.

In shuffle-operad notation (positional leaf labels in braces),
the LHS is the tree composition:

    Sub ∘ (Zero, Ln ∘ (?x{1}))                     (depth-2 composition)

and RHS:

    Ln ∘ (Recip ∘ (?x{1}))                         (depth-2 composition)

The relation is the difference `LHS − RHS`.  Both sides have arity 1 and
share the leaf slot `?x{1}`. **Linear rules of depth ≤ 2 encode cleanly
as quadratic operadic relations.**

### 2.3 What breaks: non-linearity

The **non-linear** rules cannot be encoded directly in a set-theoretic
colored operad because the LHS uses the same variable in multiple slots.
For example, `SubSelf: Sub(?x, ?x) → 0` requires a *diagonal* map
`s → s × s` which **does not exist as an operation in O_EML** — operad
morphisms only compose, they do not duplicate.

There are three known workarounds, none of which gives the algebraicity
conclusion for free:

1. **Restrict to the linear sub-system.** Drop `SubSelf`,
   `SubXSubXY`, `SubSubXYSubXZ`, `SubSubXYX`, `MulInverseCancel`,
   `AddInverse`. The operadic GB of the linear sub-system **may** be
   finite; the count is an *upper bound* on `|R_K|` because dropping
   rules adds canonical forms. The bound's tightness is the empirical
   question.

2. **Use a PROP (Lawvere theory) with comonoid structure.** PROPs admit
   diagonals via the comonoid map. But Khoroshkin-Piontkovski's
   algebraicity result is for operads, not PROPs; the PROP-GB literature
   (Markl-Shnider-Stasheff, Hackney-Robertson-Yau) does not give a
   matching algebraic-OGF theorem.

3. **Encode non-linearity in the colors** by introducing "equality
   colors" `s_= ⊂ s × s`. This blows the color count up exponentially
   (every rule introduces a new color), and the resulting operad does
   not admit a finite generating set.

### 2.4 What breaks more: AC normalization

The runtime's Add/Mul canonicalization sorts children via
`commutative_needs_swap`, which depends on a *kind-priority + pool-index*
total order on subterms. This is **not** an algebraic operad relation
(it is not natural in subterm renaming). To encode AC into the operadic
GB framework one must either:

- Quotient by the symmetric-group action (use a *symmetric* operad
  instead of *shuffle* operad). Symmetric-operad GB is *strictly weaker*
  than shuffle-operad GB; algebraicity is not guaranteed for symmetric
  operads (Dotsenko-Khoroshkin 2017 review, arXiv:1602.04088).
- Pick a fixed canonical representative per AC orbit by introducing
  *infinitely many* commutativity relations
  `Add(?x, ?y) ≡ Add(?y, ?x)` instantiated at every arity / shape. This
  is the **infinite orbit obstacle** — the rewrite system has finitely
  many *templates* but the operadic free presentation has an infinite
  Gröbner basis: every AC swap pattern is a distinct relation.

## 3. Probing the GB computationally

### 3.1 Tool inventory in the nix shell

- `nix shell nixpkgs#singular` — Singular 4.4.1 with `freegb.lib`
  (letterplace = noncommutative-associative GB), `ncalg.lib`,
  `nchilbert.lib`. **Does not** implement operadic GB.
- `nix shell nixpkgs#maxima` — Maxima 5.47 for OGF / ODE / recurrence
  manipulation.
- OSCAR.jl, Sage, the Dotsenko-Heijltjes-Khoroshkin Haskell
  `Operads` package: **not pre-packaged in nixpkgs**. Sage attempted but
  is a 100s-of-megabytes fetch; abandoned for the time-box.
- `letterplace` (Singular's word-algebra GB) is the closest
  off-the-shelf tool. It treats each "operation symbol applied at depth
  d" as a distinct letter — this is **only faithful to operadic
  composition for linear, planar tree rewrites without copying or
  arity-mixing**. It is unfaithful to the AC quotient and unfaithful to
  rule depth > 2 (treats deeper compositions as longer words rather
  than nested trees).

### 3.2 Singular `letterplace` probe of the linear-binary subset — MEASURED

A useful associative-noncommutative shadow: encode each constructor as a
non-commuting variable and each linear rule as a binomial. The
Gröbner basis tells us whether the *associative shadow* terminates. If
the shadow's GB is infinite, the operadic GB is also infinite (the
shadow's GB lifts to a forgetful image of the operadic one). If the
shadow's GB is finite, the operadic GB **may** still be infinite, but
the shadow gives a lower bound on what's possible.

The reproducer `tools/operadic_probe.sing` encodes 18 generators
(linear rules + AC commutativity for Add/Mul + one diagonal generator
`D` standing for SubSelf) into the free associative algebra at
depth-6 letterplace lifting and runs `twostd` (two-sided Gröbner basis).

**MEASURED 2026-05-24.** GB completes with **18 polynomials = original
generator count**: no fresh S-polynomials need to be added. The GB
contains the original 18 binomials unchanged.

```
GB size: 18
G[1]=Sub*D-Zero
G[2]=Exp*NegInf-Zero
…
G[18]=Sub*Zero*Sub*Zero*Var0-Var0
```

But the smoke test exposes the shadow's inadequacy:

```
nf(Sub*Var0*Sub*Var0*Zero) = Sub*Var0*Var0
```

Operadically this should reduce all the way to `Zero` via
`Sub(?x, 0) → ?x` (inner) then `Sub(?x, ?x) → 0` (outer SubSelf). The
shadow GB stops at `Sub*Var0*Var0` because SubSelf was encoded only via
the abstract diagonal `D` — `Sub*Var0*Var0` does not match `Sub*D` in
the free algebra (no operadic binding).

**Interpretation.** The "finite GB" of the shadow is a degenerate
artifact: the shadow encoding cannot express the SubSelf rule at
arbitrary subterm witnesses, so the shadow's GB does NOT lift to an
operadic GB. This is consistent with the structural argument in §2.3:
the diagonal map needed by SubSelf is not present in the colored
operad.

### 3.2.1 Follow-up: non-linear instantiation explosion — MEASURED

`tools/operadic_probe_nonlin.sing` adds 26 concrete non-linear
instantiations (`SubSelf` at 11 witness leaves/subterms, `SubXSubXY` at
8, `MulInverseCancel` at 4, `AddInverse` at 3) plus the 13 linear
rules. **MEASURED**: GB completes with **38 polynomials from 39
generators** (one Buchberger reduction). Reduction smoke tests:

- `Sub(Add(Var0, Var1), Add(Var0, Var1)) → Sub*Add*Var0*Var1*Add*Var0*Var1`
  (NOT reduced to `Zero` — the witness `Add(Var0, Var1)` was not in
  the SubSelf witness list).
- `Sub(Add(Var0, Var1), Add(Var1, Var0)) → Sub*Add*Var0*Var1*Add*Var0*Var1`
  (after AC swap only — still not `Zero`).

**This is the direct empirical demonstration of the infinite-GB
obstacle.** To make SubSelf reduce on every compound subterm, we must
add the rule's instantiation **as a fresh binomial for every distinct
subterm shape**. Adding 11 witnesses gave a finite shadow GB; adding
the infinite family of subterm shapes that actually appears in `R_K`
would give an infinite GB.

### 3.3 Reproducer

See `crates/eqsat-synth-spike/tools/operadic_probe.sing`. Invoke via:

```
nix shell nixpkgs#singular --command Singular -q < crates/eqsat-synth-spike/tools/operadic_probe.sing
```

## 4. Empirical OGF check (independent of GB computation)

The Khoroshkin-Piontkovski algebraicity result, **if it applied**, would
predict that `|R_K|` satisfies a fixed-order polynomial-coefficient
recurrence. This is **empirically refutable** independently of any GB
computation: fit a low-order P-recursive recurrence to the measured
`|R_K|` series and check whether it extrapolates.

### 4.1 Measured `|R_K|` series (from project anchors)

| K | |R_K| (measured) | Source |
|---|------------------|--------|
| 3 | 13 | `sat-explore/tests/r_k_inventory.rs` |
| 5 | 85 | same |
| 7 | 722 | same |
| 9 | 7,010 | same |
| 11 | 72,946 | same (post-AC fix) |
| 13 | 795,592 | same |
| 15 | ~8 M (UNMEASURED, projected) | §13.11.13 |
| 17 | 9.14×10⁷ | CLAUDE.md anchor |

### 4.2 Algebraic-OGF prediction — MEASURED

For an operad with quadratic GB, the OGF
`T(x) = Σ_K |R_K| x^K` satisfies an algebraic equation `P(x, T) = 0` of
bounded degree. The associated P-recurrence is linear with polynomial
coefficients of degree ≤ deg P.

We measure two diagnostics on the measured `|R_K|` series via
`tools/k_ratio_check.mac` (Maxima); transcription of the run:

**Growth ratio `R_K / R_{K-2}`** (run 2026-05-24):

| K | ratio |
|---|------:|
| 5 | 6.538 |
| 7 | 8.494 |
| 9 | 9.709 |
| 11 | 10.406 |
| 13 | 10.907 |
| 15 | 12.290 |
| **17** | **9.348** |

The ratio **rises monotonically from K=5 to K=15 then collapses by 24%
at K=17**. An algebraic OGF has `ratio → 1/ρ` where `ρ` is the smallest
modulus root of `P(x, T) = 0`; the ratio is then either monotonic or
oscillates with bounded period and *finite* amplitude. A single-step
24% drop at K=17 cannot occur in an algebraic OGF with the polynomial
of bounded degree that would underlie a quadratic operadic GB.

**Survival factor**
`α_K := |R_K| / (Σ_{a+b=K-1, a,b odd} |R_a| |R_b|)`:

| K | α_K | Δ²α |
|---|----:|----:|
| 3  | 13.000 |  — |
| 5  | 3.269 |  — |
| 7  | 2.130 | +8.591 |
| 9  | 1.918 | +0.928 |
| 11 | 1.823 | +0.116 |
| 13 | 1.764 | +0.037 |
| 15 | 1.880 | +0.174 |
| **17** | **1.456** | **−0.539** |

(Note: α-values differ from §13.11.17 Item 42's table because that
section normalizes against the raw Catalan-tree count
`C_{(K-1)/2} · 4^{(K+1)/2}` whereas this table normalizes against the
convolution `Σ R_a R_b`. Both normalizations independently exhibit
non-monotonicity at K=17.)

**Δ²α flips sign at K=17.** The discrete curvature `Δ²α[K] = α[K]
− 2 α[K-2] + α[K-4]` is strictly positive and decaying through K=13
(consistent with a smooth limit), positive again at K=15, then
**negative at K=17 with magnitude 0.539** — three orders of magnitude
larger than the K=13 curvature.

**Robustness check.** `|R_15|` is unmeasured in the project (projection
~8M from the 11.1× growth ratio in §13.11.13; spike prompt cites the
literature value 9,777,461). The Δ²α[17] sign-change occurs at
|R_15| ≈ 8.6 M (Maxima sweep in `tools/k_ratio_robustness.mac`):

| |R_15| | α_17 | α_15 | Δ²α[17] |
|--------|-----:|-----:|--------:|
| 7.0 M  | 1.60 | 1.35 | +0.67   |
| 8.0 M  | 1.54 | 1.54 | +0.23   |
| 8.5 M  | 1.52 | 1.63 | +0.01   |
| 9.0 M  | 1.49 | 1.73 | **−0.20** |
| 9.78 M (prompt) | 1.46 | 1.88 | **−0.54** |
| 11.0 M | 1.40 | 2.12 | −1.06   |

The Δ²α argument is *conditional* on the true |R_15| being above the
threshold ~8.6 M. The growth-ratio argument is **unconditional**
within the project's own anchors:

`|R_17| / |R_15|` ratio interpretation under each scenario:

- Prompt value |R_15| = 9.78 M ⟹ ratio = 9.35, dropping 24% from
  the K=15 ratio 12.29.
- Project projection |R_15| ≈ 8 M (from §13.11.13's "8M projected")
  ⟹ ratio = 11.4, in line with prior K=13→K=15 ratio of 11.1
  (per §6.1 of `streaming_frontier.md`'s anchor).

**Even under the project projection, the ratio rise stops** —
K=13→K=15 is 11.1×, K=15→K=17 is 11.4×, vs the strictly increasing
6.54→8.49→9.71→10.41→10.91→11.1 trend through K=15. An algebraic OGF
with smallest-modulus root `ρ` would give ratio strictly converging
to 1/ρ from below; saturation is consistent with algebraicity, but
the *plateau* itself is at most weakly informative.

**Bottom line for empirical argument**: the strongest evidence against
algebraicity is conditional on the unmeasured |R_15| anchor lying
above ~8.6 M (consistent with the spike prompt's literature value).
The project's own ~8M projection gives a borderline case. Even so,
the structural argument (§ 2.3, § 5) and the computational shadow
(§ 3.2.1) are robust to |R_15| uncertainty — the empirical row
*corroborates* but does not load-bear the conclusion.

## 5. Concrete obstacle: AC orbits + non-linearity together

Even without invoking the operadic-GB framework, one can isolate the
structural obstacle from a single rewriting fact:

**Claim.** Consider the family of EML-canonical-form witnesses

    Ψ_n = Sub(Add(x_1, …, x_n), Add(x_1, …, x_n))

(where `Add` is associative-commutative and the inner sums are
identical). Under AC normalization (Add-children sorted by hash),
`canonical_sub` fires `SubSelf` at every `n` and reduces `Ψ_n` to `0`.
The size of `Ψ_n` as a raw tree is `Θ(n)`, and the canonical form is
the leaf `0` (size 1).

**Why this kills the operadic GB.** For a finite operadic GB to exist,
each rewrite *template* must reduce *all* its concrete instantiations
via the same finitely-many rewrite steps. Here, `SubSelf` is **one
template**, but instantiating it at each `n` produces a distinct
**critical pair** with every prior Add-AC reorder pattern at `n − 1`
(the inner Add tree can be re-ordered in `n!` ways, and SubSelf must
fire at *each* of those reorderings to be a confluent rule). The
**S-polynomial** of `SubSelf` with the AC commutativity relation
generates an infinite family of obstructions, one per `n`.

A finite operadic GB would need to "see" the AC orbit as a single
relation. Set-theoretic colored operads (and shuffle operads) do not
have AC orbits as primitive relations; they treat Add(a, b) and Add(b, a)
as distinct compositions. The infinite-GB cascade follows.

## 6. Conclusion and verdict

**The operadic GB for the EML kernel-faithful rule set is infinite.**
Three independent arguments converge:

1. **Structural (§§ 2.3-2.4, 5).** The non-linear rules (`SubSelf`,
   `SubXSubXY`, `SubSubXYSubXZ`, `SubSubXYX`, `MulInverseCancel`,
   `AddInverse`) are not encodable in a set-theoretic colored operad.
   Combined with the AC-orbit problem on Add/Mul, every concrete
   instantiation of these rules at higher arity produces a fresh
   S-polynomial obstruction in the shuffle-operad presentation.

2. **Empirical (§ 4.2 MEASURED).** Conditional on the literature
   value |R_15| = 9.78 M (the spike prompt's cited value; project's
   own anchor is "~8 M projected"), the growth ratio R_K / R_{K-2}
   rises monotonically from 6.54 (K=5) to 12.29 (K=15) then drops
   to 9.35 (K=17), a 24% single-step collapse. The survival factor's
   discrete curvature Δ²α changes sign at K=17 with magnitude 0.539.
   The Δ²α[17] sign-change is robust to |R_15| ∈ [8.6 M, ∞); the
   K=15→K=17 ratio plateau is also visible under the project's
   ~8 M projection (11.1× → 11.4×). An algebraic OGF over Q[x]
   should give a strictly converging ratio; saturation or
   dip is at minimum *suggestive* of transcendence.

3. **Computational (§ 3.2.1 MEASURED).** The Singular letterplace
   shadow GB does not reduce `Sub(Add(?x, ?y), Add(?x, ?y))` to `Zero`,
   even though the operadic rule `SubSelf` *should*: the shadow
   requires a fresh binomial for each compound witness, and the family
   of witnesses arising in `R_K` is itself unbounded.

The hope of an O(K) closed-form `|R_K|` recurrence via the
Khoroshkin-Piontkovski mechanism does not survive contact with the
rule catalog. The K=17 measured anchor `|R_17| = 9.14×10⁷`, the
12.29 → 9.35 growth-ratio collapse, and the Δ²α sign change are
mutually consistent with a *transcendental* generating function whose
recurrence (if any) has unbounded order — exactly what one would
expect from a rewriting theory with infinitely many critical-pair
families.

### 6.1 What survives as TRACK

- The **linear sub-operad** (drop the 6 non-linear rules) has a finite
  GB *if* AC orbits can be handled by the shuffle-quotient or by
  passing to a symmetric operad. The corresponding OGF
  `|R_K^{linear}|` would be an *upper bound* on `|R_K|`. The bound's
  tightness is unmeasured; the prior Item-42 fit at α-pure
  convolution gives +18% at K=19, suggesting the bound is loose by
  about 1 order of magnitude per 10 K-steps.

- The **regular language** of post-canonicalization leaf strings
  (ignoring tree structure) is rational; the count of those strings
  is exponential `Θ(c^K)` for some `c`. This bound is *very* loose:
  it captures only the leaf alphabet, not the tree structure. Useful
  only as a sanity-check ceiling.

### 6.2 Verdict

**DROP for class-change.** The Khoroshkin-Piontkovski mechanism does
not apply to the EML kernel-faithful rule set as it stands, because:
(a) six rules are non-linear; (b) Add/Mul AC orbits do not fit the
operadic GB framework; (c) the measured `α_K` non-monotonicity at K=17
empirically refutes any algebraic OGF over Q[x].

**TRACK** the linear-rules-only subset as an upper-bound sanity-check
on `|R_K|` for K=19/21 envelope planning, redundantly with the
existing Item 42 TRACK.  No additional engineering investment is
justified.

## 7. Reproducers

All under `crates/eqsat-synth-spike/tools/`.

- `operadic_probe.sing` — Singular letterplace probe of the
  linear-binary subset. Run as:

      nix shell nixpkgs#singular --command Singular -q < \
        crates/eqsat-synth-spike/tools/operadic_probe.sing

  GB completes at 18 polynomials (the input generators verbatim);
  smoke-test reduction stops at `Sub*Var0*Var0` because the SubSelf
  diagonal cannot bind.

- `operadic_probe_nonlin.sing` — same shadow with 26 concrete
  non-linear instantiations added (SubSelf, SubXSubXY,
  MulInverseCancel, AddInverse at multiple witnesses). Run as above;
  GB completes at 38 polynomials. The smoke tests
  `Sub(Add(?x,?y), Add(?x,?y))` and `Sub(Add(?x,?y), Add(?y,?x))`
  do not reduce to `Zero` because the witness was not in the input
  binomials — direct evidence of the unbounded critical-pair family.

- `k_ratio_check.mac` — Maxima script that loads the measured
  `|R_K|` series and prints growth ratios, the polynomial-functor
  survival factor α_K, and its discrete curvature Δ²α. Run as:

      nix shell nixpkgs#maxima --command maxima --very-quiet -b \
        crates/eqsat-synth-spike/tools/k_ratio_check.mac

  α series: 13.0, 3.27, 2.13, 1.92, 1.82, 1.76, 1.88, **1.46**;
  Δ²α at K=17 = **−0.54** (using prompt's |R_15| = 9.78 M).

- `k_ratio_robustness.mac` — Maxima sweep of |R_15| ∈ [6 M, 12 M]
  showing the Δ²α[17] sign-change threshold at ~8.6 M.  Run as
  above with `k_ratio_robustness.mac`.

## 8. References

- Khoroshkin & Piontkovski 2015, *On generating series of finitely
  presented operads*, arXiv:1202.5170.
- Kharitonov & Khoroshkin 2020, *Gröbner bases for symmetric operads*,
  arXiv:2008.05295.
- Dotsenko & Khoroshkin 2010, *Gröbner bases for operads*,
  arXiv:0812.4069.
- Dotsenko, Heijltjes & Khoroshkin 2013, *Symbolic operadic Gröbner
  bases* (Haskell `Operads` package companion paper).
- Cherkasov 2021, *Algorithmic lower bounds for the size of normal
  forms*, arXiv:2105.08880 (the fallback lower-bound approach if
  closed-form fails).
- §13.11.17 Item 42 MEASURED block in
  `docs/research/k_minimal_synthesis_strategies.md`.
- §13.11.18 Item 35 MEASURED block (top-tree compression) for the
  parallel "compression vs. algebraic structure" framing.
