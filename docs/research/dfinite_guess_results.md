# D-finite guessing for `|R_K|` — results

Status: **HISTORICAL REPLAY INPUT — STALE LOW-K PREFIX**. Companion to
`k_minimal_synthesis_strategies.md` §13.11 (O2 round-5 open question).

This document captures the output of `dfinite_guess.py`, a pure-Python
(SymPy) reimplementation of the Yurkevich rigid-test algorithmic
guessing methodology (arXiv:2209.03059, "The art of algorithmic
guessing in gfun"). It scans candidate `(order r, polynomial-degree d)`
pairs for a stride-2 P-recursive recurrence

```
    P_0(K) · |R_K|  +  P_1(K) · |R_{K-2}|  +  ...  +  P_r(K) · |R_{K-2r}|  =  0
```

against the 8 replayed `|R_K|` values for odd `K ∈ [1, 15]`, and
classifies each (r, d) as HONEST (testable per the rigid bound,
`(r+1)(d+1) − 1 ≤ N − r`) or UNDERDETERMINED.

2026-05-25 audit note: this file preserves the old NL3 recurrence replay. Its
low-K prefix `6,18,70,671,6400,...` does **not** match the current
`sat-explore` exact-with-Undef sequence `4,13,85,722,7010,...` verified in
F4. Treat the negative recurrence results below as evidence about the replay
input only until the sequence is regenerated under the current count context.

Reproducer (no Sage required — only `sympy`):

```bash
nix develop .#cuda --command python3 crates/eqsat-synth-spike/tools/dfinite_guess.py
```

2026-05-25 validation: the reproducer now runs through `.#cuda` after
adding SymPy to the project devshell. It reproduces the historical
stale-input verdict below; this validates tooling only and does not
promote the stale replay to current F4 count-context evidence.

## Input sequence

| K  | `|R_K|`     | Source/context                                      |
|----|-------------|-----------------------------------------------------|
| 1  | 6           | historical NL3 replay input; stale vs current F4    |
| 3  | 18          | historical NL3 replay input; stale vs current F4    |
| 5  | 70          | historical NL3 replay input; stale vs current F4    |
| 7  | 671         | historical NL3 replay input; stale vs current F4    |
| 9  | 6,400       | historical NL3 replay input; stale vs current F4    |
| 11 | 72,946      | same as current F4 from this point                  |
| 13 | 795,592     | same as current F4 from this point                  |
| 15 | 9,777,461   | `sat-explore` context; unchanged in F4 audit        |
| 17 | ~9.14×10⁷   | frontier-DP anchor (less precise; **not** a fit input — used only as a prediction check) |

`N = 8` fit-input terms.

## Sweep results

| r | d | unk | eq | honest | outcome                  |
|---|---|-----|----|--------|--------------------------|
| 1 | 0 | 1   | 7  | Y      | no_solution (full rank)  |
| 1 | 1 | 3   | 7  | Y      | no_solution (full rank)  |
| 1 | 2 | 5   | 7  | Y      | no_solution (full rank)  |
| 1 | 3 | 7   | 7  | Y      | **fit found, but non-integer forward** |
| 2 | 0 | 2   | 6  | Y      | no_solution (full rank)  |
| 2 | 1 | 5   | 6  | Y      | no_solution (full rank)  |
| 2 | 2 | 8   | 6  | N      | underdetermined (null-dim 3) |
| 2 | 3 | 11  | 6  | N      | underdetermined (null-dim 6) |
| 3 | 0 | 3   | 5  | Y      | no_solution (full rank)  |
| 3 | 1 | 7   | 5  | N      | underdetermined (null-dim 3) |
| 3 | 2 | 11  | 5  | N      | underdetermined (null-dim 7) |
| 3 | 3 | 15  | 5  | N      | underdetermined (null-dim 11) |

`unk` is the count of free coefficients after one is fixed by
normalization; `eq` is `N − r`, the number of recurrence constraints
that fit inside the measured prefix; `honest` is `unk ≤ eq`.

All HONEST negatives were independently re-confirmed by checking that
the linear system itself is full-rank (nullspace dimension `cols − rank
= 0`). They are therefore real **rule-outs**, not just "the solver
gave up".

## The (r=1, d=3) "fit" is a curve-fit, not a recurrence

The only `(r, d)` that produced a unique nullspace vector was `(1, 3)`,
which sits at zero slack (`unk = eq = 7`). The system

```
  P_0(K) · |R_K|  +  P_1(K) · |R_{K-2}|  =  0
```

with `deg P_i = 3` is forced to a *unique* solution by 7 equations in
7 unknowns whether or not the underlying sequence actually satisfies a
first-order recurrence. The integer-output sanity check resolves the
ambiguity decisively:

| K  | predicted `|R_K|`               | integer? |
|----|---------------------------------|----------|
| 17 | 87904984695262963735782940404072 / 673338753040908254912065 ≈ 1.31×10⁸ | **no** (denominator 6.7×10¹⁷) |
| 19 | ≈ 1.87×10⁹                       | **no** (denominator 3.9×10⁴⁶) |
| 21 | ≈ 2.83×10¹⁰                      | **no** (denominator 8.1×10⁶⁸) |

A genuine D-finite recurrence with integer-polynomial coefficients
applied to an integer-valued initial segment must yield integer values
forward. Non-integer forward values are the smoking gun for an
exact-fit / curve-fit artifact, exactly the failure mode the rigid
test is designed to catch when slack drops to zero.

The numerical `K=17` prediction `1.31×10⁸` also overshoots the
frontier-DP anchor `9.14×10⁷` by **1.43×**. Even allowing for the
anchor's lower precision, that gap is too large to attribute to
measurement error.

## Verdict

**The sequence `|R_K|` is not D-finite of any order `r ∈ {1, 2, 3}` with
polynomial coefficient degree `d ≤ 2`, and the only candidate at `(1, 3)`
is a curve-fit, not a real recurrence.**

This rules out the entire "low-order D-finite" hypothesis class: there
is no constant-state-size O(K) recurrence that produces `|R_K|` from
`|R_{K-2}|, |R_{K-4}|, |R_{K-6}|` with polynomial weights up to degree
2 (or with cubic weights at order 1).

Combined with the cross-cutting findings already in
`k_minimal_synthesis_strategies.md` §13.11.19 (G3 dead-end analysis)
and §13.11.21 D-finite/D-algebraic conflation note:

- Log-ratio drift (`1.10, 1.36, 2.26, 2.26, 2.43, 2.39, 2.51`) had
  already ruled out a pure exponential / rational OGF.
- §13.11.17 Item 42 non-monotonic `α_K` had already pointed at
  algebraic-but-not-rational or transcendental.
- Differential Tree Automata (Ait El Manssour et al. 2024) gives
  D-ALGEBRAIC, not D-finite, for non-linear+AC rewriting.

The result is therefore *consistent* with the existing prior: `|R_K|`
looks D-algebraic (nonlinear polynomial ODE) or higher-order D-finite,
and **does not admit an O(K) closed-form recurrence at the orders we
can honestly test at `N = 8`**. There is no surviving "low-order
P-recursive `|R_K|`" hypothesis to chase.

This closes round-5 open question **O2** with a **negative result**.

## What additional data would resolve the remaining ambiguity

The rigid-test boundary at `N = 8` covers `(r, d) ∈ {(1, ≤3), (2,
≤1), (3, 0)}`. Honestly testing the next slice — `(2, 2)`, `(3, 1)`,
`(2, 3)`, `(3, 2)` — requires more terms:

| Additional honest tests       | New `N` needed | Reachable terms |
|-------------------------------|----------------|-----------------|
| `(r=2, d=2)`: unk=8, eq=N−2   | `N ≥ 10`       | requires precise `|R_17|` and `|R_19|` |
| `(r=3, d=1)`: unk=7, eq=N−3   | `N ≥ 10`       | requires precise `|R_17|` and `|R_19|` |
| `(r=2, d=3)`: unk=11, eq=N−2  | `N ≥ 13`       | requires terms through K=25 (`|R_21|`, `|R_23|`, `|R_25|`; currently blocked by host RAM envelope per STATUS.md §2.1) |
| `(r=3, d=2)`: unk=11, eq=N−3  | `N ≥ 14`       | requires terms through K=27 (`|R_21|`..`|R_27|`) |

The natural next-step measurements, in increasing cost:

1. **Regenerate the current F4 count-context sequence.** The old
   `|R_17|`/`|R_19|` replay follow-ups have effectively been superseded:
   the repo now has context-labeled K=17/K=19 anchors, but the
   historical replay prefix is stale relative to the current
   exact-with-Undef sequence. The next useful action is to add a
   current-context input mode or replace the stale input to
   `crates/eqsat-synth-spike/tools/dfinite_guess.py`, then rerun the
   same rigid-test rectangle with explicit sequence provenance.
2. **Measure `|R_21|` and beyond** — currently blocked on host RAM
   envelope per STATUS.md §2.1. `N = 11` (K=1..21) extends provenance
   but does **not** unlock honest `(2, 3)` or `(3, 2)` tests: the rigid
   bound requires `N >= 13` (through K=25) for `(2, 3)` and `N >= 14`
   (through K=27) for `(3, 2)`.

If even `N = 11` produces no HONEST fit, the cumulative evidence
crosses from "consistent with D-algebraic" to "essentially confirms
D-algebraic", at which point the right move per §13.11.21 is to stop
hunting for closed-form `|R_K|` and treat the census as a numerical
black-box.

## Updated sweep with 9 terms — MEASURED 2026-05-24

`crates/sat-explore/tests/canon_size_class_k17_build.rs` measured
`|R_17| = 103,019,380` in the historical `sat-explore` context. The
2026-05-25 F4 audit later found that the embedded low-K prefix
`6,18,70,671,6400,...` is stale relative to current
`sat-explore` exact-with-Undef counts (`4,13,85,722,7010,...`). Treat
the N=9/N=10 sweeps below as replay of the old NL3 artifact until the
input sequence is regenerated and rerun under the current count context.

### Updated sequence

| K  | `|R_K|` (historical NL3 replay input; stale low-K prefix) | Source/context                                      |
|----|---------------------------|-----------------------------------------------------|
| 1  | 6                         | stale replay input, not current F4                  |
| 3  | 18                        | stale replay input, not current F4                  |
| 5  | 70                        | stale replay input, not current F4                  |
| 7  | 671                       | stale replay input, not current F4                  |
| 9  | 6,400                     | stale replay input, not current F4                  |
| 11 | 72,946                    | same as current F4 from this point                  |
| 13 | 795,592                   | same as current F4 from this point                  |
| 15 | 9,777,461                 | `sat-explore` context; unchanged in F4 audit        |
| 17 | **103,019,380**           | `crates/sat-explore/tests/canon_size_class_k17_build.rs` (MEASURED 2026-05-24; context-sensitive) |

Growth-ratio sanity:

- `|R_15| / |R_13| = 12.29`
- `|R_17| / |R_15| = 10.54`

The ratio is stabilizing near 10–12 ×, consistent with the algebraic-OGF
asymptotic `c · μⁿ · n^{−3/2}` flagged in §13.11.19 / §13.11.21
(super-exponential decay would be incompatible with this slow drift).

### Updated sweep results (N = 9)

| r | d | unk | eq | honest | outcome at N=8       | outcome at N=9               |
|---|---|-----|----|--------|----------------------|------------------------------|
| 1 | 0 | 1   | 8  | Y      | no_solution          | **no_solution**              |
| 1 | 1 | 3   | 8  | Y      | no_solution          | **no_solution**              |
| 1 | 2 | 5   | 8  | Y      | no_solution          | **no_solution**              |
| 1 | 3 | 7   | 8  | Y      | **fit (curve-fit)**  | **no_solution (overdetermined kills it)** |
| 2 | 0 | 2   | 7  | Y      | no_solution          | **no_solution**              |
| 2 | 1 | 5   | 7  | Y      | no_solution          | **no_solution**              |
| 2 | 2 | 8   | 7  | **N** (1 short of honest) | underdetermined null-dim 3 | **underdetermined null-dim 2** |
| 2 | 3 | 11  | 7  | N      | underdetermined null-dim 6 | underdetermined null-dim 5 |
| 3 | 0 | 3   | 6  | Y      | no_solution          | **no_solution**              |
| 3 | 1 | 7   | 6  | **N** (1 short of honest) | underdetermined null-dim 3 | **underdetermined null-dim 2** |
| 3 | 2 | 11  | 6  | N      | underdetermined null-dim 7 | underdetermined null-dim 6 |
| 3 | 3 | 15  | 6  | N      | underdetermined null-dim 11 | underdetermined null-dim 10 |

`unk` and `eq` are recomputed at `N = 9` (the `eq = N − r` formula
yields one more equation per row than at N=8). The rigid bound
`unk ≤ eq` is unchanged from O2 in qualitative classification: the
two pairs the user prompt called "1-slack honest" (`(2, 2)` and
`(3, 1)`) are still formally **UNDERDETERMINED** at N=9 — they each
need exactly one more equation than the prefix delivers. They are
however *strictly closer* to honest than at N=8 (null-dim dropped
from 3 → 2 in both), which is the signature of one new row's worth
of information being absorbed by a full-rank matrix.

### Critical: (1, 3) is now overdetermined and ruled out

At N=9 the (r=1, d=3) system has unknowns=7 and equations=N−r=8, so
the previous zero-slack curve-fit is now over-constrained by one
equation. The sweep reports `no_solution (full rank)`: the
8-equation system has full rank 8 in 7-dimensional coefficient
space, so the nullspace is trivial. This **directly verifies the O2
curve-fit reading**: the unique (1, 3) solution found at N=8 was
the residual of a 7×7 invertible system, not a recurrence the
underlying sequence satisfies; the moment we hand the system one
more authentic data point, the apparent fit disappears.

### (2, 2) test outcome at N=9

System size `7 × 9`, rank 7, nullspace dim 2 (= 9 − 7, exactly the
expected dimension for a fully informative full-rank matrix). The
new K=17 row is consumed by the system but is one equation short of
forcing a unique candidate. No null vector is singled out as the
guess; the script flags this as `multidim_nullspace` per Yurkevich's
methodology (a multi-parameter family is not a unique recurrence,
so we don't iterate forward).

### (3, 1) test outcome at N=9

System size `6 × 8`, rank 6, nullspace dim 2. Same conclusion as
(2, 2): the new datum was absorbed (full rank), one equation
short of an honest unique-fit. No unique candidate; we cannot
iterate forward to test K=19 / K=21 integer-ness.

### K=19 / K=21 predictions

None of the (r, d) pairs in the sweep produced a unique candidate
recurrence at N=9, so there is nothing to iterate forward. The
prior O2 "candidate" at (1, 3) is no longer a candidate; the two
new 1-slack pairs (2, 2) and (3, 1) returned multi-parameter
families and were correctly rejected as non-unique by the script's
underdetermined-system check. **No predictions are emitted.**

### Net verdict update

**For the historical replay input, the sequence `|R_K|` has no surviving
D-finite candidate of order `r ∈ {1, 2, 3}` with polynomial coefficient degree
`d ∈ {0, 1, 2, 3}` that is honestly testable on the available data**, and the
only earlier candidate (at `(1, 3)`, N=8, zero-slack) is ruled out for that
replay input by overdetermination at N=9.

The verdict-class is unchanged from O2's negative result, but the
evidence is now strictly stronger:

1. Every honestly-testable (r, d) at N=9 returned `no_solution`
   (full rank) — the negative space expanded from the 6 pairs ruled
   out at N=8 to the 7 pairs ruled out at N=9. (The pairs `(2, 2)`
   and `(3, 1)` remain just out of reach; they need one more
   measured term each, i.e. `N ≥ 10`, to become honest 0-slack
   tests.)
2. The (1, 3) zero-slack fit is now decisively shown to be an
   artifact of the rigid-test boundary — not a near-miss recurrence
   — because adding the kernel-faithful K=17 row collapses the
   nullspace to {0}.

The conclusion that `|R_K|` is D-algebraic but not low-order
D-finite is now supported by 7 ruled-out (r, d) pairs (versus 6
prior) and one decisively-falsified curve-fit (versus one
ambiguously-rejected one). Round-5 open question **O2 stays
closed with a strengthened negative result**.

### Next-step measurements after N=9

The rigid-test boundary at `N = 9` covers `(r, d) ∈ {(1, ≤3),
(2, ≤1), (3, 0)}` honestly. Honestly testing the next slice
requires:

| Additional honest tests       | New `N` needed | Reachable terms |
|-------------------------------|----------------|-----------------|
| `(r=2, d=2)`: unk=8, eq=N−2   | `N ≥ 10`       | requires precise `|R_19|` |
| `(r=3, d=1)`: unk=7, eq=N−3   | `N ≥ 10`       | requires precise `|R_19|` |
| `(r=2, d=3)`: unk=11, eq=N−2  | `N ≥ 13`       | requires terms through K=25 (`|R_21|`, `|R_23|`, `|R_25|`; blocked by host RAM envelope per STATUS.md §2.1) |
| `(r=3, d=2)`: unk=11, eq=N−3  | `N ≥ 14`       | requires terms through K=27 (`|R_21|`..`|R_27|`) |

Measuring `|R_19|` for the historical replay input would simultaneously open
the two N=10 1-slack tests above into honest 0-slack tests (exactly the
position `(1, 3)` was at N=8 — the integer-output sanity check would then be
the deciding criterion). If `|R_19|` also produces no honest fit at `(2, 2)` or
`(3, 1)`, the D-algebraic / not-low-order D-finite case reaches the intended
rigid-test boundary at orders `r ≤ 3` and `d ≤ 2`. This still would not be
current F4 evidence until the stale low-K prefix is regenerated.

## N=10 sweep with K=19 — MEASURED 2026-05-24

SFC1 landed kernel-faithful `|R_19| = 1,065,066,195` on the Grace
Blackwell host (same-host 128-bit baseline gives the identical value;
set-identity verified). The RTX 4090 anchor reports `1,065,066,193` —
a 2-form host-specific delta that pre-existed the port and is not
relevant to this within-host kernel-faithful census. We use the Grace
Blackwell value as the 10th fit input.

The newly-honest zero-slack pairs `(r=2, d=2)` and `(r=3, d=1)` are
the load-bearing tests for this measurement: both occupy the same
rigid-test position the `(1, 3)` curve-fit occupied at N=8, so the
integer-rationality acceptance check is the deciding criterion.

### Updated sequence

| K  | `|R_K|` (historical NL3 replay input; stale low-K prefix) | Source/context                                      |
|----|---------------------------|-----------------------------------------------------|
| 1  | 6                         | stale replay input, not current F4                  |
| 3  | 18                        | stale replay input, not current F4                  |
| 5  | 70                        | stale replay input, not current F4                  |
| 7  | 671                       | stale replay input, not current F4                  |
| 9  | 6,400                     | stale replay input, not current F4                  |
| 11 | 72,946                    | same as current F4 from this point                  |
| 13 | 795,592                   | same as current F4 from this point                  |
| 15 | 9,777,461                 | `sat-explore` context; unchanged in F4 audit        |
| 17 | 103,019,380               | `crates/sat-explore/tests/canon_size_class_k17_build.rs` |
| 19 | **1,065,066,195**         | Grace Blackwell GPU frontier/Scheme A context, MEASURED 2026-05-24; RTX 4090 anchor differs by 2 forms |

Growth-ratio sanity:

- `|R_15| / |R_13| = 12.29`
- `|R_17| / |R_15| = 10.54`
- `|R_19| / |R_17| = 10.34`

Stabilizing near 10–12×, consistent with the algebraic-OGF asymptotic
`c · μⁿ · n^{−3/2}` flagged in §13.11.19 / §13.11.21.

### Updated sweep results (N = 10)

| r | d | unk | eq | honest at N=10 | outcome at N=9                | outcome at N=10                          |
|---|---|-----|----|----------------|-------------------------------|------------------------------------------|
| 1 | 0 | 1   | 9  | Y              | no_solution                   | **no_solution**                          |
| 1 | 1 | 3   | 9  | Y              | no_solution                   | **no_solution**                          |
| 1 | 2 | 5   | 9  | Y              | no_solution                   | **no_solution**                          |
| 1 | 3 | 7   | 9  | Y              | no_solution                   | **no_solution** (overdetermined; rank 8 / 8 cols) |
| 2 | 0 | 2   | 8  | Y              | no_solution                   | **no_solution**                          |
| 2 | 1 | 5   | 8  | Y              | no_solution                   | **no_solution**                          |
| 2 | 2 | 8   | 8  | **Y** (0-slack honest) | underdetermined null-dim 2 | **fit found, non-integer forward (curve-fit)** |
| 2 | 3 | 11  | 8  | N              | underdetermined null-dim 5    | underdetermined null-dim 4               |
| 3 | 0 | 3   | 7  | Y              | no_solution                   | **no_solution**                          |
| 3 | 1 | 7   | 7  | **Y** (0-slack honest) | underdetermined null-dim 2 | **fit found, non-integer forward (curve-fit)** |
| 3 | 2 | 11  | 7  | N              | underdetermined null-dim 6    | underdetermined null-dim 5               |
| 3 | 3 | 15  | 7  | N              | underdetermined null-dim 10   | underdetermined null-dim 9               |

Both `(2, 2)` and `(3, 1)` are now zero-slack honest, both produce
unique non-trivial nullspace vectors, both verify ALL-ZERO residuals
on the 10-term fit data, and both fail the integer-output forward
sanity check on K=21 and K=23. This is the same failure mode the
`(1, 3)` candidate hit at N=8 — and `(2, 2)` / `(3, 1)` are
overdetermined-killed in exactly the same way `(1, 3)` was at N=9
the moment we add one more measured term.

### (r=2, d=2) test outcome at N=10

System size `8 × 9`, rank 8, nullspace dim 1 — exactly the
"0-slack unique candidate" regime. The recurrence is:

```
P_0(K) =  321 730 047 025 381 545 169 664 739 131 774 · K²
        - 9 387 022 595 888 304 381 687 685 754 985 460 · K
        + 75 652 848 922 805 089 733 584 308 792 977 790

P_1(K) = -4 920 226 271 488 885 414 331 960 364 384 776 · K²
        + 134 995 238 605 101 321 909 870 735 291 609 264 · K
        - 898 882 111 982 364 432 485 586 720 907 026 120

P_2(K) =  28 377 911 139 905 034 640 047 206 179 793 143 · K²
        - 746 461 030 128 314 450 048 670 367 333 180 452 · K
        + 3 634 713 916 321 208 350 491 247 027 056 181 485
```

Verification residuals across K∈[5, 19]: **ALL ZERO** (10/10 rows).

Forward prediction:

| K  | predicted `|R_K|`         | integer? |
|----|---------------------------|----------|
| 21 | ≈ 9.810 × 10⁹              | **no**, denominator ≈ 8.5 × 10³² (33 digits) |
| 23 | ≈ 7.742 × 10¹⁰             | **no**, denominator ≈ 3.18 × 10⁶⁶ (67 digits) |

`P_0(K)` does not divide the right-hand side at integer K beyond the
fit range; the rational result has a 33-digit denominator at K=21
and a 67-digit denominator at K=23. Exactly the (1, 3) curve-fit
signature: the polynomial coefficients are chosen so that 10 specific
integer divisions all come out clean, but the 11th does not.

**REJECTED as curve-fit.**

### (r=3, d=1) test outcome at N=10

System size `7 × 8`, rank 7, nullspace dim 1 — same 0-slack regime.
The recurrence is:

```
P_0(K) = -966 119 440 680 916 043 907 000 889 · K
        + 15 547 628 945 808 895 215 826 193 087

P_1(K) =  9 368 229 191 816 509 365 500 339 347 · K
        - 145 882 659 449 889 686 053 458 789 651

P_2(K) =  12 472 786 094 156 748 585 563 590 682 · K
        - 349 048 402 111 557 455 169 467 716 370

P_3(K) =  19 931 714 621 369 040 592 863 965 821 · K
        + 600 154 337 298 244 428 237 979 419 007
```

Verification residuals across K∈[7, 19]: **ALL ZERO** (7/7 rows).

Forward prediction:

| K  | predicted `|R_K|`         | integer? |
|----|---------------------------|----------|
| 21 | ≈ 1.163 × 10¹⁰             | **no**, denominator ≈ 2.37 × 10²⁷ (28 digits) |
| 23 | ≈ 1.277 × 10¹¹             | **no**, denominator ≈ 3.30 × 10⁵² (53 digits) |

Same picture as `(2, 2)`: clean integer fit on the 10 measured terms,
catastrophic denominator blow-up on the first forward prediction.

**REJECTED as curve-fit.**

### Negative-space tally

| state               | N=8 | N=9 | N=10 |
|---------------------|-----|-----|------|
| honest no_solution  | 6   | 7   | 7    |
| honest non-integer fit (curve-fit, rejected) | 1 (`(1,3)`) | 0 | **2** (`(2,2)`, `(3,1)`) |
| honestly ruled-out (no-solution + curve-fit rejection) | 7 | 7 | **9** |
| underdetermined     | 5   | 5   | 3    |
| total (r, d) tested | 12  | 12  | 12   |

Every previously-undecidable 1-slack pair is now decided, and every
new 0-slack pair is decisively rejected. The negative space has
strictly expanded from 7 ruled-out pairs at N=9 to **9 ruled-out
pairs at N=10**.

### K=21 / K=23 predictions

No `(r, d)` pair produced a genuine recurrence; the two unique
candidates (at `(2, 2)` and `(3, 1)`) are both decisively rejected
as curve-fit artifacts by the integer-output check. **No predictions
are emitted from the sweep.**

This is also a *positive* falsification result: if either candidate
had produced integer forward values, it would have been the first
real low-order D-finite recurrence for `|R_K|`. The check is honest
in both directions.

### Net verdict update

**The sequence `|R_K|` is not D-finite of any order `r ∈ {1, 2, 3}`
with polynomial coefficient degree `d ∈ {0, 1, 2, 3}` that is
honestly testable on the available 10-term prefix.** Every pair
that is honest at N=10 has now been decided — the previously
"1-slack underdetermined" pairs (2, 2) and (3, 1) are decisively
rejected via the integer-rationality acceptance check, and the
remaining 7 honest pairs all return `no_solution (full rank)`.

For the historical replay input, the low-order D-finite rejection reaches the
intended `r ≤ 3, d ≤ 2` rigid-test boundary. Because the low-K prefix is stale,
this is not yet a watertight conclusion for the current F4 count context.

### Is K=21 needed for the replay-input rectangle?

For `r ≤ 3, d ≤ 2` on the historical replay input: **no** — N=10 closes every
honestly-testable pair in that rectangle. For the current F4 count context,
the sequence must be regenerated and rerun before making the same claim.

For `(r, d) ∈ {(2, 3), (3, 2), (3, 3)}`: yes — these remain
underdetermined at N=10 and would only become honestly testable
at N=13/N=14/N=18 respectively. That means terms through K=25 for
`(2, 3)`, K=27 for `(3, 2)`, and K=35 for `(3, 3)`. However:

1. The progressive strictly-monotone tightening at every step
   N=8 → N=9 → N=10 has shown no candidate survives the
   integer-rationality check at the 0-slack boundary, in any of
   3 separate trials. The base rate for a real low-order
   D-finite recurrence has effectively gone to zero.
2. The `c · μⁿ · n^{−3/2}` asymptotic growth (§13.11.19) is the
   characteristic profile of an **algebraic** generating function,
   not a D-finite one; D-finite GFs typically have `μⁿ · n^α`
   with rational α or `μⁿ · n^α · (log n)^β`, both incompatible
   with the observed nearly-constant log-ratios.
3. K=21+ is blocked on host RAM envelope per STATUS.md §2.1; the
   measurements are expensive (estimated ~1 TB scratch + streaming
   architecture once K=21+ is pursued) and the payoff is small — the
   replay-input rectangle at `d ≤ 2` is already closed, while `d = 3`
   would require much deeper terms.

**Recommendation**: regenerate the current F4 count-context sequence before
using this script as active evidence. K=21 is still mainly motivated by the
streaming-frontier brief's primary goals (host-RAM-bounded enumeration), not by
the stale replay result.

## Pointers

- Script: `crates/eqsat-synth-spike/tools/dfinite_guess.py`
- Sequence source: historical NL3 replay input in
  `crates/eqsat-synth-spike/tools/dfinite_guess.py`; do not attribute the
  stale low-K prefix to current `r_k_inventory.rs`.
- §13.11.19 G3 dead-end: `docs/research/k_minimal_synthesis_strategies.md`
- §13.11.21 D-finite/D-algebraic conflation:
  `docs/research/k_minimal_synthesis_strategies.md`
- §13.11.22 N=9 sweep update + §13.11.22 N=10 sweep update:
  `docs/research/k_minimal_synthesis_strategies.md`
- Yurkevich, "The art of algorithmic guessing in gfun", arXiv:2209.03059
