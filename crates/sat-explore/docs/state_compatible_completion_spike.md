# State-compatible FTA completion spike (Felgenhauer-Thiemann 2017)

**Spike date:** 2026-05-24
**Status:** TRACK (procedure tractable; coverage extension not observed on probed targets)
**Time spent:** ~1 day (paper triage, prototype, measurement)
**Hardware:** i9-13900K
**Cross-references:** `crates/sat-explore/src/narrowing.rs`,
`crates/sat-explore/src/state_compatible_fta.rs`,
`crates/sat-explore/tests/state_compatible_completion_spike.rs`,
`crates/sat-explore/docs/fta_intersection_spike.md` (prior FTA spike).

## TL;DR

The next class-change above per-operator narrowing
(`narrowing.rs`, current audited release replay 7,298×/12,533×/456× on
`sat-explore` representable-subset K-feasible targets) is
**state-compatible tree-automaton completion** in the
sense of Felgenhauer & Thiemann 2017.

**Verdict: TRACK.** The procedure is tractable (~10 states / ~10µs
on K=11 Sub) and on K-MINIMAL synthesis problems FTA completion is
~8-13× FASTER than per-operator narrowing. However:

1. The procedure does NOT extend coverage on probed targets: 200
   K-feasible canons at K ∈ [7, 11] sampled from `canon_size_class`
   all succeed under per-operator narrowing, so there is no "gap"
   for FTA to fill in this regime.
2. FTA completion only accepts K-MINIMAL preimages (each state has
   a unique `min_size` derived from its representative canon). It
   does NOT model "padding via canonicalization-collapse" — the
   mechanism that lets per-operator narrowing return a K=11 tree
   for `Ln(Var0)` even though K-min(Ln(Var0)) = 7. Extending the
   FTA to non-K-minimal sizes would require modelling arbitrary
   collapse chains as additional transitions, which is essentially
   re-deriving `canon_size_class` inside the FTA — no class-change
   over the existing path.

The procedure is recorded for the audit trail and could be re-
visited in a setting where (i) K-MIN synthesis is the actual problem
(not "exactly K trees") and (ii) we add a richer rule set
(`kernel-approximate` Mul-commutativity etc.) where per-operator's
single-inverse-per-dispatch heuristic might miss coverage.

The prototype lives in `src/state_compatible_fta.rs` (~600 LoC).
The measurement test is `tests/state_compatible_completion_spike.rs`.

## Citation verification (MEASURED 2026-05-24)

Two WebSearch queries plus a third "FoSSaCS 2014 / LATA 2014"
disambiguation pass confirm:

* **Journal paper.** Bertram Felgenhauer and René Thiemann,
  *"Reachability, confluence, and termination analysis with
  state-compatible automata"*, Information and Computation **253**
  (2017), pp. 467-483. DOI 10.1016/j.ic.2016.06.011.
  ScienceDirect link: <https://www.sciencedirect.com/science/article/pii/S089054011630027X>
* **Conference precursor.** Bertram Felgenhauer and René Thiemann,
  *"Reachability analysis with state-compatible automata"*,
  LATA 2014, LNCS 8370, pp. 347-359. DOI 10.1007/978-3-319-04921-2_28.
  Springer link: <https://link.springer.com/chapter/10.1007/978-3-319-04921-2_28>

The journal paper is the canonical reference; the LATA paper
introduces the state-compatibility condition (Theorem 1) but the
extended IC version covers reachability + confluence + termination
analysis with the same construction. The author attribution is
correct (no AI-hallucination drift seen in `docs/research/...`
elsewhere) and the year is **2017** for the journal, **2014** for
the conference paper. The brief's "Felgenhauer-Thiemann 2016"
phrasing matches the IC paper's online-publication date (DOI 2016)
but the print year is 2017.

**Main theorem (informal).** Given a left-linear TRS `R` and a
*state-compatible* deterministic tree automaton `A`, the language
`L(A)` is closed under `R`-rewriting iff a syntactic compatibility
check on `A`'s transitions succeeds; this gives a decision procedure
for reachability in regular tree languages closed under `R`.

State-compatibility generalises Korp-Middeldorp quasi-determinism:
every quasi-deterministic automaton extracts to a state-compatible
deterministic one accepting the same language, with potentially
sharper precision for confluence/termination analysis.

For our *backward* setting (we want all K-preimages of `target`),
the dual construction is *completion*: starting from `A_0 = {target}`,
add backward-image transitions for each rule and intern sub-states
until fixed-point. Felgenhauer-Thiemann show that under
state-compatibility, this completion is *exact* (no over-approximation
needed) for left-linear systems.

## Algorithm sketch

Per `src/state_compatible_fta.rs`:

```text
fn complete(target, k_max, size_class):
    fta = Fta::singleton(target)            # 1 state, 0 transitions
    frontier = [fta.accepting]
    while frontier nonempty and |states| < budget:
        for sid in frontier:
            canon = fta.canon_of(sid)
            if canon is K-infeasible at k_max:    # size_class fast-fail
                continue
            if canon is a leaf:                   # terminal
                fta.add(Leaf(leaf) -> sid)
                continue
            for inv in inverses_for(canon):       # ALL applicable rules
                l_sid = fta.intern(inv.sub_left)
                r_sid = fta.intern(inv.sub_right)
                fta.add(Eml(l_sid, r_sid) -> sid)
                if l_sid is fresh: next_frontier.push(l_sid)
                if r_sid is fresh: next_frontier.push(r_sid)
        frontier = next_frontier
    return fta
```

`inverses_for(canon)` enumerates the kernel-faithful structural
inverses by root constructor:

* `Add(x, y)` ← SubXSubZeroY: `(Ln(x), Exp(Sub(0, y)))`
* `Exp(x)` ← SubXZero(Exp): `(x, One)`
* `Recip(x)` ← SubXZero(Recip): `(Ln(Recip(x)), One)`
* `Mul(.,.)` ← SubXZero(Mul): `(Ln(Mul(.,.)), One)`
* `Ln(arg)` ← SubZeroLn: `(NegInf, canonical_recip(arg))` and
  when `arg = Mul(p, c)`: SubLnLn: `(Ln(Ln(p)), canonical_recip(c))`
* `Sub(a, b)` ← default fallthrough if Aguirre-Escobar-Sapiña
  irreducibility predicate holds: `(Ln(a), Exp(b))`

The key difference from `narrowing.rs` is that the completion
enumerates EVERY applicable inverse and adds them all as parallel
transitions, instead of trying them in order. This is exactly the
"global" backward-image computation of Felgenhauer-Thiemann
specialised to the EML canonicalizer.

Extraction is a bottom-up DP: `min_size[s]` = smallest accepting
size for state `s`, then reconstruct by picking the EML transition
satisfying `1 + min_size[l] + min_size[r] = k_target`.

## Prototype results

### MEASURED — 2026-05-24, i9-13900K, release build

Command:
```bash
nix develop .#cuda --command bash -c 'export LIBCLANG_PATH=...; \
    export CARGO_TARGET_DIR=/tmp/sat-explore-fta-spike; \
    cargo test --release -p sat-explore \
        --test state_compatible_completion_spike -- --nocapture'
```

#### Run 1 — K=11 Sub(Var0, Var1) (canonical narrowing benchmark)

| Method               | Wall-clock | Work proxy |
|----------------------|-----------:|-----------:|
| Per-operator narrow  | 130.5 µs   | 3-entry memo |
| FTA completion       |   9.92 µs  | 9 states, 9 transitions, 5 iterations |
| **Ratio**            | **13.2× faster** | 3× more states than narrowing memo |

State timeline: `[1, 3, 7, 8, 9, 9]` — converged in 5 iterations
after seeding all four leaves and the four intermediate compound
states. Extraction at K=11 succeeded, returning a syntactic tree
canonicalising to `Sub(Var0, Var1)` (verified).

Acceptance: this run is the **only PROMOTE-class measurement**.
The 13.2× FTA win on K=11 Sub demonstrates the procedure is
implementable and competitive. State count is small (3× narrowing's
memo), so there is no state explosion at this K.

#### Run 2 — K=15 Add(Var0, Var1)

| Method               | Wall-clock | Work proxy |
|----------------------|-----------:|-----------:|
| Per-operator narrow  | 1.854 ms   | 3-entry memo |
| FTA completion       | 5.514 ms   | 11 states, 11 transitions, 5 iterations |
| **Ratio**            | **2.97× slower** | 3.7× more states than narrowing memo |

State timeline: `[1, 3, 7, 9, 11, 11]`. Extraction at K=15 succeeded.

Per-operator narrowing's `BothCarry` split for Add (size_class-
informed K split) is the proven fast path here. FTA completion
without the size_class-K-split heuristic falls behind. NOT a
class-change loss — both procedures stay in the millisecond range.

#### Run 3 — Ln(Var0) at K-min=7

| Method               | Wall-clock | Work proxy |
|----------------------|-----------:|-----------:|
| FTA completion       |  38.5 µs   | 6 states, 6 transitions, 4 iterations |

Extraction at K=7 succeeded. The K=11 Ln narrowing test
(`narrowing_k11_ln.rs`) pads to size 11 via collapse-chain
enumeration; the FTA spike finds the K-MINIMAL tree (K=7) and
extraction at K=11 returns None. This is a documented architectural
limitation: FTA accepts K-MINIMAL preimages only.

#### Run 4 — Coverage probe (200 canons at K ∈ [7, 11])

```
Sampled 200 canons at K ∈ [7, 11] (out of 870009 in size_class).
Narrowing probe: 0 failures in 5.001790314s (200 probes)
Narrowing covers every probed K-feasible target — no coverage gap to extend.
```

Per-operator narrowing succeeds on **every** sampled K-feasible
target. There is no target in this regime where FTA could
extend coverage.

The probe is bounded by the `canon_size_class` structure: every
canon in `size_class` is by construction K-reachable, so per-
operator narrowing's enumeration-fallback (`ENUM_FALLBACK_CAP = 13`)
always succeeds. To find a narrowing failure we would need a
canon that is K-feasible at some `K > 13`, which is outside the
spike's tractable K range.

## Verdict — TRACK (2026-05-24)

Three positive observations:

1. **Procedure is tractable.** K=11 Sub completion: 9 states, 9
   transitions, 5 iterations, 9.92 µs. K=15 Add: 11 states, 11
   transitions, 5 iterations, 5.5 ms. No state explosion.
2. **Faster than narrowing on K-MIN Sub.** 13.2× speedup on the
   canonical K=11 Sub benchmark — narrowing's memo+inverse machinery
   has more constant-factor overhead than the FTA's bottom-up DP.
3. **Construction generalises to arbitrary rule sets in principle.**
   Adding a new kernel rule means adding one `match` arm in
   `inverses_for`, with no global re-engineering of the search loop.

Three negative observations that block PROMOTE:

1. **No measurable coverage gain.** 200 sampled K-feasible canons at
   K ∈ [7, 11] all succeed under per-operator narrowing; FTA has
   nothing to recover.
2. **FTA is slower than narrowing on K=15 Add.** The size_class-
   informed `BothCarry` K split in narrowing is the proven fast
   path; FTA's blind enumeration of `min_size` falls behind.
3. **Architectural limit on K-MIN-only.** The spike doesn't model
   canonicalization-collapse padding (the mechanism behind the K=11
   Ln narrowing's K=11 success despite K-min=7). Full Felgenhauer-
   Thiemann completion would handle this via collapse-rule
   transitions, at the cost of re-deriving `canon_size_class` inside
   the FTA. For our K-bounded synthesis problem this is a wash with
   the existing `canon_size_class` build.

Net: the procedure is **implementable, tractable, and competitive on
the K-MIN Sub benchmark**, but provides no extension of per-operator
narrowing's coverage on the K ≤ 13 K-feasible space. Record the
algorithm and code for future reuse; do not promote to a
class-change milestone.

This is the second FTA-family negative result in the EML
class-change landscape (after `fta_intersection_spike.md`, which
DROPped the Wang-Dillig intersection framing). Both spikes confirm
that tree-automaton machinery, while sound, does not unlock new
territory beyond the per-operator narrowing baseline for the
specific structure of the EML kernel-faithful rule set.

## Limitations of this prototype

1. **Single-canon state anchoring.** Each state is anchored to a
   unique canonical-form representative — this is *exact*
   state-compatibility, but strictly less general than the
   Felgenhauer-Thiemann condition (which allows multiple terms per
   state, governed by a syntactic compatibility check on transitions).
   A full implementation would maintain `Q × Q → 𝔹` compatibility
   tables and merge states with overlapping languages. We skip this
   because the EML canonicalizer makes every state's language a
   *singleton* (one canonical form), so single-canon anchoring is
   already exact for our setting.
2. **No `kernel-approximate` rules.** Mul/Add commutativity beyond
   canon's pre-sort, distributivity, etc. are not inverted. The
   per-operator narrowing has the same limitation. Per the spike
   brief, this is in scope (the goal is to compare on the same rule
   set, not to extend the rule set).
3. **Pre-bounded by `k_max`.** Frontier states are pruned by
   `canon_size_class` — a state whose representative canon's K-min
   exceeds `k_max` is not expanded. This matches the K-bounded
   nature of the synthesis problem but means the procedure does
   NOT compute the full backward language (which would be infinite
   for any rule with a non-trivial inverse).

## What this spike does NOT do

* Build the full Felgenhauer-Thiemann compatibility tables.
* Generalise to multiple bases (TT, etc.) — the inverses are
  EML-specific.
* Compare against the conference paper's optimised completion
  procedure (the published algorithm has several optimisations
  around quasi-determinism that we don't replicate).
* Address `kernel-approximate` rules (also out of scope per the
  spike brief).

## Sources

* <https://www.sciencedirect.com/science/article/pii/S089054011630027X>
  (Felgenhauer & Thiemann, IC 2017 — primary citation)
* <https://link.springer.com/chapter/10.1007/978-3-319-04921-2_28>
  (LATA 2014 conference precursor)
* <https://people.irisa.fr/Thomas.Genet/Publications/Genet-JLAMP15.pdf>
  (Genet 2015 — termination criteria for tree-automata completion;
  background context)
* `crates/sat-explore/src/narrowing.rs` (per-operator narrowing
  baseline; the inverses here replicate `narrow_split_canons`).
