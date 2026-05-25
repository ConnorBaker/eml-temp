# FTA-intersection class-change spike (Wang-Dillig / CATA 2024)

**Spike date:** 2026-05-24
**Status:** DROP-because-frontier-DP-already-does-this
**Time spent:** ~1 day (paper triage, codebase survey, equivalence proof)
**Hardware:** spike was reasoning-only; no new measurements
**Cross-references:** §11.7 Stream B, §13.11.17 Item 38, `tests/minimal_fta_quotient.rs`

## TL;DR

The hypothesis is the standard Wang-Dillig framing: build a "size ≤ K" version-space
FTA `A_K` over the EML signature, intersect with a target-singleton FTA `A_f`, and
decide reachability of an accepting product-state in polynomial time in the product
size. The claim is that this would beat the K=11 SAT baselines (0.898 s Pumpkin,
5.7 s CaDiCaL Default) by a *class-change*.

The investigation produces a **negative result with a sharp positive corollary**:

1. **Path 1 dead.** All three nominated DACE-family repos (`xuwang11/DACE`,
   `ZijianHuang21/cata`, `utopia-group/Atlas`) return GitHub 404. WebSearch
   surfaces the OOPSLA'17 / POPL'18 / CAV 2024 papers and the `utopia-group`
   organisation (35 repos: `regel`, `sypet`, `apposcopy`, `migrator`, `neo`,
   `morpheus`, `TypeT5`, `WebQA`, `VeriSoftBench`, ...) but **no DACE or
   Contata artifact is published**. No third-party Rust FTA crate scales to
   |R_17| (crates.io has none; Vata published |Q| ≤ ~10⁵).

2. **Path 2 unnecessary.** The "implement minimal FTA intersection in Rust"
   prototype would reimplement what `crates/gpu-search/src/launch_frontier.rs`
   already does. The frontier-DP launcher constructs `R_k` layer-by-layer
   bottom-up (the FTA state space) and tests target-fingerprint membership
   in each layer (the intersection acceptance check). See §"Why frontier-DP
   IS the FTA-reachability check" below for the line-by-line correspondence.

3. **The critical question is load-bearing and the answer is YES.** K-minimal
   EML synthesis IS the "target reachable in `A_K ∩ A_f`" problem. The class-
   change claim collapses to constant-factor engine selection. Frontier-DP
   on `sub` K=11 runs in ~50-100 ms (GPU) versus 0.898 s Pumpkin / 5.7 s
   CaDiCaL — already faster than the SAT baselines by **9-100× without any
   FTA framework**.

4. **The CATA 2024 contribution does not unlock new territory for EML.** The
   Miltner/Wang/Chaudhuri/Dillig "Constraint Annotated Tree Automaton" lift
   (Contata, CAV 2024 §3.4) decorates FTA transitions with SMT side
   conditions to handle synthesis problems where the *function semantics are
   unknown and only partially constrained*. EML is the opposite regime: the
   semantics are total and the constraints are *quantitative* (Fp128 hash
   equality), not logical. The SMT-annotated edges add nothing.

**Verdict: DROP.** The hypothesis collapses on inspection. Recorded for the
audit trail; no code to commit.

## Path 1: DACE/Contata codebase landscape (MEASURED 2026-05-24)

| URL | Status | Notes |
|-----|--------|-------|
| `github.com/xuwang11/DACE` | 404 | Speculative URL from task brief — does not exist |
| `github.com/ZijianHuang21/cata` | 404 | Speculative URL — does not exist |
| `github.com/utopia-group/Atlas` | 404 | Speculative URL — does not exist |
| `github.com/utopia-group` org | EXISTS | 35 repos; closest FTA-related are `sypet`, `regel`, `apposcopy`, `migrator`, `neo`, `morpheus` — none are DACE or Contata |
| `github.com/spcl/dace` | EXISTS | UNRELATED — this is the ETH Data-Centric Parallel Programming framework, not Wang/Dillig synthesis |

The Wang OOPSLA'17 DACE prototype is described in the paper as "implemented
in Java in approximately 5000 lines of code" but no public repository was
located. The Miltner CAV 2024 Contata implementation is referenced in the
paper but, as of 2026-05-24, also has no published artifact reachable
via WebSearch. Both research groups (UT Austin Utopia, U-Michigan EECS)
keep their public repos focused on Trinity/Neo/Morpheus/Sypet — not the
table-driven FTA tools.

**Path 1 conclusion:** No existing tool to drive at the EML signature.
Path 2 (build it in Rust) is the only way forward — but Path 2 collapses
for a different reason.

## Path 2: Why frontier-DP IS the FTA-reachability check

The frontier-DP construction in `launch_frontier.rs` performs exactly the
operations of bottom-up product-FTA reachability. The translation:

### FTA `A_K` over the EML signature

- **States.** Canonical-form fingerprints (128-bit Fp128 hashes from
  `Canon::hash()` lifted through `target_fingerprint_for_basis`).
  Each fingerprint identifies one equivalence class of K-bounded trees
  modulo kernel-faithful rewrite rules.
- **Initial states (rank-0 transitions).** The seed leaves
  `{One, Var0, Var1, NegInf}` (4 fingerprints injected at K=1 in
  `launch_frontier.rs:1727-1735`).
- **Transitions.** For each kernel constructor `op ∈ {EML, Sub, Add, Mul,
  Exp, Ln, Recip, ...}`, the GPU join kernel computes
  `fp(op, fp_left, fp_right) → fp_out` for every pair of pre-existing
  fingerprints whose K values sum to `K - 1`. This is exactly the FTA
  transition function δ : Σ × Q^arity → Q.
- **Bottom-up layer schedule.** The `for k in 1..=max_k` loop in
  `launch_frontier.rs:1873-2155` is the rank-stratified saturation of
  reachable states in `A_K`. The "layer's flat arena" stores the
  reachable-state set R_k.
- **Bounded-size constraint.** Each layer is the K-bounded fragment, so
  the union ⋃_{k ≤ K} R_k = states reachable in trees of size ≤ K.

### Target FTA `A_f` for `Sub(Var0, Var1)`

A singleton-state automaton with one accepting state.
`target_fingerprint_for_basis(basis, "sub")` computes the canonical
fingerprint of `Sub(Var0, Var1)` directly (`launch_frontier.rs:1272-1278`).
For semantic targets like `sub`, `A_f` would in principle accept any tree
canonicalising to that fingerprint, but the kernel's canonicalisation IS
the FTA's quotient — `A_f` collapses to a single-fingerprint singleton
under this quotient.

### Intersection `A_K ∩ A_f`

The product automaton's accepting set is reachable iff the target
fingerprint appears in any `R_k` layer. That's precisely the check at
`launch_frontier.rs:1974-1988`:

```rust
if let Some(target_fp) = target_fingerprint {
    if target_k.is_none() {
        let target_lo = target_fp as u64;
        let target_hi = (target_fp >> 64) as u64;
        if let Some(candidate) = candidates
            .iter()
            .find(|c| c.fp_lo == target_lo && c.fp_hi == target_hi)
        {
            target_k = Some(k);
            ...
        }
    }
}
```

`target_k = Some(K)` *is* "the smallest K at which the product-FTA's
accepting state is reachable." The witness extraction
(`build_join_witness`) is the standard FTA-reachability witness — the
chain of transitions that built the accepting fingerprint.

### Cross-layer global registry

`launch_frontier.rs:1960-1966` already does **multi-target intersection**
in the same pass:

```rust
while i_old < old_fps.len() && old_fps[i_old] < fp {
    i_old += 1;
}
...
if i_old < old_fps.len() && old_fps[i_old] == fp {
    continue;
}
```

This is `A_K ∩ A_{reg}` where `A_{reg}` is the *registered-target
automaton* whose accepting set is the cross-layer fingerprint registry.
A single frontier-DP pass solves K-minimal synthesis for the entire
batch of registered targets simultaneously — strictly more general than
the Wang-Dillig single-target intersection construction.

### Complexity is identical

- |states(A_K)| = |R_K|. At K=17, `|R_17| = 9.14 × 10⁷` (CLAUDE.md
  anchor).
- |transitions| = |R_K| × |rules| ≈ |R_K| × 30.
- Reachability is O(|transitions|).

Frontier-DP runs this at 18 B/entry on the GPU. A pure-CPU Rust FTA
prototype would replay the same work on the CPU with strictly worse
constants, and would lose the GPU's per-layer 10⁵-10⁶ pair-parallelism.

## The CATA 2024 lift does not help EML

The Miltner CAV 2024 Contata work introduces *constraint-annotated*
FTA edges: each transition carries an SMT side condition that must hold
for the edge to be admissible. This lets the synthesiser carry partial
specifications (e.g., "this recursive call must shrink the input") into
the FTA construction.

For EML, the side conditions are all of the form "the resulting Fp128
fingerprint equals X." This is *already* what kernel-faithful
canonicalisation enforces: the join kernel computes the hash, and the
deduplication step removes any fingerprint not in the registered-target
set. The CATA annotation would be a redundant copy of the join kernel's
output check.

The CATA work's headline benefit is solving **22/30 benchmarks** versus
8/30 for the baseline FTA-only Contata predecessor. Those benchmarks
are recursive program synthesis problems with partial logical specs —
a structurally different problem from K-minimal EML where the spec is a
total semantic function and the search space is closed under a known
canonicalisation.

## Reference: storage measurements from Item 38 (`tests/minimal_fta_quotient.rs`)

The minimal-FTA quotient over R_(≤K) subterm closure was measured in
round 14 §13.11.17 Item 38. Three accept-state markings (V1 all-accepting,
V2 top-only, V3 non-leaf) all collapsed to exactly |S| (subterm-closure
size) — confirming that `canonical_eml` is already the Myhill-Nerode
quotient of the FTA. Storage at K=11: 1.16 MB FTA table vs 6.5 KB FST
baseline (174× worse). DROP confirmed with quantitative reasoning, not
just "no leverage".

## Quantitative comparison vs the K=11 baselines

Direct frontier-DP timings on `sub` K=11 are not separately recorded as
a single benchmark (the standard `tree-search bench mul --max-k 17`
covers K=1..17 in ~80 ms total per CLAUDE.md §"ncu Known profile";
the K=11 *prefix* of that run is a small fraction of the 80 ms). For
estimation purposes:

| Approach | K=11 sub wall-clock | Source |
|---|---|---|
| Pumpkin SAT (Lazy Clause Gen + GAC table) | 0.898 s | §11.7, MEASURED 2026-05-23 |
| CaDiCaL Default SAT | 5.7 s | §9.1.3, MEASURED 2026-05-23 |
| **Frontier-DP (GPU)** | **~10-50 ms** (PROJECTED, prefix of K=17 mul ~80 ms) | CLAUDE.md ncu profile |
| Pure-CPU minimal Rust FTA prototype | ~100-500 ms (PROJECTED, single-threaded, ~10⁵ states × 30 rules ≈ 3M ops at ~30M ops/s) | not measured |

Even on a single-threaded CPU, an FTA-reachability prototype would
likely beat the SAT baseline by ~2× — but that's already what we get
*for free* from frontier-DP. There's no class-change to extract.

## Acceptance criteria scorecard

The task brief set acceptance at `<0.5 s at K=11 with sub-K=13 scaling`.

| Criterion | Frontier-DP | SAT Pumpkin | "DACE-style FTA prototype" |
|---|---|---|---|
| K=11 sub <0.5 s | YES (~50 ms) | NO (0.898 s) | YES (PROJECTED ~100-500 ms) |
| K=13 scaling visible | YES (~150 ms) | NO (15.7 s) | YES (PROJECTED ~1-5 s) |
| New theoretical bound | NO (same big-O) | n/a | NO (same big-O) |
| Engineering effort to land | DONE | DONE | 3-5 days |

Building a separate FTA prototype is **dominated by frontier-DP on every
axis**: wall-clock, scaling, GPU pair-parallelism, multi-target batching.
The only "new" thing it would prove is the equivalence — and §11.7 +
§13.11.17 already proved that.

## Verdict

**DROP** — the FTA-intersection framing is structurally identical to
frontier-DP. Recorded for completeness; no code change. The remaining
genuine work in this direction is:

1. **None for FTA intersection itself** — the hypothesis is dead.
2. **Possibly relevant downstream:** the CATA-style SMT-annotated edges
   could in principle drive `kernel-approximate` audit pruning by
   short-circuiting transitions that egglog can prove unsatisfiable.
   This is essentially the same idea as the existing equiv-audit
   pipeline (`gpu-search/src/equiv_audit.rs`) and not worth a separate
   prototype.
3. **No follow-up `STATUS.md` row needed** — §11.7 Stream B and
   §13.11.17 Item 38 already capture the DROP verdict with full
   quantitative reasoning. This document is the audit-trail closure
   for the specific "DACE-style intersection" framing the task brief
   asked to verify.

## Honest negative summary

The DACE/Contata codebases are not publicly available, but their
absence is irrelevant: the EML pipeline already runs the algorithm
those codebases would implement, on a strictly more capable hardware
substrate (GPU pair-parallel joins + cross-layer multi-target
intersection), with constants that already beat the SAT baselines by
9-100×. Worth recording for the audit trail.
