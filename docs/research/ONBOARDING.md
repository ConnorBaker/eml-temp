# Onboarding for the K-minimal EML synthesis research arc

**For fresh agents and contributors**. Read this BEFORE writing any
research-flavoured prompt, proposing any new approach, or attempting
any "what could we try next" investigation.

The §13.11 research arc spans ~10 rounds of investigation across
~20 distinct algorithmic approaches over multiple sessions. The
documentation is comprehensive but fragmented across ~10 files; this
doc is the single entry point.

---

## 1. Project summary (3 paragraphs)

This repository implements an **ahead-of-time specialized search for
K-minimal forms** in generated bases — `eml(x, y) = exp(x) - ln(y)`,
TT, and 12 other operator bases. The CPU/Rust side at
`crates/{search,sat-explore,dag,tools}` owns canonical-form
normalization, SAT/narrowing encoding, and registries; the GPU/CUDA
side at `crates/gpu-search/` owns the frontier-DP kernels that
enumerate all K-bounded canonical forms.

**The K-minimal synthesis problem**: given a target canonical form T
in the kernel theory, find the smallest syntactic tree whose
canonicalization equals T. The frontier-DP at
`crates/gpu-search/src/launch_frontier.rs` is structurally an
A_K ∩ A_target reachability algorithm; it has measured |R_K| (the
count of distinct canonical forms at exactly K) up to K=19 inclusive,
and projects K≥21 via streaming-frontier engineering work.

**The research arc** investigated whether algorithmic class-change
improvements (sub-exponential algorithms, closed-form |R_K|
predictions, etc.) are possible. After ~20 candidate approaches:
**one class-change LANDED** (per-operator narrowing for kernel-faithful
K-feasible targets, 49,938× / 12,494× / 7,541× / 459× speedups on
4 canonical targets, validated against 178 adversarial probes with
zero bugs). All other class-change candidates DROPPED with explicit
structural proofs.

---

## 2. The authoritative reading order

```
1. CLAUDE.md                                        (auto-loaded)
2. docs/research/k_minimal_synthesis_strategies.md
   §13.11.23 closure summary                        (~600 lines, line ~7689+)
3. docs/research/literature_index.md (top section)  ("Final state" block)
4. docs/research/not_pursued.md                     (before proposing anything new)
5. docs/research/STATUS.md                          (streaming-frontier engineering)
6. Spike-specific docs in crates/*/docs/            (as needed)
```

**The five-minute version**: read CLAUDE.md (auto-loaded) + this
ONBOARDING.md + the "Final state" block at the top of
`literature_index.md`. That's enough context to NOT propose
already-dismissed ideas and to know where the LANDED code lives.

**The one-hour version**: add §13.11.23 from the strategies doc
(approach/result/interpretation/decision/blocker per investigation).

**The deep dive**: read the strategies doc §13.11.10 onward (the
adversarial verification rounds), then each spike-specific doc as
referenced.

---

## 3. What LANDED (the surviving positive results)

| Result | Location | Measurement |
|---|---|---|
| **Narrowing class-change** | `crates/sat-explore/src/narrowing.rs` (734 LoC) | K=15 Add 1.47 ms / 7,541×; K=11 Sub 71.9 µs / 12,494×; K=11 Ln 1.96 ms / 459× |
| Items 8+31 SAT prune | `crates/sat-explore/src/k15.rs::encode_k15_for_shape_pruned` | 96.77% body-clause reduction; 23.5× wall-clock on K=15 add |
| `canon_size_class_through_k17` | `crates/sat-explore/src/k15.rs::canon_size_class*` | 9.78M canons (K≤15) in 30 s; 113M canons (K≤17) in 5.6 min + 91 GB RSS |
| `Canon::ac_hash` | `crates/sat-explore/src/k5.rs::Canon::ac_hash` | Zero collisions on R_1..R_13 (vs 114,862 polynomial-hash collisions) |
| FST registry at K=11/13/15 | `crates/sat-explore/tests/fst_registry_prototype.rs` | 187.8× → 894.5× → 2425× compression |
| 169-probe adversarial battery | `crates/sat-explore/tests/narrowing_adversarial.rs` (1048 LoC) | Zero soundness/completeness bugs |
| State-compatible FTA (TRACK) | `crates/sat-explore/src/state_compatible_fta.rs` (708 LoC) | K=11 Sub K-min in 9.92 µs (13.2× vs narrowing); no coverage extension |
| Build speedup ~10× | various Cargo.toml + `crates/gpu-search/build.rs` | gpu-search release build 38m+ → 3m 44s |

---

## 4. What's measured (|R_K| anchors)

| K | \|R_K\| (kernel-faithful) | Source |
|---|---:|---|
| 1 | 6 | r_k_inventory |
| 3 | 18 | r_k_inventory |
| 5 | 70 | r_k_inventory |
| 7 | 671 | r_k_inventory |
| 9 | 6400 | r_k_inventory |
| 11 | 72946 | r_k_inventory (post-§13.11.12 mirror fix) |
| 13 | 795,592 | r_k_inventory |
| 15 | 9,777,461 | canon_size_class_through_k15 |
| 17 | 103,019,380 | canon_size_class_through_k17 (O1, 2026-05-24) |
| 19 | 1,065,066,195 | SFC1 K=19 Scheme A bench (2026-05-24, cross-host ±2 forms) |
| 21 | unmeasured | Blocked on 94 GB host envelope; only needed for streaming-frontier engineering |

K=19/K=17 ratio = 10.34. K=17/K=15 = 10.54. Growth ratio stabilizing
near 10-12×, consistent with `c·μⁿ·n^{-3/2}` algebraic-OGF asymptotic
(Drmota-Lalley-Woods).

Cross-doc anchor `|R_17| = 9.14×10⁷` in CLAUDE.md refers to the
**kernel-faithful + kernel-approximate** combined GPU measurement.
The 103M kernel-faithful number is from the sat-explore mirror which
covers only kernel-faithful rules.

---

## 5. The DROP ledger (read BEFORE proposing anything)

| Candidate | Drop reason | Where |
|---|---|---|
| Operadic OGF (Khoroshkin-Piontkovski) | 6 non-linear rules + AC orbits ⇒ infinite GB; even with finite GB, only D-algebraic, NOT D-finite | §13.11.23.2 + `crates/eqsat-synth-spike/docs/operadic_ogf_spike.md` |
| FTA intersection (Wang-Dillig DACE/Contata) | frontier-DP IS the FTA ∩ reachability algorithm | §13.11.23.3 + `crates/sat-explore/docs/fta_intersection_spike.md` |
| STG / Top-DAG rewriting substrate | subtree-equality is 12% of cost, FLAT in K; STG optimizes wrong fraction | §13.11.23.4 + `tests/stg_canonicalization_bench.rs` |
| TA-with-constraints + D-finite census | RETRACTED via A2 (hallucinated "Frasca-Caccia"; actual paper proves D-algebraic) | §13.11.23.5 + `literature_index.md §3` |
| State-compatible automaton completion | Sound but no coverage extension over narrowing | §13.11.23.6 + `crates/sat-explore/docs/state_compatible_completion_spike.md` |
| Smallest Grammar lower bound | Loose 3-7×; K_min driven by intro-rule chain length, not compressibility | §13.11.23.7 |
| **D-finite \|R_K\| at low order** | WATERTIGHT NEGATIVE at r≤3, d≤2 across N=8/9/10 (3 successive curve-fit rejections) | §13.11.23.8 + `docs/research/dfinite_guess_results.md` |
| Streaming as class-change | Engineering trade (RAM↔IO), not algorithmic class | user correction post-§13.11.18 |
| ~10 more (PTHash, Top-DAG bytes, babble, bisim, Wedderburn-Etherington orbits, LSTAs, Soufflé, ASP, dreal4, RL frontier pruning, ...) | See `docs/research/not_pursued.md` sections A-G | `not_pursued.md` |

**Before proposing a new approach: grep `not_pursued.md`** for the
approach's structural keyword. The doc has explicit "revisit-when"
conditions per entry. If your new evidence doesn't satisfy them, the
dismissal stands.

---

## 6. Cross-cutting meta-findings

These are the lessons that apply beyond any single investigation:

### 6.1 Citation hallucination is systematic

The Haiku audit (V1) found 36% of agent-reported citations had
defects:
- 5 hallucinated authorships (e.g. "Frasca-Caccia 2024" → actually
  Ait El Manssour et al.; "Meseguer-Thati" → Escobar-Meseguer-Sasse;
  "Felgenhauer-Tiwari" → de Oliveira Oliveira; etc.)
- 13 co-author omissions
- 3 wrong venues/years

**Policy**: every citation in `literature_index.md` must be WebFetch-
verified by main-thread, not just by an agent. Entries marked
`[UNVERIFIED]` are provisional. arXiv IDs and DOIs are usually
correct; author names and venues are the hallucination targets.

### 6.2 D-finite ≠ D-algebraic (distinction matters)

Agents have repeatedly conflated these:
- **D-finite** (P-recursive): linear ODE with polynomial coefficients
  ⇒ O(K) per term via recurrence.
- **D-algebraic**: polynomial (often nonlinear) ODE ⇒ no general O(K)
  guarantee.

The Differential TA paper (arXiv:2407.08218) proves D-algebraic.
Khoroshkin-Piontkovski for operads proves D-algebraic. Neither gives
O(K). The narrowing class-change is the ONLY measured O(K)-style
result for K-minimal targeted search.

### 6.3 Operational frameworks beat algebraic ones for non-linear+AC theories

EML's 6 non-linear rules (SubSelf, SubXSubXY, etc.) and AC-normalization
for Add/Mul block every algebraic framework tried:
- Colored operads (no diagonal)
- Polynomial functors (Niu-Spivak)
- Species + plethystic substitution
- Wilf-classes pattern-avoidance
- MTTs (SubSelf non-regular)

But OPERATIONAL frameworks handle it:
- Narrowing (LANDED)
- Tree-automaton-with-constraints (could decide membership in poly
  time; doesn't give a closed-form |R_K|)
- Frontier-DP (operational FTA reachability)

If proposing a new "algebraic" approach, the burden of proof is on
showing how non-linearity is handled.

### 6.4 The yardstick matters

Multiple candidates were DROPPED initially against the wrong yardstick
(FST storage bytes) then re-examined under operations yardstick. Some
DROPs survived (Item 38 FTA storage = bisim quotient); some flipped
(Item 8/31 prune ladder). For ANY compression-based proposal, ask:
"what operation does this primitive accelerate, and what fraction of
the workload is that operation?" The G3 cost-profile measurement is
the model — 12% subtree-equality is the upper bound for any
"O(1)-subtree-equality" pitch.

### 6.5 Per-target STRUCTURE dominates worst-case complexity

EML's worst-case is N2EXPTIME under polynomial-order termination
(Baader-Giesl arXiv:2412.06047). Average-case can still be polynomial
(narrowing's microsecond wall-clock is consistent with this). The
"narrowing-unique" easy class characterization is GENUINELY
UNCHARACTERIZED in the literature — our empirical finding is
original work.

### 6.6 Parallel agents on Cargo.toml don't compose

Multiple agents editing Cargo.toml concurrently race each other. The
build-speedup work (round-8) had to serialize: BT5/BT8/BT10 conflicted
on workspace deps. For ANY future multi-agent Cargo.toml work,
serialize or scope-isolate via separate Cargo workspaces.

### 6.7 "Measure clean rebuild" inside agent time limits is structurally fragile

Several agents (NRC1, MV1, BT5, SFC1 initial) hit their session
timeouts while waiting for 30-60 min clean builds. Pattern: either
the agent does the code change OR a wall-clock baseline measurement
— but not both within a single session. Future build-related agents
should be scoped to one or the other.

---

## 7. Decision trees for common questions

### 7.1 "I have a new algorithmic-improvement idea"

```
1. grep `not_pursued.md` for your structural keyword
   (operad, FTA, automaton, narrowing, hashcons, MTT, polynomial,
   functor, top-dag, compress, etc.)
2. If found → check the "revisit-when" condition. If your new
   evidence doesn't satisfy it, STOP.
3. If novel → check §13.11.23.1-10 in strategies doc for the
   structural-obstacle pattern (non-linearity? AC? wrong yardstick?
   D-finite vs D-algebraic?). Pre-emptively address.
4. Propose in conversation with: hypothesis, structural argument
   for class-change, concrete measurement that would falsify it.
```

### 7.2 "I want to extend narrowing"

```
1. Read crates/sat-explore/src/narrowing.rs + the existing tests.
2. Check kernel_approximate_inversion.md if the target requires
   kernel-approximate rules (e.g. K=17 Mul/Div) — narrowing is
   OUT OF SCOPE for those.
3. Read §13.11.23.1 for the structural property "100% non-Sub-rooted
   forms in |M_K| are narrowing-unique".
4. Add tests following the pattern of `narrowing_extended.rs`.
```

### 7.3 "I want to add a new |R_K| measurement"

```
1. K ≤ 15: trivially via canon_size_class_through_k15.
2. K = 17: via canon_size_class_through_k17 (5.6 min, 91 GB RSS).
3. K = 19: via SFC1's Scheme A K=19 bench
   (`crates/gpu-search/tests/scheme_a_k19_bench.rs`).
4. K = 21+: blocked on RAM; see STATUS.md §2.1.
```

### 7.4 "I want to speed up the build"

```
1. Read docs/research/build_speedup.md fully.
2. Tier 1 is already applied (profile.test-fast, cubin_freshness_mtime).
3. Tier 2 partially applied (gpu-bases-full, sat feature, egglog feature).
4. Tier 3 (remove include_bytes! of CUBINs) NOT applied — needs
   test-harness audit; ~50 MB rlib if landed.
```

### 7.5 "I want to scale to K=21+"

```
1. Read STATUS.md §2 — RAM/IO engineering work.
2. Streaming-frontier briefs: streaming_frontier.md,
   radix_partitioning.md, smaller_fingerprints.md,
   witness_arena_streaming.md.
3. The four briefs each have §Measurement sections with explicit
   acceptance criteria.
4. NOT a class-change opportunity (per §13.11.23 / streaming DROP).
```

---

## 8. Reproducers

```bash
# Narrowing class-change (LANDED, ~2 ms per target)
nix develop .#cuda --command bash -c '
  export LIBCLANG_PATH=$(nix-store --query --references $(which clang) 2>/dev/null | grep clang-.*lib | head -1)/lib
  cargo test -p sat-explore --release \
      --test narrowing_k15_add --test narrowing_k11_sub \
      --test narrowing_k11_ln --test narrowing_adversarial \
      --test narrowing_extended -- --nocapture
'

# Items 8+31 SAT prune (LANDED, 23.5× wall-clock on K=15 add)
nix develop .#cuda --command bash -c '
  export LIBCLANG_PATH=$(nix-store --query --references $(which clang) 2>/dev/null | grep clang-.*lib | head -1)/lib
  cargo test -p sat-explore --release --test k15_prune_audit -- --nocapture
'

# K=17 canon_size_class build (~5.6 min, 91 GB RAM)
nix develop .#cuda --command cargo test -p sat-explore --release \
    --test canon_size_class_k17_build -- --ignored --nocapture

# K=19 Scheme A bench (~87 s, 69 GB RAM)
nix develop .#cuda --command cargo test -p gpu-search --release \
    --features scheme-a --test scheme_a_k19_bench -- --ignored --nocapture

# Operadic GB structural probe (Spike B, takes < 30s for linear subset)
cd crates/eqsat-synth-spike/tools && singular operadic_probe.sing

# D-finite guess (across N=8/9/10, takes seconds, sympy only)
python3 crates/eqsat-synth-spike/tools/dfinite_guess.py

# State-compatible FTA prototype (~ms range)
nix develop .#cuda --command cargo test -p sat-explore --release \
    --test state_compatible_completion_spike -- --nocapture

# Smallest grammar lower-bound experiment
nix develop .#cuda --command cargo test -p sat-explore --release \
    --test smallest_grammar_lower_bound -- --nocapture
```

---

## 9. Known open questions / not-yet-attempted

These remain genuinely open (not DROPPED, just not yet investigated):

1. **`register_only_kernels.md` Moves 1-4** — kernel-side register-
   pressure work. Move 1 audits closed 2026-05-24
   (§5 audits via MV1 round-6); Phase A/B/C implementation pending
   (~2-3 weeks per Move).
2. **K=21+ frontier-DP** — needs streaming-frontier Candidate A
   build (~2000 LoC per STATUS.md §2.2). Not class-changing, but
   would extend the measured-anchor table.
3. **Open math problem**: "equational/AC tree automata + D-finite
   census GF" — surfaced by A2 during the G4 retraction. PhD-scale
   research; would resurrect the algebraic-OGF path if closed.
4. **Babble rule-discovery on K=11/13** — never tested. Could
   augment kernel-faithful rules (shrinks |R_K| at every K
   multiplicatively if new equivalences are found).
5. **MTTs Stage A** — tracked since §13.11.17 with ~400 LoC
   prototype budget. Stage A gating measurement (SubSelf miss-rate
   at K=11) would tell us whether to invest in Stage B.

---

## 10. Code-level entry points

If reading code rather than docs:

| Crate | What's there |
|---|---|
| `crates/sat-explore/src/narrowing.rs` | The LANDED class-change |
| `crates/sat-explore/src/k15.rs` | K=15 SAT encoder + canon_size_class through K=17 |
| `crates/sat-explore/src/k5.rs` | `Canon` enum + `canonical_eml` mirror of kernel-faithful rules |
| `crates/sat-explore/src/state_compatible_fta.rs` | SCA1 TRACK prototype |
| `crates/sat-explore/src/smallest_grammar.rs` | A4 DROPped lower-bound primitive |
| `crates/sat-explore/src/catalan_orbits.rs` | Wedderburn-Etherington orbit precompute (kept for future commutative-basis use) |
| `crates/gpu-search/src/launch_frontier.rs` | The GPU frontier-DP = FTA ∩ reachability |
| `crates/gpu-search/build.rs` | nvcc invocation, gpu-bases-full feature gate, cubin freshness mtime gate |
| `crates/gpu-search/src/rewrite/fp_action.cuh` | Move 1 FpSlot scaffold (audits closed; implementation pending) |
| `crates/dag/src/kernel_syntax.rs` | KernelBasis registry + canonical rule set |
| `crates/dag/src/egglog_runner.rs` | Kernel-rule oracle (now feature-gated; default-on for compat) |
| `crates/eqsat-synth-spike/tools/dfinite_guess.py` | D-finite sweep reproducer (N=8/9/10) |
| `crates/cvc5-spike/`, `crates/dreal4-spike/`, `crates/pumpkin-spike/` | DROPPED backend alternatives; archived |

---

## 11. The K~100 ambition status

The project's ambition is K~100. Current state:

- **K=15 SAT**: LANDED at ~2ms via narrowing
- **K=17 SAT**: LANDED via Items 8+31 prune (constant factor)
- **K=17 measured \|R_K\|**: 103M kernel-faithful (5.6 min build)
- **K=19 measured \|R_K\|**: 1.065B (87 s GPU bench)
- **K=21+**: bounded by streaming-frontier engineering (RAM/IO)
- **K~100**: bounded by the combinatorial wall at K~25 even with
  perfect streaming. No remaining algorithmic-class candidates known.
  Per `register_only_kernels.md` §4.9, separate research workstream
  on bidirectional / heuristically-guided search is required —
  narrowing covers kernel-faithful K-feasible targets but does not
  scale the |R_K| frontier itself.

---

## 12. Where this doc lives in the tree

```
docs/research/
├── ONBOARDING.md                                    ← YOU ARE HERE
├── k_minimal_synthesis_strategies.md (rolling log)
│   └── §13.11.23 (closure summary of every investigation)
├── literature_index.md                              (cited papers + final-state ledger)
├── not_pursued.md                                   (every dismissed approach)
├── STATUS.md                                        (streaming-frontier engineering)
├── dfinite_guess_results.md                         (N=8/9/10 sweeps)
├── monomorphization_audit.md                        (BT9 build-investigation)
├── build_speedup.md                                 (~10× build improvement)
├── streaming_frontier.md, smaller_fingerprints.md,
├── radix_partitioning.md, witness_arena_streaming.md  (K≥19 engineering briefs)
├── register_only_kernels.md                         (kernel-side per-thread cost)
├── basis_codegen_plan.md, function_expressibility_hypergraph.md  (related)
└── egglog_acd_research.md, egglog_containers_analysis.md         (egglog-specific)

crates/sat-explore/docs/
├── fta_intersection_spike.md                        (Spike C)
├── kernel_approximate_inversion.md                  (O3 catalog)
├── state_compatible_completion_spike.md             (SCA1)
├── lsta_force_map.md                                (LSTAs DROP)
└── mtt_force_map.md                                 (MTTs Stage A TRACK)

crates/eqsat-synth-spike/docs/
└── operadic_ogf_spike.md                            (Spike B)
```

If you find yourself reading any of these for the first time, this
ONBOARDING.md is the place to start. Then follow the reading order
in §2.
