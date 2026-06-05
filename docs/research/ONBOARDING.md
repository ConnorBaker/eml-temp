# Onboarding for the K-minimal EML synthesis research arc

**For fresh agents and contributors**. Read this BEFORE writing any
research-flavoured prompt, proposing any new approach, or attempting
any "what could we try next" investigation.

The §13.11 research arc spans ~10 rounds of investigation across
~20 distinct algorithmic approaches over multiple sessions. The
documentation is comprehensive but fragmented. Use `README.md` for the
organized document map and current consolidated status; this file remains the
fast onboarding narrative.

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
**one class-change LANDED** (per-operator narrowing for `sat-explore`
representable-subset K-feasible targets). Current post-fix release
timings reproduce K=15 Add at ~7,298×, K=11 Sub at ~12,533×, and
K=11 Ln at ~456×; the older 49,938× Add headline was pre-fix
historical context. The narrowing path is validated against 169
adversarial probes plus 9 extended-target probes with zero bugs. Other investigated class-change
candidates are dropped for the explicit frontier/canonical-fingerprint
pipeline; proof-producing bounded encodings, CEGAR/symbolic automata, and
target-directed AO*/abstract-search variants remain unmeasured ALG prototype
leads.

---

## 2. The authoritative reading order

```
1. CLAUDE.md                                        (auto-loaded)
2. docs/research/README.md                         (document map + current status)
3. docs/research/k_minimal_synthesis_strategies.md
   §13.11.23 closure summary                        (~600 lines, line ~7689+)
4. docs/research/literature_index.md (top section)  ("Final state" block)
5. docs/research/not_pursued.md                     (before proposing anything new)
6. docs/research/STATUS.md                          (streaming-frontier engineering)
7. Spike-specific docs in crates/*/docs/            (as needed)
```

**The five-minute version**: read CLAUDE.md (auto-loaded) + this
ONBOARDING.md + `docs/research/README.md`. That's enough context to NOT propose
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
| **Narrowing class-change** | `crates/sat-explore/src/narrowing.rs` | Current post-fix release scale: K=15 Add 1.56 ms / 7,298×; K=11 Sub 71.6 µs / 12,533×; K=11 Ln 1.97 ms / 456× |
| Items 8+31 SAT prune | `crates/sat-explore/src/k15.rs::encode_k15_for_shape_pruned` | 96.77% body-clause reduction; 23.5× wall-clock on K=15 add |
| `canon_size_class_through_k17` | `crates/sat-explore/src/k15.rs::canon_size_class*` | 9.78M canons (K≤15) in 30 s; 113M canons (K≤17) in 5.6 min + 91 GB RSS |
| `Canon::ac_hash` | `crates/sat-explore/src/k5.rs::Canon::ac_hash` | Zero collisions on R_1..R_13 (vs 114,862 polynomial-hash collisions) |
| FST registry at K=11/13/15 | `crates/sat-explore/tests/fst_registry_prototype.rs` | 187.8× → 894.5× → 2425× compression |
| Narrowing probe battery | `crates/sat-explore/tests/narrowing_adversarial.rs` plus extended target tests | 169 adversarial probes + 9 extended-target probes; zero soundness/completeness bugs |
| State-compatible FTA (TRACK) | `crates/sat-explore/src/state_compatible_fta.rs` (708 LoC) | K=11 Sub K-min in 9.92 µs (13.2× vs narrowing); no coverage extension |
| Build speedup | various Cargo.toml + `crates/gpu-search/build.rs` | historical all-bases 38m+ path replaced by EML-default path; isolated E2 default `gpu-search --lib` audit = 4m47.41s, no-op = 0.07s |

---

## 4. What's measured (|R_K| anchors)

| K | \|R_K\| (`sat-explore` exact-with-Undef unless noted) | Source |
|---|---:|---|
| 1 | 4 | r_k_inventory |
| 3 | 13 | r_k_inventory |
| 5 | 85 | r_k_inventory |
| 7 | 722 | r_k_inventory |
| 9 | 7,010 | r_k_inventory |
| 11 | 72,946 | r_k_inventory (post-§13.11.12 mirror fix) |
| 13 | 795,592 | r_k_inventory |
| 15 | 9,777,461 | canon_size_class_through_k15 |
| 17 | 103,019,380 | canon_size_class_through_k17 (O1, 2026-05-24; context-sensitive historical anchor) |
| 19 | 1,065,066,195 | SFC1 K=19 Scheme A bench (2026-05-24, GPU frontier/Scheme A context; cross-host ±2 forms) |
| 21 | unmeasured | Blocked on 94 GB host envelope; only needed for streaming-frontier engineering |

K=19/K=17 ratio = 10.34. K=17/K=15 = 10.54. Growth ratio stabilizing
near 10-12×, consistent with `c·μⁿ·n^{-3/2}` algebraic-OGF asymptotic
(Drmota-Lalley-Woods).

Cross-doc anchor `|R_17| = 9.14×10⁷` in CLAUDE.md refers to the GPU
frontier first-at-K/non-Undef context. `sat-explore::Canon` is a
representable-subset mirror. It now includes `PosInf` for the proof/narrowing
alphabet after the 2026-05-26 audit fix, but still does not include general
rationals, so `sat-explore` counts and GPU pilot/frontier counts must not be
mixed without their rule/vocabulary/Undef context.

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
| **D-finite \|R_K\| at low order** | Negative for the historical NL3 replay input at r≤3,d≤2; rerun needed for the current F4 count context | §13.11.23.8 + `docs/research/dfinite_guess_results.md` |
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

Baader-Giesl arXiv:2412.06047 gives N2EXPTIME-completeness for the
relevant polynomial-order STR class. Treat this as a conditional worst-case
warning for EML until the local polynomial-order termination mapping is made
explicit; it is not yet a proved EML lower bound. Average-case can still be
polynomial (narrowing's microsecond wall-clock is consistent with this). The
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
2. Applied: profile.test-fast plus the default EML-only kernel basis,
   `sat`, and `egglog` feature gates.
3. Still pending: `cubin_freshness_mtime`, remove `include_bytes!`
   of CUBINs, mold/lld, and sccache.
4. Removing CUBIN `include_bytes!` needs a test-harness audit before
   landing; expected rlib after landing is ~50 MB.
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
  cargo test -p sat-explore --release \
      --test narrowing_k15_add --test narrowing_k11_sub \
      --test narrowing_k11_ln --test narrowing_adversarial \
      --test narrowing_extended -- --nocapture
'

# Items 8+31 SAT prune (LANDED, 23.5× wall-clock on K=15 add)
nix develop .#cuda --command bash -c '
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

# Proof-producing SAT smoke with DRAT/LRAT artifacts (~30s producer,
# ~20s replay verifier on the current host; replay also runs lrat-check and
# cake_lpr)
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k11_sub_minimality_binary_drat_smoke \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k11_sub_minimality_replay_manifest_verifier \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k11_sub_minimality_checker_stack_replay \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k11_sub_minimality_cryptominisat_native_frat \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k11_sub_minimality_exact_blocking_smoke \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_exact_blocking_shard_smoke \
    -- --ignored --nocapture
nix develop .#cuda --command cargo run -p sat-explore --bin proof_replay -- \
    replay target-audit/proof-smoke/k11_sub_minimality
# Expected coverage line for the full artifact:
# coverage=complete-k<11-lower-bound
# For fast metadata-only coverage checks, replace `replay` with `coverage`.
# For machine-readable finite coverage metadata, use `coverage-json`.
# It sets proof_replayed=false; use `replay` for proof validation.
# Use `replay-json` when downstream tooling needs a structured report after
# full DRAT/LRAT/lrat-check/cake_lpr replay succeeds.
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape0_leaf0_cube_split_binary_drat_smoke \
    -- --ignored --nocapture
# The replay CLI classifies this as:
# coverage=complete-shape-shard internal=4 shape_id=0 split_leaf_pos=0
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_single_leaf_cube_splits_smoke \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_adaptive_prefix_cover_smoke \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_all_but_one_completion_cube_smoke \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_four_leaf_prefix_cube_smoke \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_four_leaf_prefix_cube_replay_verifier \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_three_leaf_prefix_cube_smoke \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_two_leaf_prefix_cube_smoke \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_two_leaf_prefix_direct_lrat_checker_probe \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_two_leaf_prefix_nixpkgs_cadical_lrat_probe \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_two_leaf_prefix_external_drat_solver_compare \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_two_leaf_prefix_external_frat_rs_compare \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_two_leaf_prefix_external_grat_compare \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape10_two_leaf_prefix_cryptominisat_native_frat_probe \
    -- --ignored --nocapture
nix develop .#cuda --command cargo test -p sat-explore \
    --test k11_sub_proof_smoke k9_shape1_wrong_side_completion_cube_smoke \
    -- --ignored --nocapture
# The reduced `target-hash-blocking-v1` encoding is now the best measured
# proof-CNF path: the full K<11 lower bound replays as five unsharded rows with
# 16,063 total clauses, 187,845 DRAT bytes, 542,058 LRAT bytes, and 0.280s
# recorded proof-check time. The same K=9 shape-10 shard that cost 18.76s and
# 7.57 MB DRAT under the hash-bit table encoding now replays as one complete
# disjoint shape shard with 1,095 clauses, 9,968 DRAT bytes, 37,142 LRAT bytes,
# and 0.056s recorded proof-check time. The completion-cube manifests classify
# as coverage=partial-cubes. The
# corrected four-leaf prefix cube covers the same 4/1024 assignments as the
# older four fully pinned rows, but with one proof row. Complete four-row
# shape-10 leaf splits are disjoint 1024/1024 covers but are negative: the
# best split, leaf 4, costs 56.60s proof-check time and 29.70 MB DRAT versus
# the unsplit shape-10 shard's 18.76s and 7.57 MB. A 13-row adaptive
# first-mismatch cover around the fast prefix is also a complete disjoint
# 1024/1024 cover, but is worse again: 141.19s proof-check and 84.48 MB DRAT.
# Coarser 16/1024 and
# 64/1024 partial prefixes mostly lose the checker-time win. The native CaDiCaL LRAT
# probes emit proof bytes but are rejected by nixpkgs lrat-check on this host,
# including nixpkgs cadical 3.0 with --externallrat=true. `cake_lpr` and
# `frat-rs` are packaged locally in the flake; external DRAT comparison shows
# nixpkgs Kissat 4.0.4 survives DRAT->LRAT->lrat-check+cake_lpr on the same
# real CNF, while nixpkgs CaDiCaL 3.0's drat-trim-produced LRAT is rejected by
# lrat-check but accepted by cake_lpr. `frat-rs` now passes on the same real
# prefix CNF: DRAT->FRAT->LRAT cuts two-solver LRAT elaboration from 30.14s to
# 11.25s, and CryptoMiniSat native FRAT emits a 48.0 MB FRAT whose LRAT
# elaborates in 3.70s and passes frat-rs lratchk, lrat-check, and cake_lpr.
# GRAT also passes on the same real prefix CNF: binary DRAT->GRAT totals
# 2.87 MB, gratgen totals 7.12s, and gratchk totals 0.83s for the two
# external solvers. The full 18-row K<11 lower-bound manifest now replays
# through cake_lpr plus post-hoc FRAT and GRAT conversions: FRAT totals
# 220.26 MB and 91.39s elaboration, while GRAT totals 22.61 MB with 59.10s
# gratgen and 6.01s gratchk. Native CryptoMiniSat FRAT also passes for the
# full 18-row K<11 lower bound: 680.21 MB FRAT, 6.78s solver time, 55.20s
# LRAT elaboration, and all rows pass frat-rs lratchk, lrat-check, and
# cake_lpr. VeriPB/CakePB is packaged and smoke-tested but not yet integrated
# into real EML proof shards.

# Adversarial audit caveat: these proof artifacts certify the exact fingerprint
# CNFs plus brute-force `sat-explore::Canon` no-hit/no-hash-collision checks.
# The Canon-vs-kernel/egglog side audit now passes for the K<11 proof alphabet
# as an inductive transition check: 15,764 raw trees dedupe to 8,409
# canonical_eml(left,right) transitions, checked across eight shards. The proof
# bundle still needs to record that sidecar run plus the rule-set/version hash,
# leaf vocabulary, target AST, and collision enumeration before it should be
# presented as a standalone semantic EML lower-bound certificate.
for shard in 0 1 2 3 4 5 6 7; do
    CANON_KERNEL_SHARD_COUNT=8 CANON_KERNEL_SHARD_INDEX=$shard \
    nix develop .#cuda --command cargo test -p sat-explore \
        --test canon_kernel_crosscheck \
        k_less_than_11_canon_representatives_match_kernel_oracle_exhaustive \
        -- --ignored --nocapture &
done
wait

# Smallest grammar lower-bound experiment
nix develop .#cuda --command cargo test -p sat-explore --release \
    --test smallest_grammar_lower_bound -- --nocapture
```

---

## 9. Known open questions / not-yet-attempted

These remain genuinely open (not DROPPED, just not yet investigated):

1. **Target-directed exact-minimality prototypes** — see
   `README.md`'s active queue. Current priority order is AO*-style
   AND/OR search with candidate K lower bounds that must be proved
   admissible before they are used for pruning or minimality
   certificates (the certificate-shape scaffold is now
   `crates/sat-explore/src/and_or.rs`); bidirectional abstract pruning only
   for finite, copied-subtree/Sub-rooted, or deterministic-inverse targets;
   proof-producing SAT certificates (the reduced `target-hash-blocking-v1`
   binary-DRAT/LRAT path landed, has manifest replay tests, and has a passing
   K<11 Canon-vs-kernel transition side audit, but still needs that sidecar
   recorded in the proof bundle); PB/OPB proof shards checked by
   VeriPB/CakePB; RustSAT/CaDiCaL assumption-mode proof composition on the
   reduced rows; CDCL(T)/IPASIR-UP canonicalization propagation once proof
   explanations are clear; CATA-style SMT-annotated FTA / equality-constrained
   WTAc; and CP/LCG form-level encoding.
2. **`register_only_kernels.md` Moves 1-4** — kernel-side register-
   pressure work. Move 1 audits closed 2026-05-24
   (§5 audits via MV1 round-6); Phase A/B/C implementation pending
   (~2-3 weeks per Move).
3. **K=21+ frontier-DP** — needs streaming-frontier Candidate A
   build (~2000 LoC per STATUS.md §2.2). Not class-changing, but
   would extend the measured-anchor table.
4. **Current-context D-finite rerun** — regenerate the current F4
   count-context sequence before using the low-order replay result as
   active evidence. K=21+ remains primarily a streaming/frontier goal,
   not a prerequisite for closing the stale replay-input rectangle.
5. **Open math problem**: "equational/AC tree automata + D-finite
   census GF" — surfaced by A2 during the G4 retraction. PhD-scale
   research; would resurrect the algebraic-OGF path if closed.
6. **Babble rule-discovery on K=11/13** — never tested. Could
   augment kernel-faithful rules (shrinks |R_K| at every K
   multiplicatively if new equivalences are found).
7. **MTTs Stage A gate** — do the small SubSelf miss-rate measurement
   first. Do not start a full Stage A prototype unless that gate shows
   enough non-regular misses to justify it.

## 9.1 Current concrete next steps

1. **Bundle semantic side evidence**: add manifest or sidecar JSON recording
   the 8-shard K<11 Canon-vs-kernel transition audit, rule-set/version hash,
   proof alphabet, target AST, and hash-collision enumeration. This is the
   remaining step before the reduced proof package should be presented as a
   standalone semantic EML lower-bound certificate.
2. **PB/OPB spike**: emit one OPB translation of a
   `target-hash-blocking-v1` shard and check it with VeriPB/CakePB; compare
   proof size and checker time against binary DRAT/LRAT.
3. **Assumption-mode SAT spike**: use RustSAT/CaDiCaL on the five K<11 reduced
   rows under assumptions, then prove the replay story still works with the
   existing checker stack.
4. **Cube diagnostics only**: use PySAT/MUS/MCS, d4, or Ganak to rank cube
   candidates, but certify only through the existing proof replay plus finite
   coverage classifier.

---

## 10. Code-level entry points

If reading code rather than docs:

| Crate | What's there |
|---|---|
| `crates/sat-explore/src/and_or.rs` | Minimal AND/OR certificate-shape scaffold: K witness plus closed exact-size lower-bound frontier |
| `crates/sat-explore/src/proof_artifact.rs` | Proof-manifest replay: regenerate exact CNFs, verify hashes, replay DRAT, and check LRAT |
| `crates/sat-explore/src/narrowing.rs` | The LANDED class-change |
| `crates/sat-explore/src/k15.rs` | K=15 SAT encoder + canon_size_class through K=17 |
| `crates/sat-explore/src/k5.rs` | `Canon` enum + `canonical_eml` mirror of the representable subset used by SAT/narrowing experiments |
| `crates/sat-explore/src/state_compatible_fta.rs` | SCA1 TRACK prototype |
| `crates/sat-explore/src/smallest_grammar.rs` | A4 DROPped lower-bound primitive |
| `crates/sat-explore/src/catalan_orbits.rs` | Wedderburn-Etherington orbit precompute (kept for future commutative-basis use) |
| `crates/gpu-search/src/launch_frontier.rs` | The GPU frontier-DP = FTA ∩ reachability |
| `crates/gpu-search/build.rs` | nvcc invocation and gpu-bases-full feature gate; cubin freshness mtime gate remains pending |
| `crates/gpu-search/src/rewrite/fp_action.cuh` | Move 1 FpSlot scaffold (audits closed; implementation pending) |
| `crates/dag/src/kernel_syntax.rs` | KernelBasis registry + canonical rule set |
| `crates/dag/src/egglog_runner.rs` | Kernel-rule oracle (now feature-gated; default-on for compat) |
| `crates/eqsat-synth-spike/tools/dfinite_guess.py` | D-finite sweep reproducer (N=8/9/10) |
| `crates/cvc5-spike/`, `crates/dreal4-spike/`, `crates/pumpkin-spike/`, `crates/eboost-spike/` | Mixed backend spikes: Pumpkin remains a benchmark-track backend; cvc5 has a hash-collision caveat; dReal4 is marker-only on this host; e-boost is API-stale |

---

## 11. The K~100 ambition status

The project's ambition is K~100. Current state:

- **K=15 SAT**: LANDED at ~2ms via narrowing
- **K=17 SAT**: LANDED via Items 8+31 prune (constant factor)
- **K=17 measured \|R_K\|**: 103M historical `sat-explore` anchor (5.6 min build; context-sensitive)
- **K=19 measured \|R_K\|**: 1.065B (87 s GPU bench)
- **K=21+**: bounded by streaming-frontier engineering (RAM/IO)
- **K~100**: bounded by the combinatorial wall at K~25 for full `|R_K|`
  census even with perfect streaming. Target-directed exact minimality still
  has unmeasured ALG leads (proof-producing bounded SAT, CEGAR/symbolic
  automata, bidirectional abstract pruning, and A*/lower-bound search).
  Narrowing covers `sat-explore` representable-subset K-feasible targets but
  does not scale the `|R_K|` frontier itself.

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
├── build_speedup.md                                 (~10× build improvement + mono findings)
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
