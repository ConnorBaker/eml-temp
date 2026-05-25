# Research audit DAG

Purpose: define a parallel, evidence-first audit plan for the K-minimal
EML synthesis research arc. This is not a restatement of the conclusions in
`ONBOARDING.md`; it is the dependency graph for independently checking them.

## Audit stance

No research claim passes because a summary document says it passed. Each claim
must be tied to at least one of:

- source-code correspondence against the kernel theory,
- a reproducible measurement with command, host, features, and output log,
- a structural proof reviewed against the actual code path,
- a citation verified from the primary source,
- a cross-document consistency check.

Sampling is acceptable only for triage. Final citation and claim ledgers need
complete coverage because prior audits found systematic citation defects.

## Repository skeleton

| Area | Primary paths | Audit role |
|---|---|---|
| CPU DAG and basis registry | `crates/dag/src/*` | source of expression syntax, generated bases, kernel vocabulary, optional egglog oracle |
| CLI and CPU enumeration | `crates/search/src/*` | user-facing search/generate/bench plumbing and paper-target tests |
| GPU frontier/search kernels | `crates/gpu-search/src/*`, `crates/gpu-search/tests/*` | frontier-DP, pilot census, exact fingerprint contract, Scheme A, streaming-adjacent tests |
| SAT and research prototypes | `crates/sat-explore/src/*`, `crates/sat-explore/tests/*` | canonical mirror, narrowing, SAT pruning, census builders, negative-spike tests |
| Spike crates | `crates/{cvc5-spike,dreal4-spike,eboost-spike,eqsat-synth-spike,pumpkin-spike,treewidth-probe}` | archived or tracked backend/algorithm experiments |
| Research ledgers | `docs/research/*`, `crates/*/docs/*` | claim inventory, final states, reproducibility notes, open blockers |

## Node taxonomy

| Prefix | Meaning |
|---|---|
| `F` | Foundations that most later audits depend on |
| `C` | Citation and literature verification |
| `P` | Positive or landed claims |
| `N` | Negative, dropped, or retracted claims |
| `E` | Engineering and scaling claims |
| `X` | Cross-cutting consistency and final synthesis |

## DAG

```mermaid
flowchart TD
    F0[repo inventory and dirty-worktree snapshot]
    F1[claim ledger extraction]
    F2[artifact and command map]
    F3[kernel theory correspondence]
    F4[K accounting and census anchors]
    F5[target, basis, and leaf-policy semantics]

    C0[citation inventory]
    C1[primary-source citation verification]
    C2[D-finite vs D-algebraic classification audit]

    P1[narrowing correctness audit]
    P2[narrowing speedup audit]
    P3[SAT prune audit]
    P4[Canon::ac_hash audit]
    P5[FST and compression primitive audit]
    P6[state-compatible FTA audit]
    P7[frontier-DP and Scheme A census audit]

    N1[operadic OGF drop audit]
    N2[FTA-intersection equivalence audit]
    N3[STG and Top-DAG substrate drop audit]
    N4[TA-with-constraints retraction audit]
    N5[D-finite recurrence drop audit]
    N6[smallest-grammar lower-bound drop audit]
    N7[compression-storage drops audit]
    N8[backend alternatives drops audit]
    N9[heuristic and neural drops audit]

    E1[streaming-frontier engineering audit]
    E2[build-speedup audit]
    E3[register-only kernel roadmap audit]

    X1[cross-document consistency audit]
    X2[revisit-when and open-lead audit]
    X3[final audited research ledger]

    F0 --> F1
    F0 --> F2
    F1 --> C0
    F1 --> X1
    F2 --> F3
    F2 --> F4
    F2 --> F5

    C0 --> C1
    C1 --> C2

    F3 --> P1
    F4 --> P1
    F5 --> P1
    P1 --> P2
    F3 --> P3
    F4 --> P3
    F3 --> P4
    F4 --> P5
    P4 --> P5
    F3 --> P6
    P1 --> P6
    F3 --> P7
    F4 --> P7
    F5 --> P7

    F3 --> N1
    F4 --> N1
    C2 --> N1
    F3 --> N2
    P7 --> N2
    F3 --> N3
    F4 --> N3
    C2 --> N4
    F4 --> N5
    C2 --> N5
    F3 --> N6
    F4 --> N6
    F4 --> N7
    P5 --> N7
    F2 --> N8
    F3 --> N8
    C1 --> N8
    F1 --> N9
    C1 --> N9

    P7 --> E1
    F2 --> E2
    F3 --> E3
    P7 --> E3

    P1 --> X1
    P2 --> X1
    P3 --> X1
    P7 --> X1
    N1 --> X1
    N4 --> X1
    N5 --> X1
    E1 --> X1
    E2 --> X1
    E3 --> X1

    N1 --> X2
    N2 --> X2
    N3 --> X2
    N4 --> X2
    N5 --> X2
    N6 --> X2
    N7 --> X2
    N8 --> X2
    N9 --> X2
    E1 --> X2
    E3 --> X2

    C1 --> X3
    X1 --> X3
    X2 --> X3
```

## Parallel wave schedule

| Wave | Nodes | Parallelism notes |
|---|---|---|
| 0 | `F0` | Single owner. Snapshot git state and avoid mutating unrelated dirty files. |
| 1 | `F1`, `F2` | Can run in parallel after the snapshot. One pass extracts claims; one pass maps source/tests/docs/commands. |
| 2 | `F3`, `F4`, `F5`, `C0` | Independent foundation audits. This is the main fan-out point. |
| 3 | `C1`, `P1`, `P3`, `P4`, `P7`, `E2` | Can run concurrently if hardware permits. `P7` is GPU/RAM heavy; `E2` should use an isolated target dir or clone. |
| 4 | `C2`, `P2`, `P5`, `P6`, `N2`, `N3`, `N5`, `N6`, `E1`, `E3` | Positive follow-ups and many negative audits can run in parallel once their foundations land. |
| 5 | `N1`, `N4`, `N7`, `N8`, `N9` | Literature-sensitive or aggregate negative audits. `N1` and `N4` must wait for citation classification. |
| 6 | `X1`, `X2` | Synthesis passes over all completed audit outputs. |
| 7 | `X3` | Publish final audited ledger and update docs. |

## Node definitions

| Node | What to verify | Required evidence |
|---|---|---|
| `F0` | Current branch, dirty files, untracked spike crates, host/GPU/RAM. | `git status --short`, `git rev-parse HEAD`, host summary, CUDA availability. |
| `F1` | Complete claim list from `ONBOARDING.md`, `literature_index.md`, `not_pursued.md`, `STATUS.md`, and `k_minimal_synthesis_strategies.md` section 13.11.23. | Machine-readable claim table with claim id, status, source docs, code/tests, claimed numbers, reopen condition. |
| `F2` | Every claim has a concrete artifact or is marked reasoning-only. | Map of docs to source files, tests, scripts, external papers, expected command, runtime class. |
| `F3` | `sat-explore` canonical mirror matches GPU kernel-faithful rules and registered basis vocabulary. | Rule-by-rule diff of `crates/gpu-search/src/theory/common/standard_rules.cuh`, generated basis code, `crates/sat-explore/src/k5.rs`, and kernel hash tests. |
| `F4` | K definition, layer counts, `|R_K|` anchors, and kernel-faithful vs kernel-approximate split are internally consistent. | Re-run or inspect `r_k_inventory`, `canon_size_class*`, K=17/K=19 harnesses; record exact counts and host. |
| `F5` | Targets, leaf policies, variable sets, and basis registry assumptions are consistent across CPU, GPU, SAT, and docs. | Audit `target_catalog`, `target_registry`, `basis_registry`, `LeafPolicy`, and target-fingerprint paths. |
| `C0` | Enumerate every cited paper/tool claim. | Citation inventory with arXiv/DOI/URL, claimed authors, year, venue, theorem used, doc locations. |
| `C1` | Verify citations from primary sources, not agent summaries. | Web or local-paper verification log; mark verified, corrected, unavailable, or hallucinated. |
| `C2` | Check each literature-derived complexity claim uses the right class. | Classification table for D-finite, D-algebraic, algebraic OGF, FPT, PSPACE, N2EXPTIME, and scope caveats. |
| `P1` | Narrowing is sound and complete for claimed kernel-faithful K-feasible targets. | Tests plus independent brute-force cross-check at small K, sampled higher-K witnesses, memo/termination audit, source review of inverse rules. |
| `P2` | Narrowing speedups are measured fairly. | Same-host baseline timings for SAT/frontier/enumeration vs narrowing, release/profile flags, warm/cold distinction, confidence intervals. |
| `P3` | Items 8+31 SAT pruning preserves solutions and gives the claimed constant-factor reduction. | `k15_prune_audit`, `k17_prune_audit`, unpruned/pruned equivalence, clause-count and wall-clock logs. |
| `P4` | `Canon::ac_hash` has the claimed collision behavior and AC invariance. | Exhaustive R_1..R_13 collision logs, AC invariance tests, independent hash implementation spot-check. |
| `P5` | FST/hashcons/compression positive primitives use honest byte accounting. | Re-run FST registry and hash collision tests; separate key-store, metadata, and lookup-operation costs. |
| `P6` | State-compatible FTA is sound, faster for K-min Sub, and does not extend coverage. | Re-run spike, compare with narrowing over sampled canons, inspect completion algorithm against paper assumptions. |
| `P7` | Frontier-DP and Scheme A counts are exact under the stated rule set. | GPU kernel hash cross-checks, K=17/K=19 logs, set-identity tests, collision/recheck counters, host-difference explanation for K=19 +/-2 forms. |
| `N1` | Operadic OGF drop follows from actual non-linearity/AC obstacles and correct literature. | Rule catalog verification, Singular/Maxima script output, paper theorem verification, independent proof note. |
| `N2` | FTA-intersection proposal is genuinely equivalent to existing frontier-DP for this problem. | Line-level audit of `launch_frontier.rs`, FTA state/transition mapping, target acceptance proof, external-tool availability check. |
| `N3` | STG/Top-DAG optimizes the wrong cost component. | Re-run cost-profile bench, inspect equality instrumentation, reproduce compression measurements. |
| `N4` | TA-with-constraints plus D-finite claim was correctly retracted. | Primary-source verification of Differential Tree Automata and absence of AC/constraints/D-finite result. |
| `N5` | Low-order D-finite recurrence was rejected by valid rigid tests. | Re-run `dfinite_guess.py`, inspect exact rational/nullspace outputs, verify input sequence and integer-forward rejection. |
| `N6` | Smallest Grammar lower bound is mathematically sound but operationally loose. | Re-run lower-bound tests, inspect target set, verify ratios and no integration win over `canon_size_class`. |
| `N7` | Compression/storage drops are not hiding an operational win. | Re-run or audit hashcons/FST, PTHash, top-DAG, bisim, minimal-FTA, and Babble-compression artifacts against byte and operation yardsticks. |
| `N8` | Backend alternatives were dropped for valid structural or measured reasons. | Per-backend audit for cvc5, Pumpkin, dReal4, Souffle, e-boost, GPU SAT, ASP, ILP/MIP/MaxSAT/QBF, including post-verifier caveats. |
| `N9` | Heuristic/neural approaches do not prove K-minimality or change exhaustive verification cost. | Completeness argument audit and any cited tool/paper verification. |
| `E1` | Streaming-frontier work is an engineering path, not a class change, and pending blockers are current. | Re-run lightweight benches where possible; review K=21 blocker, Candidate A vs Candidate-Ext gap, memory/I/O estimates. |
| `E2` | Build-speedup claims are reproducible and not caused by dirty incremental state. | Isolated clean target-dir builds, feature matrix, build logs, rlib-size audit, no concurrent Cargo.toml edits. |
| `E3` | Register-only kernel roadmap assumptions still match the rule set and GPU bottlenecks. | Static rule audit, NCU/profile evidence, dependency check for Moves 1-4, acceptance-gate review. |
| `X1` | Docs agree with each other and with measurements. | Consistency report for counts, speedups, dates, hardware, rule-set labels, and known conflicts. |
| `X2` | Dropped claims have valid revisit conditions and open leads are not accidentally closed. | Revisit-when ledger; classify each open question as open, blocked, superseded, or ready to run. |
| `X3` | Final audited research state. | Updated `literature_index.md`, `not_pursued.md`, `STATUS.md`, and a signed-off audit report with logs. |

## Immediate consistency checks to prioritize

These surfaced during the skeleton read and should be audited early:

1. `|R_17|` appears with two meanings: the older GPU faithful-plus-approximate
   anchor near `9.14e7`, and the sat-explore kernel-faithful count
   `103,019,380`. `F4` and `X1` must ensure every downstream recurrence or
   scaling claim uses the right sequence.
2. `|R_19|` appears as `1,065,066,193` in the 94 GB bounded-retention anchor
   and `1,065,066,195` in the GB10 Scheme A/cross-host statement. `P7` must
   determine whether this is a documented cross-host artifact, a rule-set
   difference, or a bug.
3. Narrowing speedups are quoted with both pre-fix and post-fix numbers.
   `P2` must keep soundness-bug-era timings separate from the landed timings.
4. Build-speedup claims depend heavily on target-dir state, feature flags, and
   nvcc mtime gates. `E2` should be run in an isolated target dir before any
   doc conclusion is trusted.
5. Citation conclusions are load-bearing for `N1`, `N4`, and `N5`; do not let
   those nodes close before `C1` and `C2`.

## Expected outputs

Each terminal audit node should produce a small artifact under
`target-audit/` or `docs/research/audit_logs/`:

- command transcript or proof note,
- host and feature context,
- pass/fail verdict,
- discrepancies,
- doc updates needed,
- whether the claim remains `LANDED`, `DROP`, `TRACK`, `RETRACTED`, or changes
  status.

The final `X3` output should be a compact table of audited claims with links to
the evidence artifacts. It should not overwrite prior research logs; it should
supersede them explicitly where necessary.
