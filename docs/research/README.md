# Research documentation map

Updated: 2026-05-26.

This directory is a research archive plus a few current working guides. Do not
treat every file here as equally current. The files preserve historical
reasoning, failed approaches, and measurement logs; the current verified status
is summarized in-place here and in the specific research docs listed below.

## Start Here

| File | Role | Current status |
|---|---|---|
| `ONBOARDING.md` | Fast orientation for new agents and contributors. | Current entry point. |
| `STATUS.md` | Streaming/frontier engineering status and blockers. | Current pending-work index for GPU/frontier work. |
| `literature_index.md` | Literature-derived claims and source hygiene. | Current for load-bearing sources; lower-priority bibliography remains optional. |
| `not_pursued.md` | Drop/revisit ledger before proposing new approaches. | Current gate for reopened ideas. |

## Current Findings

- Full `|R_K|` frontier census remains output-size bounded.
- The only measured target-directed class-change is narrowing for the
  `sat-explore` representable subset.
- D-finite recurrence evidence is replay-input-only until the current F4 count
  context is regenerated.
- N2EXPTIME/PSPACE labels are conditional theorem-transfer warnings, not proved
  EML lower bounds.
- Proof-producing SAT smoke is implemented for the K=11 `Sub(Var0,Var1)`
  target. The current best path is the reduced `target-hash-blocking-v1`
  encoding: five rows for the full K<11 lower-bound package, 16,063 clauses,
  187,845 DRAT bytes, 542,058 LRAT bytes, and 0.280 s recorded proof-check
  time. `proof_replay` regenerates exact CNFs from the manifest, verifies
  hashes and sizes, replays binary DRAT, and checks retained LRAT with
  `lrat-check` plus `cake_lpr`. The Canon-vs-kernel side audit now passes for
  the K<11 proof alphabet as an 8-shard inductive transition check; the
  remaining certificate work is to record that semantic sidecar and the
  hash-collision evidence in the proof bundle.
- Target-directed exact minimality still has active ALG prototype leads:
  checked proof certificates, CEGAR/symbolic automata, finite/abstract
  bidirectional pruning, and AO*-style AND/OR search with proved admissible
  lower bounds.

## Positive Results

| Area | Current result |
|---|---|
| Narrowing | Measured target-directed class-change for `sat-explore` representable-subset K-feasible targets. Current post-fix scale: K15 Add ~7,298x, K11 Sub ~12,533x, K11 Ln ~456x. |
| SAT pruning | Items 8+31 give a validated constant-factor K15 body-clause reduction. |
| Hashing | `Canon::ac_hash` is collision-free over measured `R_1..R_13` in the current mirror context. |
| Compression | Structural FST registry compression remains useful as a storage primitive. |
| State-compatible FTA | Sound TRACK prototype, no coverage extension over narrowing. |
| Scheme A/frontier | K17 and K19 set identity passed with exact recheck; K21 remains blocked/projected. |
| Build speed | Default EML GPU build path is reproducible in an isolated clean target at 4m47.41s clean and 0.07s no-op. |

## Dropped, Retracted, Or Mixed

| Area | Current verdict |
|---|---|
| Operadic OGF | Static DROP; missing Singular/Maxima replay remains a tooling gap, not current evidence. |
| FTA intersection | DROP as a separate explicit-frontier class-change; current frontier already implements the relevant reachability/intersection. |
| STG/Top-DAG | DROP; optimizes a flat ~12% component, not the dominant cost. |
| TA constraints / DTA | RETRACTED as D-finite evidence; primary source supports D-algebraic, not D-finite. |
| D-finite recurrence | Reproduced on stale replay input only; current F4 count-context rerun required. |
| Smallest grammar | DROP; lower bound is sound but too loose operationally. |
| Backend alternatives | MIXED: Pumpkin benchmark-track, cvc5 hash-collision caveat, dReal marker-only, e-boost API-stale. |
| Heuristic/neural | TRACK only as proposal/order/schedule layers unless independently checked. |

## Active Prototype Queue

| Priority | Prototype | Required comparison |
|---:|---|---|
| 1 | AND/OR (AO*-style) target-directed exact solver over a finite K-bounded inverse hypergraph, using `g + h` where `h` is a proved admissible lower bound on residual EML size. | Initial certificate scaffold landed in `crates/sat-explore/src/and_or.rs`: OR witness at K and AND closed-frontier exact-size lower-bound evidence. Remaining gate: real inverse-rule expansion, expanded-goal count, wall-clock, and memory vs narrowing traces on K<=11/K<=13 adversarial targets; inverse-rule generator completeness proof or explicit exhaustive fallback coverage. |
| 2 | Bidirectional abstract pruning for copied-subtree/Sub-rooted/deterministic-inverse targets; pure MITM/MEET is not accepted without finite backward branching. | Finite abstraction relation, no-false-negative pruning proof, exact checker calls, expanded abstract families, and termination/closed-frontier certificate vs narrowing trace baseline. |
| 3 | Proof-producing SAT certificates: reduced binary-DRAT+LRAT replay has landed for exact-size `k < 11` on K=11 `Sub(Var0,Var1)`; next bundle the semantic sidecar and test incremental assumptions / PB encodings on the reduced encoding. | Current smoke: legacy 18-row hash-implication proof records plus a new `target-hash-blocking-v1` manifest encoding. The reduced blocking full K<11 package replays as five unsharded rows with 16,063 clauses, 187,845 DRAT bytes, 542,058 LRAT bytes, and 0.280 s recorded proof-check time, versus the legacy 18-row package's 6,268,705 clauses, 106,549,946 DRAT bytes, 46,193,900 LRAT bytes, and 218.01 s proof-check time. The same K=9 shape-10 shard now replays as one complete disjoint 1024/1024 row with 1,095 clauses, 9,968 DRAT bytes, 37,142 LRAT bytes, and 0.056 s proof-check time versus the old hash-implication shard's 7.57 MB and 18.76 s. New blocking manifests are artifact-relative (`path_base=manifest-dir`) and record `cake_lpr_checker_variant=cake_lpr`; `coverage-json` is explicitly metadata-only (`proof_replayed=false`), while `replay-json` reports only after full DRAT/LRAT/`lrat-check`/`cake_lpr` replay succeeds and separately reports `semantic_replayed=false`. The replay classifier reports row count, uncovered assignments, overlap count, max cover count, and disjointness for shape-scoped cube covers. Naive K=9 shape-0 leaf split was negative but correctly classifies as one complete disjoint shape shard. Complete shape-10 single-leaf splits are also negative: all five 4-row covers are disjoint 1024/1024 covers, but the best split, leaf 4, costs 56.60 s proof-check time and 29.70 MB DRAT versus the unsplit shape-10 shard's 18.76 s and 7.57 MB. A 13-row adaptive first-mismatch cover around the fast prefix is a complete disjoint 1024/1024 cover too, but is worse: 141.19 s proof-check time and 84.48 MB DRAT. Nixpkgs `cadical`, `kissat`, and `cryptominisat` plus local `cake_lpr`, `frat-rs`, `veripb`, `cake_pb`, and GRAT are now in the devshell. `frat-rs`, GRAT, `cake_lpr`, and CryptoMiniSat native FRAT all validate the older full lower-bound package. VeriPB/CakePB is packaged and smoke-tested, but not yet integrated into real EML lower-bound shards. SAT proofs certify the fingerprint CNF, not EML semantic non-existence, unless paired with canonicalization-mirror and hash-collision evidence. The Canon-vs-kernel side audit now runs as an inductive transition check: K<11 enumerates 15,764 raw proof-alphabet trees, dedupes them to 8,409 `canonical_eml(left,right)` transitions, and passed across eight parallel shards after the egglog oracle gained `Add`/`Mul` commutative unions to mirror runtime commutative child canonicalization. The remaining proof-bundle step is to record that sidecar run, rule-set/version hash, leaf vocabulary, target AST, and collision enumeration with the manifest. |
| 4 | CDCL(T)/IPASIR-UP-style canonicalization propagator, post proof-pipeline; requires C++/low-level CaDiCaL binding or a `rustsat-cadical` extension. | Explanation-clause size, LIDRUP/DRAT compatibility, and reduction in flat CNF/table clauses vs Items 8+31. |
| 5 | OPB/PB proof-producing shard encoding with RoundingSat or Exact, checked by the packaged VeriPB/CakePB stack. | Translate one existing `target-hash-blocking-v1` shard to OPB; compare proof bytes/check time vs binary DRAT/LRAT. |
| 6 | PySAT/MUS/MCS and d4/Ganak diagnostics for proof-friendly cube selection, with final evidence still replayed through the SAT/PB proof stack. | Rank K=9 shape-10 cube splits by complete-cover checked proof work, not SAT runtime alone. |
| 7 | CATA-style SMT-annotated FTA and/or equality-constrained WTAc for `Sub(x,x)` and `Mul(x,Recip(x))` families. | Whether constraints eliminate families rather than individual witnesses; compare exact checker calls and expanded families vs narrowing traces. |
| 8 | CP/LCG form-level encoding with Pumpkin-style table propagation. | Practical K<=13/K<=15 wall-clock vs CaDiCaL/SAT; not expected to be a class-change. |

## Immediate Next Steps

1. Package the proof semantic sidecar: manifest fields or sidecar JSON for the
   K<11 Canon-vs-kernel transition audit, rule-set/version hash, proof
   alphabet, target AST, and hash-collision enumeration.
2. Emit one OPB/PB version of an existing `target-hash-blocking-v1` shard and
   check it with VeriPB/CakePB; compare proof bytes and checker time against
   the reduced binary DRAT/LRAT baseline.
3. Add a RustSAT/CaDiCaL assumption-mode driver for the five K<11 reduced rows
   and verify whether the resulting proof can still be replayed by the current
   checker stack.
4. Keep PySAT/MUS/MCS, d4, and Ganak as cube-ranking diagnostics only; final
   evidence must still be replayed through a checked SAT/PB proof stack plus
   explicit finite coverage classification.

## Research Briefs

| File | Use it for | Notes |
|---|---|---|
| `k_minimal_synthesis_strategies.md` | Long-form chronology and detailed candidate decisions. | Historical sections are preserved; prefer the net-state sections and this README for current status. |
| `dfinite_guess_results.md` | D-finite replay details. | Historical NL3 replay input only; stale low-K prefix. |
| `build_speedup.md` | Build-speed changes, monomorphization findings, and reproduction notes. | The isolated default `gpu-search --lib` clean/no-op runs are the current validation. |

## Frontier And GPU Engineering

| File | Use it for | Current status |
|---|---|---|
| `streaming_frontier.md` | K>=19/K>=21 frontier strategy and measured UVM/Scheme A gates. | Current for measured split verdicts; K21 still blocked/projected. |
| `smaller_fingerprints.md` | Scheme A 64-bit fingerprint/recheck design. | K17 and K19 set-identity evidence is current. |
| `radix_partitioning.md` | Candidate A partitioning/scatter design. | Candidate A full driver still pending. |
| `witness_arena_streaming.md` | Witness arena storage and compression. | Current for measured compression/random-access facts. |
| `register_only_kernels.md` | Register-only/fingerprint-only kernel roadmap. | Static audit closed; implementation remains scaffold-only. |

## Historical Or Narrow-Scope Notes

| File | Scope |
|---|---|
| `basis_codegen_plan.md` | Codegen planning background. |
| `egglog_acd_research.md` | Egglog/ACD research notes. |
| `egglog_containers_analysis.md` | Egglog container/runtime analysis; contains stale-code findings by design. |
| `function_expressibility_hypergraph.md` | Expressibility/hypergraph exploration. |

## Evidence Logs

Raw command logs and isolated build target directories may exist under
`target-audit/`. They are evidence outputs only; research conclusions and
follow-ups belong in the documents above.
