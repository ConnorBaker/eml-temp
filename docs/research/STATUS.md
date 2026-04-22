# Research Status Index

Consolidated view of the four research documents under `docs/research/`.
Answers three questions:

1. What is known (MEASURED)?
2. What is not yet known, and what's blocking each measurement?
3. What bugs exist in the code that ships behind feature flags?

This file is the **source of truth for pending work**. The per-doc
§Measurement sections contain the detailed acceptance criteria and
MEASURED blocks; this page indexes across all four.

Updated: 2026-04-22.

---

## 1. Known bugs (code that compiles and ships but is known-broken)

| # | Bug | Files | Test gate | Fix effort | Blocking |
|---|-----|-------|-----------|------------|----------|
| 1 | **Scheme A witness-byte recheck**: recheck compares witness bytes instead of canonical pool bytes. Different witnesses for the same canonical form are incorrectly kept as distinct, inflating \|R_17\| by 687,021 (0.75% of forms) in the K=17 set-identity test. | `crates/gpu-search/src/scheme_a/recheck.rs`, `crates/gpu-search/src/scheme_a/mod.rs` (TODO #1) | `scheme_a_set_identity_k17` — `#[should_panic(expected = "|all_fps| must agree between the two paths")]` (PASSES today; flips to FAIL when fix lands) | ~500-1000 LOC Rust | `smaller_fingerprints.md` §7 Exp 2, Exp 3, K=17 set-identity measurements |
| 2 | **Scheme A within-layer dedup**: the sort+unique pass in `run_frontier_search_scheme_a_with` collapses same-64-bit-fp candidates within a single layer without recheck. Not triggered at K=17 (~10⁻⁴ expected); WILL trigger at K=21 (~2.7 expected). | `crates/gpu-search/src/launch_frontier.rs` sort+unique block near `run_frontier_search_scheme_a_with` | None currently (not exercised until K=21 Scheme A runs) | Same fix as bug 1 — route through `recheck_collision` | same as bug 1 |
| 3 | **encoding-bench lazy representation panic**: `parent_b witness must be in layer` in `lazy.rs:161` when recovering `(decomp_idx, pair_idx)` for some K=17 forms. Off-by-one or decomp-ordering mismatch in the reverse-index builder. | `crates/gpu-search/tools/encoding_bench/src/lazy.rs` | `encoding-bench lazy` subcommand fails | ~50-100 LOC debug + fix | Exp 4 third-leg measurement in `witness_arena_streaming.md` §7 |

---

## 2. Pending measurements by blocker

### 2.1 Blocked on hardware

| Measurement | Blocker | Workaround |
|-------------|---------|------------|
| **K=21 pilot** — pins \|R_19\| and \|R_21\| directly; unblocks every K≥19 projection across all four docs | 128 GB RAM (94 GB host OOMed on K=19 in-memory) | Implement "drop-after-last-use" for prior layers in the frontier driver (~100-200 LOC, listed in §3 below) |
| **K=19 in-memory comparison** with 128-bit vs Scheme A | same | same |

### 2.2 Blocked on implementation (requires new code)

| Measurement | What needs building | Effort | Unlocks |
|-------------|---------------------|--------|---------|
| **Scheme A Exp 2** — per-collision recheck cost benchmark | CPU pool evaluator (bug 1) | ~500-1000 LOC | `smaller_fingerprints.md` §7 Exp 2 |
| **Scheme A Exp 3** — kernel register/spill/occupancy via ncu under scheme-a feature | Scheme A recheck fixed (bug 1) so kernel output is actually valid | follows from fix to bug 1 | `smaller_fingerprints.md` §7 Exp 3 |
| **Scheme A 6.E** — K=17 end-to-end set-identity with retained-forms check | Scheme A recheck fixed (bug 1) | follows from bug 1 | `streaming_frontier.md` §6.E |
| **radix E6** — Candidate A (partitioned scatter) vs Candidate-Ext (Graefe external sort) side-by-side at K=17 | Candidate-Ext pipeline does not exist. Requires in-memory B-tree with early aggregation + spill + k-way merge against historical `all_fps` registry | Multi-day (~2000+ LOC) | `radix_partitioning.md` §10 E6 (rejection-or-accept gate for the whole partitioning design) |
| **encoding-bench Exp 4 lazy leg** | Fix bug 3 | ~50-100 LOC | `witness_arena_streaming.md` §7 Exp 4 |
| **On-device bit-packed misalignment penalty** (Candidate C layout-2 stride-5) | New CUDA microbench + ncu instrumentation | ~200-300 LOC | `witness_arena_streaming.md` §7 Exp 4 on-device subsection |

### 2.3 Blocked on design decision (would produce a useful number but we haven't chosen the design)

| Measurement | Question | Effort if answered |
|-------------|----------|--------------------|
| **Streaming-driver K=19 wall-clock** | Which streaming architecture to implement (Candidate A radix-partitioned, Candidate D UVM-for-all_fps, or a composed Scheme A + drop-prior-layers)? | ~1000-2000 LOC implementation + ~30 min measurement |
| **Elias-Fano compression on sorted u64 fp stream** | If Scheme A lands, is EF worth the ~500 LOC integration of `sucds`? Theoretical: ~1.62× at K=17, ~1.95× at K=21. General-purpose zstd gets ~1.00×. | ~50 LOC + deps (sucds crate) |

### 2.4 Quick wins available now (under 1 hour each)

These could land without blockers:

| Measurement | Effort | Value |
|-------------|--------|-------|
| Scatter kernel ncu on warp-aggregated's *surprising* 2.26× slowdown — pin the L2/ atomic metric that explains why it loses to naive | ~30 min re-running ncu with `--section MemoryWorkloadAnalysis` | Explanatory; confirms the ncu-profile narrative already in `radix_partitioning.md` §10 E2 |
| rayon-parallel k-way merge micro-benchmark vs the single-threaded 2 GB/s measured baseline | ~200 LOC Rust | Validates the 10-15 GB/s projected rayon-parallel merge in `streaming_frontier.md` §6.D.1 |
| Cold-cache NVMe with `zfs set primarycache=none` (requires sudo) | ~5 min | Validates whether ZFS ARC is masking any of the measured 9.5 GB/s O_DIRECT throughput |

---

## 3. Per-doc status summary

### `streaming_frontier.md`

| Experiment | Status |
|------------|--------|
| §6.A UVM random-probe bench | **MEASURED — SPLIT VERDICT** (see §6.A MEASURED block). D-read viable (1.49×), D-write not viable (5.3× slower). |
| §6.B fp_hi top-bit uniformity | **MEASURED PASS** (max/min = 1.012 at K=17) |
| §6.C u128 rayon sort throughput | **MEASURED** (4.42 GB/s, 3× above the 1.5 GB/s assumption) |
| §6.D NVMe merge cycle | **MEASURED** (single-threaded merge at 2 GB/s is the bottleneck; disk I/O 9.5-14 GB/s) |
| §6.E K=17 Scheme A end-to-end | **BLOCKED on bug 1** (pool-mirror recheck) |
| §6.F fp distribution stationarity | **MEASURED PASS** (KL = 1.7×10⁻⁵ nats) |
| §6.G fp_lo single-channel uniformity | **MEASURED PASS** (max/min = 1.011 at K=17) |
| §6.D.1 (follow-up) rayon-parallel merge | PENDING — quick win (2.4 above) |

### `smaller_fingerprints.md`

| Experiment | Status |
|------------|--------|
| §7 Exp 1a — K=7 collision injection | **MEASURED PASS** — the scaffold test demonstrates the recheck path fires; does not stress the witness-byte bug |
| §7 Exp 1b — K=17 set-identity baseline-vs-scheme-a | **MEASURED FAIL** — 687K extra forms under Scheme A. Documented as bug 1; test `#[should_panic]`. |
| §7 Exp 2 — per-collision recheck cost | **BLOCKED on bug 1** |
| §7 Exp 3 — kernel ncu register/spill measurement | **BLOCKED on bug 1** |
| Forward-looking four-rung cost ladder | Documented as dormant; reactivates only if hash quality or workload change raises collision count 4-5 orders of magnitude |

### `radix_partitioning.md`

| Experiment | Status |
|------------|--------|
| §10 E1 — FNV-128 top-bit uniformity at K=17 | **MEASURED PASS** (max/min = 1.012, remediation ladder not triggered) |
| §10 E2 — Scatter kernel atomic contention at 10⁸ keys | **MEASURED — WINNER IS CUB histogram** (782 ms) over naive (1221 ms) and warp-aggregated (1765 ms, doc's projected winner). Doc §4 has a SUPERSEDED banner; `ScatterStrategy::default()` has been flipped to `CubHistogram`. |
| §10 E3 — Fingerprint-registry compression | **MEASURED** via general-purpose compressors (u128 fp stream 1.00-1.05×, essentially incompressible). Elias-Fano projected ~1.24× u128 / ~1.62× u64 — integration pending under §2.3. |
| §10 E4 — Per-partition sort wall time | Effectively covered by `streaming_frontier.md §6.C` MEASURED (u128 4.42 GB/s). |
| §10 E5 — Scatter kernel end-to-end correctness at K=13 | **MEASURED PASS** (113.7 ms for 717,650 K=13 pairs, all three invariants hold) |
| §10 E6 — Candidate A vs Candidate-Ext rule-out | **BLOCKED on implementation** (§2.2 above) — multi-day task, deferred |
| K=21 pilot checkpoint | **BLOCKED on hardware** (§2.1) |

### `witness_arena_streaming.md`

| Experiment | Status |
|------------|--------|
| §7 Exp 1 — witness arena compressibility at K=11/13/17 | **MEASURED** (zstd-3 at 3.24× consistent across K; fps incompressible at 1.00-1.05×; deeper zstd levels diminishing — see MEASURED + follow-up blocks) |
| §7 Exp 2 — trie node count vs flat arena | **MEASURED** (crossover between K=13 and K=17; at K=17 trie is 1.33× smaller than arena; Candidate A + zstd-3 still wins on compactness) |
| §7 Exp 3 — mmap vs Vec upload throughput | PENDING — medium effort; would need GDS setup |
| §7 Exp 4 — 3-representation random-access latency | **MEASURED Vec + bit-packed**; lazy leg **BLOCKED on bug 3**. Bit-packed 45.6× slower than Vec; storage 2.83×. Disqualifies bit-packed for hot-path random access. |
| §7 Exp 5 — nvCOMP decode bandwidth | PENDING — needs GPU setup + nvCOMP integration |
| §7 Exp 6 — subtree-sharing density | **MEASURED — EXACT 100%** at K=13/15/17. Candidate D's "one new node per form" approximation is a theorem of the frontier construction, not a statistical claim. |
| K=21 projection under measured 100% sharing | UNMEASURED; projection-only (≈ 10¹⁰ × 14-16 B/node ≈ 140-160 GB at K=21 under row:u40 addressing) |

---

## 4. What "done" looks like

The project reaches a major milestone when all of the following are simultaneously true:

1. **Bug 1 fixed** (Scheme A pool-mirror recheck). This alone flips three pending experiments (§7 Exp 2, §7 Exp 3, §6.E) from BLOCKED to runnable.
2. **K=19 pinned** — either through 128 GB RAM upgrade or the drop-prior-layers streaming-driver path (§2.3 in this doc).
3. **radix E6 decided** — either Candidate A (partitioned) or Candidate-Ext (Graefe) is chosen based on the side-by-side K=17 comparison.
4. **K=21 pilot run** (once K=19 is tractable, K=21 becomes a matter of scaling the chosen design).

After those four, the remaining experiments (encoding-bench lazy leg, nvCOMP bandwidth, mmap vs Vec upload, Elias-Fano) are incremental refinements and not design-gating.

---

## 5. What's NOT in this file (by design)

- **Commit history** — use `git log` for narrative context of how measurements landed.
- **Tooling instructions** — each tool's README / module doc has its own invocation details. This page indexes status, not how to run.
- **Long-form motivation** — the four research briefs retain their own §0 / §1 / §2 sections for why. This file is purely an index.
- **Architecture decisions** — those live in the four research briefs' §Recommendation sections. When a MEASURED result contradicts a Recommendation, the Recommendation is updated (usually as a SUPERSEDED banner), not indexed here.
