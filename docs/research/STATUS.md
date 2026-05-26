# Research Status Index

Consolidated view of the streaming/frontier engineering research documents
under `docs/research/`.
Answers three questions:

1. What is known (MEASURED)?
2. What is not yet known, and what's blocking each measurement?
3. What bugs exist in the code that ships behind feature flags?

This file is the **source of truth for streaming/frontier pending work**. For
the full research-doc map and consolidated current status, start at
`docs/research/README.md`. The per-doc §Measurement sections contain detailed
acceptance criteria and MEASURED blocks.

Updated: 2026-05-26. Streaming/frontier status is unchanged; current
proof-producing SAT and semantic-sidecar status lives in
`docs/research/README.md` and `docs/research/ONBOARDING.md`.

---

## 1. Known bugs (code that compiles and ships but is known-broken)

No open bugs. **Bug 5** (Scheme A serial cross-layer filter) was discovered during §7 Exp 3 measurement on 2026-04-22 and fixed the same day — see §6 fix log. Bugs 1–4 were fixed earlier on 2026-04-22. After bug 5 fix, Scheme A end-to-end is **1.61× faster** than baseline at K=17 (5484 ms vs 8846 ms 3-run median), matching the §2A projection.

---

## 2. Pending measurements by blocker

### 2.1 Blocked on hardware

| Measurement | Blocker | Workaround |
|-------------|---------|------------|
| **K=21 pilot** — pins \|R_21\| directly; unblocks every K≥21 projection across all four docs | K=21 still exceeds the current host envelope even after the bounded-retention K=19 fix (2026-04-27) | Candidate A streaming path or a larger-RAM host |

### 2.2 Blocked on implementation (requires new code)

| Measurement | What needs building | Effort | Unlocks |
|-------------|---------------------|--------|---------|
| **Candidate A full build** (per-partition disk + per-partition registry merge + arena-build-from-partitions on top of the existing scatter-kernel surface) | Per-partition spill files, per-partition `all_fps_sorted.run` update, and the partitioned arena assembly that composes the scatter kernel output into a `FrontierLevel`. | ~2000 LOC | `radix_partitioning.md` §10 E6 side-by-side at K=17 (wall-clock + LOC) against Candidate-Ext, which is the decision rule for the partitioning design |

The K=19 in-memory comparison is no longer blocked: the 2026-05-24
GB10/sm_121 run preserved set identity, saved about 9 GB RSS with Scheme A, and
was about 30% slower than 128-bit on that host.

### 2.3 Blocked on design decision (would produce a useful number but we haven't chosen the design)

| Measurement | Question | Effort if answered |
|-------------|----------|--------------------|
| **Streaming-driver K=19 wall-clock** | Which streaming architecture to implement (Candidate A radix-partitioned, Candidate D UVM-for-all_fps, or a composed Scheme A + drop-prior-layers)? | ~1000-2000 LOC implementation + ~30 min measurement |
| **Elias-Fano compression on sorted u64 fp stream** | If Scheme A lands, is EF worth the ~500 LOC integration of `sucds`? Theoretical: ~1.62× at K=17, ~1.95× at K=21. General-purpose zstd gets ~1.00×. | ~50 LOC + deps (sucds crate) |

### 2.4 Quick wins available now (under 1 hour each)

The scatter-kernel full-ncu follow-up landed on 2026-04-23, and the
rayon merge micro-benchmark landed on 2026-04-27. No remaining quick
wins are open right now.

---

## 3. Per-doc status summary

### `streaming_frontier.md`

| Experiment | Status |
|------------|--------|
| §6.A UVM random-probe bench | **MEASURED — SPLIT VERDICT** (see §6.A MEASURED block). D-read viable (1.49×), D-write not viable (5.3× slower). |
| §6.B fp_hi top-bit uniformity | **MEASURED PASS** (max/min = 1.012 at K=17) |
| §6.C u128 rayon sort throughput | **MEASURED** (4.42 GB/s, 3× above the 1.5 GB/s assumption) |
| §6.D NVMe merge cycle | **MEASURED** (single-threaded merge at 2 GB/s is the bottleneck; disk I/O 9.5-14 GB/s) |
| §6.D.1 rayon-parallel merge | **MEASURED PASS** (2026-04-27). Chunk-parallel 2×625 MB merge on the 32-thread rayon pool hit **32.13 GB/s median** vs **2.17 GB/s** serial (14.81× speedup). The CPU merge itself is no longer the bottleneck; the end-to-end per-partition cycle becomes disk-bound. |
| §6.E K=17 Scheme A end-to-end | **MEASURED PASS** (2026-04-22). `scheme_a_set_identity_k17` passes: \|all_fps\|=100,179,482 matches 128-bit baseline exactly, all per-layer sizes match, `total_kept_collisions=0` out of 1,186,429 rechecks fired. |
| §6.E K=19 Scheme A end-to-end (bounded retention) | **MEASURED PASS** (2026-05-24, NVIDIA GB10 / sm_121, 121 GB RAM). Within-host Scheme A vs 128-bit on the same Grace Blackwell host: Scheme A **87.18 s / 69.21 GB max RSS**; 128-bit **67.26 s / ~78 GB RSS projected** (\|R_19\| identical at 1,065,066,195; \|all_fps\| = 1,165,245,677; 13,007,804 rechecks fired, 0 kept collisions). Scheme A wins **~9 GB of RAM headroom** (~12% reduction) but loses **~20 s of wall-clock** (~30% slower) on this host because the per-recheck `CanonPool` build amortises differently than the 128-bit binary-search. Bench in `crates/gpu-search/tests/scheme_a_k19_bench.rs`. |
| §6.F fp distribution stationarity | **MEASURED PASS** (KL = 1.7×10⁻⁵ nats) |
| §6.G fp_lo single-channel uniformity | **MEASURED PASS** (max/min = 1.011 at K=17) |

### `smaller_fingerprints.md`

| Experiment | Status |
|------------|--------|
| §7 Exp 1a — K=7 collision injection | **MEASURED PASS** — the scaffold test demonstrates the recheck path fires |
| §7 Exp 1b — K=17 set-identity baseline-vs-scheme-a | **MEASURED PASS** (2026-04-22). After the canonical-pool recheck landed (bug 1 fix), the Scheme A path produces exactly the same \|all_fps\|=100,179,482 and per-layer sizes as the 128-bit baseline; `total_kept_collisions=0`. The 687K extra forms observed before the fix were witness-byte-distinct rewrite paths to the same R_k element, which the new pool-canonical recheck collapses. |
| §7 Exp 2 — per-collision recheck cost | **MEASURED PASS** (2026-04-22). Serial 0.86 µs/coll (K=17), 0.88 µs/coll (K=19 synthetic). 32-thread rayon 0.04 µs. Well under §2A's 2–17 µs prediction. |
| §7 Exp 3 — kernel ncu register/spill measurement | **MEASURED + BUG FIXED** (2026-04-22). ncu outcome (E) "no recovery" per classifier on kernel alone; the measurement flagged host-side bug 5 (serial filter in Scheme A); after bug 5 fix Scheme A end-to-end is **1.61× FASTER** than baseline at K=17 (5484 ms vs 8846 ms). Kernel: regs 42→40, occupancy 83→100%, DRAM write sectors −45%. See §7 Exp 3 MEASURED + follow-up blocks. |
| Forward-looking four-rung cost ladder | Documented as dormant; reactivates only if hash quality or workload change raises collision count 4-5 orders of magnitude |

### `radix_partitioning.md`

| Experiment | Status |
|------------|--------|
| §10 E1 — FNV-128 top-bit uniformity at K=17 | **MEASURED PASS** (max/min = 1.012, remediation ladder not triggered) |
| §10 E2 — Scatter kernel atomic contention at 10⁸ keys | **MEASURED — WINNER IS CUB histogram.** 2026-04-22 initial run: CUB 782 ms, naive 1221 ms, warp 1765 ms. 2026-04-23 rerun on the live toolchain: CUB 753.7 ms, warp 1147.0 ms, naive 1258.5 ms. Full ncu now shows warp is slightly faster than naive in-kernel (14.94 ms vs 15.89 ms); both remain dominated by ~62% uncoalesced global accesses / ~8.3 B-per-store-sector behavior. Doc §4 has a SUPERSEDED banner; `ScatterStrategy::default()` is `CubHistogram`. |
| §10 E3 — Fingerprint-registry compression | **MEASURED** via general-purpose compressors (u128 fp stream 1.00-1.05×, essentially incompressible). Elias-Fano projected ~1.24× u128 / ~1.62× u64 — integration pending under §2.3. |
| §10 E4 — Per-partition sort wall time | Effectively covered by `streaming_frontier.md §6.C` MEASURED (u128 4.42 GB/s). |
| §10 E5 — Scatter kernel end-to-end correctness at K=13 | **MEASURED PASS** (113.7 ms for 717,650 K=13 pairs, all three invariants hold) |
| §10 E6 — Candidate A vs Candidate-Ext rule-out | **PARTIAL MEASURED** (2026-04-22). Candidate-Ext landed (2524 LOC + 572 LOC tests). K=17 wall-clock: Ext 13.9 s vs in-memory 8.9 s (1.56×). Set-identity passes. Candidate A comparison STILL pending (A only partially built). |
| K=21 pilot checkpoint | **BLOCKED on hardware** (§2.1) |

### `witness_arena_streaming.md`

| Experiment | Status |
|------------|--------|
| §7 Exp 1 — witness arena compressibility at K=11/13/17 | **MEASURED** (zstd-3 at 3.24× consistent across K; fps incompressible at 1.00-1.05×; deeper zstd levels diminishing — see MEASURED + follow-up blocks) |
| §7 Exp 2 — trie node count vs flat arena | **MEASURED** (crossover between K=13 and K=17; at K=17 trie is 1.33× smaller than arena; Candidate A + zstd-3 still wins on compactness) |
| §7 Exp 3 — mmap vs Vec upload throughput | PENDING — medium effort; would need GDS setup |
| §7 Exp 4 — 3-representation random-access latency | **MEASURED** (all three legs; 2026-04-22 completed lazy leg). Vec baseline, bit-packed (45.6× slower than Vec, 2.83× smaller storage), lazy recursive (47.7 ns mean over 1M probes at K=17; build 12.9s for 91M forms; 6 B/form = 2.83× smaller). The lazy-leg bug 3 (`parent_b witness must be in layer` at `lazy.rs:161`) was a first-vs-last depth-1-position bug in `shape::split_length`; fixed by tracking the LAST depth-1 position. |
| §7 Exp 5 — nvCOMP decode bandwidth | PENDING — needs GPU setup + nvCOMP integration |
| §7 Exp 6 — subtree-sharing density | **MEASURED — EXACT 100%** at K=13/15/17. Candidate D's "one new node per form" approximation is a theorem of the frontier construction, not a statistical claim. |
| K=21 projection under measured 100% sharing | UNMEASURED; projection-only (≈ 10¹⁰ × 14-16 B/node ≈ 140-160 GB at K=21 under row:u40 addressing) |

---

## 4. What "done" looks like

The project reaches a major milestone when all of the following are simultaneously true:

1. ~~**Bug 1 fixed** (Scheme A pool-mirror recheck).~~ **DONE 2026-04-22; generalized 2026-05-01.** The canonical-pool recheck (`CanonPool` in `scheme_a::recheck`) mirrors the generated basis operator and shared Sub/Exp/Ln/Add/Mul/Recip rewrites including commutative child canonicalization and i8-range overflow parity, and the EML K=17 set-identity test passes with 0 kept collisions. The within-layer dedup (bug 2) and cross-layer WitnessLocator scan (bug 4) have been wired in the same landing so the Scheme A path is correct at K ≥ 21 when it becomes tractable. Unblocked §7 Exp 2, §7 Exp 3, and §6.E.
2. ~~**K=19 pinned** — either through 128 GB RAM upgrade or the drop-prior-layers streaming-driver path (§2.3 in this doc).~~ **DONE 2026-04-27.** The bounded-retention 128-bit run on the 94 GB host completed successfully: \|R_19\| = **1,065,066,193**, K=19 layer wall = **62.4 s**, full build wall = **66.96 s**, max RSS = **78.4 GB**.
3. **radix E6 decided** — either Candidate A (partitioned) or Candidate-Ext (Graefe) is chosen based on the side-by-side K=17 comparison.
4. **K=21 pilot run** (once K=19 is tractable, K=21 becomes a matter of scaling the chosen design).

After those four, the remaining experiments (nvCOMP bandwidth, mmap vs Vec upload, Elias-Fano) are incremental refinements and not design-gating.

---

## 5. What's NOT in this file (by design)

- **Commit history** — use `git log` for narrative context of how measurements landed.
- **Tooling instructions** — each tool's README / module doc has its own invocation details. This page indexes status, not how to run.
- **Long-form motivation** — the four research briefs retain their own §0 / §1 / §2 sections for why. This file is purely an index.
- **Architecture decisions** — those live in the four research briefs' §Recommendation sections. When a MEASURED result contradicts a Recommendation, the Recommendation is updated (usually as a SUPERSEDED banner), not indexed here.
- **Full research status** — use `docs/research/README.md`.

---

## 6. Fix log

### 2026-04-22 — bugs 1, 2, 3 all closed (RTX 4090, sm_89)

**Bug 1 (Scheme A canonical-pool recheck).** Replaced the byte-level
`witness_pools_match` in `crates/gpu-search/src/scheme_a/recheck.rs`
with a CPU pool machine (`CanonPool`). The current implementation interprets
`OP_BASIS` through the generated basis registry and mirrors the shared kernel
rewrite vocabulary: Sub, Exp, Ln, Add, Mul, Recip, plus commutative
child-canonicalization. Verified end-to-end by
`scheme_a_set_identity_k17` (previously `#[should_panic]` for inflation
of ~687K forms; now passes strict set-identity with 0 kept collisions
out of 1,186,429 rechecks fired).

**Bug 2 (Scheme A within-layer dedup).** The `par_sort_by_key` +
scalar unique pass in `launch_frontier.rs` was collapsing same-fp64
candidates without going through the recheck. Replaced the condensed
"`if prev != Some(c.0)`" path with a recheck-aware loop that maintains
a `kept_same_fp` list of representatives already admitted under the
current fp64 and runs `recheck_collision` between each new same-fp
candidate and every prior rep before deciding DROP vs KEEP. Matches
the cross-layer recheck contract. Validated at K=11–17 where
intra-layer rechecks fired (1,285 → 1.19M across K ranges) with
exact-zero kept collisions.

**Bug 3 (encoding-bench lazy panic).** `shape::split_length` returned
the *first* position where the postfix stack-depth hits 1; for
K=17 witnesses this is always position 1 (the leftmost leaf), which
only matches the construction's actual `k_a` when `k_a == 1`. Switched
to tracking the *last* depth-1 position — which is uniquely the end
of `w_a` because inside `w_b` (entering at depth 1) the absolute depth
stays ≥ 2. Verified by running `encoding-bench lazy` with 1,000,000
probes over the K=17 arena; previously panicked on some forms, now
completes with mean 47.7 ns / probe.

**Bug 4 (cross-layer WitnessLocator single-value lookup — latent, surfaced by adversarial review).**
When the Scheme A cross-layer recheck binary-searched `all_fps` for a
matching fingerprint, it compared the new candidate against exactly
one rep's witness. If multiple reps already shared that fp64 (possible
once genuine 64-bit collisions accumulate across layers — expected
~2.7 across a K=21 run per the birthday bound), `binary_search` returns
any one of the tied positions and the recheck could spuriously admit
the candidate as distinct when it actually matches a sibling rep.
Not observable at K=17 (0 cross-layer collisions) but would over-count
starting at K=21. Fixed by scanning `all_fps` both directions from the
returned position to bound the equal-fp range, then running `recheck_collision`
against every rep in that range — drop on any match, admit only if
all compare distinct. Expected scan length is 1 in the common case;
≥2 only on genuine collisions. Verified no K=17 regression (still 0
kept collisions, 1.19M rechecks fired).

**K=7 set-identity test races (minor).** Both the lib-test version in
`src/scheme_a/tests.rs` and the integration-test version in
`tests/scheme_a_integration.rs` asserted process-global counter deltas
around `recheck_collision` calls (`RECHECK_FIRED_COUNT - fired_before`
must equal 1, etc.). Those counters are shared across parallel-test
threads, so any concurrent test invoking `recheck_collision_for_basis(_, _, _, trace=true)`
would fail the delta assertion. The outcome assertions
(`KeepCollision` / `DropDuplicate`) are the load-bearing checks and
are deterministic; reverted the trace flag to false on the direct
calls and removed the race-prone delta assertions. The lib-test's
`#[ignore = "...requires recheck-enabled wiring in dedup"]` was also
stale — the test exercises `recheck_collision` directly, not the
dedup loop — so the ignore attribute was removed and the test now
runs in the default `cargo test` invocation.

**Rat arithmetic i8-overflow parity (minor).** The GPU rewrite library
stores Rats as `int8_t` and folds any `Sub`/`Add`/`Mul` result outside
[-128, 127] to `Undef` via `rat_arith_result`. `CanonPool` was
accepting those values as wide integers, which would diverge from
kernel semantics at K-scales where running rat magnitudes could leave
the i8 range (at K=17 max magnitude is ~8, so divergence is purely
theoretical, but needed for future-proofing at K ≥ 127 or unusual
rewrite chains). Added `rat_arith_sub` / `rat_arith_add` /
`rat_arith_mul` helpers on `CanonPool` that check the i8 bound and
return the pool's `Undef` singleton on overflow; the RatRat arms
in `sub` / `add` / `mul` now route through them.

**Bug 5 (Scheme A cross-layer filter is serial, erasing the dedup-throughput
win).** Discovered 2026-04-22 during §7 Exp 3 measurement; fixed same day.
Symptom: `launch_frontier::scheme_a_impl`'s cross-layer fp filter was a
`for idx in 0..fp.len()` loop, while the 128-bit path uses
`par_iter().filter_map()`. At K=17 the ~100 M binary-search probes +
per-match witness reconstruct + recheck inline was ~10 s single-threaded;
after the fix the total Scheme A dedup phase (cross-layer filter +
within-layer par_sort + serial unique pass) runs in ~2.5 s — a ~5×
speedup over the pre-fix 12.5 s. Scaling is memory-bandwidth-limited
(binary search into the ~800 MB `all_fps` Vec), not compute-limited,
so 24 cores deliver ~5× speedup on this pass, not 24×. Pre-fix this
drove **Scheme A K=17 end-to-end wall-clock to 17.2 s vs baseline 8.5 s
(2.02× slower)**. Fix: rewrote the loop as
`(0..fp.len()).into_par_iter().filter_map(|idx| { ... }).collect()` with
`AtomicU64::fetch_add(_, Relaxed)` on the per-layer `rechecks_delta` /
`kept_delta` counters; the closure only uses shared `&`-borrows on
`index.all_fps`, `index.all_fps_witness`, and the captured `sources[d_idx]`
(immutable slices) so there's no cross-thread mutable state. The recheck
itself builds its `CanonPool` in thread-local scratch.  Verified:
`scheme_a_set_identity_k17` still passes (0 kept collisions, exact set
match); 3-run median drops from 17.2 s to **5.5 s**, which is **1.61× faster
than the 128-bit baseline's 8.8 s**. Matches the §2A "~45 % dedup-throughput
improvement" projection.

---

## 7. Known validation gaps

Acceptance gaps left by the 2026-04-22 fix landing. None are bugs —
each is a place where the test/measurement coverage is weaker than
ideal but the underlying logic has been reviewed and is believed
correct.

### 7.1 Cross-layer scan empirically untested at K=21+

The bug-4 cross-layer scan-around-`binary_search` only activates when
multiple reps share an fp64 in `all_fps`. At K=17 we observe 0 such
collisions (the K=17 set-identity end-to-end test runs the scan with
length 1 in every iteration), so the multi-rep code path is exercised
by review only, not empirically.

K=19 set identity is now measured, but it did not close this gap:
the expected true multi-rep fp64 collision rate is still near zero at
K=19, and the run kept zero collisions after recheck. K=21 would raise
the expected count to ~2.7. A pure-CPU regression test that seeds a
`FrontierIndexSchemeA` with a synthetic duplicate-fp entry and exercises
the cross-layer recheck would close this gap without hardware; not
landed because the cross-layer recheck is currently private to
`launch_frontier::scheme_a_impl` and would need a public test seam
(~50 LOC refactor).

### 7.2 `scheme_a_set_identity_k7` lib + integration tests pass via fallback paths

The K=7 scaffold tests (in `src/scheme_a/tests.rs` and
`tests/scheme_a_integration.rs`) feed the recheck two byte-distinct
malformed K=7 bytecodes (interior structure leaves 3 items on the
evaluator stack). `recheck_collision` returns `KeepCollision` because
the bytes-match fast-path fails AND `pool_canonical_match_for_basis` returns
`false` on the malformed input. The intended semantic — "two
canonically-distinct well-formed K=7 witnesses with a contrived fp
collision must both survive" — is not actually exercised by these
tests; the K=17 end-to-end test is the only place the recheck's
true canonical-form-comparison logic runs against well-formed
witnesses.

Acceptance plan: replace the synthetic K=7 bytes with two well-formed
K=7 witnesses for which a 64-bit fp collision can be forced (e.g., by
overriding the leaf hash table for the duration of the test). Effort:
~100 LOC including a fingerprint-injection test seam.

### 7.3 Per-rewrite isolated unit tests are partial

The 19 new unit tests in `src/scheme_a/recheck.rs` cover all the
*new* rewrites this fix added (Add/Mul/Recip surfaces, the four new
Sub rules, commutative canonicalization, i8 overflow). They do *not*
cover the rules inherited from the original Agent-A `CanonPool`:
`sub_x_sub_x_y`, `sub_sub_xy_sub_xz`, `sub_sub_x_y_x`, `AddIdentity`,
`MulIdentity`, `MulAbsorber`, `SubXZero`, `SubXNegInf` / `SubXPosInf`,
`SubPosInfX` / `SubNegInfX`. Those are exercised end-to-end by the
K=17 set-identity test and traced through during review, but a
single-rule regression on one of them would only surface as an
inflation delta in the K=17 test rather than a precise unit-test
failure.

Acceptance plan: add ~10 more focused unit tests (~50 LOC) once the
rest of the test scaffolding settles. Low priority — the K=17 test
runs in 25-30 s and catches everything.
completes with mean 47.7 ns / probe.
