# Radix-partitioned frontier construction

Research-only design note. Target: enable the `launch_frontier`
pipeline at **K=19 and beyond** on the 94 GB target host. The
historical full-retention in-memory driver **OOMed at K=19**, but
the bounded-retention rerun on 2026-04-27 completed successfully
at **78.4 GB max RSS** with `|R_19| = 1,065,066,193`
(`streaming_frontier.md` §0 / §3.E). Partitioning is therefore no
longer the immediate unblock for the *first* K=19 measurement on
this hardware, but it remains the primary K=21 path and the likely
K=19 wall-clock winner. Every estimate below is an up-front design-time projection; nothing
in the kernel or driver is modified by this document.

The hot facts the design rests on:

- `FrontierIndex::all_fps` is a sorted `Vec<u128>` whose length
  grows super-linearly across layers. K=17 is 1.46 GB (9.14×10⁷
  entries × 16 B, measured 2026-04-22). K=19 is now **measured**
  at **1,165,245,675 cumulative forms**, i.e. **18.64 GB** of
  u128 `all_fps`; the bounded-retention K=19 run peaked at
  **78.4 GB RSS** on the 94 GB host (see streaming_frontier.md
  §0 / §3.E).
- Per-kernel-launch output is **18 B/thread** (8 B fp_lo + 8 B fp_hi
  + 1 B valid + 1 B form_class — see the `launch_frontier.rs` module
  doc and the `JoinOutputs` struct). At K=19 with the measured
  largest-decomposition pair count of ~1.17×10⁹ (layer-total is
  UNMEASURED), one launch emits ~21.1 GB.
- **Empirical kernel throughput at K=19 is 0.547 ns/pair** (640 ms /
  1.17×10⁹ pairs; equivalently ~547 ps/pair). All projections in
  §7 use this rate. UNMEASURED beyond K=19.
- Dedup is currently a two-phase rayon parallel scan: (phase 1)
  filter per-pair outputs against `all_fps` via binary search,
  (phase 2) sort-unique the candidate stream across all
  decompositions, then a sorted merge into `all_fps`.
- The GPU is a single RTX 4090, 24 GB VRAM, sm_89. Host has
  **94 GB DDR** (not 128 GB — streaming_frontier.md §6.C
  "Caveat on hardware") and NVMe-class secondary storage (ZFS
  on-top of the NVMe; §5 disk-budget notes on ARC caching
  below).
- Witness bytecode stride is `k` bytes per entry; at K=19 with
  ~10⁹ forms the per-layer witness arena is ~19 GB on its own.

---

## 1. Prior art

### External-memory sort and MapReduce-style joins

- **Aggarwal & Vitter 1988**, "The input/output complexity of
  sorting and related problems", set the canonical I/O bound for
  external-memory sort: `O((N/B) · log_{M/B}(N/B))`, achievable by
  K-way merge with `M/B`-way fan-in. A radix-partitioned
  frontier walk reduces *exactly* to this template: per-partition
  sort is in-core; cross-partition merge is not needed because
  partitions are hash-independent.
- **TritonSort / TeraSort-2014** (Rasmussen et al., EuroSys 2012):
  hash-partition records across N disks on ingress, in-core
  sort per partition, concatenate. The demonstration at 200 TB/hr
  on modest hardware is the textbook case for "radix scatter then
  per-partition sort."
- **Vitter 2001 survey**, "External memory algorithms and data
  structures: dealing with massive data" (ACM CSUR), covers the
  hash-partition vs. merge-sort trade-off. Relevant conclusion:
  for deduplication (as opposed to sort) hash-partition is
  strictly better because per-partition dedup avoids the N log N
  merge.
- **MapReduce** (Dean & Ghemawat 2004) formalized the shuffle
  phase as "hash key → partition id → per-partition reducer".
  The frontier dedup is precisely a distinct-aggregation;
  partitioning by fingerprint hash is the shuffle step.

### GPU radix primitives

- **Merrill & Garland 2017**, "Single-pass parallel prefix scan
  with decoupled look-back", underpins CUB's `DeviceRadixSort`.
  For N=10⁸ 128-bit keys on an RTX 4090, measured throughput is
  ~1.5–2 GKeys/s (derived from NVIDIA CUB benchmarks on Ada;
  exact number depends on temp-buffer fit).
- **CUB `DeviceRadixSort::SortKeys`** takes `O(N · B/k)` work
  where `B` is key bits and `k` is radix bits per pass. For 128-bit
  keys with 8-bit radix: 16 passes. CUB auto-tunes `k ∈ {5, 7}`;
  ~4-5 passes of 128/5 ≈ 25 bits are typical.
- **CUB `DeviceSelect::Unique`** gives streaming dedup after sort
  in a single pass. Combined cost: sort + select ≈ 1.3× raw sort.
- **CUB `DevicePartition::If`** with a predicate taking the top
  bits as partition id is the natural "scatter to bins" primitive,
  but it produces only *two* partitions per call; for P bins we'd
  need `log₂ P` passes or a custom kernel.
- **CUB `WarpReduce<T>::Reduce`** is the building block for
  warp-aggregated atomics, documented in the CUB manual and
  demonstrated in the NVIDIA "Optimized Filtering with
  Warp-Aggregated Atomics" devblog (Adinetz 2014). The pattern:
  within a warp, reduce the count of threads claiming the same
  partition id, then one thread per (warp, partition) issues a
  single `atomicAdd` for the lane's whole contribution. Reduces
  global-atomic pressure by up to 32× in the common case where
  many lanes target the same counter.

### Disk-backed hash tables and hash-join partitioning

- **DuckDB's radix hash-join** (Raasveldt & Mühleisen, CIDR 2020
  + blog post "Radix partitioning for hash joins in DuckDB",
  2022-ish): partitions build-side tuples by a radix prefix of
  the hash, sized so each partition's hash table fits in L2 or
  L3 cache. Spills overflowing partitions to disk with
  configurable `temp_directory`. Report: 128 B–1 KB partitions
  fitting L2; 10× throughput vs. unpartitioned hash join at 16
  GB working set.
- **Balkesen et al. (VLDB 2013)**, "Main-memory hash joins on
  modern processor architectures", is the seminal paper:
  partition counts chosen by `P ≥ |build| / |L2|` with
  power-of-two rounding, one-pass radix when `P ≤ TLB_entries`,
  two-pass when larger.
- **ClickHouse / Presto** spill-to-disk aggregation: same
  radix-by-hash approach; partitions written as sorted runs that
  are merged back at scan time.
- **RocksDB's BlockBasedTable + Bloom filters**: for frontier
  lookup ("have I seen this fp?"), the per-partition sorted runs
  can be indexed by a Bloom filter to skip disk reads when a
  candidate is almost certainly absent. Berkeley-style 1% FPR at
  ~10 bits/entry.

### Equality-saturation adjacencies

- **egg/egglog** don't partition by hash — their e-graph is in-core
  by design — but the hash-cons table inside `egg::EGraph` is the
  same structure we're partitioning. Not a direct reference, but
  the pattern of "dedup observed-canonical-form fingerprints"
  is common to both.
- **eggcc** partitions e-classes by operator kind, not by hash.
  Different axis; not directly applicable.

---

## 2. The partitioning scheme

### Partition identity

Partition id = top `R` bits of the 128-bit fingerprint. We write
the key as `fp = (p:R | rest:128-R)` where `p ∈ [0, P)` and
`P = 2^R`.

This has two load-bearing properties:

1. **The partition of a fingerprint depends only on the fingerprint**,
   not on which kernel launch produced it. So dedup can be done
   per-partition with no cross-partition communication.
2. **The 128-bit FNV-1a dual-channel output is measured uniform in
   its high bits.** Avalanche on FNV's primes was previously
   only argued from theory. Experiment E1 (§10) has now MEASURED
   `(fp_hi >> 56)` at K=17 scale (91M samples, ratio 1.012,
   χ² = 303 on 255 dof) — PASS, no structured bias. `fp_lo`
   cross-checked at 1.011 (also PASS; relevant to Scheme A
   composition). The XOR-fold / Fibonacci / xxh3-128 / quantile
   remediation ladder in §10 and §3 "Non-uniform bins" is
   retained as documented contingency but is **not triggered
   under the measured distribution** and is not on the
   implementation critical path.

**Choice of R.** Three constraints:

- Per-partition host buffer must fit comfortably in the 94 GB
  host budget alongside witness arenas. At K=21 with |R_21| ≈
  10¹⁰ (UNMEASURED projection), each partition holds
  ~10¹⁰/P entries × 16 B ≈ 160 GB / P. We need 160/P ≤ 16 GB →
  P ≥ 10. Round up to P = 16 (R=4) as an absolute floor.
- Per-partition must absorb an entire **kernel-launch's scatter
  output** without VRAM overflow. Largest output batch at K=21
  could be a single (k_a=10, k_b=10) launch of ~10⁸ × 10⁸ =
  10¹⁶ pairs — obviously impossible as one launch; we already
  must tile. For the tiled case (see section below), a single
  tile producing ~10⁹ pairs at 18 B = 18 GB output fits on a
  single GPU if we clear between tiles.
- Per-partition sort cost scales as `(N/P) log(N/P)`; P=256 is
  the standard radix-hash-join sweet spot for 4-byte partition
  dispatch (fits in register + constant memory on GPU).

**Recommendation: P = 256 (R = 8).** One byte per output entry
identifies the partition; the scatter kernel's per-thread bin
lookup is a `fp_hi >> 56` shift. 8-bit radix matches CUB's
internal default. Largest partition at K=21 under the |R_21| ≈
10¹⁰ projection (UNMEASURED) is ~10¹⁰/256 × 16 B ≈ 625 MB —
comfortably in-core on the 94 GB host. Storage of P × P =
65,536 metadata entries per layer is ~1 MB; negligible.

### Cross-layer dedup registry

Replace `FrontierIndex::all_fps: Vec<u128>` with:

```text
FrontierIndex {
    all_fps: [Vec<u128>; 256],          // 256 sorted vectors, one per partition
    witness_arena: Vec<u8>,              // unchanged per-layer
    ...
}
```

- Each `all_fps[p]` is a sorted `Vec<u128>`. Searching for `fp` is
  `all_fps[fp >> 120].binary_search(&fp)` — O(log(N/P)) per probe.
  At K=21 with 625 MB per bin, that's ~log₂(3.9×10⁷) ≈ 25
  compares per probe (down from ~33 in a single global 10¹⁰-entry
  registry, and the working set per probe fits in L2 vs. blowing
  all cache in the unpartitioned case).
- Merge is per-partition. No global merge step.
- **On-disk layout**: each `all_fps[p]` is backed by a file
  `/scratch/frontier_L{k}_P{p:03}.bin`. When a partition is not
  currently being updated, its `Vec<u128>` is dropped and the
  file is the source of truth; mmap'd for binary search when
  probed from a different partition's launch (which would be a
  bug — see "cross-partition dependency" below; partitions are
  independent by construction).

### Composing with smaller_fingerprints.md Scheme A

`smaller_fingerprints.md` Scheme A proposes a 64-bit primary
fingerprint plus exact witness recheck on every "already
present" hit. That scheme is *mostly* orthogonal to the
partitioning axis but has one non-orthogonal cost: the
partition hash changes. Specifics:

- **Partition id** becomes the top 8 bits of the **low
  64-bit channel** (`fp_lo >> 56`), not the top 8 bits of
  the 128-bit fingerprint. Under the 128-bit encoding this
  doc's primary design partitions on `fp_hi >> 56` (§2
  "Partition identity"); under Scheme A there is no `fp_hi`
  — only the single 64-bit channel derived from what is
  currently the *low* FNV channel.
- **These are different hashes of the same forms.** A form
  that lands in partition `p_hi = fp_hi >> 56` under the
  128-bit encoding lands in an *unrelated* partition
  `p_lo = fp_lo >> 56` under Scheme A. The two hash values
  are independent (they come from the two FNV primes) and
  their top bytes are statistically independent.
- **Adopting Scheme A mid-build requires a one-time
  re-partitioning pass** over every retained layer. At K=21
  with 370 GB per layer on disk (uncompressed; compressed
  arena ~58 GB at zstd-3 per witness_arena_streaming.md §7),
  the disk-I/O budget is now bounded by merge bandwidth, not
  raw drive throughput. On the target filesystem (ZFS on NVMe),
  bulk sequential cold-disk `O_DIRECT` read/write for a 625 MB
  buffer clocks 7.5–8 GB/s (streaming_frontier.md §6.D MEASURED),
  but single-threaded merge code caps end-to-end at 2.10 GB/s.
  Taking the merge-capped path: `merge-bound read+write ≈
  370 GB / 2 GB/s = 185 s` worst case (single-threaded);
  rayon-parallel merge would project 5-10× higher (UNMEASURED
  — see §5 "Disk budget under ZFS-ARC"). The re-scattered
  output is **unsorted in the new ordering** — partitioning
  is by `fp_lo >> 56`, while the source was sorted by full
  `fp_hi`. Every destination partition needs a post-scatter
  sort. On the host this has now been measured: `rayon
  par_sort_unstable` on a 625 MB u128 buffer sustains
  **4.42 GB/s** (streaming_frontier.md §6.C MEASURED), so
  sorting 160 GB serialized is `160 / 4.42 ≈ 36 s`
  (DRAM-bandwidth-shared across partitions — parallelizing
  across partitions does not meaningfully accelerate past
  the first concurrent sort). Total realistic K=21
  re-partitioning summed strictly (no I/O overlap with sort):
  **~220 s worst-case single-threaded merge + 36 s sort =
  ~256 s**; or **~60-80 s under rayon-parallel merge
  (UNMEASURED)**. Smaller layers (K ≤ 19) combine to <10 s.
- **E1 MEASURED for `fp_lo >> 56` as well as `fp_hi >> 56`.**
  The §10 E1 uniformity measurement on the top 8 bits of
  the 128-bit `fp_hi` is **NOT** automatically a uniformity
  proof for `fp_lo >> 56` — the two channels use different
  FNV primes and may have independent distributional
  properties on pool-structured input — but both channels
  have been measured independently at K=17. Measured
  2026-04-22: `fp_hi >> 56` ratio = 1.012; `fp_lo >> 56`
  ratio = 1.011 (cross-checked in §10 E1 and
  streaming_frontier.md §6.B/§6.G). Both channels are
  individually suitable as the partition key under Scheme A.
  The "run E1 on fp_lo before committing to Scheme A" step
  is retired. Contingency if a future workload regresses:
  the remediation ladder in §10 E1 still applies.

- **Per-entry registry size** drops from 16 B (u128) to 8 B
  (u64) plus a side channel for the witness index used by
  recheck. Scheme A already notes the witness index is free:
  it is the array offset into the per-partition sorted fp
  vector (i.e. `all_fps[p][idx]` has its witness at
  `arena[p][idx * stride .. (idx+1) * stride]`). No new side
  channel is needed *within* a partition. Per-partition
  registry at K=21 drops from 625 MB (u128) to 312 MB (u64).
- **Recheck-on-collision stays inside one partition.** Two
  forms with identical 64-bit fingerprints have identical top
  8 bits, and therefore identical partition ids. Recheck is
  strictly a local probe. No cross-partition traffic. Real
  collisions (two forms that hash to the same 64 bits but
  have different pool bytes) are absorbed by the partition:
  `all_fps[p]` becomes a *possibly-multiset* — an fp may have
  multiple witness entries, disambiguated by pool compare on
  probe.
- **Recheck cost is trivially shippable at every K of
  interest.** Expected 64-bit birthday collisions per layer:
  **~0.03 at K=19, ~2.7 at K=21, ~270 at K=23** (universe
  2⁶⁴, N = |R_k|). At 2 µs warm / 17 µs cold per-collision
  pool recheck, per-layer recheck totals are: K=19 ~500 ns
  **total across the whole layer** (effectively zero — not
  per-probe, not per-decomp, the whole layer); K=21 ~46 µs
  total; K=23 ~4.6 ms total. The recheck path does not
  contribute measurably to any K=19/21/23 wall-clock budget;
  do not budget it into the per-layer cost table under §7.
  The architectural benefit of Scheme A relevant to this
  doc is the u128 → u64 halving of the `all_fps` registry
  footprint (16 B → 8 B per entry), not a reduction in
  recheck overhead that was already trivial.
- **Partition-count choice is unchanged** by Scheme A. The
  bin-capacity calculus in Section 3 depends on `|R_k|` and P,
  not on fingerprint width. P = 256 remains the recommendation.

Integration bookkeeping when both land:

1. One-time re-partition pass over every retained layer
   (~60-80 s under rayon-parallel merge + ~36 s sort at K=21,
   UNMEASURED for the parallel-merge path; ~256 s on
   single-threaded merge code — see cost breakdown above).
2. Collision-recheck compare-function slot on
   `PartitionedRegistry::contains()`. If the match returns
   true but the pool recheck fails, the probe is demoted to
   a miss (the candidate is novel). No change to the probe
   algorithm or partition identity. Expected collision counts
   at K=19/21/23 are ~0.03 / ~2.7 / ~270 per layer, so the
   recheck path runs a handful of times per layer at most;
   it does not dominate any phase of dedup.
3. Independent E1 validation of `fp_lo >> 56` uniformity.
   **MEASURED**: at K=17 scale, `fp_lo >> 56` ratio = 1.011
   (PASS, matches fp_hi result within measurement noise).
   See §10 E1 and streaming_frontier.md §6.B for the
   cross-doc record.

### The Catalan pair-join complication

Each layer k has multiple `(k_a, k_b)` decompositions, each feeding
the kernel the full `R_{k_a}` × `R_{k_b}` pair grid. The hash of
the output depends on the **whole combined form**, not on either
input's hash; the partition of each output fingerprint is thus
unknowable until the kernel runs.

This means the natural structure is **output-partitioned, not
input-partitioned**: every kernel launch scatters its outputs
across all P partitions; each output partition's dedup is done
independently.

One full layer iteration:

```
for (k_a, k_b) in decomposition_pairs(k):
    for (tile_a, tile_b) in tile_grid(R_{k_a}, R_{k_b}):
        # GPU launch processing one tile of pairs
        launch_frontier_join(tile_a, tile_b) → (fp_lo, fp_hi, valid, form_class)
        # Inline partitioning pass
        scatter_to_bins(fp_lo, fp_hi, valid, form_class) → per_bin_fps[256]
        for p in 0..256:
            # Streaming append to partition p's ingress buffer
            ingress[p].extend(per_bin_fps[p])
            if ingress[p].size > threshold:
                flush_ingress(p)

# End of layer: merge ingress into persistent all_fps[p] per partition
for p in 0..256:
    absorb_ingress_into_global(p)
```

Section 4 covers the scatter kernel in detail.

### Intra-launch dedup is partition-aware

The current implementation sort-uniques the per-launch candidate
stream as Phase 2 of dedup. Under partitioning this becomes:

- **Level 1 (per-output-slot, per-launch)**: `valid[i] == 1`
  gates the output. No per-slot cross-launch probe — that's
  Level 2's job.
- **Level 2 (per-partition, per-layer)**: for each partition p,
  the partition's ingress from *every* launch at layer k is
  sort-uniqued against `all_fps[p]` (the accumulated historical
  registry for this partition). Executed once per partition at
  layer end.

This gives two-level dedup:

- *Within* a layer, across multiple `(k_a, k_b)` decompositions,
  the same canonical form can appear in several launches. Their
  fingerprint is identical, so both land in the same partition
  p; the Level-2 sort-unique step dedups them.
- *Across* layers, each partition's historical `all_fps[p]` is
  the single source of truth for "fp already seen at k' < k".
  Level-2 binary-searches into it before emitting a new layer-k
  fingerprint.

This factorization is precisely DuckDB's radix hash-join
partitioning: partition once, join within partition.

---

## 3. Adaptive partition count

Three disadvantages to fixed R = 8 (P = 256):

- At low k (e.g., k ∈ {3, 5}) `|R_k|` ≤ 10³. With P = 256 bins,
  average bin holds 4 entries; sort/unique overhead dominates.
- Cache-line collisions on the scatter buffers (16 B × 256 = 4 KB
  of per-output bins × number of launch tiles = many pages; TLB
  pressure).
- Disk I/O per-file overhead: 256 files × small batches = many
  syscalls.

**Adaptive scheme**:

- For each layer k, pick `R_k ∈ {0, 2, 4, 6, 8}` based on the
  pilot-estimated `|R_k|`:
  - `|R_k| < 2²⁰` (≤ 1 M forms): R=0 (no partitioning). Layer
    fits in ~16 MB; disk overhead and sort overhead not worth it.
  - `|R_k| ∈ [2²⁰, 2²⁴)` (≤ 16 M): R=2. P=4, trivial
    scatter; bins hold ~4 M entries.
  - `|R_k| ∈ [2²⁴, 2²⁸)` (≤ 256 M): R=4. P=16.
  - `|R_k| ∈ [2²⁸, 2³²)` (≤ 4 B): R=6. P=64.
  - `|R_k| ≥ 2³²` (≥ 4 B): R=8. P=256.

- **Layer transitions**: when layer k+1 uses a different R than
  layer k, the dedup probes at k+1 must cover the k registry.
  Solution: the Level-2 probe hashes the candidate with R_{k+1}
  to find its partition in the k+1 registry, then **re-partitions
  the R_{k'} file** for every k' < k+1 that used a different R
  exactly once, at layer-k+1 start. Re-partitioning is a single
  radix pass: read file sequentially, scatter to P_{k+1} bins,
  write back. Cost: O(|R_k'|) I/O per k' that changes.

A simpler alternative: **keep R fixed once set**. From k=3 upward
we use a single R = 8 always; the cost at low k is negligible
(the data is small) and the logic stays uniform. This is the
recommended option for the initial landing; adaptive R is a
follow-up.

Why fixed R = 8 is fine at low k:

- At K=3 the distinct-form count is tiny. P=256 ⇒ negligible
  average bin occupancy, but 256 × small-vec allocations
  ≈ 4 KB heap; sort is trivial. Total overhead maybe 1 ms;
  negligible vs. 300 ms end-to-end at k=3.
- At K=5, K=7, K=9 the distinct-form count remains small
  (specific |R_k| values for these layers are UNMEASURED in
  this document and not cited here). Sort-unique overhead on
  256 tiny vecs is sub-millisecond at each.
- The overhead crossover (where P=256 partition cost equals
  unpartitioned cost) is ~5k forms; all of K ≤ 9 is well
  below that.

**Defense against the "most partitions empty" critique**: at
fixed R=8, most partitions are *not* empty at k=17+; they're
each holding ~4×10⁵ entries. The "empty partition" concern only
bites at k ≤ 9 where total cost is <5% of the K=19 frontier
runtime. Not worth adaptive complexity.

### Bin-capacity sizing

Per-tile scatter allocates `P × bin_capacity` × 16 B on device.
Choosing `bin_capacity` is a Chernoff-bound exercise.

For uniform hashing of N independent keys into P bins, each
bin's count is Binomial(N, 1/P) with mean μ = N/P. We want
the *probability that ANY of P bins overflows* to be below
some target τ per tile. By multiplicative Chernoff
(`Pr[X > (1+ε)μ] ≤ exp(-ε²μ/3)` for ε ∈ (0,1]) with a union
bound over P bins:

```
Pr[max X_p > (1+ε) μ] ≤ P · exp(-ε² μ / 3) ≤ τ
⇒ ε ≥ √((3/μ) · ln(P/τ))
```

This matches the form used throughout
`streaming_frontier.md` §4.A.3 and is tighter than the
Gaussian/CLT approximation `(N/P)·(1 + k·√(P/N))` that the
earlier draft used — at the small μ regime (small tile, large
P) the two can diverge by a factor of 2× or more. Adopt the
Chernoff+union-bound form for consistency across the doc
stack.

Worked examples at P=256 with τ = 1% (overflow is rare enough
that a re-launch with 2× capacity is an exceptional path):

| Scenario | N (pairs or forms) | μ = N/P | ln(P/τ) | ε ≥ √(3·ln(P/τ)/μ) | Slack |
| :-: | :-: | :-: | :-: | :-: | :-: |
| K=21, layer-aggregate registry (|R_21| ≈ 10¹⁰ forms) | 10¹⁰ | 3.9×10⁷ | 10.15 | 8.8×10⁻⁴ | 1.0009× |
| K=21, one tile (5×10⁸ pairs) | 5×10⁸ | 1.95×10⁶ | 10.15 | 3.95×10⁻³ | 1.004× |
| K=21, small tile (10⁷ pairs) | 10⁷ | 3.9×10⁴ | 10.15 | 2.8×10⁻² | 1.028× |
| K=19, one launch (1.17×10⁹ pairs) | 1.17×10⁹ | 4.6×10⁶ | 10.15 | 2.6×10⁻³ | 1.003× |
| K=13 pilot layer (10⁵ pairs) | 10⁵ | 391 | 10.15 | 2.8×10⁻¹ | 1.28× |

The layer-aggregate row is included for readers who need the
registry-wide slack rather than the per-tile slack. Per-tile
slack governs the scatter-kernel's `bin_capacity` allocation
(Section 4); layer-aggregate slack governs the persistent
per-partition registry's final size. Both are tiny at K=21
scale; the earlier per-tile-only presentation risked
conflation.

**Conclusion on sizing.** At the scales we actually care about
(tiles with ≥10⁸ pairs at K≥19), a **1.01× over-provision is
generous** at τ = 1% per-tile overflow target. The earlier
draft's 2.2× slack was unjustified. The correct formula is
the Chernoff+union-bound form above:

```
bin_capacity = ceil((N / P) · (1 + sqrt(3 * ln(P / tau) / mu)))
```

For N ≥ 10⁸ this evaluates to ~N/P · 1.01 at τ = 0.01. At
K=13-style small tiles, the Chernoff slack grows to ~28% but
the absolute overhead is still negligible (1.28 × 391 entries
× 16 B = ~8 KB per bin × 256 bins = 2 MB). The CLT form
evaluated at the same scenarios gives tighter apparent
numbers (e.g. 1.002 vs 1.004 at K=21 large tile) but
under-estimates the true tail at small μ; Chernoff is the
conservative choice.

**Mandatory overflow path.** The Binomial tail is not zero;
`bin_capacity` must be treated as an upper bound, not a
hard limit. The kernel still reports `atomicAdd` overrun via
`bin_count_out[p] > bin_capacity`; overflow triggers a
re-launch with `bin_capacity := bin_count_out[p] · 1.1`.
Because the re-launch is VRAM-to-VRAM and runs once per
overflow event, amortized cost is negligible unless overflow
is frequent — which Section 10 measures via a dedicated bin
uniformity experiment at K=13.

**Non-uniform bins (not triggered under measured E1 PASS).**
The §10 chi-squared test was measured at K=17 with ratio
1.012 / χ² = 303 on 91M samples (PASS). Retained as
contingency: if a future workload regresses uniformity, the
fix is either (a) XOR-fold the top 64 bits of `fp_hi`
before extracting partition id (adds one `xor` and one
`shift` per output thread, preserves the partition-id-from-
fp-alone property) or (b) use a multiplicative mixer (e.g.
Fibonacci hashing: `p = (fp_hi * 0x9E3779B97F4A7C15) >> (64
- R)`). Both are drop-in and preserve all correctness
properties; only their k-sigma sizing stays the same. Not on
the critical path for the initial landing.

---

## 4. GPU scatter kernel

> **SUPERSEDED by §10 E2 measurement (2026-04-22).** The
> warp-aggregated-atomics path sketched below was the projected
> winner; it MEASURED as the *slowest* of three strategies at
> 10⁸ keys / P=256 (naive 1221 ms, warp-aggregated 1765 ms, CUB
> histogram two-pass **782 ms**). Kernel-only profile shows
> warp-aggregated and naive both run in ~15 ms — at uniform
> P=256 distribution most warps have ~32 distinct partitions,
> so warp-aggregation provides ~no atomic-contention savings.
> CUB wins on smaller D→H transfer (dense output vs
> over-provisioned bin buffers). The committed design is
> **CUB `DeviceHistogram` two-pass** (option C below was
> previously hypothesised as a fallback; it's now the primary).
> Section text below preserved for historical rationale; treat
> §10 E2 as the authoritative source.

Two approaches for binning the kernel output by `fp_hi >> 56`:

### A) CUB `DeviceRadixSort::SortKeys` on the full output

Pros:
- Production-grade, auto-tuned, zero custom code.
- Throughput ~1.5 GKeys/s (128-bit keys, Ada) → 21 GB (K=19
  largest-decomp launch at 18 B/pair) / 16 B/key = 1.17 G keys →
  ~780 ms. That is **larger than the kernel's own runtime**
  (640 ms at K=19).

Cons:
- Full 128-bit sort when we only need the top 8 bits as a bin id.
  ~16× wasted work.
- Temp-buffer ≈ N × 16 B; on 21 GB output, sort requires 37 GB
  working set (keys + temp), which exceeds the 24 GB VRAM.

→ Reject for the full output; might be usable *per-partition*
  after scatter.

### B) Custom scatter kernel with warp-aggregated atomics

One warp per block, or one thread per output slot, each
computing `p = fp_hi >> 56` and (eventually) claiming a slot
in a per-partition output bin. The naive version runs one
global `atomicAdd` per valid output thread; the warp-aggregated
version reduces that to at most 32 atomics per warp (usually
far fewer), which is the recommended starting point.

**Warp-aggregated version (recommended).** Each warp's 32
lanes each compute their own partition id `p`. Lanes then
group-reduce intra-warp: lanes with identical `p` agree on a
single "leader lane" via `__match_any_sync(p)`, the leader
counts group members via `__popc`, and only the leader issues
one `atomicAdd(&bin_count_out[p], group_size)` to claim a
contiguous range. Each non-leader lane computes its own slot
as `base_slot + prefix_rank_within_group`. CUB's `WarpReduce`
primitive wraps this, and NVIDIA's "warp-aggregated atomics"
devblog (Adinetz 2014) documents the idiom.

```cuda
__global__ void scatter_by_partition(
    const uint64_t* __restrict__ fp_lo_in,
    const uint64_t* __restrict__ fp_hi_in,
    const uint8_t*  __restrict__ valid_in,
    uint64_t        total,
    uint64_t*       bin_fp_lo_out[256],
    uint64_t*       bin_fp_hi_out[256],
    uint32_t*       bin_count_out,
    uint32_t        bin_capacity
) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool active = (tid < total) && (valid_in[tid] != 0);
    uint64_t lo = 0, hi = 0;
    uint32_t p = 0xFFFFFFFFu; // "inactive" sentinel
    if (active) {
        lo = fp_lo_in[tid];
        hi = fp_hi_in[tid];
        p = static_cast<uint32_t>(hi >> 56);
    }
    uint32_t warp_mask = __activemask();
    // Lanes with matching p agree on a group; leader is lowest lane.
    uint32_t peers = active ? __match_any_sync(warp_mask, p) : 0u;
    uint32_t leader = __ffs(peers) - 1u;
    uint32_t rank  = __popc(peers & ((1u << threadIdx.x & 31) - 1u));
    uint32_t count = __popc(peers);
    uint32_t base  = 0;
    if (active && ((threadIdx.x & 31) == leader)) {
        base = atomicAdd(&bin_count_out[p], count);
    }
    base = __shfl_sync(peers, base, leader);
    uint32_t slot = base + rank;
    if (active && slot < bin_capacity) {
        bin_fp_lo_out[p][slot] = lo;
        bin_fp_hi_out[p][slot] = hi;
    }
    // overflow signalled via bin_count_out[p] > bin_capacity; caller reruns
}
```

**Contention analysis.** The per-partition counter array is
`256 × 4 B = 1 KB`, which is 16 L2 cache lines on Ada
(64 B lines). Aggregate atomic throughput at the L2 level
is not the bottleneck: Ada's L2 sustains ~10⁹ atomic
ops/s *in aggregate*. The real concern is the **per-line
serialization** — each L2 line handles one atomic at a time.
With naive per-thread atomics at the scales we hit:

- K=19 launch, 1.17×10⁹ output threads, P=256, uniform
  distribution → ~4.6×10⁶ threads per partition; each
  contends on the single `u32` counter for its bin. At
  ~10⁷ atomics/sec per contended line (a conservative
  number for per-line serialization on Ada), this alone is
  460 ms per partition or (since all 256 are atomicking
  concurrently, but only 16 lines of contention exist due
  to packing 16 counters/line) **on the order of seconds of
  serial atomic time per launch**. That would dwarf the
  64 ms kernel itself.

Warp-aggregated atomics reduce this, but the size of the win
depends strongly on the partition-id distribution:

- Each warp contributes at most one atomic per *distinct*
  partition id seen in the warp. Under uniform distribution
  over P=256 partitions with 32 lanes per warp, the expected
  number of distinct partitions is
  `P · (1 − (1 − 1/P)^32) = 256 · (1 − (255/256)^32) ≈ 256 · 0.118 ≈ 30.3`.
  The intrinsic per-warp win at P=256 under uniform hashing
  is `32/30.3 ≈ 1.07×` — i.e. **~7% fewer atomics, not a
  qualitative speedup.** At lower partition counts (R=4,
  P=16) the average distinct count per warp is ~14, for a
  2.3× reduction; at R=2, P=4, it's ~3.5, for a 9× reduction.
  But those low-P configurations aren't the design point.
- Under *skewed* distributions the win is larger: if a warp
  hits the same partition often, aggregation collapses all
  those lanes to one atomic. **The qualitative win only
  materializes when the fp top-bit distribution is skewed.**
  Section 10 experiment E1 sets the acceptance criterion for
  uniformity at max/min ≤ 1.10 on FNV-128 top bits; if that
  criterion holds, the distribution is uniform by design and
  the 7% aggregation win is all we get.
- The aggregation cost itself is a few
  `__match_any_sync` + `__popc` instructions, single-issue on
  Ada; the downside risk is near-zero.

**Recommendation ladder (E1 MEASURED PASS — branch 1
selected; 2 and 3 remain as contingency):**

1. **E1 MEASURED max/min = 1.012 (well below 1.10; uniform
   as expected):** warp aggregation is a **tactical 7%
   optimization**, not a qualitative change. The *primary*
   mechanism that avoids the naive per-thread atomic cliff
   is simply that per-line contention at P=256 / 10⁹ threads
   is already absorbed by L2 under any reasonable scatter
   implementation; naive `atomicAdd` on u32 counters spread
   across 16 cache lines is not the kernels-of-seconds
   disaster the naive analysis above suggests once warp
   scheduling is accounted for. **Preferred path at measured
   uniformity: CUB `DeviceHistogram` + exclusive-scan
   scatter (two passes)** — simpler code, no warp-primitive
   subtleties, two passes at 1 TB/s VRAM for 21 GB output is
   ~42 ms, same ballpark as the warp-aggregated single-pass.
2. **Contingency (not triggered) — max/min ∈ [1.10, 1.25]:**
   warp aggregation absorbs the skew; keep it as primary.
3. **Contingency (not triggered) — max/min > 1.25:** fix
   the partition hash (XOR-fold or Fibonacci mixing, §3
   "Non-uniform bins") *before* choosing the scatter
   primitive; the scatter primitive decision is then
   downstream of a uniform post-remix distribution.

The earlier draft claimed warp aggregation as the primary
recommendation unconditionally. Under the MEASURED E1 result
(uniform FNV-128 at ratio 1.012), that claim is not
justified by a large intrinsic win; warp aggregation is a
modest tactical improvement worth ~7% of scatter time. The
two-pass `DeviceHistogram` + scan is the equally-good low-
complexity alternative. Defer the final choice to the E2
measurement (Section 10).

Throughput projection (scatter, either variant): write-heavy
(2× u64 per valid thread), minimal input reads. At 21 GB
input and 21 GB output (K=19 largest decomp), PCIe is *not*
involved — everything is in VRAM. Effective bandwidth:
~1 TB/s (near peak 1008 GB/s on Ada). Kernel ≈ 84 ms for a
K=19 largest-decomp's 21 GB output under warp-aggregated
single-pass, ~126 ms under CUB `DeviceHistogram`+scan (two
passes). UNMEASURED.

Comparison:

| Option | Throughput | Wasted work | VRAM peak | Notes |
| --- | --- | --- | --- | --- |
| CUB `DeviceRadixSort` (128-bit) | 780 ms / launch | 16× | 37 GB (OOM) | rejected |
| Naive per-thread scatter | ~100-200 ms (atomic latency-hidden by warp scheduling; not seconds as the worst-case analysis above suggests) | 1× | 21 GB in + 21 GB bins | works; modest win from aggregation |
| Warp-aggregated scatter | 84 ms / launch | 1× | 21 GB in + 21 GB bins | 7% intrinsic win under uniform hashing |
| CUB `DeviceHistogram` + scan scatter | 126 ms / launch (two passes) | 1× | 21 GB in + 21 GB bins + ~256 B counts | simpler code; deferred to E2 |
| Warp-aggregated + per-bin sort | 84 + 60 ms | per-bin sort cheap | 21 GB + per-bin temp | |

**Recommendation (conditional): default to CUB
`DeviceHistogram` + exclusive-scan scatter** unless
experiment E2 shows warp aggregation saves >15% on the
scatter phase. The 8-bit bin id is all we need; CUB's
128-bit sort is overkill. For the warp-aggregated variant,
the custom kernel is ~80 lines of CUDA, uses the same
`__match_any_sync` / `__popc` warp-primitive set already in
the Ada PTX exemplars, and fits within the kernel entry TU
split. The CUB-histogram variant is ~30 lines of launcher
glue against CUB's library primitive. E2 measures both and
picks.

**Alternative: fused scatter into the kernel.** Instead of a
separate scatter kernel, modify the frontier kernel to directly
scatter its own output to per-partition bins. This avoids the
21 GB intermediate. But it requires the frontier kernel to do
an atomic increment per thread on a 256-entry bin-counter array
— warp-aggregation applies here too. Projection: adds ~5-10%
to the frontier kernel runtime (640 → 704 ms at K=19) but
eliminates the ~84 ms scatter pass → net ~20 ms saved per
largest-decomp launch. Worth pursuing as a follow-up; not
recommended for the first landing because (a) it changes the
hot kernel that already has precise ncu baselines and (b) it
requires per-partition bin capacity pre-sizing that the
current kernel signature doesn't expose.

### Per-partition sort

After scatter, each bin holds `~N/P` unsorted entries. Sort
each bin with `DeviceRadixSort::SortKeys` on the 128-bit keys:
- Bin size at K=21: ~625 MB = ~3.9×10⁷ keys.
- CUB sort at 1.5 GKeys/s: ~25 ms per bin.
- 256 bins × 25 ms = 6.4 s total sort time.
- But bins are processed one at a time (to fit temp buffer in
  VRAM), so this is sequential: the 6.4 s is the real wall time.

This is the most expensive phase of the partitioned pipeline
at K=21. Section 5 quantifies it against per-kernel times.

---

## 5. Disk layout

### Per-layer, per-partition files

```
/scratch/frontier/
├── layer_003/
│   ├── P_00.fp      — sorted u128 fingerprints in partition 0
│   ├── P_00.wit     — corresponding witness bytecodes, stride = 3
│   ├── P_01.fp
│   ├── P_01.wit
│   ├── ...
│   └── P_ff.wit
├── layer_005/
│   ├── ...
```

- `P_{pp}.fp` is binary `u128[]`, little-endian, sorted.
- `P_{pp}.wit` is flat `u8[]`, stride = k bytes, same order as
  `P_{pp}.fp`. I.e., `witness[i]` of the partition is bytes
  `i*k..(i+1)*k` of the `.wit` file.

### I/O bandwidth

At K=21, layer 21 has `|R_21|` ≈ 10¹⁰ forms (per DESIGN
projections):

| Data | Bytes (uncompressed) | Bytes (zstd-3) |
| --- | --- | --- |
| Fingerprints | 10¹⁰ × 16 = 160 GB | ~160 GB (measured fp streams zstd-3 = 1.00-1.05×, essentially incompressible — witness_arena_streaming.md §7) |
| Witnesses (stride 21) | 10¹⁰ × 21 = 210 GB | ~65 GB (measured 3.24× on the K=17 arena, projects to ~58-65 GB at K=21) |
| Total per layer | 370 GB | ~225 GB |

**Disk budget under ZFS-ARC.** The earlier draft's
`~5-6 GB/s per NVMe drive` steady-state model is no longer
the binding constraint. streaming_frontier.md §6.D (MEASURED,
ZFS on NVMe, 2026-04-22, **all I/O via `O_DIRECT`**) clocks
sequential cold-disk writes at **7.56 GB/s** and reads at
**7.69 GB/s** on 625 MB buffers — ARC and the kernel page
cache are both bypassed. The merge step in the same benchmark
caps end-to-end at **2.10 GB/s (single-threaded)**. The
disk-I/O budget thus simplifies to:

- Bulk write of the new layer: 370 GB / 7.6 GB/s ≈ **49 s**
  raw (zstd-3-in-flight would write ~225 GB / 7.6 ≈ **30 s**).
- Bulk sequential read of a prior layer: 370 GB / 7.7 GB/s ≈
  **48 s** raw, or ~29 s at zstd-3.
- **Single-threaded merge is the real bottleneck**: 370 GB /
  2 GB/s ≈ **185 s**, which still swamps the raw disk figures.
  The 2026-04-27 follow-up in `streaming_frontier.md` §6.D.1
  measured the chunk-parallel rayon merge itself at
  **32.13 GB/s** (14.81× over serial), so the CPU merge is no
  longer the limiter. For single-drive planning, treat the
  *end-to-end* spill/update cycle as disk-bound instead of
  merge-bound; the older 10-15 GB/s merge projection below is
  now conservative/stale.

But we don't need to read the full layer every time: a join
at layer k+2 (=23) with decomposition (k_a, k_b) reads
`R_{k_a}` and `R_{k_b}` *once*. Decomposition at k=23 where
k_a = 21 is a single load of R_21 = 370 GB (or ~225 GB at
zstd-3 inline).

Per-layer total disk I/O for a single layer (K=21):

- Write new layer (370 GB raw or 225 GB at zstd-3 inline):
  370 GB / 7.6 ≈ 49 s raw or 225 GB / 7.6 ≈ **30 s
  compressed** (§6.D cold-disk).
- Read R_k inputs for this layer's decompositions (pairs like
  (k_a=1..19, k_b = k-1-k_a)): sum of all `R_k'` for k' < k.
  At layer 21: roughly 16 GB (R_19) plus 1.46 GB (R_17
  fingerprints, measured) plus lower → ~17-19 GB total
  kernel-input read at 7.7 GB/s ≈ **2.5 s**. Not dominant.
- **Prior-layer registry merge is the binding constraint.**
  The streaming flow in §5 "Streaming discipline" loads each
  prior-layer partition's fp+witness *from disk* during the
  merge step (step 4, sub-step "Load prior layer's partition
  p"). Per partition that's 625 MB fp + 820 MB witness =
  1.45 GB; summed across 256 partitions that is the full
  370 GB prior-layer footprint. At cold-disk `O_DIRECT` read
  speed (7.7 GB/s) the raw read is ~48 s; at zstd-3 it's ~29 s.
  But the **merge step itself is single-threaded at 2.10 GB/s**
  (§6.D) — sort-merging the new ingress against the resident
  prior-layer partition moves 2× the data and clocks
  `740 GB / 2 GB/s ≈ 370 s` in the naive serial path. Under
  the 2026-04-27 rayon follow-up (`streaming_frontier.md`
  §6.D.1), the **CPU merge** is no longer the limiter
  (32.13 GB/s measured). The old 50-75 s parallel-merge band
  here should therefore be read as a conservative historical
  placeholder until this section is recomputed from the new
  disk-bound full-cycle model.
- **Re-partitioning** (if adaptive R changes across layers):
  one radix pass per k' < k = one full read + one full write
  of each prior layer's files. At layer 21 re-partitioned once
  at startup, that's roughly 16 + 1.46 GB = 17.5 GB × (read +
  write) = 35 GB → **~4.5 s** cold-disk. Negligible if
  R is fixed; O(layers) passes if R adapts.

**Disk+merge budget for K=21 (single NVMe, cold-disk
`O_DIRECT`):** this subsection's old **~85-120 s** parallel-merge
band predates the 2026-04-27 §6.D.1 follow-up. That follow-up
measured the CPU merge at 32.13 GB/s and shifted the bottleneck
back to the disk cycle, so for current planning use the updated
K=21 storage discussion in `streaming_frontier.md` §3.E rather
than the stale 10-15 GB/s merge-only projection here. The
optimization ladder is still: (a) preserve the chunk-parallel
merge path, (b) zstd-3 inline compression, (c)
witness_arena_streaming.md §7's lazy-rehydrate schemes.

### Streaming discipline: strict one-partition-at-a-time

The 94 GB host cannot hold all 256 partitions of a K=21
layer simultaneously — that is 256 × 625 MB = 160 GB of
fingerprints plus 256 × 820 MB = 210 GB of witnesses = 370 GB.
Host RAM caps the working set even at the earlier 128 GB
assumption. **The design is therefore strict one-partition-
at-a-time:**

1. At layer start, all 256 partitions of the prior layer are
   on disk; the in-memory state of `PartitionedRegistry` is
   "all partitions evicted" (`in_core[p] = None` for every p).
2. Frontier kernel emits `(fp_lo, fp_hi, valid, form_class)` to
   VRAM (tile by tile — Section 5 "Streaming pattern" and
   Section 6 K=21 notes cover tiling). Each tile's output fits
   in one VRAM tile budget (~9.0 GB at 18 B/pair × 5×10⁸
   pairs/tile).
3. Scatter kernel bins each tile's output into 256 VRAM-resident
   per-partition scatter arenas. Scatter arena size per tile is
   bounded by `bin_capacity × P × 16 B`, budgeted to fit VRAM
   given the tile-input size. For a 5×10⁸-pair tile,
   `bin_capacity × 256 × 16 B ≤ 9.0 GB`, so
   `bin_capacity ≤ 2.2×10⁶` entries = ~35 MB per bin
   (9 GB / 256 bins = 35 MB/bin; checks).
4. For each partition p in a strict loop 0..256:
   - **DtoH** copy partition p's accumulated scatter rows from
     this layer's tiles into one host buffer for p.
     Size: roughly `|R_k|/P × 16 B + overhead` = 625 MB + header
     at K=21. (Multiple tiles of layer k all contribute to the
     same partition p before moving on to partition p+1.)
   - **Load prior layer's partition p** from disk
     (`/scratch/frontier/layer_{k-2}/P_{p:02x}.fp` and `.wit`).
     Size: ~625 MB + 820 MB at K=21. The prior layer's
     partitions (k_a = k-2 for the "grandparent" join) are what
     the frontier kernel consumed as input during step 2; once
     the kernel releases them they can be dropped.
   - **Sort-unique + merge**: sort the new ingress (rayon
     parallel), dedup-against-resident, merge into a new
     partition vector. Peak ephemeral memory ≈ 3 × 625 MB
     ≈ 2 GB while the merge is in progress.
   - **Flush** new partition p to disk as
     `/scratch/frontier/layer_{k}/P_{p:02x}.fp`, append
     witness bytes to `.wit`, drop all ephemerals, set
     `in_core[p] = None`.
5. After all 256 partitions cycle, layer k is fully on disk;
   in-core state is back to "all evicted"; advance to layer
   k+2.

Peak host resident set during one partition iteration at
K=21 is **~7.9 GB active** under the partition-granular
breakdown in §6 (625 MB prior-fps + 820 MB prior-witness +
625 MB ingress-fps + 820 MB ingress-witness + 2.9 GB
merge/sort scratch + 35 MB per-partition scatter slice +
~2 GB Rust/thread-pool overhead). Peak host resident across
a layer's processing: the same ~7.9 GB, since we cycle
through partitions strictly one at a time. **There is no
LRU cache in this design**; LRU only enters for
`equiv-audit` consumers that want to walk the whole layer
(Section 8 "Equiv-audit compatibility"). The one-at-a-time
discipline is a property of the main frontier build loop and
not negotiable for K=21 on 94 GB hosts.

Peak VRAM after step 2: ~21 GB (one K=19 launch's output at
18 B/pair × 1.17×10⁹ pairs). After step 3: ~21 GB scatter
output (reusing the same arena with swizzled order is
possible; simpler is to allocate fresh and free the input).
After step 3 for one partition: scatter bins drop their p-th
slice, freeing that VRAM for the next partition's DtoH.
Untiled peak VRAM: 21 GB (input) + 21 GB (scattered) = 42 GB.
**Does not fit in 24 GB.**

**Workaround: tile the input.** Break one decomposition's
`num_a × num_b` pair grid into tiles that each emit ≤ 10 GB
output. At K=21, `num_a × num_b` can reach 10⁸ × 10⁸ = 10¹⁶;
even 10⁹ pairs is 18 GB output, over-budget. Tile
granularity:

- Tile = `T_a × T_b` pairs, T_a = T_b = 2²⁰ → 10¹² pairs /
  tile = too large. Reduce: T_a = T_b = 2¹⁵ → 10⁹ pairs /
  tile = 18 GB. Over-budget for a 24 GB VRAM + scatter buffer.
- Practical: `T_a × T_b = 5×10⁸` pairs / tile = 9.0 GB output
  (at 18 B/pair). Two scatter buffers of 9.0 GB = 18 GB total
  in VRAM. Leaves 6 GB for witness arenas and overhead. Fits.

With this tile size, one K=19 decomposition (1.17 B pairs) is
~2.3 tiles, roughly 2.5× the old single-launch runtime.
Kernel runtime per tile: ~32 ms (half the non-tiled). Total
kernel time per decomposition: 2.3 × (32 + scatter) ≈ 160 ms,
vs. ~64 ms at K=19 today → 2.5× slowdown for the partitioning
overhead at K=19. At K=21, tile count scales linearly with
pair count, so per-decomposition cost is linear in pair count
(unchanged asymptotically).

---

## 6. Memory budgets

### K=17 (baseline today, in-memory works)

- |R_17| = **9.14×10⁷ forms** (measured 2026-04-22 on RTX 4090;
  prior drafts cited 1.6×10⁸ — retracted, the measured value is
  ~1.75× smaller).
- Current all_fps: 9.14×10⁷ × 16 B = **1.46 GB**. Fits host easily.
- Witnesses: 9.14×10⁷ × 17 B = **1.55 GB** (witness stride = k
  bytes at layer k; unrelated to the 18 B/pair kernel-output
  width). Fits.
- Kernel output: at most 10⁸ pairs / launch × 18 B = 1.8 GB.
  Fits 24 GB VRAM.
- **Conclusion**: partitioning is pure overhead at K=17. No
  benefit, some cost. Full K=17 build completes in 7.73 s
  in-memory (streaming_frontier.md §3.A MEASURED).

### K=19 (MEASURED on 94 GB host under bounded retention)

- **|R_19| = 1,065,066,193** forms (MEASURED 2026-04-27).
- Cumulative `all_fps`: **1,165,245,675** forms = **18.64 GB**
  of u128 fingerprints. Witnesses at stride 19 occupy
  **20.24 GB**. Kernel-output buffer for the largest decomp is
  still 21.1 GB (1.17×10⁹ pairs × 18 B).
- **Historical note**: the original full-retention
  `dump_k19_frontier` attempt on the same 94 GB host **OOMed**
  on 2026-04-22. The bounded-retention rerun on 2026-04-27
  succeeded with **78.4 GB max RSS** and **66.96 s** whole-build
  wall-clock (`streaming_frontier.md` §0 / §3.E).
- With P=256 partitioning: each partition holds ~6×10⁶
  forms × 16 B = 62 MB. 256 partitions × 62 MB = 16 GB
  (total unchanged — partitioning is a reshape, not a
  reduction). But peak host working set drops: only the active
  partition's sort-unique working memory (~3-4 GB including
  merge scratch) is live at a time. This is still attractive
  for K=19 wall-clock and is the clean path toward K=21, but it
  is no longer what makes the *first* K=19 measurement
  achievable on this host.
- Partitioning is therefore **no longer the unblock for K=19
  feasibility**, but it is still the likely win for K=19
  performance and the feasibility path for K=21.

### K=21 (next milestone)

- |R_21| projection: 10¹⁰ forms (UNMEASURED — extrapolated
  from the K=17→K=19 asymmetric-dominance pattern; see §7
  "Sensitivity to |R_23| assumption" for the growth-factor
  caveat).
- all_fps: 10¹⁰ × 16 B = 160 GB. **Exceeds 94 GB host by
  far.** Disk-backing is mandatory.
- Witnesses: 10¹⁰ × 21 B = 210 GB raw, ~65 GB at zstd-3
  inline (witness_arena_streaming.md §7 MEASURED 3.24×).
  Must be disk-backed.
- Kernel output per tile: 5×10⁸ × 18 B = **9.0 GB**. Fits
  24 GB VRAM with room for scatter buffer (also 9.0 GB).
- Per-partition registry: 625 MB fingerprints + 820 MB
  witnesses = 1.4 GB raw per partition (or 625 MB fps + ~250 MB
  witness at zstd-3). Fits host RAM per partition; 256
  partitions × 1.4 GB = 360 GB on disk raw, ~225 GB compressed.

**Host active memory at K=21 (arithmetic).** §5's strict
one-partition-at-a-time discipline admits two granularities
for the scatter-buffer host mirror, and the arithmetic
differs between them. Commit to one:

*Tile-granular (§5 as written).* After each tile's kernel
launch, DtoH-copy the full tile's scatter output (all 256
bins in one mirror) to host, then process partition-at-a-time
inside that host buffer. The host mirror is sized per-tile at
~9.0 GB (one tile scatter buffer at 18 B × 5×10⁸). Per-
partition resident state is layered on top:

| Item | Size | Notes |
| --- | ---: | --- |
| Current partition's prior-layer fps | 625 MB | `all_fps[p]` loaded from disk |
| Current partition's prior-layer witnesses | 820 MB | `arena[p]` loaded from disk |
| Current partition's ingress from this layer's tiles | 625 MB | max case: full new partition of fps |
| Current partition's ingress witnesses | 820 MB | same |
| Merge/sort scratch (rayon parallel) | 2.9 GB | 2× largest sorted run (625 MB fps + 820 MB witness = 1.45 GB) |
| Scatter-buffer host mirror (per-tile) | 9.0 GB | one tile's worth of DtoH, all 256 bins |
| Rust + BSS/heap overhead | ~2 GB | tokio/rayon thread pools (~256 MB), CUDA driver pinned allocator metadata (~1 GB for the 9 GB VRAM buffer's staging descriptors), BSS + static tables (~200 MB), ordinary allocator fragmentation at the 6+ GB working set (~500 MB). Upper bound; a tighter accounting could shave this to ~1 GB. |
| **Total active (tile-granular)** | **~16.8 GB** | |

*Partition-granular (stricter §5).* DtoH each partition's
slice independently as it comes off the scatter kernel; the
p-th slice's mirror is ~35 MB (9.0 GB ÷ 256) and is freed
after it's merged into that partition's ingress. The scatter
buffer's VRAM slices are freed on the same cadence. Per-
partition resident state shrinks:

| Item | Size | Notes |
| --- | ---: | --- |
| Current partition's prior-layer fps | 625 MB | `all_fps[p]` loaded from disk |
| Current partition's prior-layer witnesses | 820 MB | `arena[p]` loaded from disk |
| Current partition's ingress from this layer's tiles | 625 MB | max case: full new partition of fps |
| Current partition's ingress witnesses | 820 MB | same |
| Merge/sort scratch (rayon parallel) | 2.9 GB | 2× largest sorted run (625 MB fps + 820 MB witness = 1.45 GB) |
| Scatter-buffer host mirror (per-partition slice) | 35 MB | one tile × one bin's DtoH |
| Rust + BSS/heap overhead | ~2 GB | tokio/rayon thread pools (~256 MB), CUDA driver pinned allocator metadata (~1 GB for the 9 GB VRAM buffer's staging descriptors), BSS + static tables (~200 MB), ordinary allocator fragmentation at the 6+ GB working set (~500 MB). Upper bound; a tighter accounting could shave this to ~1 GB. |
| **Total active (partition-granular)** | **~7.9 GB** | |

Partition-granular is tighter (7.9 GB vs 16.8 GB active host)
but requires 256 separate DtoH calls per tile vs 1 — which at
K=21 with 20 tiles is 5120 DtoH calls vs 20. Each extra
DtoH adds ~10 µs setup overhead, so 5120 calls × 10 µs ≈
51 ms per layer of extra latency. That's negligible (<0.5%
of K=21 layer time).

**Committed choice: partition-granular streaming.** The host
arithmetic floor is ~7.9 GB active (merge/sort scratch
dominates; each sorted run at K=21 is 625 MB fps + 820 MB
witness = 1.45 GB, and rayon's parallel merge uses ≈ 2× that
as scratch). The 16.8 GB "tile-granular" figure is a
conservative upper bound on top of what the discipline
allows. Both comfortably under 94 GB. All 256 partitions
resident would be 160 GB for fps alone, which is why the
streaming discipline is mandatory regardless of granularity.

- **Disk I/O** (cold-disk `O_DIRECT`, §5 measured):
  **single-threaded-merge bound** lands at ~370 s (merge
  dominates); **rayon-parallel-merge projection (UNMEASURED)**
  lands at **~85-120 s** per layer under zstd-3 inline. Raw
  drive bandwidth is no longer binding; merge-code parallelism
  is — see §5 "Disk budget under ZFS-ARC".

### K=23 (stretch)

- |R_23| projection: 10¹¹ forms, contingent on the layer-21 →
  layer-23 growth factor holding near 10×. (Section 7 details
  the sensitivity of the wall-clock estimate to this
  assumption.)
- all_fps: 10¹¹ × 16 B = 1.6 TB raw (**essentially
  incompressible** under general-purpose compressors —
  witness_arena_streaming.md §7 MEASURED fp zstd-3 =
  1.00-1.05×). Disk-only; even mmap'd partitions spill disk
  cache.
- Witnesses: 10¹¹ × 23 B = 2.3 TB raw. At zstd-3 inline
  (MEASURED 3.24× on the K=17 arena, same ratio observed at
  K=11/13/15/17 with ~1% variance), this becomes
  **~710 GB compressed**.
- Per-partition at P=256: 1.6 TB / 256 ≈ 6.25 GB fingerprints
  + 2.3 TB / 256 ≈ 9 GB witness raw (or ~2.8 GB compressed)
  = **~15 GB/partition raw, ~9 GB/partition with compressed
  witness**. A single partition resident fits 94 GB; 256 ×
  15 = 3.9 TB on disk raw, or **~2.3 TB compressed** (fits
  the 2.6 TB NVMe available with ~13% headroom).
- **Host peak at K=23 (partition-granular streaming).**
  Because one partition alone is 15 GB and the streaming
  discipline keeps the prior-layer partition resident while
  the current-layer partition is being merged, peak active
  host at K=23 is:
  prior-layer-fps 6.25 GB + prior-layer-witness 9 GB +
  current-ingress-fps 6.25 GB + current-ingress-witness 9 GB
  + merge/sort scratch ~30 GB (2× largest sorted run of
  15 GB) + per-partition scatter slice ~35 MB +
  Rust/thread-pool overhead ~2 GB = **~65 GB active**.
  Fits 94 GB host (with only ~29 GB headroom — tighter than
  the K=21 case). This is much larger than the K=21
  partition-granular 7.9 GB figure because each partition is
  10× larger at K=23.
- Disk peak I/O: **3.9 TB total write uncompressed / ~2.3 TB
  compressed** (fp registry is incompressible at ~1.6 TB;
  witness arena compresses 3.24× to ~710 GB; total
  ~2.3 TB). Under cold-disk `O_DIRECT` at 7.6 GB/s write, the
  compressed-inline path projects to **~300 s raw write**
  (merge-path separate); merge-step single-threaded at 2 GB/s
  drives the real wall-clock (see §7). Cumulative at layer
  23: ~17 min disk I/O under single-threaded merge,
  substantially less under rayon-parallel merge (§6.D.1
  follow-up, UNMEASURED).
- Witness compression is **MEASURED** at 3.24× (zstd-3)
  across K=11/13/15/17 in witness_arena_streaming.md §7; the
  ratio is stable within ±1% as |R_k| grows 10× per 2-layer
  step. Extrapolating to K=23 gives ~710 GB witness on disk
  (from 2.3 TB raw).
- Fingerprint-registry compression is owned by this doc's
  experiment E3 (Section 10). For a sorted integer sequence
  of N entries drawn from universe U, Elias-Fano asymptotes
  to `log₂(U/N) + 2` bits/entry. At K=23 with |R_23| ≈ 10¹¹
  (UNMEASURED projection) the per-regime numbers are:
  - **u128 K=23 registry** (N=10¹¹, U=2¹²⁸):
    log₂(2¹²⁸/10¹¹) + 2 ≈ 93.5 bits/entry vs 128 stored =
    **~1.37× compression** → 1.6 TB → ~1.17 TB (saves
    ~430 GB). UNMEASURED. General-purpose compressors
    (LZ4/zstd/gzip) reach 1.00-1.05× on u128 fp streams at
    K=11/13/15 — MEASURED, witness_arena_streaming.md §7;
    EF is the only path to meaningful fp compression.
  - **u64 K=23 registry (Scheme A, raw 800 GB)**
    (N=10¹¹, U=2⁶⁴): log₂(2⁶⁴/10¹¹) + 2 ≈ 29.5 bits/entry
    vs 64 stored = **~2.17× compression** → 800 GB →
    ~370 GB (saves ~430 GB). UNMEASURED.
  Under u128 the compression is modest at K=23; under
  Scheme A it is substantial. Flag this dependency when
  choosing between Scheme A and the u128 design.

### Summary table

| K | |R_k| | FP bytes | Wit bytes raw / zstd-3 | VRAM peak | Host peak | Disk (uncompressed / compressed) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 17 | 9.14×10⁷ (MEASURED) | 1.46 GB | 1.55 GB / 480 MB | 1.8 GB | 6 GB (in-memory OK) | — |
| 19 | 10⁹ (UNMEASURED) | 16 GB | 19 GB / ~5.9 GB | 21 GB (must tile) | 40-60 GB projected; MEASURED OOM at ≥94 GB on in-memory driver → partitioning mandatory (~4 GB active partition-granular) | 0 in-memory OOMed; ~35 GB / ~22 GB partitioned |
| 21 | 10¹⁰ (UNMEASURED) | 160 GB | 210 GB / ~65 GB | 18 GB (tiled: 9 GB kernel out + 9 GB scatter bins) | ~7.9 GB active (partition-granular) | 370 GB / ~225 GB |
| 23 | 10¹¹ (UNMEASURED) | 1.6 TB | 2.3 TB / ~710 GB | 18 GB (tiled) | ~65 GB active (partition-granular; per-partition 10× K=21) | 3.9 TB / ~2.3 TB |

Compressed columns reflect witness_arena_streaming.md §7
MEASURED 3.24× zstd-3 on the K=17 arena (stable within ±1%
at K=11/13/15/17) applied to the witness column; fp columns
are unchanged because u128 fp streams are measured
incompressible at zstd-3 (1.00-1.05×). K=17 in-memory is
MEASURED as working (7.73 s full build). K=19 in-memory is
MEASURED as OOM on 94 GB; partitioning is the mandatory
alternative. K=21 and K=23 rows are projections from the
K=17→K=19 pattern; |R_21|/|R_23| pin-down is the **K=21
pilot checkpoint** in §10 (E4 measures per-partition sort
wall time at K=13/15/17 and does NOT pin |R_k| at K=21 or
K=23).

**Conclusion: the scheme works up to K=23 on a single 24 GB
GPU + 94 GB host + 2.6 TB NVMe (with zstd-3 witness
compression bringing K=23 disk footprint to ~2.3 TB,
comfortably within the 2.6 TB available).** K=25 would need
~23 TB disk (uncompressed) or ~14 TB compressed and weeks of
runtime; out of scope for this design.

---

## 7. Wall-clock estimates

Known costs from `launch_frontier.rs` module doc:

| Kernel | K=17 | K=19 (measured or derived) |
| --- | --- | --- |
| frontier_join_kernel (per launch) | 64 ms | 640 ms (linear in pairs) |
| Host dedup (sort + unique) | 11% of total | scales as N log N |
| all_fps merge | ~200 ms at 16 GB | ~1 s at K=19 |

### Pair-count scaling is asymmetric, not quadratic

The pair count at layer k is

```
pairs(k) = sum over (k_a, k_b) with k_a + k_b = k-1
           of |R_{k_a}| × |R_{k_b}|
```

An earlier version of this doc claimed the sum is
"quadratic in |R|" and projected K=19→K=21 growth at ~100×.
That is **wrong**. Empirically |R_1| = 4 is tiny and
|R_{k-2}| dominates; the sum is therefore dominated by the
*bidirectional pair* `|R_1| × |R_{k-2}| × 2` (the `(1, k-2)`
and `(k-2, 1)` decomps mirror each other), not by the
balanced term.

**Pair-count vocabulary.** Throughout this subsection, two
quantities need to be kept distinct:

- A *single decomp* is one direction of the `(k_a, k_b)`
  ordered pair; its pair count is `|R_{k_a}| × |R_{k_b}|`
  without a factor of 2.
- A *bidirectional pair* (at asymmetric `k_a ≠ k_b`) combines
  `(k_a, k_b)` and `(k_b, k_a)`; its pair count is
  `|R_{k_a}| × |R_{k_b}| × 2`.

The `launch_frontier.rs` module doc identifies K=19's
~1.17×10⁹ pairs as the **largest single decomp**. Cross-
checking against MEASURED |R_17| = 9.14×10⁷: a naive
`|R_1| × |R_17|` single decomp is 4 × 9.14×10⁷ = 3.66×10⁸;
the bidirectional pair `(1,17) + (17,1)` without filter
headroom is `2 × |R_1| × |R_17| ≈ 7.3×10⁸`. The module-doc
~1.17×10⁹ number includes filter headroom (unfiltered pair
counts before `valid` gating) — see streaming_frontier.md
§3.A for the reconciliation. Subsequent derivations in this
doc use the bidirectional form for layer-total projections
but call out the single-decomp form explicitly where
per-launch kernel budgets matter.

Under asymmetric dominance with |R_k| growing ~10× per
2-layer step (odd k → k+2):

- K=17 → K=19: largest single decomp grows by
  `|R_17|/|R_15| ≈ 10×`; total layer pair-count grows
  similarly. Measured/implied: 10× per 2-layer step
  (odd k → k+2) in the bidirectional `(1, k-2) + (k-2, 1)`
  pair. Layer-total K=19 pair count is UNMEASURED;
  projection range is 3×10⁹ to 6×10⁹.
- **K=19 → K=21: ~10× growth**, not 100×. Largest single
  decomp at K=21 is `|R_1| × |R_19| ≈ 4 × 10⁹ ≈ 4×10⁹`;
  the bidirectional pair `(1,19) + (19,1)` is ~8×10⁹; total
  layer pairs ~10¹⁰ (UNMEASURED projection) after summing
  the smaller balanced and near-balanced terms.
- **K=21 → K=23: ~10× growth**, giving total ~10¹¹ pairs at
  K=23 (UNMEASURED projection; again dominated by the
  bidirectional pair `(1, 21) + (21, 1) ≈ 8×10¹⁰`, with the
  largest single decomp at ~4×10¹⁰).

(If the balanced term `|R_{k/2}|²` were dominant, pair count
*would* grow quadratically with |R|, giving ~100× per 2-layer
step (odd k → k+2). The empirical module-doc observation
that K=19's largest decomp is the 1.17×10⁹ `(1, 17)` single
decomp (or equivalently the `(1,17)+(17,1)` bidirectional
pair at the same order of magnitude) confirms asymmetric
dominance at the scales we care about.)

Propagating the correct scaling through kernel cost:

- Kernel runtime per pair is constant (the canonical form hash
  doesn't grow with k in work-per-node terms). So wall-clock
  for the frontier kernel scales as pair count. Empirical rate
  at K=19: 640 ms / 1.17×10⁹ pairs = **0.547 ns/pair**
  (≈ 547 ps/pair). All projections below use **0.547 ns/pair**.
- K=19 largest decomp: 1.17×10⁹ pairs × 0.547 ns/pair = 640 ms
  (round-trip check on the rate). Layer-total pair count at
  K=19 is **UNMEASURED**; two projection routes disagree
  (see F13 note at end of this subsection). Using the range
  **3–6×10⁹ pairs** at K=19 layer-total, the layer kernel
  time spans **1.6 s – 3.3 s**.
- **K=21 kernel (projected, UNMEASURED): 10¹⁰ pairs × 0.547
  ns/pair ≈ 5.5 s**; widening to reflect pair-count
  uncertainty (10¹⁰ point estimate, pair count itself
  UNMEASURED), kernel wall-clock is **5-17 s**. At 5×10⁸
  pairs/tile that's 20 tiles × ~25 ms startup = 0.5 s
  overhead → total kernel+scatter **5-17 s** over the whole
  uncertainty range.
- **K=23 kernel (projected, UNMEASURED): 10¹¹ pairs × 0.547
  ns/pair ≈ 55 s**. At 5×10⁸ pairs/tile that's 200 tiles
  × 25 ms ≈ 5 s overhead → total kernel+scatter ~60 s.

**Cross-doc note on K=19 layer-total pair count.** This doc
earlier asserted layer-total K=19 ≈ 3×10⁹ pairs (derived from
the 1.17×10⁹ largest-decomp count under asymmetric dominance).
`streaming_frontier.md` §3.A reports K=19 aggregate output
~100 GB, which at 18 B/pair implies ~5.6×10⁹ pairs. The
discrepancy comes from different scaling assumptions for the
smaller (balanced and near-balanced) decomps' contribution.
**Neither figure is a measurement; layer-total K=19 pair
count is UNMEASURED.** The range 3–6×10⁹ covers the two
projection routes. **The K=21 pilot checkpoint (§10) is
the measurement that pins this** — E6 is a separate rule-
out experiment (Candidate A vs streaming_frontier.md's
Candidate E at K=17) that does NOT measure K=19 layer-total
pair count. Treat all K=19/21/23 layer-total numbers in
this doc as a range until the pilot runs.

### Per-layer wall time at K=21

Scatter kernel projection at K=21 (under projected ~10¹⁰
layer pair-count — see layer-total range caveat above):

- 10¹⁰ pairs × 18 B output = 180 GB VRAM bandwidth across
  all tiles. VRAM bandwidth on Ada is ~1008 GB/s → ~0.18 s
  raw scatter.
- Tile count = 10¹⁰ / (5×10⁸ per tile) = 20 tiles × ~50 ms
  kernel + scatter / tile ≈ 1 s. Total kernel+scatter ≈
  **5–17 s** at K=21 (range reflects pair-count uncertainty
  from §7 "Cross-doc note on K=19 layer-total pair count";
  pair count itself UNMEASURED).

Per-partition sort after scatter at K=21 (the pair-count
correction does not change |R_21|: sort counts are per
distinct form after dedup, not per pair):

- 256 partitions × ~3.9×10⁷ keys/partition.
- CUB 128-bit sort ≈ 25 ms/partition → 6.4 s total if done on
  GPU sequentially.

Host-side per-partition dedup at K=21:

- 256 × sort-unique on 625 MB each is DRAM-bandwidth-limited,
  not core-limited. Total fingerprint data per layer at K=21
  ≈ 160 GB. **MEASURED rayon `par_sort_unstable` on 625 MB
  u128 = 4.42 GB/s** (streaming_frontier.md §6.C, i9-13900K
  / 32 threads / DDR5, median of 5 runs). u128 comparator
  penalty vs u64 = 0.93× (essentially zero — u64 is
  marginally slower per byte because it processes 2× the
  entries). 256 serial partitions × 0.148 s per partition =
  **~36 s serialized host sort** (streaming_frontier.md §6.C
  has the full derivation: parallelism across partitions is
  throttled by DRAM bandwidth once any one rayon sort
  saturates the memory subsystem, so serial-across-
  partitions is the relevant model). This measurement
  **supersedes** the earlier 30-55 s range from a
  `×8 multi-pass-merge / 25-50 GB/s bandwidth` model;
  `par_sort_unstable` is a pattern-defeating quicksort, not
  the 8-pass merge-sort the earlier form assumed, and the
  measured throughput lands at the lower end of the prior
  range.
- Merge with historical `all_fps[p]` (same size): O(n)
  streaming merge at DRAM bandwidth → similar order-of-
  magnitude contribution (already amortized inside the sort's
  working-set pass).

Disk I/O at K=21 (see §5): the measurement picture on the
target ZFS+NVMe host is **cold-disk `O_DIRECT` sustains
7.5–8 GB/s; single-threaded merge at ~2 GB/s is the real
bottleneck**. Under rayon-parallel merge
(see `streaming_frontier.md` §6.D.1 for the **32.13 GB/s**
measured CPU merge and the updated disk-bound interpretation),
the old **~85-120 s** disk+merge band here is now best read as
a conservative historical placeholder. Under single-threaded
merge (MEASURED baseline) the merge phase alone still balloons
to ~370 s, dominating everything else.

**Per-layer wall time at K=21 (projected, UNMEASURED
aggregate)**:

| Phase | Time |
| --- | --- |
| Frontier + scatter kernel | 5-17 s (range: pair-count uncertainty) |
| Per-partition host sort (MEASURED 4.42 GB/s × 160 GB) | ~36 s |
| Disk write + prior-layer merge read (cold-disk `O_DIRECT`) | **Historical conservative band: ~85-120 s** under the old merge-only projection; see `streaming_frontier.md` §3.E for the updated post-§6.D.1 interpretation |
| **Total under rayon-parallel merge path** | **Historical conservative band: ~125-175 s per layer, K=21** on single NVMe; the §6.D.1 follow-up removed merge CPU as the main uncertainty, so this table should now be read together with `streaming_frontier.md` §3.E |

The earlier "65 s kernel / 150 s total" figure used the wrong
100× pair-count scaling; correcting to ~10× (asymmetric
dominance) cuts kernel time by ~10× and shifts the layer
budget off kernel compute. The current bottleneck is
**single-threaded merge code**, not disk bandwidth. After the
§6.D.1 follow-up, the merge CPU itself is no longer the blocker;
the remaining limiter is the disk-backed spill/update cycle.
`streaming_frontier.md` §3.E/§4 commits to the same
updated interpretation under analogous remediation assumptions.

**Cumulative frontier build up to K=21** is still dominated by the
K=21 layer itself. Use `streaming_frontier.md` §3.E for the
current storage/merge interpretation after §6.D.1; the older
~125-175 s band here is conservative and predates that follow-up.
All previous layers combine to <10 s (K=17 is 7.73 s MEASURED).

### Per-layer wall time at K=23 (corrected)

With the corrected ~10× pair-count scaling K=21→K=23 (per the
asymmetric-dominance argument above; total K=23 pairs ~10¹¹):

| Phase | Derivation | Time |
| --- | --- | ---: |
| Frontier + scatter kernel | 10¹¹ pairs × 0.547 ns/pair + 200 tiles × 25 ms | ~60 s |
| Host sort + dedup (MEASURED 4.42 GB/s × 1.6 TB aggregate, serial-across-partitions) | 1.6 TB / 4.42 GB/s | ~360 s |
| Disk write (1.6 TB fp registry + 2.3 TB witnesses raw, or 1.6 TB + ~710 GB = ~2.3 TB compressed at zstd-3) | ~2.3 TB / 7.6 GB/s (cold-disk `O_DIRECT`) | ~300 s write raw-bandwidth-bound |
| Merge write dominated path | Historical conservative row based on the old 10-15 GB/s merge-only projection; recompute from the post-§6.D.1 disk-bound model before using K=23 wall-clock numbers for decisions | ~2300 s single-threaded measured |
| Disk read (kernel-input `R_{k_a}`, `R_{k_b}` across all K=23 decomps — ~370 GB R_21 plus <20 GB of smaller R_k) | ~390 GB / 7.7 GB/s | ~51 s |
| **Total per-layer at K=23** | | **Historical conservative band: ~1070-1230 s ≈ 18-20 min under the old rayon-merge projection; ~2770 s ≈ 46 min under single-threaded merge MEASURED baseline** |

Note: the table **does not include** the GPU-sort
alternative path (6.4 s × 10 ≈ 64 s). Per §9 "Host sort:
simpler code path", the design commits to host-side rayon
sort; listing GPU sort as a table row would double-book the
sort phase against the host-sort row. If E5 or the pilot
shows host sort is infeasible and GPU sort becomes the
primary path, swap — do not add.

The earlier draft had two compounding errors:

1. **Pair-count scaling.** It used 100× per 2-layer step
   (odd k → k+2), giving 6500 s kernel time. Asymmetric
   dominance yields ~10× per 2-layer step (odd k → k+2),
   so kernel time is ~60 s (not ~108 min). Section
   "Pair-count scaling is asymmetric" has the full argument.
2. **Disk-write budget.** It counted only the 2.3 TB witness
   write (~460 s at a then-assumed 5 GB/s), omitting the
   1.6 TB fingerprint-registry write. True per-layer disk
   write is 2.3 + 1.6 = 3.9 TB raw or ~2.3 TB compressed
   (zstd-3 witness arena at MEASURED 3.24× → ~710 GB
   witness; u128 fps incompressible) → ~190 s warm-cache
   raw-bandwidth-bound (but merge is the real binding
   constraint).

Net effect: the old K=23 **~18-20 min** band should now be read
as a conservative historical projection rather than a load-bearing
merge estimate. The measured single-threaded merge upper bound
remains ~46 min. Follow-up optimization should target (a) the
storage/spill path that preserves the measured chunk-parallel
merge, (b) witness compression
(owned by `witness_arena_streaming.md` §7, MEASURED 3.24×
at zstd-3 reduces K=23 disk from 3.9 TB to 2.3 TB), (c)
fp-registry layout (this doc's E3 in Section 10 —
Elias-Fano on sorted u64/u128 partitions) before investing
in kernel throughput.

**Cumulative frontier build up to K=23** is still dominated by
the K=23 layer itself. The old ~19-22 min aggregate band should
be read as conservative historical planning data until the
post-§6.D.1 disk-bound cycle is propagated through this section.

Sensitivity is concentrated in |R_23| (Section 7
"Sensitivity to |R_23| assumption" below), in the
asymmetric-vs-balanced-dominance assumption itself (the K=21
pilot checkpoint in Section 10 is the first measurement that
pins the per-decomp pair breakdown at K=21+), and in the
single-drive spill/update cycle once the measured §6.D.1
chunk-parallel merge is wired into the real path.

### Sensitivity to |R_23| assumption

The K=23 estimate assumes |R_23| ≈ 10 × |R_21| AND assumes
the asymmetric-decomp-dominance pattern continues (largest
bidirectional pair is `|R_1| × |R_{k-2}| × 2`; largest single
decomp is `|R_1| × |R_{k-2}|`). Both can fail:

- **Saturation (smaller |R_23|).** If distinct-form growth
  plateaus at K=21, |R_23|/|R_21| could drop to 3×. Under
  still-asymmetric dominance that's ~30 s kernel (vs ~60 s),
  and disk write drops proportionally.
- **Balanced-dominance crossover (larger pair count).** If
  the balanced `|R_{k/2}|²` term catches up with the
  asymmetric term, pair count would jump back to the quadratic
  regime. The balanced term at K=23 is |R_{11}|² (specific
  |R_{11}| is UNMEASURED in this document and not cited
  here); under the 10×-per-2-layer growth extrapolation, this
  balanced term remains smaller than the asymmetric
  bidirectional pair `|R_1| × |R_21| × 2 ≈ 8×10¹⁰` at K=23
  (single-decomp form: `|R_1| × |R_21| ≈ 4×10¹⁰`), so
  asymmetric still wins. Crossover is plausible further out
  (K≥25) when |R_{k/2}| grows enough. No E1-E6 experiment
  directly tests the decomp-term balance at K=21+ — the
  K=21 pilot checkpoint is the first measurement that pins
  the per-decomp pair breakdown (E6 measures a K=17 rule-
  out between Candidate A and Candidate-Ext, which is
  orthogonal to the balance question).

A pilot run at K=21 pins |R_21| precisely and lets us
re-derive K=23 exactly; this is the **pilot K=21 checkpoint**
in Section 10 (NOT experiment E4 — E4 is post-hoc per-
partition sort wall time at K=13/15/17, which does not pin
|R_21|). The earlier draft conflated the two; only the pilot
measures layer-magnitude growth.

---

## 8. Integration sketch against `launch_frontier.rs`

### New types

```rust
// Fixed P=256 for initial landing; adaptive later.
pub const FRONTIER_PARTITION_BITS: u32 = 8;
pub const FRONTIER_NUM_PARTITIONS: usize = 1 << FRONTIER_PARTITION_BITS;

#[inline]
pub fn partition_of(fp: u128) -> usize {
    ((fp >> (128 - FRONTIER_PARTITION_BITS)) & 0xff) as usize
}
```

### `FrontierIndex` changes

```rust
pub struct FrontierIndex {
    // Was: pub all_fps: Vec<u128>,
    // Now: per-partition sorted registries, optionally disk-backed.
    pub all_fps: PartitionedRegistry,
    pub levels: std::collections::HashMap<u32, FrontierLevel>,
    // merge_scratch retired; per-partition merge uses local temp.
}

pub struct PartitionedRegistry {
    /// In-memory state per partition. `None` means "on disk only".
    pub in_core: [Option<Vec<u128>>; FRONTIER_NUM_PARTITIONS],
    /// Base directory for disk-backed partitions.
    pub scratch_dir: Option<PathBuf>,
    /// Metadata: per-partition current on-disk length (entries).
    pub disk_lens: [usize; FRONTIER_NUM_PARTITIONS],
}

impl PartitionedRegistry {
    pub fn contains(&mut self, fp: u128) -> Result<bool, std::io::Error> {
        let p = partition_of(fp);
        self.ensure_in_core(p)?;
        Ok(self.in_core[p].as_ref().unwrap().binary_search(&fp).is_ok())
    }

    pub fn absorb_sorted(&mut self, p: usize, new: &[u128])
        -> Result<(), std::io::Error> { /* sorted merge */ }

    pub fn flush_to_disk(&mut self, p: usize) -> Result<(), std::io::Error> {
        /* write in_core[p] to scratch_dir/P_{p:02x}.fp, drop in_core[p] */
    }

    pub fn ensure_in_core(&mut self, p: usize) -> Result<(), std::io::Error> {
        /* load from disk if dropped */
    }
}
```

### `FrontierLevel` changes

```rust
pub struct FrontierLevel {
    pub stride: u32,
    // Was: pub arena: Vec<u8>, pub fps: Vec<u128>,
    // Now: per-partition witness-fingerprint pairs, optionally
    // disk-backed.
    pub partitions: [Option<FrontierLevelPartition>; FRONTIER_NUM_PARTITIONS],
    pub disk_manifest: Option<PathBuf>,
}

pub struct FrontierLevelPartition {
    pub fps: Vec<u128>,         // sorted
    pub arena: Vec<u8>,          // parallel to fps, stride = level's k
}
```

### `JoinOutputs` additions

Currently holds three flat buffers. Add per-partition scatter
buffers:

```rust
pub struct JoinOutputs {
    // Existing tile-output buffers.
    fp_lo: Option<CudaSlice<u64>>,
    fp_hi: Option<CudaSlice<u64>>,
    valid: Option<CudaSlice<u8>>,
    capacity: usize,
    // New: per-partition scatter arenas.
    bin_fp_lo: Option<CudaSlice<u64>>,      // flattened; bin p starts at p*bin_capacity
    bin_fp_hi: Option<CudaSlice<u64>>,
    bin_counts: Option<CudaSlice<u32>>,     // length FRONTIER_NUM_PARTITIONS
    bin_capacity: usize,
}
```

### `run_frontier_search_with` flow change

Inner loop at each layer k:

```rust
for (k_a, k_b) in decomps {
    for tile in tile_grid(num_a, num_b, tile_size) {
        // Existing: launch frontier kernel on one tile.
        launch_frontier_join_tile(..., tile)?;
        // New: scatter to per-partition bins.
        launch_scatter_by_partition(&mut outputs)?;
        // Existing, but now per-partition: copy one bin at a time
        // to host, dedup, write back.
        for p in 0..FRONTIER_NUM_PARTITIONS {
            let bin_len = outputs.bin_counts_host[p];
            let (fp_lo_bin, fp_hi_bin) = copy_bin_to_host(p, bin_len);
            // Phase-1 dedup against historical registry:
            let news = phase1_filter_parallel(
                p, &fp_lo_bin, &fp_hi_bin, &mut index.all_fps
            );
            // Accumulate into this layer's layer-local partition
            // ingress (still unsorted across launches).
            layer_ingress[p].extend(news);
        }
    }
}
// Layer-end: per-partition sort-unique.
for p in 0..FRONTIER_NUM_PARTITIONS {
    let mut merged = std::mem::take(&mut layer_ingress[p]);
    merged.par_sort_by_key(|(fp, _, _)| *fp);
    let unique = dedup_sorted(merged);
    // Build per-partition witness arena (parallel).
    let (fps_sorted, arena) = build_partition_arena(unique, &sources);
    // Merge into persistent all_fps[p].
    index.all_fps.absorb_sorted(p, &fps_sorted)?;
    // Store per-partition layer level.
    level.partitions[p] = Some(FrontierLevelPartition { fps: fps_sorted, arena });
    // Evict this partition to disk before moving to p+1 (strict streaming).
    level.flush_partition_to_disk(p)?;
    index.all_fps.flush_to_disk(p)?;
}
```

### Target-witness reconstruction

The target-fingerprint lookup currently searches `unique.iter()`
for a specific fp. Under partitioning, look up the target's
partition first:

```rust
if let Some(target_fp) = target_fingerprint {
    let p = partition_of(target_fp);
    if let Some(Some(level_p)) = level.partitions.get(p).map(|o| o.as_ref()) {
        if let Ok(idx) = level_p.fps.binary_search(&target_fp) {
            target_k = Some(k);
            target_witness = Some(level_p.witness(idx).to_vec());
        }
    }
}
```

No new work, just a partition-id-aware probe.

### Equiv-audit compatibility

`equiv_audit.rs::audit_all_layers` iterates `index.levels` and
walks per-layer witness arenas. Under partitioning it needs
to re-concatenate partitions into a flat view, or the audit
needs to be partition-aware. The former is simpler and
preserves the API; audit size is bounded by `max_forms`
(default 10,000) so concatenation is trivial. If audit is
run on a large layer (e.g., K=17 with audit uncapped), it
becomes a streaming walk over partitions — load partition p,
audit its contents, evict, next partition. The audit's
egglog saturation is already per-form, so partition
boundaries don't interact with the audit semantics.

---

## 9. Recommended approach

**Land a fixed-P=256 radix-partitioned `FrontierIndex` with
a scatter kernel (primitive to be decided by E2:
CUB-histogram+scan or warp-aggregated atomics) and disk
backing, enabled at K ≥ 19 (mandatory — the in-memory driver
OOMs at K=19 on 94 GB, MEASURED).** Under the measured
FNV-128 top-bit uniformity (E1 PASS, §10), the XOR-fold /
Fibonacci / xxh3-128 / sampled-quantile hash-remediation
ladder is documented as backup only; no fallback hash is on
the implementation critical path.

Components, in implementation order:

1. `kernel_scatter_ep.cu` — single CUDA kernel that reads
   `(fp_lo, fp_hi, valid, form_class)` (18 B/pair) and scatters
   to 256 per-partition bins. Primitive choice is E2-driven: either (a) warp-
   aggregated atomics (`__match_any_sync` + `__popc` + one
   atomic per (warp, partition-id)) or (b) CUB
   `DeviceHistogram` + exclusive-scan + scatter. Under
   E1-MEASURED uniform FNV-128 distribution (§10, ratio
   1.012 at 91M samples), option (b) is preferred for
   simpler code; option (a) wins only if E2 uncovers skew
   not visible at K=17 scale.
2. `PartitionedRegistry` type replacing `Vec<u128> all_fps`.
   In-memory first (one `Vec<u128>` per partition in a fixed
   256-element array); disk backing lands in step 5.
3. Tile-the-inputs logic in `launch_frontier_join`: cap each
   launch's pair count to `TILE_PAIRS = 5×10⁸`. At K ≤ 19 this
   is a no-op (single tile); at K=21 it's **20 tiles**
   (10¹⁰ / 5×10⁸). For perspective: K=19 is ~2 tiles, K=23
   would be ~200 tiles.
4. `FrontierLevel` splits into 256 partitions; target-lookup
   and equiv-audit adapt as above.
5. Disk backing for `PartitionedRegistry`: write/read routines,
   strict one-partition-at-a-time streaming discipline (per
   Section 5), and recovery routines on restart.

### Why not the alternatives

**Alternative A: Keep `all_fps: Vec<u128>` flat; grow host RAM.**
Requires > 370 GB host for K=21 (the in-memory peak including
witnesses). Possible on server-class hardware but not on the
94 GB target workstation, and the measured K=19 OOM on
94 GB already rules this out at the next layer up — in-
memory is infeasible from K=19 onward on this host, full
stop. Doesn't solve K=23 under any memory budget.

**Alternative B: Per-kernel-launch streaming dedup against
the running registry.** Each kernel-launch batch scans the
current `all_fps` as candidates arrive, dedups, then appends
any novel entries atomically to `all_fps` before the next
launch begins. Correctness is preserved: as long as every
candidate checks `all_fps` *including* the results from every
prior launch at this layer, no form is ever re-emitted at the
same k — which is exactly the invariant the current code
maintains. The real reason this loses isn't correctness — it's
**probe amplification at disk-backed scale.** At K=21,
`all_fps` lives on disk (160 GB + 210 GB witnesses = 370 GB
per layer > 94 GB host). K=21 has **10 decompositions** (per
the `layer_decomps` enumeration in `launch_frontier.rs`:
`a ∈ {1,3,5,7,9}` contributes `(a, 20-a)` and its mirror
`(20-a, a)` when `a ≠ 20-a`; at K=21 none is balanced, so
all 10 are distinct mirror pairs), not the ~96 the earlier
draft claimed.

At K=21 with layer-total ~10¹⁰ pairs and TILE_PAIRS = 5×10⁸,
the tile count is **20 tiles total across all decomps**:
10¹⁰ layer-total pairs / 5×10⁸ pairs-per-tile = 20. The 20
tiles cover all 10 decomps collectively (the earlier draft
incorrectly multiplied 20 tiles × 10 decomps, double-
counting). The earlier "200 tiles" figure applied to K=23;
at K=21 the correct tile count is 20.

A naive full-scan per tile gives
`20 tiles × 370 GB = 7.4 TB` of disk I/O at ~12 GB/s warm
ZFS-ARC (§6.D MEASURED) = **~600 s ≈ 10 min per layer** —
still disqualifying (target is ~105-150 s single NVMe under
rayon-parallel merge projection from §7). The excess over
target depends on the access model; under full-scan the
excess is ~4-6×, and even under the hottest-cache "all
probes in page cache" access model, the excess is still
~1.5-2× (see below).

A smarter streaming-dedup would **not** full-scan per tile;
it would issue **range probes** into the sorted registry (the
registry is a sorted `Vec<u128>` keyed on the fingerprint, so
each probe is an O(log N) seek into the sparse index + a
bounded-range read). Even then the attack is fatal:

- Per-layer candidate count is ~10¹⁰ fingerprints (one per
  emitted pair after `valid_out` filtering; layer total).
  Equivalent to 5×10⁸ candidates/tile × 20 tiles; 20 tiles
  covers all decomps, do not multiply by decomp count.
- Each probe does a sparse-index binary search in memory
  (~10 ns) plus one NVMe seek (~25 µs at QD32 random read)
  plus a short sequential read of the containing block
  (~500 µs for a 1 MB block).
- Amortizing the block-read across ~50 probes per block
  reduces per-probe cost to ~35 ns sparse-index + 500 µs/50 =
  10 µs effective per probe under batch-by-block.
- At 10¹⁰ probes × 10 µs per probe = **10¹¹ µs = 10⁵ s ≈
  28 hr per layer** (earlier drafts reported 11.5 days, which
  double-counted the decomps factor).
- Under the more optimistic ~25 ns/probe (all probes hit page
  cache, no NVMe round-trip): 10¹⁰ × 25 × 10⁻⁹ = **~250 s
  per layer** (earlier drafts reported 2500 s, which also
  double-counted decomps). 250 s is ~1.7-2.4× the 105-150 s
  K=21 radix-partition target — still disqualifying given
  that the alternative hits the target, but the magnitude
  of the gap is substantially smaller than previously
  advertised.

Partitioning sidesteps both amplifications: each launch's
candidates go directly to their destination partition, and
dedup against the registry is a single final pass per
partition (sequential read + sequential merge). Rejected:
probe amplification against an out-of-core registry is
inherent to the streaming-dedup pattern, regardless of
full-scan vs range-probe implementation.

**Alternative C: Bloom filter + exact registry only on Bloom
hits.** Uses ~12 bits/fp for 1% FPR = 15 GB at K=21 — roughly
the same memory pressure, plus the complexity of Bloom
contention. Doesn't help.

**Alternative D: CUB full `DeviceRadixSort` on the output.**
Already discussed in Section 4. 16× wasted work, and the sort
temp buffer is 2× the input size, so the sort itself OOMs the
GPU at K=19+. Rejected.

**Alternative E: Approximate hash probabilistic counting only
(no witness retention).** Turns frontier into a pilot. Loses
witness bytecodes, so target reconstruction is impossible.
Rejected: loses the primary purpose of `frontier`.

**Alternative F: Adaptive R (Section 3).** Reasonable but adds
complexity. Deferred; fixed R=8 is the cheap first landing.

### Complexity tax summary

- New CUDA TU: `kernel_scatter_ep.cu` (~100 lines including
  warp-aggregation preamble).
- New launcher module: `launch_scatter.rs` or fold into
  `launch_frontier.rs` (~150 lines).
- `PartitionedRegistry` type: ~300 lines.
- `FrontierLevel` refactor: **~450+ lines** (revised). The
  earlier "~100 lines" estimate undercounted. The
  `FrontierLevel.arena` / `FrontierLevel.fps` flat layout
  is read directly by multiple consumers, each of which
  needs partition-aware rewrites:
  - The seed-path fp lookup in `launch_frontier.rs` —
    needs partition-local `binary_search`.
  - The target-witness reconstruction in `launch_frontier.rs`
    — `unique.iter()` scan replaced by partition-local probe.
  - The flat iteration over `level.arena` in
    `equiv_audit.rs::audit_all_layers` — must concatenate
    partitions or iterate them in order.
  - The `equiv-audit` CLI arena-slicing read in
    `crates/search/src/main.rs` — slices
    `level.arena[idx × stride..]` directly while rendering
    missed-merge classes; must translate `idx` through the
    partition mapping before indexing.
  - `pack_filtered_level` + `pack_filtered_level_fused`
    (parallel `par_chunks_mut` walks that assume a single
    contiguous `Vec<u8>` arena) — must become per-partition
    fills.
  - `tests/frontier_filter_invariance.rs` (assumes flat
    arena layout; needs a partition-concatenating view).
  - If Scheme A lands, `all_fps_witness` locator widens
    from `(u32 layer_k, u32 row_offset)` (8 B) to
    `(u8 partition, u32 layer_k, u32 row_offset)` (9+ B
    packed, or ~12 B aligned).
- `run_frontier_search_with` rewrite: ~200 lines changed.
- Disk backing (phase 2): ~300 additional lines.
- Tests: reuse existing fingerprint-crosscheck + add
  partition-invariant test (all fps in `all_fps[p]` have
  `partition_of(fp) == p`).
- **Hash-remediation fallbacks (XOR-fold / Fibonacci /
  xxh3-128 / sampled-quantile) are NOT on the critical
  path**: E1 MEASURED (§10) as PASS. The ~200-300 LOC of
  scaffolding for swappable hash functions, cross-check
  fixtures against alternate primes, and runtime-computed
  quantile split-points is retained as a "contingency if E1
  regresses under a future workload" deliverable (§10
  "Remediation ladder") but not counted below.

Total impact: **~900-1050 lines new + ~450 changed.**
(~250 LOC scope reduction from dropping the hash-fallback
scaffolding from the initial landing.) Larger than the
width-doubling change the module already absorbed, and
justifies pre-implementation review of the consumer-
touching parts of the refactor before committing
engineering time.

### Host sort: simpler code path, measured roughly competitive

At K=21, per-partition sort is 6.4 s on GPU (256 partitions
× ~25 ms CUB sort; the per-partition bin fits comfortably
in HBM, so GPU sort runs at near-peak memory bandwidth).
Host sort is **~36 s** MEASURED: rayon `par_sort_unstable`
sustains 4.42 GB/s on a 625 MB u128 buffer on i9-13900K /
32 threads / DDR5 (streaming_frontier.md §6.C), giving
160 GB / 4.42 GB/s ≈ 36 s when serialized across 256
partitions. This supersedes the earlier
"×8 passes / 25-50 GB/s → 30-55 s" model; the actual
`par_sort_unstable` is a pattern-defeating quicksort with
much better cache behavior than the 8-pass merge-sort the
earlier model assumed, and the measured rate lands at the
lower end of the prior projected range.

**Therefore host sort loses the wall-clock race by ~5× at
K=21** (6.4 s GPU vs ~36 s host). The gap is smaller than
the earlier 5-10× claim (because the measured host rate is
better than the prior projection) but still real. The
earlier "~1.4 s raw-gap" argument was wrong: it assumed
rayon scales linearly on a 160 GB working set, which it
doesn't.

The **primary** argument for choosing host sort despite
this must therefore be code-path complexity, not wall-clock
parallelism:

- **Simpler integration**: no CUB `DeviceRadixSort` wrapper,
  no per-partition GPU sort temp-buffer management, no
  extra VRAM reservation. The host path is a rayon
  `par_sort_unstable` per partition.
- **Deterministic ordering**: rayon sort is stable under
  identical input; CUB's internal partitioning is not
  exposed for debug inspection. Helpful for reproducibility
  tests.
- **Easier debugging**: panics, stack traces, allocator
  tracking are all host-side Rust, not CUDA. Post-mortem on
  a sort failure is dramatically cheaper on host.

Secondary (non-load-bearing) arguments:

- **Host RAM (94 GB) >> VRAM (24 GB).** True in aggregate
  but, per partition, both fit comfortably — so this is not
  the deciding factor.
- **Rayon parallel-across-partitions.** Parallelism exists
  but is throttled by DRAM bandwidth (MEASURED §6.C); it
  does not win the wall-clock race.

**Aspirational argument — pipeline overlap (NOT budgeted).**
A qualitatively stronger case for host sort would be
pipeline overlap: GPU runs `tile_{N+1}` while host sorts
`tile_N`'s scatter output, hiding most of the host-sort
budget behind the next kernel+scatter tile. At K=21 this
could hide the ~36 s host sort behind kernel+disk work per
layer. That would be a substantial win if the overlap were
watertight.

However, pipeline overlap requires stream-management
infrastructure that is **not present in the current
codebase and not budgeted in this design's engineering
estimate**:

- Two overlapping CUDA streams (the current launcher uses
  `ctx.default_stream()` exclusively in
  `launch_frontier.rs`).
- Pinned host memory for async DtoH (the current DtoH in
  `launch_frontier.rs` is synchronous `memcpy_dtov` into
  standard `Vec<u8>`).
- CUDA events for kernel/DtoH sequencing across streams.
- Overlap-aware worker threads on the host side so rayon
  sort can begin on `tile_N` while the main thread launches
  `tile_{N+1}`.

Adding this infrastructure is ~300-500 lines of additional
engineering (async CUDA stream wrappers, pinned allocator,
event chain) not counted in the §9 complexity tax. **This
design does not claim pipeline overlap.**

**Final recommendation on sort**: host-side rayon parallel
per-partition sort. The justification is simplicity of
integration, determinism, and debuggability — not wall-
clock parallelism, which host sort actually loses by ~5×
(MEASURED). The absolute loss (~30 s per K=21 layer) is
small compared to the merge-phase bottleneck (65-95 s
under rayon-parallel merge, or ~370 s under single-threaded
merge) so it does not change the layer-level dominant cost.
If future E4/E5 measurements show the host sort rises to
be the dominant phase on single NVMe, revisit: either add
pipeline overlap (to hide it) or move to per-partition GPU
sort (to eliminate it).

---

## 10. Risks, open questions, and measurement plan

### Measurement plan: validate at K ≤ 17 before committing

Before implementing the K=21-scale partitioned pipeline, six
small-K experiments plus a pilot K=21 go/no-go checkpoint
pin the critical unknowns. E1-E5 run on the existing
in-memory frontier driver with minor instrumentation; E6
requires side-by-side implementation of Candidate A and
`streaming_frontier.md`'s Candidate E (external sort) at
K=17; the pilot K=21 runs full K=21 on a downsampled
|R_19| ≤ 10⁸.

**Status as of 2026-04-22**: E1 and E3 have MEASURED
results (PASS and u128-incompressible respectively —
see MEASURED blocks inline below). Additional measurements
recorded in the streaming_frontier.md §6.A-6.D and
witness_arena_streaming.md §7 blocks feed into this plan
(host sort 4.42 GB/s, NVMe cold-disk `O_DIRECT` 7.5–8 GB/s,
single-threaded merge 2 GB/s, witness arena zstd-3 3.24×). E2, E4,
E5, E6, and the pilot remain outstanding.

**E1: FNV-128 top-bit uniformity (K=17 scale) — MEASURED
PASS.** Compute histogram of `fp_hi >> 56` over every form in
R_17 (9.14×10⁷ samples, MEASURED). Chi-squared test against
uniform distribution at 255 degrees of freedom. Expected
per-bin count under uniform = 9.14×10⁷ / 256 ≈ 3.57×10⁵.
Pass criterion: no bin deviates by more than 5σ (≈0.65%).
Result below (2026-04-22): **PASS**, ratio 1.012, χ² = 303,
no bin worse than 4.0σ.

**Remediation ladder (contingency only — not triggered under
measured E1 PASS).** Retained for future re-runs on workloads
that might regress uniformity (different base, different pool
encoding, etc.). The earlier draft's "use the lo channel" is
not a genuine fallback because Scheme A
(smaller_fingerprints.md) already uses the *lo* channel, and
the two channels derive from closely related FNV-1a
structures over the same input pool bytes (they differ only
in their offset-basis / prime pair); if a future regression
surfaces structural bias in `fp_hi >> 56`, the same pool-
structured input could plausibly bias `fp_lo >> 56` in a
correlated way. The remediation ladder, from cheapest to
most aggressive:

1. **XOR-fold of the two 128-bit channels:**
   `p = ((fp_hi ^ fp_lo) >> 56) & 0xff`. Cost: one XOR in
   the scatter kernel (one-line CUDA change + mirror in CPU
   fingerprint computation). Works if the two channels are
   independently biased.
2. **Fibonacci mixing on top of FNV:**
   `p = (fp_hi * 0x9E3779B97F4A7C15) >> 56`. Cost: one 64-bit
   multiply (one-line CUDA change + mirror). Works if FNV
   top bits have low-bit structure but the rest of the
   channel is well-mixed (multiplication by the golden ratio
   redistributes structure across all 64 bits).
3. **Replace FNV with a structurally different hash**
   (xxh3-128, CityHash, SipHash) on the pool bytes, recomputed
   at layer end before partitioning. Cost: one rehash pass
   per form at layer end (~10 ns/form × |R_k|), plus a new
   CUDA kernel (or device function) for the chosen hash, a
   CPU mirror rewrite in the `fnv_lo_hi` / fingerprint-
   assembly routines in `launch_frontier.rs` (the
   `FNV_{LO,HI}_INIT`/`FNV_{LO,HI}_PRIME` constants become
   the new hash's state), and a new cross-check test fixture
   analogous to `tests/kernel_hash_crosscheck.rs`. Mandatory
   if (1) and (2) both fail — the failure mode would be that
   FNV's avalanche is insufficient for this input and a
   fundamentally different mixing function is needed.
4. **Switch to sampled-quantile split points** (TeraSort
   style). Cost: extra pass to sample at each layer; the
   partition boundaries are layer-specific (runtime-computed
   rather than derived from a fixed shift). Correctness is
   preserved but the fixed-P=256 "partition p identified by
   top-8-bits" property no longer holds; lookups need an
   explicit binary search of split points. Last resort.

**Effort asymmetry.** Steps 1 and 2 are each *a single*
one-instruction CUDA change plus its CPU mirror; each lands
in a day. **Step 3's effort is ~10× Steps 1-2 combined** —
new device hash implementation, CPU mirror rewrite of the
fingerprint assembly in `launch_frontier.rs`, new cross-check
test fixture, re-run of the existing K=17 fingerprint-
crosscheck tests under the new constants, and a fresh E1
pass on the new hash's top bits. **Step 4's effort is
another ~2-3×** on top of Step 3 because partition
boundaries become layer-runtime data rather than compile-
time constants, which ripples through the
`PartitionedRegistry` API, the disk manifest format, and
every `partition_of(fp)` call site.

**Prefer Steps 1-2 if a future E1 re-run shows mild skew.**
Only escalate to Step 3 if both XOR-fold and Fibonacci mixing
still fail the max/min ≤ 1.10 acceptance criterion. Step 4
is a true last resort — it materially changes the
partitioning API. **None of these steps is triggered under
the 2026-04-22 E1 PASS**; this ladder exists as a
contingency for future workloads.

**Iterative workflow.** Step 3 (switching to a structurally
different hash) requires its own E1-style pass on the new
hash's top 8 bits before committing: replacing FNV does not
guarantee uniformity *for this construction's pool-
structured input*. If the new hash also fails the max/min
criterion, escalate to Step 4. E1 is thus potentially
re-entrant under Step 3; budget for one or two additional
E1 iterations if ever triggered.

For future re-runs, E1 should report the max/min ratio
against each of the four remediations (XOR-fold, Fibonacci,
xxh3-128 candidate, sampled quantile) so the remediation
choice is data-driven. This experiment has no kernel-code
dependency for the measurement itself; it runs today with a
host-side histogram over pilot output.

#### E1 MEASURED — 2026-04-22, K=17 mul frontier / 91 M samples

Ran `tests/analyze_fp_uniformity.rs` against a fresh K=17 dump.
Histogrammed `(fp_hi >> 56) & 0xff` into 256 bins over
|R_17| = 91,390,504 samples.

| Metric                  | Measured     | Pass threshold |
|-------------------------|--------------|----------------|
| max/min ratio           | **1.012**    | < 1.10         |
| χ² (255 dof)            | 303          | ≈ 255 expected |
| Worst bin deviation     | 4.0σ         | ≤ 5σ           |

**Verdict.** PASS. Primary FNV-128 top-bit partitioning holds
without remediation. The XOR-fold / Fibonacci / xxh3-128 /
quantile ladder is not needed; Chernoff bounds in §3 apply
unchanged.

**Cross-check.** `fp_lo` (Scheme A's partition key) at K=17 also
passes with max/min = 1.011. Both fingerprint channels are
individually suitable as the partition key. See
`streaming_frontier.md §6.B/§6.G` for the cross-doc analysis.

Also measured per-K for k ∈ {11, 13, 15, 17}:

| K  | N           | max/min   | Verdict        |
|----|-------------|-----------|----------------|
| 11 | 66,560      | 1.330     | Sample-size noise (worst 2.6σ) |
| 13 | 717,650     | 1.111     | Tolerable      |
| 15 | 7,997,537   | 1.032     | PASS           |
| 17 | 91,390,504  | **1.012** | PASS           |

Uniformity monotonically improves with sample size, consistent
with a well-mixing hash + bounded-σ Binomial sampling.

**Bench location.** `crates/gpu-search/tests/analyze_fp_uniformity.rs`
(requires `/tmp/eml_k17_dump/` from `dump_k17_frontier`).

**E2: Scatter-kernel atomic contention (synthetic, K=13
scale).** Standalone micro-benchmark: generate 10⁸ random
u128 keys, run a custom scatter kernel with (a) naive
per-thread `atomicAdd`, (b) warp-aggregated atomics, and (c)
CUB `DeviceHistogram` two-pass. Measure wall time for each
plus ncu metrics (L2 atomic ops/s, warp stall reasons, IPC).
Expected: naive dominates at seconds of kernel time due to
L2-line serialization; warp-aggregated lands at VRAM-BW limit
(~20 ms for 10⁸ × 16 B = 1.6 GB); CUB histogram lands at
~40 ms (two passes). Decision: validate that warp-aggregated
beats naive by the expected 10-100×; if warp-aggregated loses
(unlikely, but possible if the warp-level primitives are
mis-issued), fall back to CUB histogram.

#### MEASURED — 2026-04-22, RTX 4090 / 10⁸ keys / P=256

Ran via `cargo test --release -p gpu-search --test bench_scatter
-- --ignored --nocapture`. Kernel in
`crates/gpu-search/src/kernel_scatter_ep.cu`; launcher in
`src/launch_scatter.rs`.

| Strategy             | Wall (includes H→D + kernel + D→H) | Relative |
|----------------------|------------------------------------|----------|
| **CUB histogram**    | **782 ms**                         | **1.00×** (winner) |
| Naive atomicAdd      | 1221 ms                            | 1.56×    |
| Warp-aggregated      | 1765 ms                            | 2.26×    |

This exact naive-vs-warp ordering did **not** reproduce on the
2026-04-23 rerun below; keep it as historical signal for the
2026-04-22 toolchain / run configuration, not as the current
steady-state ranking.

Per-partition balance ratio (min/max counts): 1.009 across
256 bins, consistent with E1's uniformity measurement.
`overflow_count = 0` — bin capacity sized at 1.25× slack
over Chernoff bound was sufficient.

**Verdict — the doc's prediction is WRONG.** Warp-aggregated
was projected to win; instead it's the SLOWEST, ~2.3× worse
than CUB histogram. Possible causes (UNMEASURED — ncu profiling
would pin):

1. At P=256 with uniform distribution, most warps have 32
   distinct partitions among their 32 threads → the warp-vote
   primitive finds ~32 unique votes and still issues one
   atomic per partition per warp (no aggregation win).
2. Warp-level `__ballot_sync` + popcount overhead per partition
   decision exceeds the saved atomics at these scales.

Naive at 1.56× CUB is expected: L2-line contention for 10⁸
atomics serializes but isn't catastrophic at P=256 (each
line serves ~400K atomics over the full run).

**Commit decision: switch the design's scatter primitive to
CUB DeviceHistogram two-pass.** The `launch_scatter.rs`
`ScatterStrategy::default()` has since been flipped to
`CubHistogram`. Engineering-
wise, CUB histogram is also simpler — no warp-primitive
correctness concerns, no per-partition tuning.

**Follow-up — ncu kernel-only profile (2026-04-22).**

| Strategy             | ncu kernel duration | Wall-clock | Wall − kernel |
|----------------------|---------------------|------------|---------------|
| Naive atomicAdd      | 15.99 ms            | 1221 ms    | ~1200 ms      |
| Warp-aggregated      | 15.04 ms            | 1765 ms    | ~1750 ms      |
| CUB (count+scatter)  | 27.16 ms (11 + 16)  |  782 ms    | ~755 ms       |

**Kernel-only, warp-aggregated is NOT meaningfully different
from naive** (15.04 ms vs 15.99 ms — 6% faster). The expected
"warp-aggregated beats naive by 10-100×" hypothesis assumed
heavy atomic contention; under uniform P=256 hash distribution,
warp ballots find ~32 distinct partitions among 32 threads on
most warps, so warp-aggregation provides no atomic savings.
Both naive and warp-agg paths see 63% uncoalesced global
accesses (ncu flags `UncoalescedGlobalAccess` at 62% estimated
speedup) and ~84% occupancy.

**CUB's kernel-only is SLOWEST (27 ms for the two-pass total),
but it wins wall-clock by a wide margin.** The wall-clock
difference is therefore **not** kernel-driven — it's driven by
D→H transfer size:
- Naive/WarpAgg allocate `P × bin_capacity × 8 B × 2 channels ≈
  2 GB` for the over-provisioned bin buffers (most slots unused),
  and copy all 2 GB back.
- CUB allocates dense `N × 8 B × 2 ≈ 1.6 GB` output and copies
  only that.

At ~20 GB/s effective PCIe the 400 MB difference is ~20 ms per
run, but the test runs each strategy 3 times. The reported
wall-clock sums across runs, amplifying the transfer gap; there
is also a host-RNG cost of ~0.6 s per run. Adjusting for those:
per-run net wall (kernel + transfers) is roughly CUB ~260 ms,
Naive ~390 ms, WarpAgg ~580 ms. WarpAgg's extra ~200 ms vs
Naive is unexplained by kernel or output size; one hypothesis
is that the warp-ballot primitive introduces divergence that
hurts memory-transaction batching, but this is UNMEASURED.

**Interim conclusion (2026-04-22):** the design decision to
commit to CUB stands, but the REASON is "smaller D→H transfer"
and "simpler code", not "wins on atomic contention". Under the
partitioned streaming pipeline at K=21, per-tile scatter is
~5×10⁸ pairs (half the benchmark scale); D→H for CUB would be
~8 GB per tile. Kernel-bound portion scales linearly: ~14 ms ×
5 = 70 ms per K=21 tile. Tiles run serially; 20 tiles × 70 ms =
~1.4 s aggregate kernel time at K=21 (matches the §9 estimate).

**Follow-up rerun — 2026-04-23, RTX 4090 / CUDA 13.2 /
Nsight Compute 2026.1.0.9.**

Ran from the flake's CUDA shell via three separate commands so
each `.ncu-rep` survived independently:

1. `nix develop .#cuda --command cargo test --release -p gpu-search --test bench_scatter --no-run`
2. `nix develop .#cuda --command ncu --target-processes application-only --kernel-name-base function --kernel-name scatter_kernel_naive --launch-count 1 --set full -f -o /tmp/scatter_naive_full <bench_scatter_bin> --ignored --exact bench_scatter_naive --nocapture`
3. `nix develop .#cuda --command ncu --target-processes application-only --kernel-name-base function --kernel-name scatter_kernel_warp_aggregated --launch-count 1 --set full -f -o /tmp/scatter_warp_full <bench_scatter_bin> --ignored --exact bench_scatter_warp_aggregated --nocapture`

The live wall-clock rerun no longer reproduces the earlier
"warp-aggregated is 2.26× slower than naive" ordering:

| Strategy             | Wall (includes H→D + kernel + D→H) | Relative |
|----------------------|------------------------------------|----------|
| **CUB histogram**    | **753.7 ms**                       | **1.00×** (winner) |
| Warp-aggregated      | 1147.0 ms                          | 1.52×    |
| Naive atomicAdd      | 1258.5 ms                          | 1.67×    |

Full ncu on the kernels themselves:

| Metric | Naive atomicAdd | Warp-aggregated |
|--------|------------------|-----------------|
| Kernel duration | 15.89 ms | 14.94 ms |
| Registers / thread | 16 | 18 |
| Achieved occupancy | 84.48% | 82.77% |
| `l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum` | 3.125 M | 3.125 M |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum` | 70.70 M | 65.04 M |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum` | 195.68 M | 191.26 M |
| `UncoalescedGlobalAccess` estimated speedup | 62.33% | 62.25% |

**Updated interpretation.** The current-toolchain data narrows the
claim further:

1. **Warp aggregation is not a qualitative atomic-contention win at
   uniform P=256.** Both kernels execute the same number of atomic
   instructions / requests (3.125 M); the top-8-bit hash remains
   uniform, so warp ballots usually find distinct partitions and
   don't collapse the request count.
2. **On the current stack, warp is slightly better than naive
   in-kernel.** It cuts atomic sectors by ~8% (70.7 M → 65.0 M),
   cuts store sectors by ~2% (195.7 M → 191.3 M), and reduces the
   dominant long-scoreboard stall band; the earlier 2026-04-22
   warp<naive wall-clock relation should therefore be treated as
   historical / toolchain-sensitive rather than a stable property
   of the kernel.
3. **The real common bottleneck is still uncoalesced store traffic.**
   Both kernels average only ~8.3-8.4 bytes per 32-byte global-store
   sector and trip ncu's `UncoalescedGlobalAccess` rule at ~62%.
   That is why both stay in the same ~15 ms kernel band.
4. **The design choice still stays CUB.** CUB remains the clear
   wall-clock winner because dense output avoids the over-provisioned
   fixed-stride D→H copy, and it still carries the simpler host/kernel
   integration surface.

**Bench location.** `crates/gpu-search/tests/bench_scatter.rs`.

**E3: Fingerprint-registry compression ratio (K=11/13/15/17).**
This doc's E3 covers **only** compression of the
sorted-`u128`/`u64` fingerprint stream. The companion
`witness_arena_streaming.md` §7 owns the same measurements
for **witness bytecode** and predicts identical 2-8× ratios
across LZ4/Zstd/Zstd+dict at the same Ks. Delegate all
witness-compression measurements to that doc; do not
duplicate. This doc's E3 scope:

- Target data: per-partition sorted `u128` fingerprint files
  at K=11, K=13, K=15, K=17 (re-partitioned post-hoc from
  the existing flat `all_fps`).
- Compressors: LZ4 (fast), Zstd 3/9, Elias-Fano / PForDelta
  on the sorted-integer sequence.
- Target: Elias-Fano on a sorted integer sequence of N entries
  drawn from universe U compresses to `log₂(U/N) + 2`
  bits/entry asymptotically (the formula is `log₂(U/N) + 2`,
  not `log₂(N/U) + 2`; the earlier draft had the fraction
  inverted). The ratio against the stored width depends on
  both N and the stored width (128 vs 64 bits):
  - **u128 at K=17** (N = 9.14×10⁷ MEASURED, U = 2¹²⁸):
    `log₂(2¹²⁸/9.14×10⁷) + 2 ≈ 101.6 + 2 ≈ 103.6 bits/entry`
    vs 128 stored = **~1.24× compression**. Marginal.
  - **u64 at K=21 (Scheme A)** (N = 10¹⁰, U = 2⁶⁴):
    `log₂(2⁶⁴/10¹⁰) + 2 ≈ 30.8 + 2 ≈ 33 bits/entry` vs 64
    stored = **~1.9× compression**. Worthwhile.
  General-purpose LZ4/Zstd on sorted-u128 streams is expected
  at 1.3-1.8× (delta-patterns are too small for the byte-LZ
  window to catch).
- Decision: Elias-Fano's ~1.9× for u64 (Scheme A) is the
  primary regime where compression is worthwhile; ~1.25× for
  u128 is marginal and probably not worth the extra random-
  access complexity. If the measured ratio matches the
  theoretical (and random-access latency is within ~2× of
  raw `binary_search` on the sorted array), update Section 6
  K=23 fp-registry disk budget to the achieved ratio. This
  decision is contingent on Scheme A landing; under the
  primary u128 encoding, leave the 1.6 TB uncompressed.

Cross-reference: witness_arena_streaming §7 owns witness
bytecode compression; this doc owns fp-registry compression.
No measurement duplication.

#### E3 MEASURED — 2026-04-22, K=11/13/15 sorted fp streams

General-purpose compression (zstd -3, zstd -19, gzip -9) measured
on the K=17 mul dumps. See `witness_arena_streaming.md` §7
Experiment 1 for the full table (cross-doc since the tooling was
shared). Key numbers for the u128 fp stream:

| K  | raw fps_u128 | zstd -3 | zstd -19 | gzip -9 | verdict       |
|----|--------------|---------|----------|---------|---------------|
| 11 | 1.07 MB      | 1.00×   | 1.00×    | 1.00×   | incompressible|
| 13 | 11.5 MB      | 1.00×   | 1.02×    | 1.02×   | incompressible|
| 15 | 128 MB       | 1.03×   | 1.05×    | 1.04×   | incompressible|

**General-purpose compression does not compress sorted u128 fp
streams.** Random-looking 128-bit FNV hashes have near-maximum
entropy; LZ-family compressors find no patterns to exploit.

**Elias-Fano remains the only effective scheme** for sorted fp
streams, at the theoretical ratios derived above (~1.24× u128
K=17, ~1.62× u64 K=17 Scheme A, ~1.32× u128 K=21, ~1.95× u64
K=21 Scheme A). Off-the-shelf libraries: `sux-rs` for Rust
(https://crates.io/crates/sux) has an Elias-Fano implementation.
Landing it at K=21 requires ~300-500 LOC of integration:
per-partition EF encode, random-access binary_search via the
EF's `rank`/`select`, cross-check test fixture.

**Decision.** Elias-Fano at u64 (Scheme A) gives ~2× compression
— worth pursuing if memory is tight. At u128 (Scheme B) the 1.24×
ratio is marginal and doesn't justify the complexity. **Gate on
Scheme A landing**: if the codebase adopts Scheme A (per
`smaller_fingerprints.md`'s corrected recommendation), wire EF
onto the per-partition u64 fp files at K=21+. Otherwise, leave
u128 uncompressed.

**Bench data.** Summary in `/tmp/compression_bench.log`.

**E4: Per-partition sort wall time (K=13, K=15, K=17) —
streaming_frontier.md §6.C MEASURED at 625 MB u128 /
K=21-partition-size, 4.42 GB/s.** The headline throughput
number is already pinned (4.42 GB/s, u128:u64 ratio 0.93×
— §6.C, 2026-04-22). E4 is still worth running as a
per-K-scale validation of the model (smaller per-partition
sizes at lower K may show different cache behavior), and to
verify the 1.5 GKeys/s GPU CUB throughput projection for
the "all-GPU-sort" alternative path on the same hardware.
The earlier draft's "×8-pass / 25-50 GB/s DRAM-bound"
regime is **superseded** by the measured 4.42 GB/s
`par_sort_unstable` throughput (a pattern-defeating
quicksort rather than merge-sort, so the 8-pass RMW model
overstated the data-motion cost). E4 pins the per-K sort-
wall-time numbers feeding Section 7's tables; it does
**NOT** pin |R_21| or |R_23| (that is the K=21 pilot
below).

**E5: Scatter kernel throughput (K=13 end-to-end).** Build
a minimal `kernel_scatter_ep.cu` and a Rust launcher that
takes a fresh K=13 frontier kernel output (~10⁷ pairs), runs
the scatter, and validates (a) per-partition counts sum to
the original total, (b) every emitted fp has
`partition_of(fp) == p` for the partition it landed in, and
(c) no valid fp is lost. Measure wall time; project to K=21
at 10¹⁰ pairs. Expected: at 10⁷ pairs, ~2 ms kernel; at 10¹⁰
pairs, ~2 s raw scatter (single data-point extrapolation).

#### MEASURED — 2026-04-22, K=13 mul frontier dump

Ran via `scatter_e5_k13_correctness` test. Loads 717,650 K=13
fingerprints from `/tmp/eml_k17_dump/fps_u128_k13.bin`. At the
time of this 2026-04-22 run, the test still exercised the then-
default WarpAggregated path; the current code has since flipped
`ScatterStrategy::default()` to `CubHistogram` per E2. The run
below validates all three correctness invariants.

| Metric                           | Result            |
|----------------------------------|-------------------|
| N (K=13 forms)                   | 717,650           |
| Scatter wall-clock (warp-agg)    | **132.5 ms**      |
| Per-partition counts sum         | 717,650 (PASS)    |
| Every fp's partition assignment  | (a)+(b)+(c) PASS  |
| Partition balance min/max        | 2650 / 2945 (1.111 ratio) |

**Extrapolation to K=21.** K=21 ≈ 10¹⁰ pairs is 14,000× the K=13
scale. Under CUB-histogram (E2 winner) at 782 ms for 10⁸ pairs,
linear scaling gives **~78 s at K=21 for the scatter phase
alone**. Under warp-aggregated (measured here at K=13) scaling
would give ~2 s for K=21 — but this has been superseded by
E2's CUB-is-actually-faster finding. The K=21 scatter is
~78 s single-kernel-launch, but in the partitioned pipeline
this is split across tiles (§5) so per-tile cost is
~782 ms × (5×10⁸ / 10⁸) ≈ ~4 s per K=21 tile, tractable.

**Bench location.** `crates/gpu-search/tests/bench_scatter.rs`.

**E6: Rule-out experiment — Candidate A vs Candidate-Ext
(Graefe external sort, streaming_frontier.md's Candidate E)
at K=17.** Every failure mode in E1-E5 maps to a tactical
patch (tighten slack, switch hash, swap scatter primitive).
None of E1-E5 can *reject the scheme*. E6 is the rule-out:

*Setup.* Implement two K=17 frontier builds side-by-side:

1. **Candidate A (partitioned, this doc).** P=256 radix
   partition, warp-aggregated or CUB-histogram scatter,
   per-partition rayon host sort, serialized layer merge.
2. **Candidate-Ext (Graefe external sort, see
   streaming_frontier.md Candidate E).** No partitioning;
   emit per-pair `(fp, decomp, pair_idx)` to an in-memory
   B-tree with early aggregation; spill sorted runs as
   RAM fills; wide k-way merge at end of layer; sorted-stream
   merge against the historical `all_fps` registry.

*Measurement.* Wall-clock per layer at K=17 for each; code
size (lines added + changed); defect density (hours of
debug time per added feature).

*Decision rule.* If Candidate-Ext is within 2× of A's
wall-clock at K=17 AND has ≤50% of A's line-count,
**prefer Candidate-Ext**: partitioning at K=17 is pure
overhead, and Candidate-Ext's absence of partition
bookkeeping is easier to scale (no P=256 metadata, no
per-partition registry, no split-point uniformity
experiments). Commit to A only if Candidate-Ext fails to
scale linearly in |R_k| (at K=17 its k-way merge fan-in
saturates around `M/B ≈ 2000`; at |R_19| = 10⁹ the merge
phase would require ~500k-way merge which is
operationally fraught). The rule-out thus anchors the
Candidate A recommendation in a *comparative* measurement,
not just in the decomposition of costs.

**Pilot K=21 checkpoint (go/no-go + |R_21| pin-down).** After
E1-E6 pass, before committing to full K=21 engineering (the
~900+ line refactor, disk backing, per-partition recheck
paths), run a *small K=21 pilot*: restrict to |R_19| ≤ 10⁸
(sub-sample) and do one full K=21 layer end-to-end with
partitioning. This pilot serves **two** purposes that no
E1-E6 experiment covers: (a) a go/no-go wall-clock check
against the §7 projection (**~105-150 s/layer on single
NVMe under rayon-parallel-merge projection, or ~410-430 s
under measured single-threaded merge baseline** for full
K=21), and (b) the **|R_21| pin-down** — the first actual
measurement of layer-21 distinct-form count, which feeds
back into the K=23 projection in §7 "Sensitivity to |R_23|
assumption". Decision rule:

- **Within 1.5× of projection:** proceed with full K=21
  engineering.
- **Within 2× of projection:** profile to find the
  divergence (ncu on scatter kernel, perf on host sort,
  iostat on disk writes). If the fix is tactical, apply it
  and re-pilot. If the fix requires architectural change,
  revisit the design.
- **Worse than 2× of projection:** stop. The pilot has
  rejected the scheme at its target scale; the wall-clock
  projections were miscalibrated. Consider fallback to
  Candidate-Ext (streaming_frontier.md Candidate E) or a
  server-class host-RAM machine.

The pilot is ~4 hours of runtime at the downsampled scale
and is unambiguous: either the projections hold or they
don't.

All six experiments + the pilot should run on the current
(non-partitioned) driver with a few hundred lines of
instrumentation. Expected total work: two weeks of agent
time (one week for E1-E5, one week for E6 + pilot). The
scheme commits to full K=21 engineering only after
everything passes; any failure mode becomes a design
revision rather than discovered debt mid-implementation.

#### E6 MEASURED — 2026-04-22, K=17 mul frontier / RTX 4090 + i9-13900K + DDR5

Candidate-Ext landed as a feature-gated module
(`crates/gpu-search/src/candidate_ext/{btree,spill,merge,registry,driver}.rs`,
cargo feature `candidate-ext`) + a `--driver ext` flag on the
`tree-search frontier` subcommand. Wall-clock comparison against
the existing in-memory driver (`launch_frontier::run_frontier_search`):

As of 2026-04-27 the same Candidate-Ext host pipeline is basis-aware:
EML uses the binary frontier kernel and TT uses the ternary TT frontier
kernel. The K=17 measurements below are still the EML decision-rule
numbers from 2026-04-22; the TT enablement was correctness-smoked at
the first ternary join layer (`candidate_ext_tt_set_identity_k4_summary`).

| Driver                            | Wall clock | K=17 layer | Kernel | Dedup/btree | Merge | Registry-merge | Arena |
|-----------------------------------|-----------:|-----------:|-------:|------------:|------:|---------------:|------:|
| In-memory (128-bit, reference)    | **8.90 s** | 7.92 s     | 413 ms | 4234 ms     | 918 ms | —              | 602 ms |
| Candidate-Ext (this doc)          | **13.91 s**| 12.67 s    | 439 ms | 3610 ms     | 4695 ms | 1549 ms       | 320 ms |

Both drivers emit identical `|R_k|` at every layer of the K=17
run (1, 3, 5, 7, 9, 11, 13, 15, 17 → 4, 12, 80, 671, 6 464,
66 560, 717 650, 7 997 537, 91 390 504 for both). The formal
set-identity gate (`candidate_ext_set_identity_k7`) runs at K=7
only — it compares arena bytes + sorted fps + form_classes at
every layer ≤ K=7 and passes. **K=17 layer-count match is
observed but not formally gated**: a K=17 byte-identity test
was not added in this landing (would need a slightly larger gate,
~50 LOC + ~15 s runtime per run). `Total spills = 0, Total spill
bytes = 0` — the 8 GB default B-tree budget holds all 91 M K=17
entries in memory without spilling; the disk path is
code-complete but unexercised at K=17.

**Decision-rule assessment against the original E6 rubric
("within 2× wall-clock AND ≤ 50% LOC of Candidate A → prefer
Ext").**

- **Wall-clock:** Candidate-Ext is **1.56×** the in-memory driver
  at K=17. The full Candidate-A (partitioned-scatter with
  per-partition disk + per-partition registry merge) isn't built,
  so a *direct* Ext-vs-A wall-clock is UNMEASURED; against the
  in-memory baseline Ext is inside 2×.
- **LOC (two ways to count — both reported for transparency):**
  Candidate-Ext under `crates/gpu-search/src/candidate_ext/`
  totals **2 524 LOC** across btree 424 + spill 261 + merge 323 +
  registry 507 + driver 950 + mod 59. Of that, **559 LOC are
  inline `#[cfg(test)]` unit-test modules** (btree 117 + driver
  69 + merge 158 + registry 131 + spill 84) and **1 965 LOC are
  production src**. External integration tests add **572 LOC**
  under `crates/gpu-search/tests/candidate_ext_*.rs`.
  Partially-built Candidate-A infrastructure
  (`launch_scatter.rs` 602 + `kernel_scatter_ep.cu` 259 +
  `bench_scatter.rs` 274) totals **1 135 LOC**, of which
  ~274 LOC is the bench-scatter test harness. Pure-src-to-pure-src
  ratio: **1 965 / 861 ≈ 2.28×**. Full-surface-to-full-surface
  ratio (including all tests): **3 096 / 1 135 ≈ 2.73×**. Both
  exceed the rubric's 50 % threshold regardless of which counting
  convention is used; the ratios are similar because Ext's
  inline-unit-test share (22 %) and Candidate A's bench-scatter
  share (24 %) are comparable. The LOC prong of the decision
  rule **fails** on this comparison, BUT the measurement isn't
  apples-to-apples: Ext's 2517 LOC is a full disk-backed
  external-sort system that handles `all_fps` persistence +
  B-tree dedup + k-way merge + registry merge + driver
  orchestration, while A's 1135 LOC is only the scatter kernel
  path without any per-partition disk / registry infrastructure
  (an additional ~1 000–2 000 LOC would be needed for A to
  scale past K=17). Under a like-for-like comparison both paths
  converge near 2 500–4 000 LOC.

**Verdict: keep both paths open as complementary, not mutually
exclusive.** The wall-clock gap at K=17 (1.56×) is explainable
by Ext's extra merge + registry bookkeeping (the sorted-run
merge is ~5 s vs the in-memory driver's 1 s merge). At K=17 the
in-memory driver is still the fastest path; Ext's value shows up
at K=19 where the in-memory driver OOMs (measured 94 GB host).
Candidate A's value is device-side parallelism of the scatter
step, orthogonal to Ext's host-side external sort.

**What the measurement actually shows.**

1. **Set-identity confirmed at K=7** — Ext's FrontierLevel output
   (arena + fps + form_classes) is byte-identical to the
   in-memory driver's across all four layers.
2. **K=17 is in the "fits trivially" regime** — no spills fired
   (8 GB btree budget >> 91 M × 32 B = 2.9 GB working set), so the
   disk-path LOC is validated by unit tests (`candidate_ext_*` lib
   tests, 23 pass) but not by end-to-end measurement.
3. **K=17 layer breakdown shows merge dominance for Ext.** Ext's
   k-way merge (4.7 s over spill runs + hot B-tree residue) and
   registry-merge (1.5 s streaming 2-way merge against
   `all_fps_sorted.run`) together account for 6.2 s of the 12.7 s
   K=17 layer; dedup/btree (3.6 s) is comparable to in-memory's
   dedup (4.2 s). Both merge phases run single-threaded. The
   streaming-merge component (registry merge) is analogous to the
   `all_fps` merge in `streaming_frontier.md` §6.D MEASURED whose
   rayon-parallel follow-up is listed as a §2.4 quick-win in
   `STATUS.md`; parallelising it would close ~1.5 s of the 5 s
   gap. The k-way merge is architecturally different
   (loser-tree/heap-based) and not covered by §6.D.1; closing that
   4.7 s would need a separate parallel-merge prototype.
4. **Candidate-Ext scales past K=17; in-memory does not.** At K=19
   the in-memory driver's `all_fps` alone (16 GB u128 registry)
   + per-layer candidate buffer exceed 94 GB; Ext's 8 GB btree
   budget + 16 GB registry-on-disk fit comfortably.

**Open follow-ups.**

- **K=19 wall-clock comparison is pending** (blocked on either
  the 128 GB RAM upgrade or a drop-prior-layers implementation —
  see STATUS.md §2.1). Ext should scale; in-memory does not.
- **Candidate A full build** is pending (~2 000 LOC remaining for
  per-partition disk + registry). Until A is built, its LOC +
  wall-clock numbers are inferred, not measured.
- **Rayon-parallel merge** is now measured (`streaming_frontier.md`
  §6.D.1: 32.13 GB/s CPU merge, disk-bound full cycle). Candidate A
  still needs to preserve that structure in the real spill/update path.
- **`registry.read_all()` at the top of each layer** loads the
  full `all_fps_sorted.run` into RAM for binary-search. At K=17
  that's 1.6 GB; at K=21 ~160 GB (exceeds host). The disk-backed
  registry path would need mmap or an online-merge refactor
  before Ext is K=21-viable; the 2026-04-22 landing validates the
  architecture but flags this scaling wall.

**Bench location.** `crates/gpu-search/src/candidate_ext/`.
Invoke with
`CUDA_ARCH=sm_89 cargo build --release -p tree-search --features candidate-ext`
then
`time target/release/tree-search frontier mul --max-k 17 --driver {memory,ext}`.
Unit tests at `cargo test -p gpu-search --features candidate-ext --lib candidate_ext::`
(23 tests); integration tests at `cargo test -p gpu-search --features candidate-ext --test candidate_ext_*`
(11 tests, all pass); set-identity K=7 at
`cargo test -p gpu-search --features candidate-ext --test candidate_ext_set_identity -- --ignored`
(GPU-required, 2 tests pass).

### Risks and open questions

- **Non-uniform fingerprint top bits — CLOSED (E1 MEASURED
  PASS).** FNV-1a top bits were *assumed* uniform prior to
  measurement; E1 has now empirically validated this at the
  K=17 scale (91M samples, ratio 1.012, χ² = 303; 2026-04-22).
  Retained as a contingency: if a future workload changes the
  pool-byte distribution materially, re-run E1. Mitigation
  ladder (XOR-fold, Fibonacci, xxh3-128, sampled quantiles)
  remains documented in Section 3 "Non-uniform bins" and the
  E1 remediation ladder. Not on the critical path.

- **Scatter-kernel atomic contention.** Addressed by the
  warp-aggregated design in Section 4. Experiment E2 validates
  the projected contention reduction. If E2 unexpectedly shows
  warp-aggregation no faster than naive, swap to CUB's
  `DeviceHistogram` two-pass; if that *also* loses, the
  scatter kernel becomes a serious bottleneck and we revisit
  either fused in-kernel scatter or a different partitioning
  strategy (e.g., output-buckets assigned at launch boundaries).

- **Witness storage at K=23 — DE-RISKED (witness_arena_streaming.md
  §7 MEASURED 3.24× at zstd-3).** The K=23 witness projection
  is now ~710 GB compressed (from 2.3 TB raw), bringing total
  K=23 disk footprint to ~2.3 TB — fits the 2.6 TB NVMe with
  13% headroom. The compression ratio is stable within ±1%
  across K=11/13/15/17, so the extrapolation to K=23 is
  well-supported. Residual risk: if the K=21+ arena shifts
  entropy (e.g., more diverse pool-leaf distributions), the
  3.24× ratio may regress. Mitigation: zstd-19 gives 3.84×
  (at 100× compression-time cost) as a fallback, and delta
  encoding / bit-packed arenas are the next axis in
  witness_arena_streaming.md §5.C/§7.

- **Layer dependencies in adaptive R.** If layer k uses R_k=4
  and layer k+2 uses R_{k+2}=8, the k+2 probe needs the k
  registry re-partitioned on the fly. Single one-shot radix
  pass over each prior layer at layer transition; cost in
  Section 3. For the recommended fixed R=8 design this issue
  doesn't arise.

- **Equiv-audit at K=21.** The audit saturates egglog
  per-form; with partition-aware layers, the audit can
  parallelize across partitions. Preserves the existing
  default size limit (10 k forms per audited layer) by
  auditing only a size-capped partition sample. Design ticket,
  not a blocker.

- **Interaction with smaller_fingerprints.md Scheme A.** If
  Scheme A lands, Section 2 "Composing with
  smaller_fingerprints.md Scheme A" describes the combined
  layout. Recheck stays inside one partition; no cross-
  partition traffic. Expected collision counts per layer are
  ~0.03 at K=19, ~2.7 at K=21, ~270 at K=23, so recheck cost
  is trivially absorbed (microseconds per layer). The only
  non-trivial transition cost (§2) is a one-time ~60-80 s
  per-layer re-partitioning pass at K=21 when switching from
  128-bit to 64-bit encoding under rayon-parallel merge
  (UNMEASURED), ~256 s under single-threaded merge MEASURED
  baseline, plus 36 s re-sort (MEASURED). E1's `fp_lo >> 56`
  cross-check has already been MEASURED PASS (ratio 1.011 at
  K=17 — §10 E1 / streaming_frontier.md §6.B), so the
  "run E1 on fp_lo before committing to Scheme A" step is
  retired; the two FNV channels are individually verified.

- **|R_23| growth-factor assumption.** The 10× layer-to-layer
  growth is extrapolated from K=17→K=19→K=21. If K=23 is the
  saturation knee, the pair count (and kernel time) could be
  3-30× lower than projected. Experiment E4 at K=17 tests the
  per-partition density; K=21 pilot at production time tests
  the layer-to-layer ratio. Both refine the K=23 estimate
  before engineering commitment.

---

## 11. Summary

**Headline.** K=19 already OOMs the 94 GB in-memory driver
(MEASURED, 2026-04-22 — streaming_frontier.md §0/§3.E); K=21
is materially larger still. **Partitioning is mandatory at
K=19**, not a K=21-only stretch concern. E1 FNV-128 top-bit
uniformity is MEASURED PASS (ratio 1.012, χ² = 303 on 91M
K=17 samples — §10 E1), so the hash-remediation ladder
(XOR-fold / Fibonacci / xxh3-128 / sampled quantiles) is
retained as documented contingency but is **not on the
implementation critical path**.

Radix-partition the `FrontierIndex` by the top 8 bits of the
128-bit fingerprint into P=256 independent registries. A
scatter pass (either CUB `DeviceHistogram` + exclusive-scan
or warp-aggregated atomics, to be decided by E2) bins the
join kernel's `(fp_lo, fp_hi, valid, form_class)` outputs
(18 B/pair — see the `launch_frontier.rs` module doc);
host-side rayon sort-uniques per partition (MEASURED
4.42 GB/s, §6.C); disk backs partitions via strict
partition-granular streaming (~7.9 GB host active at K=21
under the revised merge-scratch budget). Tile the pair-join
inputs to keep one launch's output ≤ ~9.0 GB in VRAM
(5×10⁸ pairs × 18 B/pair). Fixed P; no adaptive choice in
the initial landing. Six small-K experiments (E1-E6,
Section 10) plus a pilot K=21 go/no-go checkpoint validate
the approach before full K=21 engineering; E1 and E3 have
already landed as MEASURED.

Expected outcome (under corrected asymmetric-dominance pair
scaling, corrected 18 B/pair output width, and corrected
3.9 TB / ~2.3 TB compressed disk write at K=23):

- **K=17 runs in-memory** in 7.73 s (MEASURED
  streaming_frontier.md §3.A); no partitioning needed.
- **K=19 OOMs in-memory on 94 GB** (MEASURED). Partitioned
  path reduces peak active host to ~4 GB per partition, so
  K=19 becomes achievable. Empirical K=19 kernel rate is
  **0.547 ns/pair** (640 ms / 1.17×10⁹ pairs). K=19
  **full-layer wall-clock projection is 32-34 s** on single
  NVMe (per `streaming_frontier.md` §3.D); kernel compute
  alone within that layer is **~3 s**. Partitioning here is
  the unblock, not a tax.
- **K=21 runs on 24 GB GPU + 94 GB host + 2.6 TB NVMe in
  ~105-150 s/layer under rayon-parallel-merge projection
  (UNMEASURED) / ~410-430 s under single-threaded merge
  MEASURED baseline** — merge-dominant, not kernel-bound —
  disk-backed with strict one-partition-at-a-time streaming.
  Kernel time is **5-17 s** (range reflects the K=19
  layer-total pair-count disagreement flagged in §7; the
  10¹⁰-pair point estimate is UNMEASURED and pair-count
  uncertainty widens the kernel band; the K=21 pilot
  checkpoint — NOT E6 — pins it). Host sort is **~36 s**
  MEASURED (rayon `par_sort_unstable` 4.42 GB/s on u128,
  serialized across 256 partitions; u128:u64 penalty 0.93×
  — essentially zero). Disk bandwidth is no longer binding
  (cold-disk `O_DIRECT` sustains 7.5–8 GB/s write/read,
  MEASURED in §6.D); the binding constraint is single-threaded
  merge at ~2.10 GB/s, whose remediation is the rayon-parallel
  k-way merge follow-up (§6.D.1).
- **K=23 runs in ~18-20 min per layer under rayon-parallel-
  merge projection (UNMEASURED), ~46 min under single-
  threaded merge baseline** — merge-bound, not disk-bound —
  with the 3.24× zstd-3 witness compression
  (witness_arena_streaming.md §7 MEASURED) bringing K=23
  disk footprint from 3.9 TB raw to **~2.3 TB compressed**.
  This fits the 2.6 TB NVMe with ~13% headroom. The earlier
  "2 hours" figure assumed 100× per-layer pair growth;
  asymmetric-dominance gives ~10× per 2-layer step (odd
  k → k+2). Host sort at K=23 is ~360 s (160 GB-equivalent
  scaled up 10× at MEASURED 4.42 GB/s). Rayon-parallel
  merge (UNMEASURED) and fp-registry Elias-Fano (this
  doc's E3) are the next optimization axes if K=23 wall-
  clock needs to drop further.

The recommended scheme is the standard GPU-database
radix-partitioned hash-join applied to the frontier-DP
fingerprint-dedup loop, with the one twist that partitioning
happens on *output* (not input) because the Catalan pair-join
structure doesn't let us predict output partitions from
input identities.
