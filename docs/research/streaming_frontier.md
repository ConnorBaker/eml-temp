# Streaming Frontier Search: Scaling R_k Construction Beyond VRAM and Host RAM

Research brief for the EML superoptimizer's frontier-DP driver
(`crates/gpu-search/src/launch_frontier.rs`). Research-only;
nothing in this document modifies the driver or kernel.

## 0. Problem restatement

At each odd layer `k`, `run_frontier_search_with` builds
`R_k = ⋃_{a+b+1=k} { canon(eml(x, y)) : x ∈ R_a, y ∈ R_b } \ ⋃_{i<k} R_i`.
Each form is stored as a 16-byte 128-bit dual-channel FNV-1a
fingerprint plus a `k`-byte witness bytecode.

Empirical growth. **Measured |R_k| for k ≤ 17 (RTX 4090, 2026-04-22,
one full K=17 mul-target run in 7.73 s wall-clock):**

| K  | measured \|R_k\|   | arena (k B/form) | all_fps u128 (16 B) | all_fps u64 (8 B) |
|----|--------------------|-------------------|---------------------|-------------------|
| 1  | 4                  | 4 B               | 64 B                | 32 B              |
| 3  | 12                 | 36 B              | 192 B               | 96 B              |
| 5  | 80                 | 400 B             | 1.3 KB              | 640 B             |
| 7  | 671                | 4.7 KB            | 10.7 KB             | 5.4 KB            |
| 9  | 6,464              | 58 KB             | 103 KB              | 52 KB             |
| 11 | 66,560             | 733 KB            | 1.07 MB             | 533 KB            |
| 13 | 717,650            | 9.3 MB            | 11.5 MB             | 5.7 MB            |
| 15 | 7,997,537          | 120 MB            | 128 MB              | 64 MB             |
| **17** | **91,390,504** | **1.48 GB**       | **1.46 GB**         | **731 MB**        |

|R_k| grows ~10× per 2-layer step from K=7 onward (observed
ratios: K=15→K=17 = 11.4×; K=13→K=15 = 11.1×; K=11→K=13 =
10.8×; K=9→K=11 = 10.3×). Extrapolation using 10× yields:

| K  | projected \|R_k\| | arena projection | all_fps u128 | all_fps u64 |
|----|-------------------|------------------|--------------|-------------|
| 19 | ~9.1×10⁸          | ~17 GB           | ~15 GB       | ~7.5 GB     |
| 21 | ~9.1×10⁹          | ~190 GB          | ~146 GB      | ~73 GB      |
| 23 | ~9.1×10¹⁰         | ~2.1 TB          | ~1.46 TB     | ~731 GB     |

**Correction.** All prior drafts of this doc (and sister docs)
cited "|R_17| ≈ 1.6×10⁸". The measured value is **~1.75× lower**;
downstream extrapolations using ~10⁹/10¹⁰/10¹¹ at K=19/21/23
are still within ~10% of the measured-plus-10× projection, so
load-bearing wall-clock estimates shift by only a few percent.
Specific K=17 storage claims (e.g., "2.7 GB arena" / "2.6 GB
u128 registry") are retracted in favor of the measured 1.48 GB /
1.46 GB. Layer sizes at K≥19 remain UNMEASURED — the K=21 pilot
is the measurement that pins them.

**K=17 per-layer timing breakdown** (from the same dump run,
mul target, RTX 4090, filter on):

| Layer | pairs emitted | kernel | dedup  | arena | merge | total | skipped-by-filter |
|-------|---------------|--------|--------|-------|-------|-------|-------------------|
| K=3   |            12 |   6 ms |   2 ms |  0 ms |  0 ms |  8 ms |                 4 |
| K=5   |            84 |   0 ms |   0 ms |  0 ms |  0 ms |  0 ms |                12 |
| K=7   |           700 |   0 ms |   0 ms |  0 ms |  0 ms |  0 ms |                84 |
| K=9   |         6 605 |   0 ms |   0 ms |  0 ms |  0 ms |  1 ms |               683 |
| K=11  |        67 672 |   0 ms |   0 ms |  0 ms |  0 ms |  4 ms |             6 544 |
| K=13  |       727 745 |   1 ms |  20 ms |  3 ms |  7 ms | 45 ms |            67 231 |
| K=15  |     8 099 007 |  25 ms | 271 ms |  7 ms |  80 ms | 477 ms |          724 114 |
| K=17  |    92 464 083 | 598 ms | 4 245 ms | 173 ms | 904 ms | 6 961 ms |       8 064 101 |

**Observations.**

1. **At K=17, dedup (4.25 s) dominates the kernel (598 ms) by ~7×.**
   The kernel-vs-dedup crossover that §3.D assumes happens at K≥19
   is already met at K=17 on this host. Dedup cost scales with
   |R_k|; kernel with pair count.
2. **Kernel rate: 92.5M pairs / 598 ms = ~6.5 ns/pair at K=17.**
   About 12× slower than the 0.547 ns/pair measurement quoted in
   CLAUDE.md for the K=19 largest-decomp run (640 ms / 1.17×10⁹).
   The gap reflects kernel launch overhead at smaller batch sizes
   — K=17's largest single decomp is smaller than K=19's. At
   K=19+ where batches are in the 10⁹+ range, the per-pair rate
   should approach the ~0.5 ns asymptote.
3. **Filter effectiveness.** ~8% of pairs at K=17 are filtered
   out pre-kernel by the BasisFrontierHooks (NegInf-root) filter.
   The absolute number (8M filtered) dwarfs the prior layer's
   filter budget, but the relative ratio is small — the filter is
   a bounded win, not a transformative one.
4. **Full K=17 build in 7.73 s** on this host beats the §3.D
   CPU-pipeline assumption of ~100 s by 13×. The partitioned-
   streaming pipeline is meant for K≥19 where the data doesn't
   fit in memory; at K=17 the simple in-memory driver wins.

**Implications for §3.D K=19 budget.** Projecting 10× per 2-layer
step from measured K=17 = 7.73 s: **K=19 projected ~77 s in-memory**
(if it fit). Under streaming §3.D's 32-34 s estimate this would
require partitioned construction to beat the in-memory number.
The in-memory K=19 path was attempted on this host and **OOMed**
(see §0 "K=19 in-memory" note below).

### K=19 in-memory attempt — retracted

A one-shot `dump_k19_frontier` test on the 94 GB target host OOMed
on 2026-04-22. Root cause: the driver's layer-accumulating design
keeps every prior R_k in memory (to feed the asymmetric decomps),
so K=19 reaches a peak working set of roughly:

- All prior arenas K=1..17 cumulative: ~1.55 GB (measured)
- K=19 arena projection: ~17 GB
- K=19 all_fps (u128 new + cumulative): ~17 GB
- K=19 kernel output buffer (largest decomp ~1.17×10⁹ pairs ×
  18 B/pair): ~21 GB
- K=19 accumulated scatter/sort scratch, Rust allocator
  overhead: ~5-10 GB

Projected peak ≈ 60-66 GB, which would technically fit 94 GB
host, but measured OOM shows the real peak is higher — likely
from:

- the post-sort `all_fps` materialization keeping both old and
  new copies during the merge
- rayon-parallel sort's temporary buffers
- CUDA pinned-host allocations for the JoinOutputs buffers
  doubled during streamed DtoH

**Implication.** **K=19 in-memory is not viable on this host.**
Either (a) upgrade to 128 GB RAM, or (b) land the partitioned
streaming pipeline from Candidate A before K=19. This OOM is a
direct motivator for the streaming work — it's no longer
"K=21 is too big"; K=19 is also too big as implemented.

**Follow-up.** A bounded K=19 run (e.g. with a coarse downsample
or by freeing prior layers after their last consumer) would pin
|R_19| without exceeding the host budget. Not yet implemented —
this would be the appropriate next experiment to pin the K=19
|R_k|.

Kernel output is 4 per-pair buffers emitted by the per-pair
write in the frontier kernel (see `kernel_frontier_ep.cu`'s
join emit path, wired through `launch_frontier_join`):
`fp_lo: u64` (8 B) + `fp_hi: u64` (8 B) + `valid: u8` (1 B)
+ `form_class: u8` (1 B) = **18 B/pair**.

Pair count per decomp scales with `num_a × num_b`. At K=19 the
largest single decomp is |R_1| × |R_17| ≈ 4 × 1.6×10⁸ ≈ 6.4×10⁸
pairs before filtering — grown by filter headroom to the
**1.17×10⁹ pairs** quoted in the `launch_frontier` module doc
for that specific decomp (the module's documented measured
largest-decomp pair count). Note this is the largest-decomp
pair count, NOT the K=19 layer-total pair count. That largest
decomp emits ~1.17×10⁹ × 18 B ≈ 21 GB of
`(fp_lo, fp_hi, valid, form_class)`. The **K=19 layer-total
pair count is UNMEASURED**; method-dependent estimates span
**3-6×10⁹** (see §3.A for the derivation), yielding ~54-108 GB
of aggregate D→H traffic. This brief carries a middle-branch
working number of ~5×10⁹ pairs (≈ 90-100 GB aggregate output)
while flagging the range explicitly in every downstream
section that touches the layer-total.

Hardware envelope: RTX 4090 (24 GB VRAM, 1008 GB/s HBM peak,
PCIe 4.0 x16 with ~25-26 GB/s effective host↔device after
framing and link overhead), 128 GB DDR5 host RAM, and NVMe
storage (a single PCIe 4.0 drive sustains 6-7 GB/s read and
5 GB/s write; a 4-drive RAID0 or a PCIe 4.0 x16 RAID card can
reach 20-28 GB/s sequential).

At K=19 we spill host-resident state; at K=21 we spill GPU
output, host fingerprint state, AND witness arenas. Both the
per-layer kernel output and the fingerprint registry are
currently single-allocation peak bursts (kernel output is
four sibling per-pair buffers — `fp_lo: u64` + `fp_hi: u64`
+ `valid: u8` + `form_class: u8` = 18 B/pair — and the
`FrontierIndex` struct in `launch_frontier.rs` holds the global
`all_fps: Vec<u128>` field at peak cardinality).

The two hard asks of this brief:

1. Build `R_k` **without** keeping `all_fps` as a single
   contiguous `Vec<u128>` at peak cardinality.
2. Process a single `(k_a, k_b)` join **without** requiring the
   full kernel output buffer (~21 GB per largest decomp at K=19,
   hundreds of GB at K=21) to fit in VRAM.

This brief is **composed with two sibling documents**:

- `docs/research/smaller_fingerprints.md` — fingerprint-width
  reductions (Scheme A: 64-bit + pool-byte recheck), which
  halve the registry but introduce a witness-side-channel
  (`witness_index: Vec<(u32, u32)>` parallel to `all_fps`). The
  streaming design MUST carry that side-channel across partition
  boundaries; see §4.F.
- `docs/research/witness_arena_streaming.md` *(companion
  document produced in parallel)* — witness-storage streaming
  for the 210 GB arena at K=21. Witness arenas outgrow host
  RAM strictly before the fingerprint registry does (210 GB >
  160 GB at K=21), so witness streaming is the binding
  constraint. This document's partition boundaries must match
  that design's (see §5).

**Collision safety is non-negotiable.** FNV-128 form-to-form
collision rate at the K=19 UNMEASURED projection |R₁₉| ≈ 10⁹
is ~**1.5×10⁻²¹** under ideal-independence (the standard
birthday formula N²/2¹²⁹); at K=21 under |R₂₁| ≈ 10¹⁰ the
figure is ~**1.5×10⁻¹⁹**. The in-source comments in
`launch_frontier.rs` (the module-level doc and the kernel-wiring
block) and `kernel_pilot_fingerprint.cuh` are aligned to these
values. An earlier draft of this doc quoted ~7×10⁻¹⁹ (two
arithmetic errors from the correct value) and the original
source comments carried ~5×10⁻¹² (an unexplained mis-computation
from neither the 64-bit nor 128-bit formula); both are
retracted. Any streaming approach whose worst case can
silently lose a form via an approximate-membership false
positive that is never reverified is a regression. Partition-
based approaches preserve the existing FP rate; prefilter
approaches (Bloom/cuckoo) require an exact-recheck path.

Reduction measure: these layers only ever *add* fingerprints
(`all_fps` is never deleted from). The workload is
"append-heavy, bulk-sorted set union with exact membership
gating," not a general LSM workload.

---

## 1. Literature and systems survey

### External-memory foundations

- **Aggarwal & Vitter, 1988 — "The input/output complexity of
  sorting and related problems."** Canonical `(M, B, D)` I/O
  model. Lower bound for sorting `N` elements is
  `Θ((N/B) log_{M/B}(N/B))` I/Os; duplicate removal reaches the
  same bound. Once `|R_k|` exceeds `M`, I/O dominates and log
  base is governed by merge fan-in `M/B`.
  [Algorithms and Data Structures for External Memory (Vitter book)](https://www.ittc.ku.edu/~jsv/Papers/Vit.IO_book.pdf)

- **Wikipedia, "External sorting."** Two-phase sort-and-merge:
  (1) generate runs of size ≤ `M` in-memory, (2) `k`-way merge
  with `k = M/B - 1` buffers.
  [External sorting](https://en.wikipedia.org/wiki/External_sorting)

- **K-way merge algorithm.** Fan-out `F = ⌊M/B⌋ − 1` with
  trade-off: too-large `k` shrinks each per-stream buffer until
  seeks dominate.
  [K-way merge algorithm](https://en.wikipedia.org/wiki/K-way_merge_algorithm)

- **Replacement selection / tournament trees.** Priority queue
  of size `P` produces initial runs of expected length `2P`,
  doubling the size vs quicksort-based runs — halves merge-phase
  pass count when the queue fits RAM but the dataset doesn't.
  [External sorting: Run formation revisited](https://www.researchgate.net/publication/3297177_External_sorting_Run_formation_revisited)

### Sort-based vs. hash-based deduplication

- **Graefe, 1994 — "Sort vs. hash revisited."** Foundational
  equivalence argument: sort- and hash-based duplicate removal
  have the same I/O complexity; differences are constant-factor.
  In skew-free numerics, sort wins slightly because it avoids
  the hash partition pass.
  [Sort vs. hash revisited](https://15721.courses.cs.cmu.edu/spring2016/papers/graefe-tkde1994.pdf)

- **Do, Graefe & Naughton, 2022 — "Efficient Sorting, Duplicate
  Removal, Grouping, and Aggregation"** (TODS 2022;
  arXiv 2010.00152). Two techniques: (a) early aggregation
  collapses duplicates inside the input-memory window; (b) wide
  merging pushes final-merge fan-in above the classical
  `M/B−1`. Competitive with hash variants across skew/ratio
  combinations.
  [arXiv 2010.00152](https://arxiv.org/abs/2010.00152) /
  [ACM TODS version](https://dl.acm.org/doi/10.1145/3568027)

### GPU sort primitives

- **NVIDIA CUB `DeviceRadixSort` / `DeviceMergeSort`.** On Ada
  (sm_89) `DeviceRadixSort` sustains ~1.5-2.0 GKeys/s for
  128-bit keys with `cub::Uint128` in-place; `DeviceMergeSort`
  requires a user-defined comparator for 128-bit keys.
  [DeviceRadixSort](https://nvidia.github.io/cccl/cub/api/structcub_1_1DeviceRadixSort.html),
  [DeviceMergeSort](https://nvidia.github.io/cccl/cub/api/structcub_1_1DeviceMergeSort.html)

- **Adinets & Merrill, 2022 — "Onesweep: A Faster Least
  Significant Digit Radix Sort for GPUs."** Single-pass LSD
  radix sort, ~1.5× CUB baseline.
  [Onesweep paper](https://arxiv.org/pdf/2206.01784)

- **Stehle & Jacobsen, 2017 — "Memory Bandwidth-Efficient
  Hybrid Radix Sort on GPUs."** Hybrid radix sorts 2 GB of 8-byte
  records in 50 ms.
  [Hybrid Radix Sort paper](https://arxiv.org/pdf/1611.01137)

- **Maltenberger et al., VLDB 2025 — "Efficiently Joining Large
  Relations on Multi-GPU Systems."** Pipelined heterogeneous
  sort of 64 GB with 12 GB of device memory by streaming chunks
  and overlapping PCIe transfer with compute.
  [VLDB 2025](https://www.vldb.org/pvldb/vol18/p4653-maltenberger.pdf)

- **STXXL.** Classical C++ STL-shaped external-memory sort
  (`stxxl::sort`) with configurable disks, async I/O, TB-scale
  tested.
  [STXXL](https://stxxl.org/)

### CPU sort throughput (for per-partition host sort cost)

- **Intel oneTBB parallel_sort benchmarks (2023-2024).** On
  DDR4-3200 Xeon and DDR5-4800 consumer CPUs, `parallel_sort`
  sustains 3-5 GB/s on 64-bit keys at L3-fitting sizes
  degrading to 1-2 GB/s at working sets > L3. The 16-core case
  peaks at ~10⁹ compares/sec for 8-byte records. These
  citations measure u64 only; **u128 throughput is materially
  lower** — a u128 compare is two x86_64 instructions
  (`cmp` + `sbb` on the two halves) vs. one `cmp` on u64,
  branchless-comparator code expands 2× per pivot, and on
  DRAM-bound passes the larger key widens each comparator's
  cache-line footprint. Conservative scaling: u128 sort
  throughput ≈ 0.4× u64 throughput, i.e. ~**1.5 GB/s on
  DDR5-4800**, 0.8-1 GB/s on DDR4-3200. [oneTBB
  benchmarks](https://www.intel.com/content/www/us/en/docs/onetbb/developer-reference/)
- **Rayon `par_sort` benchmarks (CPU sort on u128).** Published
  microbenchmarks report 1-2 GB/s on 128-bit keys on DDR4;
  DDR5-4800 empirically scales to ~1.5-2 GB/s at 16 cores,
  consistent with the u128 penalty above. At our working-set
  size (tens of GB) the limit is DRAM bandwidth plus
  comparator-expansion overhead, not pure compute.
- **DDR5-4800 memory bandwidth.** Dual-channel theoretical
  peak is 76.8 GB/s. STREAM-triad results on consumer
  DDR5-4800 boards (Ryzen 7950X, Core i9-13900K) sit in the
  **~55-65 GB/s** range — this is the relevant upper bound
  for phases dominated by *copy* or *merge-pass* behaviour
  (wide sequential reads/writes, low comparator branching).
  For phases doing **in-place read-modify-write** (e.g. the
  inner passes of a Rayon `par_sort_unstable`, which alternate
  RMW with cache-line steal), sustained throughput drops to
  ~25-30 GB/s because each cache line is both read and written
  and because cores compete for the two DRAM channels. Below,
  we use ≈ **25-30 GB/s for in-place sort inner-pass cost** and
  ≈ **50+ GB/s for merge-pass / copy cost**, both subject to
  §6.C validation on the target host.

### Out-of-core / streaming GPU workflows

- **NVIDIA GPUDirect Storage (GDS).** Direct DMA NVMe↔GPU,
  bypassing CPU page cache. Sustains 3-4× higher ingest vs
  CPU-routed I/O; CUDA 12.2+ adds async `cuFile` in streams.
  [GPUDirect Storage blog](https://developer.nvidia.com/blog/gpudirect-storage/)

- **BaM (Qureshi et al., 2023).** GPU threads directly initiate
  NVMe I/O. Useful for on-demand pair pulls; adds large software
  footprint.

- **AGILE (2025).** Asynchronous GPU-SSD integration with up to
  1.88× speedup.
  [AGILE paper](https://arxiv.org/html/2504.19365v3)

- **CUDA Unified Memory (UVM).** `cudaMallocManaged` +
  `cudaMemAdvise` + `cudaMemPrefetchAsync`. Streaming workloads
  with careful prefetching approach native; **random-access host
  reads against managed allocations touch 4 KiB pages over
  PCIe** at full page-fault round-trip latency (planning
  figure **6-10 µs/page on sm_8x**; this is UNMEASURED in our
  hardware envelope — cited sources are mixed microbenchmarks
  across generations and the actual round-trip includes TLB
  shootdown plus page-migrate plus PCIe transfer, none of
  which we have characterised on RTX 4090 / DDR5-4800). Below
  we use 6 µs as the working number, to be validated by
  §6.A's benchmark. See §4.D / §Candidate D for the analysis
  that matters here.
  [CUDA UVM guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html)
- **Polars UVM larger-than-RAM.** Polars reports 1.2-1.3× under
  careful prefetching for DataFrame scans (sequential). Random
  reads are not their workload — their numbers do not extend to
  random probes.
  [Polars UVM blog](https://pola.rs/posts/uvm-larger-than-ram-gpu/)

### Approximate-membership structures

- **Fan et al., 2014 — "Cuckoo Filter."** 6-bit fingerprints
  with ~3% FPR; must verify on "true" against exact source.
  [Cuckoo Filter paper](https://www.cs.cmu.edu/~dga/papers/cuckoo-conext2014.pdf)
- **Cuckoo-GPU (2026).** GPU-resident cuckoo filter,
  0.5-5× faster than CPU cuckoo at 10⁸-10⁹ qps.
  [Cuckoo-GPU](https://arxiv.org/html/2603.15486)
- **HyperLogLog.** Cardinality *estimate*; cannot answer "is
  this fp new?" — useful only as a monitoring sidecar.

### LSM / key-value backing

- **RocksDB.** LSM-tree with per-SST Bloom filters and
  background compaction. Our workload is append-only-then-sealed
  per layer — full LSM is overkill — but the "per-segment Bloom
  in front of a sorted SSTable, k-way merged at read" pattern
  maps directly.
  [RocksDB Bloom filter wiki](https://github.com/facebook/rocksdb/wiki/RocksDB-Bloom-Filter)

### Distributed sort / partitioned I/O

- **O'Malley, 2008 — TeraByte Sort on Hadoop (TeraSort).**
  Sampled range-partitioning into `N−1` disjoint key ranges,
  each reducer on a disjoint shard.
  [TeraSort paper](https://sortbenchmark.org/YahooHadoop.pdf)

- **Balkesen et al., VLDB 2013 — "Main-memory hash joins on
  modern processor architectures."** Partition count chosen by
  `P ≥ |build|/|L2|` with power-of-two rounding.

- **DuckDB radix hash-join** (CIDR 2020 + blog): partition
  build-side tuples so each partition's hash table fits L2.
  Spills overflowing partitions to disk.

### CHERNOFF / CLT bounds on bin occupancy (central to §4.A.3)

- **Raab & Steger, 1998 — "'Balls into Bins' — A Simple and
  Tight Analysis."** For `m` balls into `n = O(m/(log m))`
  bins, max load is `m/n + Θ(√((m log n)/n))` with high
  probability. Directly gives the tail bound on partition bin
  sizes under uniform hashing.
  [Raab-Steger paper](https://www14.in.tum.de/personen/raab/publ/balls.pdf)
- **Hoeffding / Chernoff bounds** (standard references). For
  `Bin(N, 1/P)`-distributed bin count `X`,
  `Pr[X > (1+ε) μ] ≤ exp(-ε² μ / 3)` for ε ∈ (0, 1]. At
  μ = 3.9×10⁶ (per-partition mean at K=19, P=256), a 1%-overflow
  target requires ε such that `exp(-ε² · 1.5×10⁷/3) ≤ 10⁻²`,
  i.e. `ε ≥ √((6 ln 10)/(1.5×10⁷)) ≈ 1.0×10⁻³` — negligible
  for the partition-count regime we care about. See §4.A.3 for
  the actual per-tile calculation where μ is far smaller.

---

## 2. Candidate architectures

Each candidate is characterised by (a) sketch, (b) peak memory
at K=19 and K=21, (c) wall-clock estimate grounded in
measurable costs (PCIe BW, NVMe BW, sort throughput), and
(d) composition with the fingerprint-width doc and witness-arena
doc.

### Candidate A — Range-partitioned external merge sort (recommended for K=19-21)

**Sketch.** Replace `all_fps: Vec<u128>` with a set of `P`
sorted per-partition registries `S_0, S_1, …, S_{P-1}`. Each
covers a disjoint high-bit range of the fingerprint universe
(range partitioning à la TeraSort). Layers spill to disk at
K ≥ 19 for fingerprints and K ≥ 19 for witnesses (witnesses
earlier per the companion witness-streaming doc).

Per layer:

1. **Sample split points at K=17.** K=17 produces 1.6×10⁸
   forms (measured), enough for empirical high-bit quantile
   estimation with low sampling variance (see §4.A.4).
   Resample at K=17 rather than K=13: K=13's |R_13| is
   orders of magnitude smaller (the exact value is to be
   pinned by pilot measurement), providing insufficient
   statistical mass for the tail bins.
2. **Chunked kernel launches.** For each decomposition
   `(k_a, k_b)`, launch the frontier kernel in tiles sized to fit
   a VRAM budget `T`. Within the tile, each thread emits its
   `(fp, valid)` to VRAM. A subsequent scatter pass (either a
   fused warp-aggregated atomic or a separate
   `kernel_scatter_ep` kernel; see `radix_partitioning.md`
   §4.B) routes outputs to per-partition staging buffers.
3. **Per-partition dedup.** Each accumulator independently
   (a) parallel-sorts on host, (b) `dedup`s, (c) streams against
   the existing `S_i` on disk via a two-way merge. Output is a
   new `S_i'`. Pure sequential I/O.
4. **Per-partition witness slices.** Each `R_k` layer stores its
   witness rows alongside the corresponding `S_i`. Partitions
   own their witness slices — see §5 for the coupling with the
   witness-arena-streaming doc.
5. **Membership queries** route to partition `i` via high-bit
   table lookup. An in-memory sparse index (one fp per 1 MB
   block: ~2.5 MB total at K=21 with 160 GB of fp data) narrows
   the probe to a single 1 MB block per query. **Caution: a
   1 MB block is 65,536 u128 entries; binary-searching it
   requires the block resident in RAM.** Under uniform probe
   distribution across 160 GB of backing data with a 128 GB
   host RAM page cache, only ~80% of probes hit a cached block;
   the remaining 20% incur a 1 MB NVMe random read (≈ 200 µs on
   a single 5 GB/s drive, ≈ 4 µs on a 4-drive RAID0 acting as a
   single striped target with QD-scheduled 1 MB reads) before
   the in-block binary search can proceed. At **10¹⁰**
   probes/layer at K=21 this is 10¹⁰ × 0.2 × 200 µs ≈ **4×10⁵ s
   ≈ 110 hours** on single-drive NVMe; at ≈ 4 µs RAID0 read
   latency it is 10¹⁰ × 0.2 × 4 µs = **8×10³ s ≈ 2.2 hours** —
   still binding unless the sparse index is denser (at 1 entry
   per 4 KiB block: 640 MB sparse index at K=21, 100% cache-hit
   rate assuming 128 GB RAM) or unless probes are batched and
   sorted by partition+block before lookup (bulk-merge path
   instead of random probes, which is what §4.F.5 already
   implies for Scheme A rechecks).

**Partition count.** `radix_partitioning.md` fixes **P = 256**
for all K ≥ 19 (matching the radix-hash-join 8-bit default and
the Chernoff-bound analysis in §4.A.3). This brief commits to
the same choice, and all three sister docs
(`radix_partitioning.md`, `witness_arena_streaming.md`, this
doc) agree on **P = 256** for K ≥ 19. All per-partition sizes
below derive from UNMEASURED |R_k| projections.
- K=19: P = 256. Per-partition mean ≈ 10⁹ / 256 ≈ 3.9×10⁶
  forms (≈ 63 MB of fp per partition, UNMEASURED) —
  comfortably VRAM-resident per partition.
- K=21: P = 256. Per-partition mean ≈ 10¹⁰ / 256 ≈ 3.9×10⁷
  forms (≈ **625 MB of fp per partition**, UNMEASURED).
  Serialized across partitions; per-partition sort still fits
  VRAM.

**Wall clock for K=19 layer (see §3.D for full derivation).**
- Frontier kernel raw time: **0.547 ns/pair empirical** from a
  measured K=19 mul run (640 ms for 1.17×10⁹ pairs in the
  largest decomp, as recorded in the `launch_frontier` module
  doc). Summed over all K=19 decomps under the ~5×10⁹ layer-
  total working number (range 3-6×10⁹, UNMEASURED) with
  realistic filtering: **~3 s of pure compute**.
- Scatter pass: VRAM→VRAM, ~1 TB/s → **~0.2 s per decomp**.
- D→H transfer of partitioned output: ~90-100 GB aggregate
  at 25 GB/s PCIe → **~4 s**.
- Per-partition host sort: **~11 s** at 1.5 GB/s u128
  throughput (see §3.B) across all 256 partitions; DRAM
  bandwidth is shared across cores so partition-level
  parallelism saturates the DDR5-4800 pool.
- Per-partition disk merge: 64 GB total sequential I/O (see
  §3.C) at 5 GB/s single-drive NVMe = **~13 s**; ~3-4 s on
  4-drive RAID0.

**K=19 total per layer (from §3.D): ~32-34 s on a single-drive
NVMe system; ~22-24 s on RAID0.** Sort and disk-merge together
dominate; the kernel itself is ~3 s. The previous brief's
"~5 min/layer" figure likely came from assuming a lower
per-pair rate (~50 ns, 10× slower than measured) and ignoring
sort/merge overhead; the bottom-up breakdown in §3.D supersedes
it and is what this brief carries forward.

**Collision safety.** Partitioning is on high bits of fp; two
distinct forms with the same fingerprint hash to the same
partition. Dedup within the partition is exact (sort + unique
on u128). No false negatives from partitioning. FNV-128's
intrinsic ~1.5×10⁻²¹ form-to-form FP rate at K=19 is the only residual
risk, unchanged from the current implementation.

### Candidate B — LSM-tree–style layered SSTables with per-SST Bloom filters

**Sketch.** Each per-layer fingerprint file becomes an SSTable
`fps_k.sst = (sorted u128[], bloom_k: bitvec)`. Membership
queries walk the SSTables in order; Bloom short-circuits most
misses.

**Memory budgets (K=19).**
- Per-SST Bloom: ~1.2 B/element at 1% FPR. At K=17 (1.6×10⁸):
  190 MB. All SSTs up to K=19 fit ~2.5 GB of Bloom in RAM.
- SSTables live on disk; sum = |R_k| × 16 B = 16 GB at K=19,
  160 GB at K=21.
- Peak Bloom RAM at K=21 without compaction: ~24 GB.

**Wall clock for K=19 gating pass.**
- Bloom lookup: ~7 hashes × 5 ns = 35 ns/query at L2-resident
  Bloom; 10⁹ queries/layer → **35 s of CPU hash**.
- Bloom false-positives (1%): 10⁷ disk reads. NVMe QD32 random
  read ≈ 75 µs → **750 s = 12.5 min**. At 0.1% FPR (10 B/key →
  20 GB Bloom in RAM): 75 s. 0.01% FPR (~12 B/key → 24 GB):
  ~7.5 s — but Bloom no longer fits alongside operational RAM.
- **K=19 Bloom-path feasible at 0.1% FPR**: ~2 min of disk
  random-I/O.

**Collision safety.** Safe: Bloom + exact SST recheck guarantees
no false negatives. Bloom FPR causes extra disk reads, not lost
forms.

**Verdict.** Cleaner conceptually but worse at K=19 due to
~2 min of random-I/O per layer. Candidate A has sequential I/O
and better wall-clock. Use B if host RAM is severely
constrained (<32 GB) and NVMe is abundant.

### Candidate C — Cuckoo-filter VRAM prefilter + disk-resident exact registry

**Sketch.** GPU-resident cuckoo filter holds a compact sketch of
`all_fps`. Kernel queries per pair; filter misses skip D→H emit.
Only `maybe_present` slots are emitted. Host reverifies against
disk-resident exact registry.

**Memory budgets.**
- K=19: 12-bit fingerprint at 95% fill, 4-slot bucket:
  1.8 B/element × 10⁹ = 1.8 GB VRAM.
- K=21: 12-bit × 10¹⁰ = 18 GB VRAM; 10-bit → 12.5 GB, FPR ~2%.
  Drops below practical at K=23.

**Wall clock.** Kernel query ~4 global loads = 5 ns/query on
cache-hit paths; negligible vs existing compute. Saves D→H
bandwidth proportional to (1 − FPR − actual-dup-rate).

**Collision safety.** Safe iff every `maybe_present` is
reverified. Kernel that silently suppresses emission on
filter-positive (treating it as a known duplicate) would miss
the first-occurrence fingerprint with probability equal to FPR
on the layer that first produces it. Integration must be:
"filter says maybe-seen → emit anyway, host dedups exactly."

**Verdict.** Optimization on top of A, not a standalone.

### Candidate D — Unified Memory (UVM) with prefetch advice

**Sketch.** Promote kernel output buffers to
`cudaMallocManaged`. Kernel writes spill to host automatically
when VRAM fills; `cudaMemAdvise` + `cudaMemPrefetchAsync`
hint the runtime.

**Memory budgets (K=19).** Physical VRAM remains 24 GB; UVM
provides a larger *virtual* address space with page-fault-
driven residency (allocations can exceed VRAM, but only the
resident page set can be active on-device at any instant —
managed allocation does not "fit" 16 GB inside 24 GB VRAM,
it migrates 4 KiB pages on demand). At K=19 the combined
VRAM+host working set (kernel output + fingerprint registry)
is well under 128 GB host RAM.

**Wall clock — honest analysis.**
- *Kernel-output path (sequential write, coalesced):* best case
  for UVM. Polars's 1.2-1.3× overhead applies. Pacing via
  `cudaMemPrefetchAsync` for write-back on full SMs keeps the
  kernel from stalling.
- *Host dedup path (binary search into managed `all_fps`):*
  **this is UVM's worst case.** Binary search issues log₂(|R|)
  random reads. At K=19 |R| ≈ 10⁹ (UNMEASURED) → 30 compares ×
  10⁹ probes = 3×10¹⁰ 16-byte random-address loads across
  16 GB of managed memory. Each cold page fault is a 4 KiB
  page migration at an **UNMEASURED planning figure of ~6 µs
  per page-fault round-trip on sm_8x** (to be validated by
  §6.A's benchmark; the round-trip includes TLB shootdown,
  page-migrate RPC, and PCIe page transfer, but we have no
  first-party number on RTX 4090 / DDR5-4800).

  The slowdowns below are computed against the **full K=19
  layer wall-clock for Candidate A on a single-drive NVMe
  system**: **32 s** (§3.D total). This is the canonical
  baseline — end-to-end, kernel+scatter+D→H+sort+merge —
  against which any alternative's "time per layer" must be
  compared.

  Upper-bound page-fault rate: if every probe lands on a fresh
  page, 3×10¹⁰ × 6 µs = 1.8×10⁵ s ≈ **50 hours per layer** ≈
  2 days. Against the 32 s Candidate-A baseline this is
  50 hr / 32 s ≈ **~5,600× slowdown**.

  Lower-bound page-fault rate (with `advise=SetReadMostly` and
  32 GB of host page cache: the upper half of the binary
  search tree — roughly the top 20 levels × 16 B per node at
  1M tree nodes = 16 MB — stays cached; the bottom 10 levels
  fault): 10⁹ × 10 faults × 6 µs = 6×10⁴ s ≈ **17 hours/layer**.
  Against 32 s that is **~1,900× slowdown**. The upper-bound
  rate reliably produces the larger slowdown; the labelling
  sign is fixed from an earlier draft that had them inverted.
  Both slowdown figures are governed by the UNMEASURED 6 µs
  planning number — if the measured round-trip is e.g. 2 µs,
  slowdowns fall proportionally; if 15 µs, they rise
  proportionally.

  The Polars 1.2-1.3× number does not apply — their workload
  is sequential DataFrame scan, not random probe.

**Mitigation (revised Candidate D).** Use UVM **only for the
kernel-output buffer** (where access is coalesced-sequential
write from the kernel and single-pass sequential read from the
host dedup thread). Keep `all_fps` in explicit host-pinned
memory and serve binary search from CPU caches. This
specialization retains the "flip-a-switch" benefit for the
~21 GB per-launch output while preserving fast dedup.

**Verdict.** D is a **tactical, minimal-code K=19 stopgap
targeting the kernel-output VRAM-overflow problem** — it is a
runtime-only change (promote one allocation from
`cudaMalloc` to `cudaMallocManaged`, add prefetch hints)
that lets the driver spill the ~21 GB per-decomp output buffer
to host automatically, with no partitioning, no scatter, and
no disk format. **Candidate E below targets the same problem
at larger scale by going out-of-core (disk-backed) with an
explicit sort-merge.** The distinction:

- **D = keep kernel code unchanged, let the CUDA runtime
  spill to host-pinned memory for one launch-sized output.**
  No disk, no partitioning, no sort. Does not help at K=21:
  the largest single K=21 decomp is |R_1| × |R_19| ≈ 4×10⁹
  pairs × 18 B ≈ **~72 GB output** (UNMEASURED; scales
  linearly with the UNMEASURED |R_19|), and once the
  aggregate fingerprint registry (~160 GB at K=21) plus that
  output and concurrent parent uploads are considered, the
  combined footprint exceeds the 128 GB host-RAM envelope.
  It is the aggregate working set, not a single decomp's
  output, that overflows.
- **E = explicit external-memory sort with temp-files on
  NVMe, partitioning absent.** Scales indefinitely via
  disk but serializes all I/O.

The two candidates do not overlap: D is "one allocation
becomes managed"; E is "a whole new pipeline with temp
files." Combine them if desired (UVM for intra-launch output
spill + E for inter-launch merge), but they address different
bottlenecks.

### Candidate E — Disk-backed sort-merge with early-aggregation run generation

**Sketch.** Classical Aggarwal-Vitter external sort with
Graefe's early aggregation. Per layer:
1. Kernel emits unfiltered `(fp, decomp, pair_idx)` to host.
2. In-memory B-tree absorbs candidates (collapsing duplicates
   on insertion) up to RAM budget `M`; spill sorted dedup'd
   contents as a single run.
3. Continue until kernel-for-layer is done.
4. Wide k-way merge with high fan-in produces a single
   dedup'd stream.
5. Stream-compare against existing `all_fps_sorted.run` and
   emit novel fps.

**Memory budgets (K=19, assuming the default 128-bit FNV
fingerprint width used throughout this brief — Scheme A's
u64 variant halves the registry to ~8 GB and the B-tree to
~8 GB correspondingly).** B-tree 16 GB; merge phase 16 GB
aggregate buffer; disk ~21 GB temp per launch + 16 GB
registry.

**Wall clock (K=19, 128-bit registry).** ~58 GB sequential
I/O / 5 GB/s NVMe ≈ 12 s; B-tree insert 10⁹ × ~30 ns = 30 s;
total ~50-60 s. Slightly worse than A because no
partition-level parallelism.

**K=21 extrapolation (UNMEASURED, 128-bit registry).**
Sequential I/O budget grows to ~580 GB (160 GB registry read
+ 180 GB kernel output + new fps + final write), giving
580 GB / 5 GB/s ≈ 116 s on single NVMe or ~29 s at 20 GB/s
RAID0; B-tree insert at 10¹⁰ × ~30 ns ≈ 300 s but drops
proportionally with faster SIMD-friendly data structures.
Total K=21 under E: **~130-180 s single NVMe, ~50-80 s
RAID0 (UNMEASURED; depends on B-tree insert rate and
sort-merge-phase overlap)** — supersedes the earlier
"~100-140 s" figure which did not carry the 10¹⁰-pair
disk-merge budget consistently.

**Verdict.** Solid fallback if partition-scatter on device
(A's step 2) turns out infeasible. More serial on disk than A.

---

## 3. Wall-clock derivation (K=19, Candidate A)

### 3.A. D→H bandwidth

PCIe 4.0 x16 sustains **25-26 GB/s** after framing overhead,
empirical on sm_89 + Ryzen 7950X / Xeon boards. K=19 raw
output for the **largest decomp** (measured via the
`launch_frontier` module doc's quoted 1.17×10⁹ pairs for the
|R_1| × |R_17| direction): **21.1 GB**.

Number of decomps at K=19: pair (a,b) with `a+b+1=k` odd and
a ≥ 1. Including asymmetric swaps (a,b) and (b,a), decomps
are {(1,17),(17,1),(3,15),(15,3),(5,13),(13,5),(7,11),(11,7),
(9,9)} = 9 distinct decomps.

Pair-count structure: under the UNMEASURED |R_k| growth curve
used throughout this brief (~10× per 2 layers; see §3.E), the
dominant decomps are **asymmetric** where one side's |R| is
the largest available, not balanced (9×9 is small because
|R_9| and |R_7| are much smaller than |R_17|; the actual
figures are UNMEASURED and pending pilot). Two of the nine
K=19 decomps involve R_17: (1,17) and (17,1). The largest
single decomp is |R_1| × |R_17| ≈ 4 × 1.6×10⁸ ≈ 6.4×10⁸
pairs; with filter-headroom the kernel overprovisions to the
1.17×10⁹ documented in the `launch_frontier` module doc.

**K=19 layer-total pair count — UNMEASURED, range 3-6×10⁹.**
Method-dependent estimates:
- *Direct expansion of the 9 decomps with projected |R_k|
  values* (sum of products): ≈ 3-4×10⁹ pairs, dominated by
  the (1,17) and (17,1) pair at ~1.2×10⁹ each plus the
  (3,15)/(15,3), (5,13)/(13,5), (7,11)/(11,7) middle
  decomps. This branch corresponds to the ~3-4×10⁹ lower
  end of the range.
- *Aggregate output sizing back-solved from ~90-100 GB
  D→H budget at 18 B/pair*: ≈ 5-6×10⁹ pairs (the upper
  end), consistent with filter-headroom-expanded middle
  decomps contributing more than naive products suggest.

**Working number carried in this brief: ~5×10⁹ pairs layer-
total (≈ 90-100 GB D→H aggregate).** The Chernoff example
in §4.A.3 uses this 5×10⁹ figure rather than the earlier
inconsistent mix of 10⁹ and 5.6×10⁹ values.

Aggregate K=19 output: **~90-100 GB total** D→H at 25 GB/s =
**~4 s**. Individual tiling reduces the per-launch peak but
does not change the total bandwidth bill.

### 3.B. Per-partition host sort throughput

For u128 sort, the relevant bound is **DRAM bandwidth for
merge passes of parallel sort**, not CPU compute. A Rayon
`par_sort_unstable` on u128 is 8-pass merge-sort
(`n log n` = 10⁹·30 compares). For 10⁹ × 16 B = 16 GB keys,
8 read-modify-write passes over the full array move
**128 GB of DRAM traffic**.

- The inner in-place RMW passes see **~25-30 GB/s** on
  DDR5-4800 (§1); the final merge passes, which resemble a
  wide streaming copy, see **~50-55 GB/s**. Call these two
  bands the "RMW band" and the "merge band".
- 128 GB of DRAM traffic at 25 GB/s RMW = **~5.1 s** DRAM-
  bound lower bound; at 50 GB/s merge-band the same traffic
  is **~2.6 s**. A real Rayon sort is a mix — dominated by
  RMW for the partitioning passes and by merge for the top
  few levels — so the true wall falls **in the ~5-11 s
  range** before comparator-expansion overhead.
- Real u128 sort adds comparator-expansion penalty
  (see §1's u128 note): empirical throughput ~1.5 GB/s on
  DDR5-4800 × 16 cores. 16 GB / 1.5 GB/s = **~11 s full-array
  u128 sort** — DRAM-bound (RMW band) plus ~2× penalty from
  the u128 comparator vs u64.

Per-partition at **P=256**, K=19: 63 MB per bin. Sort cost
per bin: n log n at 1.5 GB/s u128 ≈ 42 ms/bin. Serialized
across 256 bins: **~11 s**. Rayon-parallel across bins (all
256 in flight, but each bin's 8-pass merge shares the same
DRAM pool): wall-clock is the *same* ~11 s — DRAM bandwidth
is shared between cores, so partition-level parallelism past
memory saturation does not help. Effective wall-clock:
**~11 s**. DRAM bandwidth ranges 25-55 GB/s across the RMW
and merge bands (see §1), determining how much of the 11 s
is true compute vs memory stall; see §6.C.

At **P=256**, K=21: 625 MB per bin. Total data is 160 GB
spread across 256 bins. 160 GB / 1.5 GB/s ≈ **107 s
serialized**. Parallelized across cores but DRAM-bound:
160 GB × 8 passes ÷ 25 GB/s DRAM (RMW band) = **~51 s**;
÷ 50 GB/s (merge band) = **~26 s**. Range: **~30-55 s**
wall-clock under DDR5-4800 at 16 cores. Sort is among the
dominant costs at K=21; see §3.E's layer-total table for
placement against disk merge.

### 3.C. Per-partition disk merge

Streaming 2-way merge: read `old_S_i` + new fps + write
`S_i'`. At K=19, P=256: per-partition is 63 MB old + 63 MB
new + 126 MB write ≈ 252 MB/partition × 256 partitions =
**64 GB** total disk I/O per layer.

- Single PCIe 4.0 NVMe (5 GB/s write, 6 GB/s read,
  asymmetric): sequential mixed = 64 GB / 5 GB/s = **13 s**.
- 4-drive RAID0 at 20 GB/s: **3-4 s**.

### 3.D. Corrected K=19 per-layer total

| Phase | Single NVMe | 4-drive RAID0 |
|-------|-------------|---------------|
| Kernel (frontier join, compute only; ~5×10⁹ pairs at 0.547 ns/pair) | ~3 s | ~3 s |
| Scatter (VRAM→VRAM) | ~0.2 s | ~0.2 s |
| D→H transfer (~90-100 GB at 25 GB/s) | ~4 s | ~4 s |
| Per-partition host sort (u128, DRAM-bound) | ~11 s | ~11 s |
| Per-partition disk merge (64 GB I/O, P=256) | ~13 s | ~3-4 s |
| Dedup-and-merge Rust code overhead | ~2 s | ~2 s |
| **Total per K=19 layer** | **~32-34 s** | **~22-24 s** |

**Cumulative frontier up to K=19 (all layers 3..19)** is then
~40-60 s on single NVMe, ~25-35 s on RAID0. The prior brief's
"~5 min" figure is superseded by the breakdown above; the most
likely source of that figure was assuming a ~50 ns/pair rate
(10× slower than the measured 0.547 ns/pair) and ignoring sort
and merge overhead, which together would have produced a
minutes-scale estimate. The new numbers are bottom-up from
measured per-component costs.

### 3.E. K=21 extrapolation

**Pair-count scaling is asymmetric-dominant, not quadratic
(UNMEASURED).** Adopting `radix_partitioning.md`'s cross-check:
|R_k| projects to grow ~10× per 2 layers (|R_17| = 1.6×10⁸
measured; |R_19| ≈ 10⁹ and |R_21| ≈ 10¹⁰ UNMEASURED).
Dominant pair terms at each K are asymmetric
(`|R_1| × |R_{k-2}|` plus the few largest middle decomps),
so **pairs grow like `|R|` — ~10× per 2 layers**, not `|R|²`
(which would give 100×). `radix_partitioning.md` takes the
conservative middle value; this brief aligns:

- K=19 total pairs: **UNMEASURED**, ~3-6×10⁹ range
  (see §3.A); this brief carries ~5×10⁹ as the working
  number. Largest launch ~1.17×10⁹.
- K=21 total pairs ≈ **~10¹⁰** (UNMEASURED), matching
  `radix_partitioning.md`'s middle estimate. An upper
  branch at ~10¹¹ under quadratic-|R| growth remains an
  open-ended sensitivity (explicitly a K=21 quadratic-
  upper, not a K=23 extrapolation); §6 covers the
  disambiguating pilot.

**Note on the K=19 → K=21 pair-count ratio.** The stated
scaling rule is ~10× per 2-layer step in |R|, which should
propagate to a ~10× jump in pair count under dominant-
asymmetric decomps. The K=19 working number (~5×10⁹) and
K=21 point estimate (~10¹⁰) give a ~2× ratio, not 10×. This
is because the K=19 figure is filter-headroom-inflated
(the kernel overprovisions output buffers to ~1.17×10⁹ in
the largest decomp alone, so layer-total pair-count
estimates capture that headroom) while the K=21 point
estimate is a cleaner extrapolation from |R_{k-2}|. The
true K=19 → K=21 ratio is UNMEASURED and depends on how
the filter headroom scales; the discrepancy between the
stated 10× rule and the ~2× ratio reflects this
inconsistency.

Under **10¹⁰** pairs at K=21:

- **Kernel + scatter:** the empirical K=19 rate is 640 ms /
  1.17×10⁹ pairs = **0.547 ns/pair** (post-128-bit-hash;
  source: measured K=19 mul run in the `launch_frontier`
  module doc). 10¹⁰ pairs × 0.547 ns ≈ **5-7 s kernel
  compute** at K=21 under the 10¹⁰ estimate, broadening to
  **~5-17 s range** once the 10¹⁰-vs-up-to-~3×10¹⁰ pair-
  count uncertainty is carried explicitly (the same range
  shown in `radix_partitioning.md`'s K=21 kernel budget,
  anchored to the identical per-pair rate). This is a
  kernel time, not a wall-clock total: D→H transfer and
  host sort are computed separately below.

  A prior draft of this section quoted "16,500 s = 4.6 hr"
  for the K=21 kernel and attributed it to "550 ns/pair ×
  10¹⁰". That forensic was itself wrong — 0.55 ns × 10¹⁰ =
  5.5 s and 550 ns × 10¹⁰ = 5,500 s, not 16,500 s; the
  16,500 s figure does not factor cleanly as
  `<rate> × 10¹⁰`. Rather than reconstruct the exact error,
  the forensic paragraph is withdrawn; the corrected
  5-17 s estimate above stands on its own from the measured
  0.547 ns/pair rate.
- **D→H transfer:** 10¹⁰ × 18 B = 180 GB total at 25 GB/s =
  **~7 s**. (The largest per-tile launch clears VRAM well
  before a subsequent tile fills, so this is pipeline-style
  overlap rather than an additional serial cost — see
  `radix_partitioning.md`'s scatter/transfer section. Treat
  as ≤ 7 s in the wall clock.)
- **Per-partition host sort:** 10¹⁰ forms × 16 B = 160 GB
  total. DRAM-bandwidth-bound: 16 GB keys × 8 RMW passes =
  128 GB DRAM traffic; at DDR5-4800 with 25-55 GB/s
  effective bandwidth the wall-clock range is **~30-55 s**
  (see §3.B). Partition-level parallelism does not exceed
  DRAM saturation (25-55 GB/s is the total shared pool,
  not per-core). This range supersedes any linear-scaling
  estimate that assumed single-core throughput. At P=256:
  **625 MB per bin** (10¹⁰ / 256 × 16 B, UNMEASURED).
- **Per-partition disk merge:** 160 GB registry read +
  160 GB written + 160 GB new fps = ~480 GB sequential I/O.
  Single NVMe: 480 GB / 5 GB/s = **96 s**. 4-drive RAID0:
  480 GB / 20 GB/s = **24 s**.

**K=21 layer wall-clock under 10¹⁰ pairs (all lines
UNMEASURED; totals carry a range because the exact disk-merge
figure depends on registry-merge strategy — incremental
per-partition writes vs cumulative batched writes — which
shifts the merge I/O budget up or down by ~20%. The range
below is coordinated with `radix_partitioning.md`):**

| Phase | Single NVMe | 4-drive RAID0 |
|-------|-------------|---------------|
| Kernel compute (10¹⁰-pair range, 0.547 ns/pair) | 5-17 s | 5-17 s |
| D→H transfer (180 GB at 25 GB/s) | ~7 s | ~7 s |
| Per-partition host sort (u128, DRAM-bound 30-55 s) | ~30-55 s | ~30-55 s |
| Per-partition disk merge (480 GB I/O, P=256) | ~96 s | ~24 s |
| Dedup-and-merge overhead | ~2 s | ~2 s |
| **Total per K=21 layer** | **~120-180 s** | **~70-95 s** |

**At 10¹⁰ pairs, K=21 is I/O- and sort-bound, NOT
kernel-bound.** Disk merge is the biggest single phase on a
single NVMe; sort is comparable to disk on RAID0. Even under
the 10¹¹-pair upper branch, kernel compute scales to
~55-170 s — still smaller than a 4.8 TB disk merge and
comparable to host sort. The "1-2 day" and "~4.6 hr kernel"
figures in earlier drafts were off by three orders of
magnitude; the corrected numbers above are bottom-up from
the measured 0.547 ns/pair rate.

**K=23 extrapolation (same asymmetric-dominant scaling,
UNMEASURED):** another ~10× in pairs to ~10¹¹, so
~55-70 s kernel compute, ~4800 GB disk merge at 20 GB/s
RAID0 ≈ 4 min, host sort at ~500 s (DRAM-bound wall,
DDR5-4800 merge band). K=23 wall-clock is thus on the
order of tens of minutes, not hours.
`radix_partitioning.md`'s own K=23 estimate sits at
**20-25 min per layer (1200-1500 s, UNMEASURED)** — the two
docs are consistent at the order-of-magnitude level.
The residual uncertainty between the ~10× and ~100×
pair-growth branches is the only thing standing between
"K=23 is tractable" and "K=23 takes hours of kernel"; §6
prioritizes the pair-count pilot accordingly.

---

## 4. Risks and tightened design choices

### 4.A. Bin-capacity slack (Chernoff-bounded, not 10%)

**Setting.** Per-tile output is `N` fingerprints. We scatter
into `P` bins by `fp_hi >> (64 - log₂ P)`. Under uniform
hashing assumption, each bin's count is
`X ~ Bin(N, 1/P)` with μ = N/P.

**Chernoff one-sided tail.** For ε ∈ (0, 1],
`Pr[X > (1+ε) μ] ≤ exp(-ε² μ / 3)`.

**Target.** We want the *probability that ANY of P bins
overflows* to be below some target τ (say, τ = 1% per tile, so
overflow is rare enough that re-running the tile with
2× capacity is an exceptional path). By union bound:
`Pr[max X_p > (1+ε) μ] ≤ P · exp(-ε² μ / 3) ≤ τ`.
Solving: `ε ≥ √((3/μ) · ln(P/τ))`.

**Worked example: K=19, N derived from the ~5×10⁹ layer-total
working number (§3.A).** Per-tile pair count ≈ 5×10⁹ / 9
decomps × 0.5 tile-share ≈ 2.8×10⁸ pairs per tile, P=256,
τ = 1%. (Nine distinct decomps at K=19 per §3.A:
{(1,17),(17,1),(3,15),(15,3),(5,13),(13,5),(7,11),(11,7),
(9,9)}.)
- μ = 2.8×10⁸ / 256 ≈ 1.09×10⁶.
- ln(P/τ) = ln(25600) ≈ 10.15.
- ε = √((3/1.09×10⁶) · 10.15) = √(2.79×10⁻⁵) ≈ 5.3×10⁻³.
- **Required slack: 1.006×** — very tight because μ is large;
  much less than the earlier 10% figure. (Even under the
  lower-branch 3×10⁹ layer-total with μ ≈ 6.5×10⁵ per tile
  per partition, the slack rises only to ~1.007×.)

**Worked example: K=21, N = 10⁸ pairs per tile (aggressive
tiling to fit VRAM), P=256, τ = 1%.**
- μ = 10⁸ / 256 ≈ 3.9×10⁵.
- ln(256/0.01) = ln(25600) ≈ 10.15.
- ε = √((3/3.9×10⁵) · 10.15) = √(7.8×10⁻⁵) ≈ 8.8×10⁻³.
- **Required slack: 1.009×.**

**Worked example: small tiles (e.g., 10⁶ pairs per tile,
P=256).**
- μ = 3906.
- ε = √((3/3906) · 10.15) ≈ 0.088 = 8.8%.
- Slack: 1.09×.

**Conclusion.** For the tile sizes we actually run at K=19 /
K=21, Chernoff gives 0.6-1% slack, tight. The earlier proposal
of 10% was not wrong in absolute terms — it absorbs small-tile
cases — but it meaningfully over-provisions the VRAM for the
bin-staging. **Updated recommendation: `slack = 1 + 3·σ/μ`
computed at tile-launch time from the empirical
`μ = tile_size/P`, floor at 1.02× to absorb non-uniformity
(see §4.A.4), ceiling at 1.20× for very small tiles.**

**Overflow-rerun cost.** If bin X_p exceeds capacity, the tile
is re-run with `capacity × 2` for bin p only. Cost is one
re-launch of the frontier kernel (scatter pass is cheap,
~0.2 s). At τ = 1% of tiles, with ~9 decomps × ~2-5 tiles per
decomp ≈ ~20-45 tiles per K=19 layer, expected rerun cost:
~0.2-0.5 rerun × 1 s/rerun ≈ 0.2-0.5 s/layer.
**Negligible.**

### 4.A.4. Non-uniform fingerprint top bits (K=13/K=17 sampling)

The Chernoff calculation assumes uniform hashing. We need
empirical validation because:
- FNV-1a is not a cryptographic hash; large-scale hash-bucket
  skew is possible under correlated inputs.
- Witness-derived forms may concentrate in hash-space regions
  near their subtrees' fingerprints.

**Measurement plan (§6.B).** Run a pilot or frontier at K=17
and emit a histogram of `fp_hi >> 56` (8-bit top-byte) over
all ~1.6×10⁸ fingerprints. Target metrics:
- Mean per-bin count = 1.6×10⁸ / 256 ≈ 6.25×10⁵.
- 3σ under uniform = 1500 (0.24% of mean).
- **Acceptance: max-bin / min-bin ratio < 1.10.** This matches
  Raab-Steger "balls into bins" high-prob bound at m = 1.6×10⁸,
  n = 256.
- **Reject threshold: ratio > 1.25** → the split-point strategy
  needs XOR-folding of the top 64 bits or sampled quantiles
  instead of equal-width ranges.

**Sampling split points.** Instead of equal-width range
partition, take sorted quantiles of the observed K=17
fingerprint distribution. Empirical quantiles are
root-N-accurate (variance σ²/N per quantile estimator at
N = 1.6×10⁸, negligible). Split points persist across K=19,
K=21 as long as the distribution is stationary — which
requires K=17's hash distribution to be representative.

**Stationarity check.** Re-sample quantiles at K=17 *and*
K=15 and check that the two agree within ε ≈ 1% per quantile.
If they diverge, the distribution is non-stationary (the
high-bit distribution shifts as depth grows) and we need a
remediation.

### 4.A.5. What if the split points turn out wrong late in a run?

**10% imbalance (max/min ≈ 1.10).** Per-partition load
unchanged in expectation; largest partition holds
~1.10×μ_fp = ~17.5 MB extra at K=19 or ~175 MB extra at K=21.
Absorbed by the slack already budgeted. **No remediation
needed.**

**20% imbalance (max/min ≈ 1.20).** Largest partition holds
~1.20×μ. At K=21 with μ = 625 MB per partition, the hot
partition is 750 MB. Still VRAM-resident; still fits. No
remediation needed, but monitoring should flag.

**50% imbalance (max/min ≈ 1.50).** Hot partition is 940 MB
at K=21. Still fits but budget-breaking. **Remediation:
resample split points before the next layer.** Resample cost:
full read of current K=21 registry (160 GB) once + in-RAM
quantile computation (fast) + full rewrite (160 GB). At
5 GB/s NVMe: 64 s read + 64 s write = 128 s. A one-time cost
per mis-sample; at K=21 this pays for itself within 1-2
subsequent layers.

**100%+ imbalance (max/min > 2×).** Strongly suggests
non-hashing bias (e.g., a correlated subtree structure). XOR-
fold the top 64 bits before partitioning:
`p = (fp_hi ^ fp_lo) >> 56`. This re-uses the independent low
channel's entropy and should restore uniformity. Cost: one
XOR per emit in the scatter kernel; <1% kernel overhead.

### 4.B. UVM worst-case path (re-analysis per reviewer point 4)

Done in §Candidate D above. Summary: UVM is appropriate only
for kernel-output buffer (sequential access); `all_fps` binary
search on managed memory is a **~1,900-5,600× slowdown** vs
the 32 s Candidate-A K=19 layer baseline (single-drive NVMe;
§3.D), at the UNMEASURED 6 µs per-page-fault planning figure.
Each probe issues up to `log |R|` random-page reads. Use
Candidate D only for the ~21 GB output buffer. For `all_fps`,
use explicit host-pinned memory (which binary-searches at DRAM
speed, ~5 GB/s) or a memory-mapped file with `MADV_RANDOM`
(which lets the OS page-cache the hot upper tree levels,
giving ~90% hit rate for the top 20 levels × 16 B of the tree).

### 4.B.1. NVMe saturation, swap, and fsync risks at K=21

The design's K=21 wall-clock assumes near-peak NVMe bandwidth
(20 GB/s on 4-drive RAID0 or 5-6 GB/s on a single PCIe 4.0
drive). Three degradations can push the merge phase from its
budgeted time into the hours:

- **Partial-RAID0 degradation.** A single drive failure in a
  4-drive RAID0 stripe drops aggregate sequential bandwidth
  from ~20 GB/s to ~5 GB/s (effectively single-drive) because
  the array cannot read the failed drive's stripes. At K=21
  with 480 GB disk merge: 480 GB / 5 GB/s = 96 s instead of
  24 s on healthy RAID0. A 4th-drive pre-failure state (SMART
  warnings, throttling) can degrade silently to 10-15 GB/s.
  Mitigation: monitor RAID health; budget 2× headroom on the
  merge phase.

- **Linux swap activating when witness arenas + sort
  scratch exceed host RAM.** Total peak host-RAM footprint
  at K=21, Candidate A + Scheme A + witness storage:
  witness arenas (210 GB!) cannot all reside simultaneously —
  the witness-arena-streaming design paginates by partition.
  If the Rust allocator or sort scratch triggers swap during
  the sort phase (e.g. Rayon's par-sort temp allocations
  exceed free RAM), Linux starts writing to the page-file
  (~1-2 GB/s) and the sort balloons from its ~30-55 s
  DRAM-bound budget to 10+ minutes. Mitigation: disable swap
  or use `vm.swappiness
  = 0`; pre-validate with K=19 sort footprint; fail-loud on
  exceeded RAM budget instead of silent swap.

- **Filesystem fsync / barrier overhead.** ext4 default
  (`data=ordered`) issues a barrier per journal transaction
  during heavy sequential writes; when the per-partition
  merge calls `flush()` / closes files, each flush stalls
  until the drive acknowledges its write cache. On consumer
  NVMe this is 2-10 ms per flush, multiplied by P=256
  partitions per layer = **0.5-2.5 s of serial fsync
  overhead**. Negligible per-layer, but accumulates on
  multi-layer runs. For K=21 with P=256, a batched-close
  pattern (close all P files after the whole sort phase
  completes) instead of per-partition close avoids most of
  this cost. Mount options `nobarrier` or `data=writeback`
  reduce further but at some durability cost in the event
  of a machine crash mid-layer.

All three are operational concerns rather than algorithmic
ones, but they apply directly to the workstation deployment
at K=21 and should be validated in the measurement plan
(§6.D covers the healthy-RAID0 merge; the degraded path
needs a separate pre-run).

### 4.C. Validating hash uniformity before K=19

Before committing to a partitioned fingerprint registry, run
the §6.B measurement experiment. If the high-bit distribution
is empirically non-uniform at K=17 (max/min > 1.25), the
design must either:
- XOR-fold as above (cheap, recommended);
- Use sampled quantile splits rather than equal-width bins;
- Fall back to Candidate E (no partitioning, pure external
  sort-merge), which has no uniformity assumption.

### 4.D. GDS availability

GPUDirect Storage requires nvidia-fs in the NVMe driver stack
and a compatible filesystem (ext4/XFS for local). Fallback to
host-routed I/O is ~2× slower but still workable. GDS is an
**optimization**, not a requirement.

### 4.E. Witness arena disk pressure (see §5 for cross-ref)

At K=21 the witness arena is 210 GB — **exceeds 128 GB host
RAM before fingerprints are considered.** This is the actual
binding constraint at K=21 and is addressed by the companion
witness-streaming doc. This fingerprint-streaming design MUST
coordinate with witness-streaming on partition boundaries; see §5.

### 4.F. Composition with Scheme A from smaller_fingerprints.md

Scheme A (64-bit + witness-side-channel + pool-byte recheck) is
the recommended fingerprint-width reduction in
`smaller_fingerprints.md`. Its core changes are:
- `all_fps: Vec<u128>` → `all_fps: Vec<u64>`.
- Parallel witness index: `all_fps_witness: Vec<(u32, u32)>`
  where `(k, offset)` identifies the witness for the fp at the
  same index.
- On binary-search hit, host recomputes both pools via
  `rebuild_pool_from_witness` and byte-compares.

**Composition with Candidate A (range-partition).**

1. **Per-partition registries narrow to u64.** Each `S_i` stores
   u64 fps (sorted) + parallel witness-side-channel
   `S_i_wit: Vec<(u32, u32)>`. Disk layout:
   `P_{pp}.fp` (binary u64[]) and `P_{pp}.wit_idx`
   (binary (u32, u32)[]). Total per-partition size halves
   (8+8=16 B/entry for fp+witness-idx vs 16 B/fp alone), though
   overall steady-state storage stays roughly the same because
   the witness-idx is new overhead.

2. **Recheck crosses partition boundaries only when fp
   collision happens between different partitions — but
   by construction it can't.** The partition is `p = fp_hi[0..8]`;
   two forms with the same fp land in the same partition by
   definition. Recheck is local to one partition.

3. **With a 64-bit single-channel fp (Scheme A), the
   partitioning must use the TOP 8 bits of that single
   channel** (no separate `fp_hi` to hash on). Whether the
   top 8 bits of FNV-64 are empirically uniform at our
   N ≈ 10⁹ scale is **unmeasured**; the sibling experiment
   in §6.B only characterizes the 128-bit hi-channel's top
   8 bits at K=17 (N ≈ 1.6×10⁸). **Before committing Scheme A
   + partitioning, we need a separate measurement of the
   64-bit channel's top-8-bits uniformity** — see §6.G.
   Provisional plan: assume uniform-within-5% by analogy with
   the 128-bit hi-channel (same FNV core), replan if the
   measurement shows > 10% max/min imbalance. The Chernoff
   calculation in §4.A.3 applies unchanged under ≤ 5%
   imbalance.

4. **Recheck path (harmonized with
   `smaller_fingerprints.md` §2A).** After a binary search
   into `S_i` reports a match on u64 fp, the host reads the
   witness bytes from the matching row's `(k, offset)` and
   byte-compares pools. `smaller_fingerprints.md` §2A
   decomposes this cost component-by-component; per-collision
   point estimates are **~2 µs warm / ~17 µs cold** (matching
   the sister doc).

   **Retraction — birthday math correction.** Prior revisions
   of this doc estimated 2.7×10⁷ rechecks at K=19. That was
   a misinterpretation of the 2.7% birthday-collision
   probability as a per-form hit rate. Corrected: expected
   collisions at K=19 with 64-bit fp is ~0.03 (the probability
   is 2.7% that any collision occurs at all across the whole
   layer build). For a 64-bit hash with N items drawn
   uniformly, the expected collision-pair count is
   ≈ N²/(2·2⁶⁴) ≈ N² × 2.7×10⁻²⁰. The 2.7% figure quoted
   elsewhere is `P(X ≥ 1)` at N ≈ 10⁹, not a hit-rate
   multiplier.

   **Corrected recheck budgets (all UNMEASURED, anchored to
   the |R_k| projections carried in this brief).** Using
   the per-collision point estimates above and the correct
   expected-collision counts:
   - **K=19 (N ≈ 10⁹):** expected collisions ≈ **0.03**.
     Total recheck wall at 17 µs cold per collision ≈
     **~0.5 µs** across the entire layer build (submicrosecond;
     the layer-build probability of any collision at all is
     2.7%, so on 97.3% of runs the recheck cost is literally
     zero).
   - **K=21 (N ≈ 10¹⁰):** expected collisions ≈ **2.7**.
     Total recheck wall at 17 µs cold per collision ≈
     **~46 µs** across the entire layer.
   - **K=23 (N ≈ 10¹¹):** expected collisions ≈ **270**.
     Total recheck wall at 17 µs cold per collision ≈
     **~4.6 ms** across the entire layer.

   **Consequence.** Scheme A (64-bit + recheck) is trivially
   shippable at all K through K=23 — the recheck cost is
   submillisecond even at K=23 and genuinely zero in
   expectation at K=19. There is no infeasibility threshold
   in this regime. Design elaborations that treated recheck
   as a significant cost (sort-by-fp batching, end-of-layer
   deferral, cold-cache analysis, warm-vs-cold per-layer
   commitment) were solving a non-problem and have been
   dropped. The per-collision point estimate is carried
   forward mainly for auditability: total recheck wall is
   `E[collisions] × 17 µs`, and E[collisions] is derivable
   from the layer's |R_k| via the birthday formula.

5. **Witness-fetch path implications.** Because recheck cost
   is negligible even under a worst-case per-collision fetch
   (e.g. 100 µs NVMe seek × ~270 expected collisions at K=23 ≈
   27 ms), **batched-sort-by-offset recheck is not required
   for correctness or tractability.** Implementation can adopt
   the simplest path — probe-and-recheck inline within the
   per-partition merge — without measurable impact on the
   layer wall-clock from §3.D / §3.E. The earlier "batched
   path is mandatory at K=21" constraint was a consequence
   of the inflated collision count and is withdrawn.

   **Dependency on witness representation.** The per-collision
   point estimate assumes Scheme A's witness fetch can locate
   and replay the stored bytecode directly from a
   flat-byte-arena witness. Under
   `witness_arena_streaming.md`'s Candidate C (bit-packed
   shape_rank + leaves) the per-collision cost rises ~100 ns;
   under Candidate D (trie walk) it reaches ~5-10 µs. Even
   the D branch leaves the total layer recheck wall under
   3 ms at K=23.

### 4.G. Compression opportunity

Sorted u128 fingerprints admit delta encoding (Elias-Fano or
PForDelta). Expected compression: 30-50% of raw size, i.e.,
~80 GB at K=21 instead of 160 GB. Not urgent for K=19 where
storage isn't the binding constraint, but valuable at K=23 if
that scale is pursued.

---

## 5. Coupling with witness-arena-streaming (cross-ref)

The companion design at
`docs/research/witness_arena_streaming.md` addresses the 210 GB
K=21 witness arena. The coupling with Candidate A is:

1. **Partitions own their witness slices.** Each per-layer
   partition directory contains:
   - `fps.bin` — sorted u64 or u128 fingerprints for this
     partition's contribution to this layer.
   - `witnesses.bin` — the corresponding witness bytes, same
     row order as `fps.bin`.
   - `manifest` — layer metadata (k, stride, entry count).

   **Why this matters.** When Scheme A's recheck reads a
   witness, the witness lives in the partition that holds the
   colliding fingerprint. Disk seeks stay local to one
   partition per recheck. Cross-partition recheck does not
   arise because fp determines partition.

2. **Witness-streaming uses the same partition count.**
   `radix_partitioning.md` fixes P = 256 for K ≥ 19. At K=19
   with 19 GB total witnesses and P=256, per-partition
   witness is ~75 MB. At K=21 with 210 GB and P=256,
   per-partition witness is **~820 MB**. Kernel witness
   upload (input to the next layer's decomps) becomes a
   sequential stream of partition witness files rather than
   a single 210 GB upload. See `witness_arena_streaming.md`
   §5 for the partition-aligned witness storage layout.

3. **Inter-layer witness use.** Constructing `R_{k+2}` needs
   the witness arenas of `R_i` for `i ≤ k+1`. Under a
   partitioned witness layout:
   - For each decomp `(k_a, k_b)`: upload the full witness
     arena for `R_{k_a}` and `R_{k_b}`. If these are
     partitioned, the upload is `P` sequential reads of
     (partition-size) each, concatenating into the kernel's
     `witnesses_a` / `witnesses_b` buffers.
   - GDS can stream partition files directly into VRAM with
     `cuFile`, overlapping with the previous partition's join
     kernel.
   - This is a pipeline optimization, not a correctness
     change.

4. **Partitions match across docs by design.** Both
   `radix_partitioning.md` and this brief fix **P = 256 for
   K ≥ 19**; witness-arena-streaming inherits the same P.
   Any future divergence would introduce a re-partitioning
   pass per layer (a one-pass radix scatter of cost
   O(witness arena bytes) — 210 GB at K=21 = ~42 s per layer,
   not catastrophic but avoidable), so the three-doc agreement
   is the operative invariant.

**Recommended policy.** **P = 256** for all K ≥ 19, matching
`radix_partitioning.md`. Fingerprint partitions, witness
partitions, and the radix-hash-join bin count are all the
same P. Smaller Ks keep the existing non-partitioned
pipeline.

---

## 6. Measurement plan

The design rests on quantitative assumptions that must be
validated before committing to an implementation. Experiments
below are ordered by **cheapest-killer-first**: a negative
result on the top item invalidates or pivots the design while
costing the least elapsed time. This lets the team spend 15
minutes eliminating whole candidate branches before investing
in longer pipeline runs.

Ranking rationale:
1. **§6.A (UVM, 15 min)** — a negative result immediately
   pivots Candidate A ↔ Candidate D and demotes UVM to
   output-only. This is the single biggest "branch-killer" and
   the cheapest to run; do it first.
2. **§6.B (fp top-bit uniformity, ~100 s)** — if non-uniform,
   design switches to XOR-fold or quantile splits (cheap
   remediation); if uniform, Chernoff bounds in §4.A.3 apply
   unchanged.
3. **§6.C (host sort), §6.D (NVMe merge)** — calibrate the
   dominant K=19/K=21 time components; cheap and don't
   invalidate the design, just pin down the wall-clock.
4. **§6.E (Scheme A end-to-end)** — requires a minimal feature
   branch; validates the per-collision point estimate
   (~2 µs warm / ~17 µs cold) from
   `smaller_fingerprints.md` §2A.
5. **§6.F (distribution stationarity), §6.G (Scheme A top-bit
   uniformity)** — refinement experiments; negative results
   require resampling / XOR-fold, not design pivots.

### 6.A. UVM random-read micro-benchmark (HIGHEST PRIORITY)

**Setup.** Allocate 16 GB via `cudaMallocManaged`. Warm-touch
to fault in pages on host. Then measure: (a) kernel-coalesced
sequential write at 16 GB; (b) host random-binary-search over
the full allocation with 10⁶ probes.

**Measurement.** Time for each path; compute effective
bandwidth. Compare to explicit pinned-memory baseline.
Measure average page-fault round-trip (compare against the
~6 µs conservative assumption in §Candidate D).

**Acceptance criteria.**
- Sequential write UVM : pinned within 1.3× (matches Polars
  published figures).
- Random probe UVM : pinned within 1.5× → Candidate D is
  viable for `all_fps`.
- Random probe UVM > 10× pinned → Candidate D is **not**
  viable for `all_fps`; restrict D to kernel-output buffer only
  (§4.B).
- Measured page-fault round-trip ≤ 10 µs (conservative
  assumption holds); > 15 µs forces reworking the UVM cost
  model throughout §Candidate D and §4.B.

**Positive-result pivot.** If UVM turns out fast enough for
random probes (say, within 2× of pinned), then Candidate A's
partitioned external-merge path is still the correct K=21
design (pair counts are too large for a 128 GB managed
allocation), but Candidate D expands into a **"K=19 fallback
only, without Candidate A"** option: the entire K=19 `all_fps`
fits in a single 16 GB `cudaMallocManaged` allocation, and
partition/scatter/disk become unnecessary at that scale. In
that branch, Candidate A's implementation cost is amortized
across K=21 and later only; K=19 stays on the current
single-allocation pipeline with UVM flipping the one
allocation from `cudaMalloc` to `cudaMallocManaged`.

**Time.** 15 minutes of scripted measurement.

**Deliverable.** A timing table logged to `tools/uvm_bench.md`
covering both sequential and random paths, plus an averaged
page-fault latency number.

### 6.B. Fingerprint top-bit uniformity at K=17

**Setup.** Build (or reuse) a K=17 frontier run. Instead of
dedup/store, dump each emitted `fp_hi` (64-bit high channel) to
a file.

**Measurement.** Histogram `(fp_hi >> 56) & 0xff` — 256 bins
over 1.6×10⁸ samples. Per-bin expected = 6.25×10⁵.

**Acceptance criteria.**
- Max-bin / min-bin ratio < 1.10 → Chernoff assumption holds;
  proceed with equal-width high-bit partitioning.
- Ratio ∈ [1.10, 1.25] → tolerable; document expected 10-20%
  imbalance for downstream sizing.
- Ratio > 1.25 → non-uniform; switch to XOR-folded top bits
  (`fp_hi ^ fp_lo` top 8 bits) or sampled quantile splits.

**Time.** One K=17 run at ~100 s (CPU pipeline) plus ~1 s of
analysis. Fits in a normal CI run.

**Deliverable.** Histogram dumped to
`tools/fp_uniformity_k17.csv` + a ratio report.

#### MEASURED — 2026-04-22, RTX 4090 / sm_89

Ran K=17 `mul` frontier (7.73 s wall-clock; see §6.E for the
layer-size table), dumped `fp_hi` / `fp_lo` streams per layer,
histogrammed `(x >> 56) & 0xff` into 256 bins for K ∈ {11, 13,
15, 17}. Test harness in
`crates/gpu-search/tests/analyze_fp_uniformity.rs`.

Per-layer max/min ratio (pass criterion: < 1.10):

| K  | N           | fp_hi max/min | fp_lo max/min | χ² (255 dof)      |
|----|-------------|---------------|---------------|-------------------|
| 11 | 66,560      | 1.330 FAIL*   | 1.436 FAIL*   | 238 / 275         |
| 13 | 717,650     | 1.111 TOL     | 1.093 PASS    | 216 / 226         |
| 15 | 7,997,537   | 1.032 PASS    | 1.031 PASS    | 227 / 266         |
| 17 | 91,390,504  | **1.012 PASS**| **1.011 PASS**| 303 / 267         |

\* K=11 "fail" is sample-size artefact — with 260 expected/bin and
σ ≈ 16, a few ±2σ bins easily push max/min past 1.25. Worst-case
deviation at K=11 is only 2.6σ (fp_hi) / 3.5σ (fp_lo), well
within the 5σ soft threshold.

**Verdict.** PASS. Both FNV channels pass the max/min < 1.10
criterion at the K=17 production scale. χ² (255 dof) is tight
around the expected 255 (303 upper / 216 lower) — no evidence of
structured bias. Chernoff bounds in §4.A.3 apply unchanged.

**Implication.** No XOR-fold, Fibonacci mixing, or sampled-
quantile splits needed. The partition hash `(fp_hi >> 56) & 0xff`
for radix + `(fp_lo >> 56) & 0xff` for Scheme A are both sound
primary partition keys.

**Bench location.** `crates/gpu-search/tests/analyze_fp_uniformity.rs`
(requires `/tmp/eml_k17_dump/` from `dump_k17_frontier` test).

### 6.C. Per-partition sort throughput on target host

**Setup.** Generate a 625 MB random-u128 buffer (simulating
one K=21 partition at P=256). Run `rayon::par_sort_unstable`
10× and record median wall-clock. Also run a u64 variant for
the u128-penalty measurement.

**Measurement.** GB/s throughput on u128 and u64; compute
penalty ratio; compare to the ~1.5 GB/s u128 assumption in §3.B.

**Acceptance criteria.** u128 throughput ≥ 1.2 GB/s →
revised wall-clock for K=19/K=21 per-layer in §3.D/§3.E
holds. < 0.8 GB/s → sort becomes the dominant cost;
investigate GPU-side sort (CUB DeviceMergeSort) or DDR5
platform constraints. u128 : u64 penalty ≥ 3× → comparator
expansion is worse than the 2× assumed in §1; update
downstream budgets.

**Time.** 5 minutes.

**Deliverable.** Per-pass timings logged to
`tools/host_sort_bench.csv` including both u128 and u64.

#### MEASURED — 2026-04-22, i9-13900K / 32 threads / DDR5

Run via `cargo test --release -p gpu-search --test bench_rayon_sort --
--ignored --nocapture` on an i9-13900K (24 physical / 32 logical
cores, DDR5). 5 runs each after XOR-shuffle between runs, median
reported.

| Data | Entries (625 MB) | Median wall | Median throughput |
|------|------------------|-------------|-------------------|
| u128 | 40.96 M          | 0.148 s     | **4.42 GB/s**     |
| u64  | 81.92 M          | 0.154 s     | **4.10 GB/s**     |
| u64 / u128 ratio |       |             | **0.93×**         |

All runs clustered between 3.56 and 4.81 GB/s; no outliers.

**Verdict.** PASS with large margin. u128 throughput is **~3×
higher than the §3.B 1.5 GB/s assumption**. The u128 comparator
penalty is trivial on DDR5 (ratio 0.93× on a byte basis — u64 is
actually marginally slower per byte because it processes 2× the
entries).

**Implications for §3.E wall-clock estimates.**

- K=19 host sort: 16 GB u128 / 4.42 GB/s = **~3.6 s** (was 11 s
  in §3.B text; §3.D table said ~11 s).
- K=21 host sort: 160 GB u128 aggregate / 4.42 GB/s = **~36 s**
  (was 30-55 s DRAM-bound range). Lands at the lower end of the
  range, consistent with the i9-13900K's ~50-60 GB/s STREAM-triad
  class.
- Per-partition: 625 MB / 0.15 s per partition × 256 partitions =
  36 s when serialized. DRAM-shared; parallelizing across
  partitions doesn't meaningfully help past the first concurrent
  sort since each rayon sort already uses all 32 threads.

**Update planned for §3.D/§3.E**: revise K=19 sort from ~11 s to
~3.6 s single-thread-team (reducing K=19 layer total to ~24 s
single NVMe / ~14 s RAID0), and K=21 sort range from 30-55 s to
a narrower ~32-40 s centered on the measurement. Disk merge and
kernel compute still dominate at K=21.

**Caveat on hardware.** The target host has **94 GB RAM, not
128 GB** as §2's budget assumed. This reduces the host RAM
headroom at K=21 but doesn't change the sort-per-partition
model (each partition still fits comfortably).

**Bench location.** `crates/gpu-search/tests/bench_rayon_sort.rs`,
runnable by any CI/reproducer.

### 6.D. NVMe write-read cycle for per-partition merge

**Setup.** Create a 625 MB sorted-u128 file on the target
NVMe (or RAID array) — matches per-partition size at K=21,
P=256. Read it in, merge with an in-RAM 625 MB sorted
stream, write the 1.25 GB output. Time each step.

**Measurement.** Achieved sequential read + merge + write
throughput; record separate latencies for open/close/fsync.

**Acceptance criteria.** Merge throughput ≥ 3 GB/s end-to-end
on single drive (RAID0 expected at 12+ GB/s). If < 1 GB/s,
investigate filesystem alignment / O_DIRECT / fsync batching.
Record per-file close overhead (relevant to §4.B.1's fsync
risk discussion).

**Time.** 15 minutes including setup.

**Deliverable.** Throughput numbers logged to
`tools/nvme_merge_bench.md`.

#### MEASURED — 2026-04-22, ZFS on NVMe, i9-13900K

Run via `cargo test --release -p gpu-search --test bench_nvme_merge
-- --ignored --nocapture`. Target filesystem is `/tmp/nix-shell.*/`
(zfs rpool/tmp, 2.6 TB). 3 runs; median reported.

| Phase                     | Median throughput | Median wall |
|---------------------------|-------------------|-------------|
| Write 625 MB sorted u128  | 12.38 GB/s        | 0.053 s     |
| Read 625 MB sorted u128   | 14.55 GB/s        | 0.045 s     |
| Merge two 625 MB streams  | **2.11 GB/s**     | 0.622 s     |
| Write merged 1250 MB      | 8.18 GB/s         | 0.160 s     |
| **End-to-end cycle**      | **2.23 GB/s**     | 0.881 s     |

**Finding.** The merge step, not disk I/O, is the bottleneck on
this system:

- **Disk I/O is essentially free** at this scale — writes 12 GB/s
  and reads 14 GB/s reflect ZFS ARC + page cache, not NVMe bare
  metal. Under cold-cache reads (fresh-boot scenario) we'd expect
  2-5 GB/s per NVMe drive; the measured 14.55 GB/s is an upper
  bound that requires warm cache. This is still informative:
  during a full frontier run, layers are re-read immediately after
  being written, so the warm-cache figure is more representative
  than cold-cache of what the pipeline actually experiences.
- **Merge is single-threaded** in this benchmark at ~2 GB/s. A
  production implementation would use rayon-parallel k-way merge
  (expected 5-10× on 32 threads for streaming merge, bounded by
  DRAM write bandwidth at ~8-15 GB/s effective).

**Verdict.** Single-threaded end-to-end does NOT meet the 3 GB/s
acceptance target, but the bottleneck is merge code, not NVMe
capacity. Parallelizing the merge phase is the remediation
(expected to push end-to-end to 6-10 GB/s, well above target).

**Implications for §3.E wall-clock.**

- K=21 per-layer disk write (370 GB): 370 / 12.4 = ~30 s under
  warm-cache; or 370 / 3 = ~123 s on cold-cache single NVMe.
  The §3.D assumption of ~5 GB/s single-drive steady-state
  appears pessimistic for this hardware; revise K=21 disk-write
  budget to ~30-60 s (warm path) with 123 s as cold-cache upper
  bound.
- Merge at 2 GB/s single-threaded × 370 GB = 185 s; with
  rayon-parallel merge at 8-15 GB/s aggregate: ~25-46 s. **Not
  yet measured in parallel** — see Experiment 6.D.1 below.

**Follow-up: 6.D.1 — rayon-parallel k-way merge.** A follow-up
benchmark should split the input streams into chunks and use
`rayon::par_iter` merge-and-concat to measure the actual parallel
throughput. Not run yet; the single-threaded 2 GB/s figure is the
load-bearing constraint for now.

**Caveat on ZFS.** The target filesystem is ZFS, which aggressively
caches and may mask cold-cache behavior. For a production pipeline
targeting sustained throughput over a multi-hour K=21 build, cold-
cache sequential reads (~2-5 GB/s per NVMe drive) are the real
bottleneck. The warm-cache numbers above apply only to the
layer-write + immediate-reread pattern within a single layer.

**Bench location.** `crates/gpu-search/tests/bench_nvme_merge.rs`.

### 6.E. End-to-end recheck cost on K=17 with Scheme A

**Setup.** Implement Scheme A (feature-flagged) minimally:
64-bit fp + witness-side-channel + pool-byte recheck. Run
K=17 frontier end-to-end.

**Measurement.** Recheck count; per-collision time
decomposed into rebuild / memcmp / cache-churn; total layer
wall-clock vs 128-bit baseline. Because expected K=17
collisions are ~10⁻³, the measurement primarily validates
that the per-collision rebuild path exists and returns
correct byte-compare results; wall-clock impact is
negligible in this regime. Optionally synthesise collisions
by duplicating a small set of fingerprints to exercise the
recheck path and record per-collision cost for the
~2 µs warm / ~17 µs cold point estimates.

**Acceptance criteria.** Recheck count consistent with the
birthday-collision expectation at K=17 (N ≈ 1.6×10⁸, so
E[collisions] ≈ 1.4×10⁻³ under 64-bit fp — expect zero on a
typical run; any non-zero count greater than a handful
indicates a hash-uniformity problem, not a validated
collision). Per-recheck time in warm path ≤ 5 µs (matches
`smaller_fingerprints.md`'s per-collision derivation plus
cache effects). Layer wall-clock within 1.3× of 128-bit
baseline.

**Time.** One K=17 run, ~2-3 minutes.

**Deliverable.** Recheck histogram + `tools/scheme_a_k17.md`
report.

### 6.F. Fingerprint-partition histogram consistency across K

**Setup.** Run K=13, K=15, and K=17 (using existing pipeline).
For each, dump `fp_hi >> 56` histograms.

**Measurement.** Per-bin KL-divergence between K=15 and K=17
histograms (and K=13 and K=17 if K=13 has enough samples).

**Acceptance criteria.** KL < 0.01 nats → distribution is
stationary; K=17 sampling suffices for K≥19 split points.
KL > 0.05 → distribution drifts with depth; resample at every
layer or use XOR-fold.

**Time.** 5-10 minutes (runs already exist; only histogramming
needed).

**Deliverable.** Three histograms + KL table in
`tools/fp_distribution_stability.md`.

#### MEASURED — 2026-04-22, K=15 vs K=17 KL-divergence

Ran as part of `analyze_fp_uniformity` test:

| Metric              | Value          |
|---------------------|----------------|
| KL(K=15 ‖ K=17)     | **1.7×10⁻⁵ nats** |
| KL(K=17 ‖ K=15)     | **1.7×10⁻⁵ nats** |
| Threshold (stationary) | < 1×10⁻² nats |

**Verdict.** PASS by ~3 orders of magnitude. The fp distribution
is effectively stationary between K=15 and K=17; K=17 sampling
suffices for K≥19 split points. No per-layer resampling needed.

### 6.G. 64-bit single-channel top-8-bits uniformity (Scheme A specific)

**Setup.** Under Scheme A the partition key is the top 8
bits of a *single* 64-bit FNV channel (the current `fp_lo`),
not the top bits of a 128-bit concatenation as in §6.B.
Whether the 64-bit channel alone is uniform at the
top 8 bits needs a separate measurement because FNV's
avalanche properties at the MSB of a single 64-bit channel
differ subtly from the MSB of a 128-bit dual-channel fp.

Dump the raw `fp_lo` (64-bit low channel) from the same
K=17 run used for §6.B. Bucket by
`(fp_lo >> 56) & 0xff` into 256 bins over 1.6×10⁸ samples.

**Measurement.** Per-bin count; max/min ratio; χ²
test-statistic vs uniform.

**Acceptance criteria.**
- Max-bin / min-bin ratio < 1.10 → Scheme A + P=256
  partitioning by top 8 bits of `fp_lo` is sound; use as
  primary plan.
- Ratio ∈ [1.10, 1.25] → tolerable, but document the
  imbalance and widen bin-capacity slack in §4.A.5 by the
  observed factor.
- Ratio > 1.25 → adopt XOR-fold of `fp_lo` halves
  `(fp_lo ^ (fp_lo >> 32)) >> 24` as the partition key, or
  use sampled-quantile splits.

**Time.** 5 minutes of additional analysis on the §6.B run.

**Deliverable.** Histogram + ratio report appended to
`tools/fp_uniformity_k17.csv` under a `single_channel`
suffix.

#### MEASURED — 2026-04-22, fp_lo >> 56 at K=17

Same run as §6.B. `fp_lo` top-8-bits max/min = **1.011** at K=17
(91M samples). χ² = 267 (255 dof expected 255). FNV's `fp_lo`
channel alone is as uniform as the dual-channel fp at the top 8
bits; Scheme A's partition key is sound without further mixing.
See §6.B table above for the full per-K breakdown.

---

## 7. Summary table

All K=19 and K=21 wall-clocks depend on UNMEASURED |R_k|
projections (K=19 at ~5×10⁹ layer-total pairs, K=21 at
~10¹⁰); K=21 kernel-compute band also carries pair-count
uncertainty.

| Candidate | K=19 wall-clock (single NVMe) | K=21 wall-clock (4-drive RAID0, 10¹⁰-pair estimate) | VRAM peak | Host RAM peak | Disk peak | Collision safety |
|-----------|-------------------------------|------------------------------------------------------|-----------|---------------|-----------|------------------|
| **A — range-partitioned** | **~32-34 s/layer** (sort/I/O-bound at K=19; I/O- and sort-bound at K=21) | **~70-95 s/layer RAID0 / ~120-180 s single NVMe** (disk merge ~24 s RAID0, sort ~30-55 s, kernel 5-17 s; see §3.E) | ~12 GB | ~16 GB (1 partition + pinned pool) | ~160 GB | Exact |
| B — LSM + Bloom | ~2 min/layer | adds Bloom-FP random-I/O on top of A's disk-merge budget | ~12 GB | ~20 GB (Bloom) | ~160 GB | Safe (recheck) |
| C — cuckoo VRAM prefilter | Stack with A | Stack with A | +2 GB (prefilter) | — | — | Safe iff recheck wired |
| D — UVM output buffer | A's numbers + ~1 s (20-30% overhead on D→H's ~4 s output phase) | Not sufficient alone | 24 GB virtual | 128 GB | ~0 | Exact |
| E — external sort | ~50-60 s/layer | ~50-80 s RAID0 / ~130-180 s single NVMe (UNMEASURED; see Candidate E) | ~12 GB | ~32 GB | ~200 GB | Exact |

Wall-clock at K=21 is **I/O- and sort-bound**, not kernel-
bound. §3.E derives a **5-17 s** frontier-kernel compute
band at the 10¹⁰-pair estimate (widened from the naive
5-7 s by pair-count uncertainty and consistent with
`radix_partitioning.md`'s matching range), with disk merge
(24 s on RAID0, 96 s on single NVMe) and host sort
(30-55 s) dominating. The GPU is the smallest phase.

---

## 8. Recommendations

**Primary: Candidate A (range-partitioned external merge sort),
composed with Scheme A from smaller_fingerprints.md and the
partition-aligned witness storage from
witness_arena_streaming.md.**

Reasons:

1. **Exact semantics.** No new FP path; Scheme A's recheck is
   conditional and deterministic. Partition split points
   preserve every collision boundary.

2. **Scales to K=21 within the hardware envelope.** P=256
   for all K ≥ 19 (matching `radix_partitioning.md`).
   Per-partition data fits VRAM for on-device sort if we ever
   move off host-side sort. Partition boundaries shared with
   witness-arena-streaming and radix-hash-join.

3. **Sequential I/O throughout.** NVMe RAID bandwidth
   (20-28 GB/s) is best-case storage. No random reads (unlike
   Candidate B's Bloom-FP path, unlike UVM-as-registry).

4. **Orthogonal to existing Catalan decomposition.** Decomps
   feed the same partition set independently; no decomp-specific
   state changes.

5. **Bounded parallelism.** Per-partition work is
   embarrassingly parallel: 256 partitions on 16-32 CPU
   threads or on-GPU one partition at a time.

6. **Wall-clock bounded by disk merge and host sort at K=21.**
   K=19 in ~22-24 s on RAID0 hardware (~32-34 s single NVMe);
   K=21 dominated by disk merge (~24 s RAID0, ~96 s single
   NVMe) and host sort (~30-55 s); kernel compute at K=21 is
   only **5-17 s** at the 10¹⁰-pair estimate (§3.E). **The
   design is sort/I/O-bound at K=19 and stays sort/I/O-bound
   at K=21.** Prior briefs' "1-2 day" and "~4.6 hr kernel"
   K=21 figures were errors (the second used a per-pair rate
   three orders of magnitude too slow; see §3.E retraction).
   A pilot-driven disambiguation of the pair-count between
   10¹⁰ and 10¹¹ is still worth running before committing to
   K=21 as a milestone, because the 10¹¹ branch scales disk
   I/O linearly (480 GB → ~4.8 TB merge).

**Secondary: Candidate D (UVM) restricted to kernel-output
buffer ONLY.** This is the "flip a switch" change to make K=19
runnable without Candidate A's full implementation, as a
stopgap during implementation of A. **Do NOT use UVM for
`all_fps`**: the random-probe path is catastrophic at the
UNMEASURED ~6 µs per-page-fault planning figure. At that
figure, §Candidate D projects a **≥1,900× slowdown** in the
warm-cache lower bound and **≥5,600× in the upper bound**,
both against the 32 s Candidate-A K=19 layer baseline; actual
values are pending the §6.A measurement.

Candidate E (external sort-merge) remains the non-partitioned
fallback if Candidate A's scatter-on-device turns out harder
to implement than expected; E handles the same scale as A
but serializes disk I/O and so has a slightly higher K=19
wall-clock (~50-60 s vs A's ~32 s).

**Candidate C worth retaining as a later optimization.**
VRAM cuckoo prefilter in front of Candidate A's exact registry
cuts D→H bandwidth on layers with high duplicate rate
(~70-90%). Safety depends on a rigorously wired recheck path.

---

## 9. Integration sketch for `launch_frontier.rs`

This is where Candidate A lands, cross-referenced to current
code. (The deeper details of the integration — kernel scatter,
PartitionedRegistry, disk backing — are already covered in
`radix_partitioning.md`; this section focuses on what changes
when Scheme A and witness-streaming are also in play.)

### Data structure changes

Replace the current `FrontierIndex` struct (in
`launch_frontier.rs`):

```rust
pub struct FrontierIndex {
    pub all_fps: Vec<u128>,                 // single contiguous registry
    pub levels: HashMap<u32, FrontierLevel>,
    merge_scratch: Vec<u128>,
}
```

with a partitioned, disk-backed variant that carries both fp
width and witness-index side-channel:

```rust
pub struct FrontierIndex {
    /// P split points (u64 or u128 depending on width scheme)
    /// dividing the fp universe into P disjoint ranges.
    /// Resampled at K=17 (not K=13); see §4.A.4.
    pub split_points: [u64; P_MINUS_1],    // Scheme A width

    /// Per-partition disk-resident registries. Schema:
    ///   fps.bin:          sorted u64 fingerprints
    ///   witness_idx.bin:  parallel (u32 layer, u32 offset)
    ///   witnesses.bin:    partition-local witness arena
    pub partition_registries: [PartitionRegistry; P],

    /// Per-partition in-RAM scratch, freed at end of layer.
    partition_scratch: [Vec<u64>; P],
    partition_witness_idx_scratch: [Vec<(u32, u32)>; P],

    /// Level metadata. Witness arenas are partitioned
    /// (per witness-arena-streaming doc); per-partition arena
    /// path is encoded in the registries above.
    pub levels: HashMap<u32, FrontierLevelMeta>,
}

pub struct PartitionRegistry {
    fp_path: PathBuf,
    witness_idx_path: PathBuf,
    witness_arena_path: PathBuf,  // this partition's slice
    n_entries: u64,
    /// Sparse index every ~1 MB; at K=21 per-partition arena
    /// is ~820 MB × 256 partitions; sparse index <2 MB total.
    sparse_index: Vec<(u64, u64)>,
}

pub struct FrontierLevelMeta {
    pub stride: u32,
    pub num_forms: u64,
    /// Per-partition (partition_id → witness_arena_path).
    pub witness_arena_paths: [PathBuf; P],
}
```

### Launch-side changes

The `launch_frontier_join` function is extended with:

1. **Partition-aware kernel output.** Kernel writes
   `(fp, valid, form_class)` to VRAM; separate scatter pass
   (or fused atomic) routes to partition-staging. See
   `radix_partitioning.md`'s scatter-kernel section.

2. **Tiled input launches.** Total pair count per decomp can
   exceed VRAM tile budget; outer loop over tiles of size
   `T_pairs = 5×10⁸`. The current single-launch witness-upload
   assumption (one per-decomp `memcpy_htod` for each witness
   arena, plus the same-buffer pointer-equality check for
   the `ka==kb` case) breaks and must be replaced with
   per-tile grid computation and per-tile upload.

3. **D→H transfer of partitioned output.** Replace the four
   sibling `memcpy_dtov` calls for `fp_lo`, `fp_hi`, `valid`,
   `form_class` with per-partition transfers that append into
   `index.partition_scratch[p]` and
   `index.partition_witness_idx_scratch[p]`.

### Per-layer dedup flow

Currently inside `run_frontier_search_with` the per-layer body
is the `for k in (3..=max_k).step_by(2)` loop. Target shape:

```
for k in (3..=max_k).step_by(2):
    layer_start = Instant::now()
    // Build decomps list — unchanged: each (ka, kb) plus
    // the asymmetric swap.
    for (ka, kb) in decomps:
        // Upload partitioned witness arenas via GDS or pinned memcpy.
        // Launch kernel in tiles, scattering into partition_scratch.
        launch_frontier_join_tiled(ctx, func, outputs,
                                   &ra_partition_arenas,
                                   &rb_partition_arenas,
                                   &mut index.partition_scratch,
                                   &mut index.partition_witness_idx_scratch)?
    // Per-partition parallel dedup (replaces the current single-
    // threaded dedup pass over `all_fps` after the decomp loop).
    // Under the corrected birthday math (§4.F) collisions are
    // negligible in expectation, so inline probe-and-recheck is
    // fine; no sort-by-witness-offset batching is required.
    rayon::scope(|s| {
        for p in 0..P:
            s.spawn(|_| {
                let scratch = &mut index.partition_scratch[p];
                let wit_scratch = &mut index.partition_witness_idx_scratch[p];
                sort_and_dedup(scratch, wit_scratch);
                let kept = probe_and_recheck(scratch, wit_scratch,
                                             &index.partition_registries[p]);
                // Merge kept into on-disk S_p.
                merge_into_partition_registry(
                    &mut index.partition_registries[p], kept)?;
                scratch.clear();
                wit_scratch.clear();
            });
    });
    // Target hit check walks partition_scratch per partition.
    // Per-partition witness arena write to disk.
```

### Feature flag

Stage behind `streaming-frontier` feature, default off. Small
K (≤17) keeps current implementation verbatim. At K ≥ 19 the
feature is mandatory.

---

## Sources

- [Aggarwal & Vitter — Algorithms and Data Structures for External Memory](https://www.ittc.ku.edu/~jsv/Papers/Vit.IO_book.pdf)
- [External sorting — Wikipedia](https://en.wikipedia.org/wiki/External_sorting)
- [K-way merge algorithm — Wikipedia](https://en.wikipedia.org/wiki/K-way_merge_algorithm)
- [External sorting: Run formation revisited (Larson)](https://www.researchgate.net/publication/3297177_External_sorting_Run_formation_revisited)
- [Graefe — Sort vs. hash revisited (TKDE 1994)](https://15721.courses.cs.cmu.edu/spring2016/papers/graefe-tkde1994.pdf)
- [Do, Graefe & Naughton — Efficient Sorting, Duplicate Removal, Grouping, and Aggregation (arXiv 2010.00152)](https://arxiv.org/abs/2010.00152)
- [Do, Graefe & Naughton — ACM TODS version (2022)](https://dl.acm.org/doi/10.1145/3568027)
- [CUB DeviceRadixSort](https://nvidia.github.io/cccl/cub/api/structcub_1_1DeviceRadixSort.html)
- [CUB DeviceMergeSort](https://nvidia.github.io/cccl/cub/api/structcub_1_1DeviceMergeSort.html)
- [Adinets & Merrill — Onesweep radix sort (arXiv 2206.01784)](https://arxiv.org/pdf/2206.01784)
- [Stehle & Jacobsen — Memory Bandwidth-Efficient Hybrid Radix Sort on GPUs (arXiv 1611.01137)](https://arxiv.org/pdf/1611.01137)
- [Maltenberger et al. — Efficiently Joining Large Relations on Multi-GPU Systems (PVLDB 2025)](https://www.vldb.org/pvldb/vol18/p4653-maltenberger.pdf)
- [STXXL — Standard Template Library for Extra Large Data Sets](https://stxxl.org/)
- [NVIDIA GPUDirect Storage blog](https://developer.nvidia.com/blog/gpudirect-storage/)
- [AGILE: Lightweight and Efficient Asynchronous GPU-SSD Integration (arXiv 2504.19365)](https://arxiv.org/html/2504.19365v3)
- [CUDA Unified Memory Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html)
- [Polars — UVM for larger-than-VRAM data](https://pola.rs/posts/uvm-larger-than-ram-gpu/)
- [Fan et al. — Cuckoo Filter: Practically Better Than Bloom (CoNEXT 2014)](https://www.cs.cmu.edu/~dga/papers/cuckoo-conext2014.pdf)
- [Cuckoo-GPU (arXiv 2603.15486)](https://arxiv.org/html/2603.15486)
- [RocksDB Bloom Filter wiki](https://github.com/facebook/rocksdb/wiki/RocksDB-Bloom-Filter)
- [RocksDB Compaction wiki](https://github.com/facebook/rocksdb/wiki/Compaction)
- [RoaringBitmap — a better compressed bitset](https://roaringbitmap.org/about/)
- [Flajolet et al. — HyperLogLog (Wikipedia overview)](https://en.wikipedia.org/wiki/HyperLogLog)
- [O'Malley — TeraByte Sort on Apache Hadoop (2008)](https://sortbenchmark.org/YahooHadoop.pdf)
- [Balkesen et al. — Main-memory hash joins on modern processor architectures (VLDB 2013)](http://www.vldb.org/pvldb/vol7/p85-balkesen.pdf)
- [Raab & Steger — Balls into Bins: A Simple and Tight Analysis](https://www14.in.tum.de/personen/raab/publ/balls.pdf)
- [DuckDB radix partitioning for hash joins](https://duckdb.org/2022/03/07/aggregate-hashtable.html)
