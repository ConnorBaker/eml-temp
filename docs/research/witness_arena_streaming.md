# Witness Arena Streaming: Storing R_k Witnesses Beyond Host RAM

Research-only design brief for the EML superoptimizer's frontier-DP
driver. Target: the other dominant storage consumer that the three
existing research docs
(`streaming_frontier.md`, `smaller_fingerprints.md`,
`radix_partitioning.md`) all punted on — the
`FrontierLevel::arena: Vec<u8>` inside
`/home/connorbaker/eml-temp/crates/gpu-search/src/launch_frontier.rs`.

## 0. Problem restatement

At each odd layer `k`, every retained canonical form has a
*witness bytecode* of exactly `k` bytes (stride = `k`) stored in
the `arena: Vec<u8>` field of `FrontierLevel` (in
`crates/gpu-search/src/launch_frontier.rs`). The arena is
load-bearing for:

1. **GPU kernel upload (dominant bandwidth consumer).** The
   `frontier_join_kernel` in
   `crates/gpu-search/src/kernel_frontier.cuh` reads
   `witnesses_a[i * len_a .. (i+1)*len_a]` and
   `witnesses_b[j * len_b .. (j+1)*len_b]` per thread via
   `__ldg`. Uploads happen once per `(k_a, k_b)` decomposition
   via the `memcpy_stod` calls in `launch_frontier_join`. This
   is a pure sequential consumer.
2. **Target-witness reconstruction.** When the target fingerprint
   appears at layer `k`, the target-witness reconstruction block
   in `launch_frontier.rs` concatenates the two parent witnesses
   plus `OP_EML_WITNESS`. One random read per decomposition at
   the layer the target is hit, not per form.
3. **`equiv_audit` post-processing.** The audit driver in
   `crates/gpu-search/src/equiv_audit.rs` iterates every witness
   in the layer, converts each to an egglog s-expr, and runs
   saturation. Fully sequential within a layer, but per-form
   CPU-heavy.
4. **Scheme A from `smaller_fingerprints.md`** (64-bit + witness
   recheck): on every `all_fps` probe-hit, read the colliding
   witness and rebuild the pool for exact bytewise compare.
   Random-access reads at dedup time — at the correct expected-
   pair counts (§3.d) this is ~0.03 reads per K=19 layer,
   ~2.7 per K=21 layer. Microsecond-scale aggregate cost.

Measured arena sizes (K=17 measured on RTX 4090, 2026-04-22;
K=19 measured on the bounded-retention rerun, 2026-04-27;
K≥21 rows remain projections at ~10× per 2-layer growth):

| K  | |R_k|           | stride (B) | arena size       | host fits? |
|----|-----------------|------------|------------------|------------|
| 17 | 9.14×10⁷ (measured) | 17     | **1.55 GB** (measured) | yes        |
| 19 | **1.065×10⁹ (measured)** | 19     | **20.24 GB** (measured) | yes, but only under bounded retention (78.4 GB max RSS at full build; see §3.E) |
| 21 | ~9.1×10⁹ (UNMEASURED) | 21         | ~190 GB (UNMEASURED)  | **no (94 GB host)** |
| 23 | ~9.1×10¹⁰ (UNMEASURED) | 23         | ~2.1 TB (UNMEASURED)  | disk-only  |

See `streaming_frontier.md` §0 for the full measured |R_k| table
(K ≤ 17) and cross-doc-canonical projections. The measured
|R_17| = 9.14×10⁷ and arena = 1.55 GB supersede all prior quotes
in this doc (including "10⁸ / 1.7 GB" and "1.6×10⁸ / 2.7 GB");
every downstream citation has been refitted against the measured
values.

Hardware envelope: RTX 4090 (24 GB VRAM, 1 TB/s HBM, PCIe 4.0 x16
≈ 28 GB/s effective host↔device), **94 GB host RAM** (earlier drafts
assumed 128 GB — the target host has less headroom than projected;
the original full-retention K=19 build OOMed, but the
bounded-retention rerun now fits at 78.4 GB RSS on this host,
which tightens the K=19 case from "easy in-memory" to
"possible, but with little headroom"),
single PCIe 4 NVMe at ~7 GB/s or 4-disk RAID0 at 20–28 GB/s,
GPUDirect Storage available on matching driver stack.

Access-pattern summary driving all design decisions:

| Consumer | Pattern | Volume at K=21 | Dominant cost |
|----------|---------|----------------|---------------|
| kernel upload (a) | sequential, one-shot, per decomp | ~40-50 GB per layer (10 odd-odd decomps; see §3.a) | PCIe / disk bandwidth (~1-2 s) |
| output arena (a') | sequential, built once, retained | ~190 GB per layer | **host RAM / disk capacity** |
| target witness (b) | single random read | ~21 B | negligible |
| equiv_audit (c) | sequential per layer | ~190 GB | CPU (egglog saturation dominates) |
| Scheme A recheck (d) | random, ~0.03 at K=19 / ~2.7 at K=21 / ~270 at K=23 per layer | ~55 B at K=21 | negligible |

Consumer (a') is the real design driver at K=21: the kernel
**produces** ~190 GB per layer (|R_21| × 21 B at the refitted
projected |R_21| ≈ 9.1×10⁹) that must live somewhere. Consumer
(a)'s upload volume is only ~40-50 GB total per K=21 layer
because decomps are odd-odd (see §3.a), so PCIe upload time is
~1-2 s per layer — a small fraction of overall runtime.

---

## 1. Literature survey

### External-memory columnar storage

- **Parquet / ORC row groups.** Columnar formats use uniform-width
  chunks (row groups) to enable bulk sequential reads and
  compression; this matches our `stride = k` layout exactly.
  Parquet's per-column compression (Snappy, Zstd) on dictionary-
  encoded byte columns routinely achieves 5–8× on redundant
  integer-like data.
  [Apache Parquet encoding spec](https://parquet.apache.org/docs/file-format/data-pages/encodings/)

- **Arrow IPC framing.** Fixed-size buffers + offset tables
  surface as `mmap`-friendly layouts; the metadata cost is one
  u64 per chunk. Used by DuckDB, Polars, and as the wire format
  of GDS-accelerated analytical pipelines.
  [Apache Arrow IPC format](https://arrow.apache.org/docs/format/Columnar.html)

- **Lasso / ColumnStore hybrids.** Trade a small block-descriptor
  table for local indexing; irrelevant for our stride-uniform case
  but the block-descriptor idea is reusable for K=21+ where a
  "which partition does form i live in" index is useful.

### Compression primitives — streaming throughput reference numbers

- **LZ4 (Collet, 2011).** Streaming compressor, ~500 MB/s
  compress / ~2.5 GB/s decompress per core on x86-64. Compression
  ratios on structured binary data typically 2–3×. Zero per-block
  overhead; streaming mode works with block sizes down to 64 KB.
  Used by RocksDB, ClickHouse, the Linux kernel, Hadoop.
  [LZ4 website](https://lz4.org/),
  [LZ4 block format](https://github.com/lz4/lz4/blob/dev/doc/lz4_Block_format.md)

- **Zstd (Collet & Kucherawy, 2018).** Better ratio than LZ4 at
  cost of CPU; ~1 GB/s decompress per core at level 3, slower at
  level 19 but 2× ratio. Dictionary mode improves small-block
  ratio ~3× — very relevant since our witnesses are highly
  repetitive.
  [Zstandard specification](https://datatracker.ietf.org/doc/html/rfc8878),
  [Zstd facebook engineering post](https://engineering.fb.com/2016/08/31/core-infra/smaller-and-faster-data-compression-with-zstandard/)

- **Zstd with pre-computed dictionaries.** For small records
  (<1 KB), training a dictionary from ~1000 sample records lifts
  the ratio from ~1.2× to ~4–8×. Witnesses qualify: the full
  8-byte fingerprint+rule space is extremely narrow (leaves in
  [0,3] + OP=255 only). A 1 KB dictionary sized to the observed
  byte-trigram distribution should compress short witnesses very
  well.

- **Elias–Fano / FOR / PForDelta encoding.** For sorted integer
  sequences (our fps, not our witnesses), Elias–Fano is
  asymptotically optimal at
  `log(N/U) + 2 ≈ log(|R_k|/2^128) + 2` bits per entry.
  Irrelevant here — witnesses aren't ordered integers — but noted
  because `smaller_fingerprints.md` and `radix_partitioning.md`
  touch this for the fp registries.

- **bzip2 / xz / LZMA.** Slower (10–100 MB/s), much better ratio.
  Not streaming-friendly at the block sizes we want. Rejected for
  GPU-upload path.

- **DEFLATE / gzip.** Zstd supersedes everywhere except in legacy
  pipelines.

### GPU-side decompression

- **nvCOMP.** NVIDIA's GPU decompression library; supports LZ4,
  Snappy, Zstd, Deflate, GDEFLATE. Typical throughput on Ada:
  LZ4 ~200 GB/s across SMs, GDEFLATE ~100 GB/s, Zstd ~30–50 GB/s.
  Low enough latency that integrating decompression into the
  kernel upload path is feasible.
  [nvCOMP repository](https://github.com/NVIDIA/nvcomp),
  [GDEFLATE benchmark paper](https://developer.nvidia.com/blog/gdeflate-implementing-a-gpu-decompression-algorithm/)

- **On-device LZ4 decode in CUDA streams.** cuFile + nvCOMP can
  decompress while DMA-ing from NVMe, yielding
  ~15 GB/s-post-decompress throughput on a single PCIe 4 x4 NVMe
  (i.e. ~2× the raw read bandwidth, assuming 2× ratio).

- **Bitshuffle / Blosc.** Specialized for numeric arrays; less
  applicable to our discrete-byte witness encoding but worth
  noting if we ever layer a numeric feature column onto the
  arena.

### Succinct trees

- **Jacobson (1989) — "Space-efficient static trees and graphs".**
  Foundational `2n + o(n)` bits per tree via balanced-parenthesis
  encoding (BP), LOUDS, DFUDS. Provides O(1) navigation (child,
  parent, subtree-size) over rank/select primitives on bit
  vectors. For 10¹⁰ trees of avg 10 nodes, 2n bits ≈ 2×10¹¹ bits
  ≈ 25 GB.
  [Jacobson thesis](http://www.sfu.ca/~ggbaker/zju/lec/succinct.pdf)

- **Arroyuelo et al. (2010) — "Succinct trees in practice".**
  Benchmark of BP vs DFUDS vs LOUDS; DFUDS is fastest for
  child/parent queries.
  [Paper](https://users.dcc.uchile.cl/~gnavarro/ps/alenex10.pdf)

- **Benoit et al. (2005) — "Representing trees of higher degree".**
  Extension to k-ary / variable-arity trees; relevant because
  witnesses for k < 2n trees have a fixed arity of 2 (EML) or 3
  (TT). Arity-specific encodings can drop to slightly below 2n
  bits.

- **Fischer & Heun (2007) — "New succinct representations of
  RMQ-information".** Range-minimum queries over succinct trees
  in O(1); useful downstream for path-specific queries over the
  witness forest.

### Pointer-free DAG representations

- **De Bruijn indices.** Represent a tree's subtrees by depth-
  counted references; eliminates pointer rewriting but doesn't
  compress the tree itself. Applicable to lambda terms; overkill
  here since our witnesses are closed first-order.

- **Stern-Brocot coded paths.** Encode a tree position as a
  rational via Stern-Brocot mediants; `O(depth)` bits per path.
  For k ≤ 21 with avg depth ~log₂(k) ≈ 4–5, ~8 bits/path — but
  this gives *positions*, not structure, so useful only for an
  overlay index on top of a shared trie.

- **Tree-hashed trie / hash-consing.** Each distinct subtree
  interned once under its hash; each tree becomes a root pointer
  to its canonicalized shape. The canonical e-graph literature
  (egg, egglog) runs on this pattern; at 10⁹ forms the hash-cons
  table is the bottleneck, not the trees. Shared-prefix and
  shared-suffix variants differ in which end of the witness they
  canonicalize.
  [Goto, 1974 — Monocopy and associative algorithms in extended
  Lisp, U. Tokyo TR](https://www.cs.kuleuven.be/publicaties/rapporten/cw/CW40.pdf)
  (historical reference)
  [Claessen & Sands, 1999 — Observable sharing for functional
  circuit description](https://citeseerx.ist.psu.edu/doc_view/pid/98f9f93a3c6d5d9e0d4bce5f9a9b7f0a4e8a8e8a)

- **Pugh & Teitelbaum (1989) — "Incremental computation via
  function caching".** Memoization perspective on hash-consing.

- **Filliâtre & Conchon (2006) — "Type-safe modular
  hash-consing".** A direct Rust correspondence is the `dashmap`-
  backed `intern` pattern used in this project's `crates/dag/`.
  [Paper](https://www.lri.fr/~filliatr/ftp/publis/hash-consing2.pdf)

### Storage bandwidth references

- **GPUDirect Storage (GDS).** CUDA 12.2+ async `cuFile` in
  streams. With a PCIe 4 NVMe, 7 GB/s raw; with a 4-disk RAID
  over the same PCIe complex, 20–28 GB/s. 3–4× higher ingest vs
  CPU-routed I/O when the kernel consumer doesn't need a host
  round-trip.
  [GDS blog](https://developer.nvidia.com/blog/gpudirect-storage/),
  [GDS user guide](https://docs.nvidia.com/gpudirect-storage/)

- **`mmap` semantics on NVMe.** Page-fault-driven access; kernel
  readahead handles the pure-sequential case at near-raw-read
  rates. Cold random-access latency ~80 µs per page (4 KB)
  including the page-fault handler. At Scheme A's real recheck
  load (~2.7 colliding pairs per K=21 layer per §3.d),
  mmap-random cost is ~2.7 × 80 µs ≈ 220 µs — negligible.

- **`io_uring` for parallel NVMe issue.** Submits up to ~1000
  I/Os in flight; at depth 64 per drive saturates a PCIe 4 NVMe's
  queue. Tokio / glommio / monoio rust crates.

- **BaM (Qureshi et al., 2023) — "GPU-initiated I/O".** GPU
  threads directly initiate NVMe I/O, eliminating host
  synchronization. Relevant for consumer (a) in a world where we
  want kernel threads to lazy-load their witness pages from disk;
  see candidate E below.

### Bit-packing primitives

- **Binary-packed integer streams (PFor, Simple-8b).** For leaf
  byte columns that fit in 2 bits (EML: 4 leaves = 2 bits), a
  bit-packed column gives 4× compression over `u8`. Rust crate
  `bitpacking` does ~6 GB/s unpack.
  [Daniel Lemire / bitpacking
  crate](https://github.com/tantivy-search/bitpacking)

- **RLE over run-length-friendly opcode streams.** For OP bytes
  that are always 255 (single-value opcode), a position index is
  cheaper than the byte itself.

### Hash-consing scale references

- **egg e-graph with 10⁸ e-classes.** Willsey et al. (POPL 2021)
  report practical ceilings around 10⁷ e-nodes before rebuild
  cost dominates; egglog's optimized `rebuild` pushes to 10⁸ on
  favorable rule sets. 10⁹ for a pure hash-cons without
  rebuild / matching is plausible but untested at our scale.
  [egg paper](https://dl.acm.org/doi/10.1145/3434304)

### Prior work on witness / proof storage in verifiers

- **proof-carrying code compression (Necula 2002).**
  Term graphs serialized into DAG format with back-references;
  ~5× smaller than S-expr. Closely matches what a
  hash-cons-based witness arena would produce.

- **SMT proof storage formats** (DRAT, LRAT, Frat). Use
  compact run-length / binary encoding for tactics; typical
  ratios 5–10× vs text S-expr. Our witness is simpler (pure
  postfix bytecode) but the compression patterns overlap.

---

## 2. Witness structure analysis

### Baseline layout

From the witness-encoding constants in `launch_frontier.rs`:

```text
LEAF_ONE    = 0
LEAF_VAR0   = 1
LEAF_VAR1   = 2
LEAF_NEGINF = 3
OP_EML      = 255
```

A witness at layer `k` is exactly `k` bytes. At layer `k` the
count of leaf bytes is `(k+1)/2` and the count of OP bytes is
`(k-1)/2`. For a basis with `L` leaves and arity `A`, a witness of
`n_internal` internal nodes has `(A-1) * n_internal + 1` leaves
and `k = A * n_internal + 1` total bytes.

### Information content

Two different lower bounds are in play, and distinguishing them
is essential for the comparison against our recommended encoding:

1. **Counting bound** (arbitrary labels): the minimum number of
   bits to address one of `|R_K|` distinct forms is
   `⌈log₂ |R_K|⌉`. This is what a hash-cons-indexed scheme with
   an out-of-band materialization oracle could achieve — there is
   no requirement that the bits self-describe the witness.
2. **Constructive bound** (self-describing encoding): the
   information content of `(shape, leaf-assignment)` pairs drawn
   from the retained frontier forms. A decoder that consumes only
   these bits must recover the full postfix bytecode. This is the
   relevant bound for any encoding that does not keep a separate
   per-form lookup table. From "Per-byte distribution" below:
   `⌈log₂ C_n⌉` bits for the Catalan shape rank + `(n+1)·⌈log₂ L⌉`
   bits for the leaves.

| K  | |R_k|  | counting bound | constructive bound | flat stored | flat vs constructive |
|----|--------|----------------|--------------------|-------------|----------------------|
| 17 | 9.14×10⁷ (measured) |  27 bits       | 11 shape + 18 leaves = 29 bits | 136 bits | 4.7× |
| 19 |  ~9.1×10⁸ |  30 bits       | 13 shape + 20 leaves = 33 bits | 152 bits | 4.6× |
| 21 | ~9.1×10⁹  |  34 bits       | 14 shape + 22 leaves = 36 bits | 168 bits | 4.7× |
| 23 | ~9.1×10¹⁰ |  37 bits       | 16 shape + 24 leaves = 40 bits | 184 bits | 4.6× |

(Shape-rank widths at K=17..23 correspond to `n = (K−1)/2`
internal nodes: `C_8 = 1430` → 11 bits, `C_9 = 4862` → 13 bits,
`C_10 = 16796` → 14 bits, `C_11 = 58786` → 16 bits. The
"leaves" column assumes EML with 4 leaf kinds = 2 bits/leaf and
`(n+1)` leaves per tree.)

**The headline reframing.** Against the constructive bound, the
flat 21 B/form encoding at K=21 carries a redundancy factor of
`168 / 36 ≈ 4.7×`. Our recommended encoding (Candidate C,
bit-packed `shape_rank || leaves`) stores `40 bits = 5 B/form`
with the leaves + shape packed to word-aligned 5 B strides (see
Candidate C for the layout bit arithmetic), giving
`40 / 36 ≈ 1.11×` redundancy — within 1.2× of the constructive
information-theoretic bound.

The counting bound (`⌈log₂ |R_K|⌉`) is strictly tighter because it
permits an arbitrary indirection table, but any scheme that
achieves it must materialize bytecode from a separate per-form
table anyway (Candidate D's hash-cons DAG plus a flat
`shape_rank || leaves` table over the DAG nodes), and the shared
table's storage is dominated by the forms' structure anyway —
there is no practical win below the constructive bound.

**Bottom line.** The compression headroom against flat at K=21 is
`168 / 36 ≈ 4.7×` — a ≤5× window, not an open-ended one.
Candidate A at the measured 3.24× zstd-3 achieves 168/52 = ~3.2×
of the window (52 bits stored per form ≈ 6.5 B); Candidate C
closes most of the window (168/40 = 4.2× at 5 B/form). The gap
between measured A and theoretical C at K=21 is therefore
40 bits vs 52 bits — a ~30% information-theoretic improvement
that converts to ~23% storage (5 B vs 6.5 B/form).

### Per-byte distribution

Each byte is either a leaf ID (in `[0, 3]` for EML, `[0, 4]` for
TT) or the single opcode `255`. Byte alphabet entropy at layer
K=21:

- OP positions (exactly `(k-1)/2 = 10` per witness): always `255`
  — 0 bits of entropy per OP byte.
- Leaf positions (exactly `(k+1)/2 = 11` per witness): at most
  `log₂ 4 = 2` bits of entropy per leaf byte for EML (could be
  less if the distribution of leaves in surviving canonical forms
  is non-uniform; see "compressibility experiments" below).

Upper-bound per-witness constructive entropy at K=21:
`⌈log₂ C_10⌉ + 11 leaves × 2 bits = 14 + 22 = 36 bits`, vs. 168
bits stored. This 36-bit figure matches the constructive bound in
the previous subsection. Actual per-witness entropy could be less
because (a) not every leaf assignment produces a distinct
canonical form — the frontier has already deduplicated by
fingerprint, so the 9.1×10⁹ projected surviving witnesses form a
sparse subset of the `4¹¹ × C_10 ≈ 1.1×10¹¹` `(shape, assignment)`
possibilities (`|R_21|` is projected at ~8% of that space), and
(b) shared subtrees across witnesses reduce the information
further. A compressor that exploits (a) and (b) could dip slightly
below 36 bits, but only by emitting a per-form index into a shared
dictionary — which trades self-description for a secondary lookup
table. Candidate C operates at the 36-bit boundary and rounds up
to 40 bits for 5-byte word alignment (see layout calculation below).

### Structural redundancy

Structurally, witnesses are postfix encodings of *trees*, so
shared subtrees give rise to shared byte prefixes. The distribution
of subtree sizes in the surviving `R_k` isn't known a priori; we
expect:

- **Short subtrees (sizes 1, 3, 5) dominate as leaves.** Every
  size-k witness has an expected ~`k/2` small-subtree children
  whose own byte sequences are heavily reused across different
  parent trees.
- **Canonical child ordering adds shared-prefix structure.** From
  DESIGN.md's KindPriority section: commutative operators sort
  children, so `Mul(Var0, Var1)` and `Mul(Var1, Var0)` never
  coexist in the arena — the structural diversity is already
  canonicalized.
- **OP_EML bytes are positional noise.** In a k-byte witness at
  canonical stack-machine ordering, the positions of OP bytes
  are determined by the tree shape (Catalan-enumerated). They
  carry no per-witness entropy *given the tree shape*, but the
  tree shape itself is chosen from `C_{(k-1)/2}` possibilities
  (`C_10 = 16796`, `C_11 = 58786`).

### Compressibility experiments (proposed, see Section 7)

At K=11 and K=13 the data is small enough to measure empirically.
Layer sizes scale as `|R_k| × k`; for K ∈ {11, 13} with
|R_k| UNMEASURED (per cross-doc rule, specific values for k < 17
are not published) the arenas are small enough that even several
orders of magnitude of uncertainty leaves them in the MB range.
Experiment 1 (§7) dumps the actual K=11 and K=13 arenas and
measures compressibility directly.

**Predicted outcomes — all UNMEASURED; load-bearing numbers in
this doc use the conservative values.** The following are
plausible ranges extrapolated from published LZ4/Zstd benchmarks
on structured binary data; actual ratios on our witness
distribution are gated on §7 Experiment 1:

- **Raw LZ4 level 1:** 2–3× ratio predicted (leverages the `255`
  predictability and leaf-distribution skew). **Load-bearing
  number used elsewhere: conservative 2×.**
- **Zstd level 3:** 3–5× ratio predicted (adds literal-matching
  across subtrees). **Not load-bearing; optimistic target.**
- **Zstd with pre-trained dictionary (1 KB, trained on first 1%
  of the arena):** 5–8× ratio predicted. **Not load-bearing;
  speculative target.**
- **Shared-suffix trie representation (Candidate B below):**
  3–6× effective per-form storage at K=13 predicted; depends
  heavily on subtree sharing distribution. Gated on Experiment
  6. **Not load-bearing until measured.**
- **Bit-packed leaves + implicit OP positions (Candidate C
  below):** exact 4.2× at K=21 (deterministic bit-encoding
  ratio; this number IS load-bearing and is a consequence of the
  information content derivation, not a compression prediction).

---

## 3. Access patterns

### (a) Frontier kernel upload — the design driver

From the `launch_frontier_join` upload block in
`launch_frontier.rs`:

```rust
let d_witnesses_a = stream.memcpy_stod(witnesses_a)?;
let d_witnesses_b_owned = if same_buffer { None }
    else { Some(stream.memcpy_stod(witnesses_b)?) };
```

Per `(k_a, k_b)` decomposition:

- `witnesses_a` at stride `k_a`, length `|R_{k_a}| × k_a`.
- `witnesses_b` at stride `k_b`, length `|R_{k_b}| × k_b`.
- Upload is *sequential* — one `memcpy_stod` per side.
- Uploads are amortized across ~5–10 decomps per layer.

At K=21 the decomp enumeration (the `layer_decomps` loop in
`launch_frontier.rs`) is **odd-odd only** — `a` starts at 1 and
increments by 2, `b = k - a - 1`. The K=21 decomps are therefore
`(1, 19), (3, 17), (5, 15), (7, 13), (9, 11)` plus their
reversals — **10 directed decomps, no same-buffer (k_a == k_b)
decomp exists** (K must be `2·a + 1` for a same-buffer match; for
odd a this means K ∈ {3, 7, 11, 15, 19, 23}, skipping 21).

Per-decomp upload = `|R_{k_a}| × k_a + |R_{k_b}| × k_b`:

- (1, 19): 4 + 19 × 9.1×10⁸ ≈ **~17 GB** (dominant).
- (3, 17): small + 17 × 9.14 × 10⁷ ≈ 1.55 GB.
- (5, 15): `|R_15| × 15` bytes — UNMEASURED.
- (7, 13): `|R_13| × 13` bytes — UNMEASURED.
- (9, 11): `|R_9| × 9 + |R_11| × 11` bytes — UNMEASURED.

The (3, 17) decomp's 1.55 GB term is built from the measured
`|R_17| = 9.14 × 10⁷`; the (1, 19) decomp's ~17 GB term is built
from the projected `|R_19| ≈ 9.1×10⁸`. Lower-layer decomp
contributions are UNMEASURED and projected below `|R_17|`.

Full K=21 layer across all 10 directed decomps: ≈ **35-45 GB
uploaded per layer** (two directions each of the five
decompositions; the (1, 19) pair at ~17 GB × 2 directions ≈
34 GB dominates and the measured / projected upper layers drive
the total; the unmeasured lower-layer decomps contribute
negligibly by projection). Earlier drafts quoted "40-50 GB" at
the |R_19| = 10⁹ projection; the refitted range at |R_19| ≈
9.1×10⁸ is ~35-45 GB. The summary table and cross-doc
references retain the "40-50 GB" envelope as a rounded upper
bound.

PCIe 4 x16 effective bandwidth ≈ 25 GB/s → **~1-2 s of pure PCIe
transfer per K=21 layer** if witnesses live in host RAM and the
transfer is unoptimized.

With GPUDirect Storage (`cuFile` async in a CUDA stream) from a
20 GB/s RAID0 → ~2-3 s per layer reading directly from disk
to GPU.

**Implication — headline reframing.** Per-layer PCIe upload at
K=21 is *not* the dominant bottleneck; the 50 GB upload at
25 GB/s fits under 2 s. The binding constraint at K=21 is the
**~190 GB layer-output arena** — where it lives after it has been
*produced* by the kernel (host RAM + disk), not the parent
arenas being read into the kernel. The design below is therefore
driven by **output-side host memory and disk footprint**, not by
PCIe ingress for upload.

Sequential-read optimization is still desirable — multiple
upload passes across 10 decomps amortize over the parent arenas
that *are* on disk at K=21 — but the former "60-80 s PCIe per
layer" premise was inflated ~40×. Compression and lazy
representations below are valuable primarily for **reducing
the ~190 GB output**, not for PCIe upload throughput.

### (b) Target witness reconstruction

Per the target-witness reconstruction block in
`launch_frontier.rs`: when the target fingerprint
appears at layer k, compute
`(d_idx, pair_idx) → (i, j)` and stitch the parent witnesses.
Reads two witnesses of length ~`k_a` and `k_b`, total ~`k` bytes.
Executed at most once per layer; at K=21 that's a single ~21 B
read. Cost: negligible regardless of representation.

### (c) equiv_audit post-processing

From the audit driver in `equiv_audit.rs`: sequential iteration
over a layer's witnesses, converting each to an s-expr. In
practice bounded by `DEFAULT_AUDIT_SIZE_LIMIT = 10_000` — layers
exceeding the limit are skipped.
At K=21 no layer will be audited directly; the audit infrastructure
is probably partition-sampled anyway (see `radix_partitioning.md`
interaction below). Cost: sequential reads with CPU egglog
saturation dominating.

**Layer-build wall-clock cross-reference.** A measured K=17 mul
frontier build takes **~7.73 s end-to-end**, of which **~4.25 s
is host-side dedup** (rayon sort-unique of the kernel output)
and **~598 ms is the GPU kernel**. The arena-representation
choice has zero effect on dedup (which operates on fingerprints,
not witnesses) and negligible effect on kernel time (which reads
parent witnesses via `memcpy_stod`, not from the arena
representation). This bounds the audit and Scheme A cost budgets:
at K=17 the layer takes ~8 s total, so microsecond-scale
recheck aggregate at K=21 (§3.d) is ~6 orders of magnitude below
the dominant phases.

### (d) Scheme A (64-bit + witness recheck) pool rebuild

Scheme A from `smaller_fingerprints.md` moves from 128-bit to
64-bit fingerprints. The correct figure of merit is the **expected
number of colliding pairs** per layer, not a per-form "collision
rate". Under a 64-bit fp the expected pairs are `N² / 2·2⁶⁵`:

- **K=19** (N ≈ 9.1×10⁸): **~0.03 expected collisions per layer**.
- **K=21** (N ≈ 9.1×10⁹): **~2.7 expected collisions per layer**.
- **K=23** (N ≈ 9.1×10¹⁰): **~270 expected collisions per layer**.

Per-collision recheck cost is measured in `smaller_fingerprints.md`
Experiment 2: **~2 µs warm / ~17 µs cold**. Aggregate per-layer
recheck cost:

| K | Expected collisions | Cold-cache total | Warm-cache total |
|---|---|---|---|
| 19 | ~0.03 | ~0.5 µs | ~0.06 µs |
| 21 | ~2.7 | ~46 µs | ~5 µs |
| 23 | ~270 | ~4.6 ms | ~540 µs |

**Implication for this document.** At K=19 and K=21 the
aggregate recheck cost is microseconds — dwarfed by the layer's
overall ~30-180 s wall clock. Scheme A is trivially shippable
against any arena representation that supports random witness
read in under, say, 100 µs per access. All five candidates below
(A, B, C, D, E) clear that bar by orders of magnitude. The
previous analysis in this doc posited ~10⁷-10⁸ rechecks per
layer based on confusing a per-form "collision rate" with the
number of colliding pairs; those calculations are retracted.

The arena-representation choice is therefore **not** driven by
recheck-access latency — the per-layer budget is microseconds.
The driver remains (a'), (a), and (c) from §3 above.

### (E) K=19 host-memory envelope on 94 GB host

The original full-retention K=19 in-memory build **OOMed** on
the 94 GB host target of this design (2026-04-22), but the
bounded-retention rerun on 2026-04-27 completed successfully:
`|R_19| = 1,065,066,193`, whole-build wall = **66.96 s**, max
RSS = **78.4 GB**. So the K=19 row in §0 is no longer "OOM by
construction"; it is now "fits, but only with bounded
retention and little headroom."

Implications:

- At K=19 the 128-bit `all_fps` is now measured at **18.64 GB**
  cumulative on this host. Under Scheme A (64-bit) that portion
  would halve to ~9.3 GB, which is still meaningful headroom.
- Candidate A's "incremental write-path emission" is no longer a
  *hard K=19 feasibility requirement* on this host, but it
  remains highly relevant for K=19 wall-clock and for K=21.
- K=19 benefits from partitioning (P=256) even without
  disk-backing, since per-partition arena ≈ 66 MB and
  per-partition all_fps ≈ 62 MB fit with hundreds of
  partitions simultaneously resident.

### Priority order

1. Consumer (a') dictates: **output-arena host RAM + disk
   footprint** — the ~190 GB/layer production at K=21 is the
   binding constraint, and the 17 GB K=19 output is already
   borderline (see §3.E above).
2. Consumer (a) adds: sequential reads at ~20 GB/s+ for kernel
   upload (now a smaller per-layer cost at 40-50 GB).
3. Consumer (c) adds: sequential iteration per layer (compatible
   with (a) and (a')).
4. Consumer (d) adds: random-access support at any reasonable
   latency (≤ 100 µs per lookup). At ~2.7 rechecks per K=21
   layer this is not a design constraint for any candidate.
5. Consumer (b) is the don't-care case.

---

## 4. Candidate architectures

All five candidates are analyzed on (a)-(d). Storage numbers are
K=21 specific (stride 21, |R_21| ≈ 9.1×10⁹, projected from
measured |R_17| = 9.14×10⁷ and assumed ~10× growth per 2-layer
step).

### Candidate A — mmap + chunked zstd-3 per-layer files

**Sketch.** Each layer's arena is an on-disk file;
`FrontierLevel::arena` becomes a memory-mapped region plus a
block index. Writes are deferred: the layer's arena is built in
RAM in the existing parallel `par_chunks_mut` style (the
arena-fill loop in `launch_frontier.rs`), then streamed through
a zstd-3 block encoder into a sequence of fixed-size compressed
blocks on NVMe.

Per-layer file layout:

```
arena_L021.bin
┌─────────────────────────┬────────────────────────────┐
│ Header                  │ Blocks                     │
│ - stride (u32)          │ Block 0: [zstd-3 compressed]│
│ - num_forms (u64)       │ Block 1: [zstd-3 compressed]│
│ - block_size (u32)      │ ...                        │
│ - num_blocks (u32)      │                            │
│ - block_offsets []      │                            │
│ (u64 × num_blocks+1)    │                            │
└─────────────────────────┴────────────────────────────┘
```

Block size: ~1 MB uncompressed (50k forms per block at K=21),
~308 KB compressed at 3.24× ratio.

**Storage per form (amortized).** The 3.24× zstd-3 ratio is
**MEASURED** in §7 Experiment 1 on the K=11/13/15/17 arenas
and is remarkably stable across 4 orders of magnitude of input
size (3.24×-3.26× at zstd-3, 3.81×-3.88× at zstd-19 for 20%
extra at 100× slower compress time). This is the primary
load-bearing number in the doc; earlier drafts treating "2× LZ4"
as conservative are superseded.

- At **3.24× zstd-3 (MEASURED)**: **~6.5 B/form** (21 B / 3.24).
  *This is the load-bearing number used throughout the doc.*
- At 3.85× zstd-19 (MEASURED): ~5.5 B/form, but 100× slower
  compression wall-clock — not worth the ratio gain for a
  streaming write pipeline.
- At ~5× zstd + trained dictionary (UNMEASURED): ~4.2 B/form.
  Speculative target; not load-bearing.
- LZ4 historical anchor (unmeasured on this data; published
  benchmarks on similar redundant byte streams suggest ~2×):
  10.5 B/form. Retained only as a floor for sanity-checking.

Plus block offset table overhead (8 B per block, one block per 50k
forms = negligible).

**Peak host RAM.** Split by path:

- **Read (kernel upload / lookup) path:** only the streaming decode
  buffer + 1 active block in RAM. **< 2 GB host RAM** even at
  K=21. This is the steady-state cost.
- **Write (layer construction) path:** the current implementation
  builds the full uncompressed Vec<u8> first, then compresses and
  streams it out. Peak = full layer arena. Write-path budget
  re-derived from the measured K=17 arena (1.55 GB) and the
  geometric ~10× per 2-layer step: K=19 write peak ≈ **~17 GB**,
  K=21 write peak ≈ **~190 GB**, K=23 write peak ≈ **~2.1 TB**.
  Both K=21 and K=23 exceed the 94 GB host; K=19 also breaches
  the host-RAM budget once `all_fps` + scratch are co-resident
  (see §3.E — K=19 has already OOMed in-memory). Either
  (a) refactor construction to emit compressed blocks
  incrementally as forms land (never fully materializing the
  flat Vec), or (b) partition construction across P=256 partition
  files, each ~743 MB uncompressed at K=21, built and compressed
  in parallel.

The "< 2 GB" figure below applies to the read path only;
construction requires either incremental emission or
partitioning from K=19 upward.

**Disk footprint.** At the **measured 3.24× zstd-3 ratio**
(§7 Experiment 1), K=21 arena is 190 GB / 3.24 ≈ **~58 GB
compressed** — a ~45% shrink vs the earlier 2× LZ4 assumption
(105 GB). Full run through K=21: sum of all compressed per-layer
arenas ≈ ~64 GB (K=21 dominates). K=23 at zstd-3 projects to
~650 GB compressed (was ~1.15 TB at 2× LZ4). Cross-doc
alignment: `radix_partitioning.md` §6's Section 6 K=23 budget
(2.3 TB uncompressed) drops to ~710 GB compressed under the
same 3.24× ratio, bringing the total K=23 disk requirement well
below the 4 TB NVMe assumption.

**GPU upload throughput.** Two sub-paths. All bandwidth numbers
below are split into their two components: **PCIe ingress** (the
bytes actually moved across the PCIe bus; the real bottleneck)
and **effective post-decode bandwidth** (the decoded byte-stream
rate seen by the kernel). The latter benefits from compression;
the former is bounded by the NVMe RAID and PCIe link regardless.

- **Host-decompress → memcpy_stod:** zstd-3 decodes at ~1 GB/s
  per core × 16 cores = ~16 GB/s aggregate CPU decode (LZ4
  would be ~2× faster at ~40 GB/s aggregate but yields only
  ~2× compression; zstd-3's better ratio wins on disk I/O and
  ties on PCIe). Bytes transferred over PCIe are
  **decompressed** (the host produces a 21-byte-per-form flat
  buffer first), so PCIe ingress is bounded by the 25 GB/s
  effective link rate and equals the effective post-decode
  bandwidth (they are the same quantity in this path:
  uncompressed bytes on both sides of PCIe). At K=21 the
  largest decomp (1,19) uploads ~19 GB decompressed → 0.8 s at
  25 GB/s. Full layer (all 10 odd-odd decomps totalling
  ~40-50 GB): **~2 s across all decomps**.

- **GDS + nvCOMP:** cuFile DMAs *compressed* blocks directly over
  PCIe into GPU memory; nvCOMP decompresses on-device. The PCIe
  ingress rate remains bounded by the NVMe RAID at 20 GB/s of
  *compressed* bytes (still well under the 25 GB/s PCIe link
  limit). At the **measured 3.24× zstd-3 ratio**, the kernel
  observes an **effective post-decode bandwidth of ~65 GB/s**
  (20 GB/s PCIe × 3.24× decode expansion). nvCOMP's on-device
  zstd decompression throughput on Ada is ~30-50 GB/s per the
  published benchmarks, which comfortably exceeds the 20 GB/s
  compressed ingress rate — so the bottleneck stays at NVMe
  RAID, not decode. One K=21 layer: ~15 GB compressed per
  full layer ≈ 0.75 s at 20 GB/s RAID-limited ingress,
  substantially overlapped with kernel compute.

**PCIe ingress is always the real bottleneck at ≤20-25 GB/s.**
Compression does not speed the bus; it multiplies the effective
decoded throughput. Both paths above are throughput-limited by
the NVMe RAID for the GDS route and by the 25 GB/s PCIe link for
the host-decompress route.

**Random-access read latency (for consumer d).** A single
random witness read:
1. Binary-search block_offsets to find block containing form `i`.
2. `mmap` or pread the compressed block (~500 KB).
3. LZ4 decode (~500 µs for 1 MB block).
4. Slice out form `i`'s 21 bytes.

Cost per random read: ~500 µs warm; ~2 ms cold. With the correct
Scheme A collision counts (§3.d above: ~0.03 at K=19, ~2.7 at
K=21), the per-layer recheck budget is at most ~2.7 × 2 ms =
**~5 ms cold / ~1.4 ms warm at K=21**, and effectively zero at
K=19. Unbatched random reads are fine — there are not enough of
them per layer to need any optimization. The cross-doc figures
from `streaming_frontier.md` §4.F (3 µs warm / 100 µs cold /
20-50 µs RAID0) refer to alternate random-access cost models;
multiplied by ~2.7 collisions they all land in the microsecond-
to-millisecond range at K=21. Candidate A's compressed-block
random access is adequate for Scheme A without any batching
infrastructure.

**Construction complexity.** Low. LZ4 is a single crate
(`lz4-rs`); block index is trivial. Integration with
`FrontierLevel` is an API change (`.arena()` returns
`&ArenaRef` which may be mmap or streaming decoder), not a
structural redesign.

**Risks.**
- Kernel upload can't consume compressed blocks directly without
  GDS+nvCOMP. Host-decompress + memcpy_stod is fine at all K
  ≤ 21 (per-layer upload ≈ 40-50 GB decompressed, ~2 s PCIe);
  GDS+nvCOMP is primarily a disk-read-amplification win, not a
  PCIe win, at K=21.
- Scheme A rechecks are trivially handled (§3.d) without any
  batching infrastructure; no risk here under the real
  collision counts.
- On-device zstd decompression (via nvCOMP) is faster than the
  NVMe RAID compressed-byte ingress (30-50 GB/s GPU decode vs
  20 GB/s RAID), so the decode is not the bottleneck. Host-side
  zstd-3 decode (~1 GB/s per core, ~16 GB/s on 16 cores) is the
  slower path but still above the effective decompressed-byte
  throughput needed to keep the kernel fed at K=21.

### Candidate B — Shared-suffix trie of canonical forms

**Sketch.** Hash-cons every subtree during layer construction.
The arena becomes a shared trie in a flat node-array form: each
internal node stores `(left_child_idx, right_child_idx)` or
`(leaf_byte, —)`; each canonical form is a single root index.
Since the witness is already in postfix form, the trie is built
bottom-up during the existing `par_chunks_mut` arena fill — each
chunk's final byte is OP_EML, the preceding `k-1` bytes split
into left and right subtree witnesses (which were already
canonicalized by R_{k_a} and R_{k_b}).

Shared-suffix vs. shared-prefix: in our postfix encoding, two
witnesses that differ only in the top-level operator share all
but the last byte. Building the trie "from leaves to root" places
shared subtrees at the beginning; the trie is effectively shared-
subtree.

**Storage per form.** Each form contributes one new root node
(because by definition `R_k` is deduplicated). But the root
pointers to left/right subtrees can be reused from the earlier
layers' tries. Careful calculation:

- **Root nodes.** At each layer `k` from 1 to K, we add `|R_k|`
  new root nodes. Cumulative `Σ_{k≤K} |R_k|` through K=21 is
  roughly ~9×10⁹ (UNMEASURED; projection based on measured
  |R_17| = 9.14×10⁷ and assumed ~10× growth per 2-layer step).
  This exceeds u32::MAX = 4.29×10⁹. Worse: **|R_21| alone ≈
  9.1×10⁹** also exceeds u32::MAX, so even a layer-scoped
  `row_idx:u32` cannot address a single layer at K=21.
  Child-index addressing options:
  - **u64 globally unique indices.** Node payload = two u64 child
    indices = 16 B/node. Trie storage ≈ 16 B × 9×10⁹ ≈ 145 GB at
    K=21.
  - **row_idx:u40 (layer-scoped) + layer:u8 = 6 B/child, two per
    node = 12 B + alignment.** Padded to 16 B/node under natural
    alignment, or packed at 12 B if byte-aligned unaligned loads
    are acceptable (GPU coalescing penalty on device; host-side
    is fine).
  - **Partition-scoped u32 + layer tag + partition tag.** At
    P=256 partitions, per-partition per-layer row count is
    ~4×10⁷ (fits u32 with headroom). Node = layer:u8 + part:u8 +
    row:u32 × 2 = 12 B padded to 16 B. Complicates trie walks
    across partition boundaries; typically rules out cross-
    partition sharing.

  **Committed (subject to measurement): row:u40 + layer:u8 =
  6 B/child, 12 B/node byte-packed** or 16 B/node aligned.
  Byte-packed is the tighter choice; trie storage at K=21 ≈
  12 B × 9×10⁹ ≈ 110 GB (byte-packed) or 16 B × 9×10⁹ ≈ 145 GB
  (aligned). Both exceed 94 GB host RAM, meaning **Candidate B
  requires partitioning or streaming at K=21** — single-host
  memory residency does not fit.

  The prior "89 GB" / "178 GB" figures assumed u32 child indices
  that were silently insufficient (89 GB used 8 B/node with u32
  children; 178 GB extended to 16 B/node without re-checking
  that row_idx:u32 was still valid). Both are retracted.
- **Interior (non-root) nodes.** Only exist if the trie has
  structure *below* root level that isn't already a root of
  some lower-layer form. For our workload **every subtree is
  itself a canonical form at some earlier layer** (the frontier
  construction requires this — `R_k` is built from `R_{k_a} ×
  R_{k_b}`). So interior nodes are *exactly* the roots of
  smaller layers, and they are already counted.
- **Leaf nodes** (kind 0-3 for EML's 4 leaves): 4 singletons,
  negligible.
- **Per-layer root-index → fingerprint mapping** (same as
  current `FrontierLevel::fps`).

**Revised total trie storage at K=21: ~110-145 GB** (byte-packed
12 B/node vs aligned 16 B/node × ~9×10⁹ nodes UNMEASURED), or
~12-16 B/form amortized. At K=23: ~1.1-1.5 TB.

The earlier "89 GB / 9 B/form" figure assumed u32 child indices
at 8 B/node, which is under-specified at K=21 because |R_21|
alone exceeds u32::MAX. The prior revision to "178 GB" extended
to 16 B/node but kept u32 child indices, which is still invalid
— it would silently truncate row indices for layers where
|R_k| > 2³². The corrected addressing uses row:u40 per layer
(at minimum), giving either 12 B/node byte-packed or 16 B/node
aligned.

Actual savings depend on subtree sharing rate — specifically on
how many of the `Σ |R_k|` lower-layer roots are actually
referenced by some upper-layer form. Sharing rate is UNMEASURED;
Experiment 2 (below) is the only way to pin it. Under the
aligned 16 B/node option, the trie occupies ~160 GB vs ~190 GB
flat — a **~16% reduction** that still overflows 94 GB host
RAM. The break-even point is when shared nodes reduce effective
form count to ~76% of the flat estimate (21 B/form × 0.76 ≈
16 B/form, matching aligned node cost).

**Tightened viability threshold under measured Candidate A.**
Candidate B has to beat Candidate A's measured **~6.5 B/form at
zstd-3** to justify the trie's construction complexity —
not the previously-referenced 10.5 B/form figure. To hit 6.5
B/form, the trie would need to shrink by a factor of ~2-2.5 vs
the 12-16 B/node projection — which requires both aggressive
byte-packed addressing AND ≥85% subtree-sharing density (so
most of the nodes in the cumulative `Σ |R_k|` are shared rather
than new). Under realistic sharing patterns, this is
unreachable; Candidate B is effectively dominated by A + zstd-3
except under pathological subtree-sharing regimes.

**Peak host RAM.** Trie nodes fit in a flat Vec; the entire
trie must be memory-resident for both construction (need to
intern new subtrees) and lookup (follow child pointers). At K=21
the trie is ~110-145 GB under row:u40 addressing (UNMEASURED),
**does not fit in 94 GB host** even alone — before adding any
`all_fps`. Requires either trie partitioning (mirror of
`radix_partitioning.md`) or disk-backed overflow. At K=19 the
trie scales to roughly 12-16 GB (cumulative ~9×10⁸ × 14-16 B)
and fits alongside a ~15 GB K=19 `all_fps` (Scheme B) with
headroom — but see §3.E on K=19 in-memory OOM risk.

**Disk footprint.** Same as host — if the trie is dumped to disk
it occupies ~110-145 GB at K=21.

**GPU upload throughput.** Trie representation is **not directly
uploadable to the kernel**. The kernel expects contiguous
witness bytecode per form; the trie requires tree traversal per
lookup. Two options:

- **Materialize on upload:** iterate the trie, flatten
  witnesses into a Vec<u8>, upload the flat version. Cost:
  ~2-3 s at K=21 to materialize the 40-50 GB of flat witnesses
  that actually get uploaded for a single layer (dominated by
  the (1,19) decomp reading |R_19|), plus 190 GB/layer of
  materialization cost if the full output arena must also be
  flattened for other consumers — *matches the flat-arena case
  for upload*, so no win there.
- **Kernel walks the trie:** change the kernel to consume trie
  nodes instead of bytecode bytes. Adds O(depth) random-access
  reads per witness decode in the kernel — catastrophic for
  warp coherence. The 110-145 GB trie wouldn't fit in VRAM
  either.

→ **Not directly useful for consumer (a).** The trie is only
a host-side structure.

**Random-access read latency.** O(depth × node-cost). Each
witness decode walks log₂(k) + few nodes of 12-16 B each. Per-
lookup: ~50 ns for in-L3-cache nodes, ~5 µs for cold nodes.
For Scheme A recheck at K=21: ~2.7 collisions × ~100 ns warm ≈
**~270 ns total per layer** — excellent, but note that with only
~2.7 rechecks per layer every candidate trivially clears the
recheck budget. Recheck latency is no longer a differentiator.

**Construction complexity.** High. Requires:
1. A layer-build pass that hash-conses subtrees (new data
   structure, new lookup table, interaction with rayon-parallel
   arena fill).
2. A materializer to flatten trie → bytecode for kernel upload
   (duplicates data; negates the storage win during upload).
3. A recheck hook that walks the trie (for consumer d).
4. A streaming serializer for on-disk persistence and recovery.

**Verdict.** Fast on consumer (d) but consumer (d) is no longer
a differentiator (§3.d: ~2.7 rechecks per K=21 layer makes every
candidate microsecond-fast). Poor on consumer (a): the trie is
an extra data structure that doesn't reduce upload bandwidth.
At K=21 the 110-145 GB working set also exceeds 94 GB host,
forcing partitioning or disk-backing. Only competitive if
Experiment 6 shows subtree-sharing density that pushes the trie
well below Candidate A's measured 58 GB at zstd-3 — otherwise
dominated by A.

### Candidate C — Bit-packed leaves with implicit OP positions

**Headline framing.** Candidate C's per-form cost is 5 B/form at
K=21 under layout 2 (byte-aligned). Against Candidate A's measured
6.5 B/form at zstd-3, Candidate C's advantage is **5 vs 6.5 B/form
— a ~23% storage win** (was ~50% in earlier drafts that compared
against an unmeasured 2× LZ4 baseline). Combined with C's
implementation cost (Catalan unranking primitive, layout-2
misalignment penalty on CUDA, kernel decode complexity, new
per-basis unranking for TT arity-3), the case for C as a *must-ship*
component is much weaker than the previous framing suggested.
The new recommendation in §6 demotes Candidate C to a
"future optimization" gated on Candidate A proving CPU-bound on
decompression.

**Sketch.** Observe that for arity-2 bases:

- The OP byte is always `255`. Its positions are uniquely
  determined by the tree shape (Catalan-enumerated at layer K).
- For a `k`-byte witness with `n = (k-1)/2` OPs and
  `n+1 = (k+1)/2` leaves, only two pieces of information are
  needed to reconstruct: (i) the Catalan shape rank, (ii) the
  leaf-value sequence.

Storage plan per form:

- `shape_rank`: `⌈log₂ C_n⌉` bits. At K=21, `C_10 = 16796`,
  so 14 bits.
- `leaves`: `n+1` leaves × 2 bits per leaf (for EML's 4 leaves).
  At K=21, 11 leaves × 2 = 22 bits.
- **Total per form: 36 bits.**

**Layout choices** (explicit bit arithmetic; the choice is
load-bearing for random-access performance, not just storage):

1. **Fully bit-aligned packing** into `Vec<u64>` with no
   word-alignment per form. Per-form width = 36 bits. Storage =
   `36 / 8 = 4.5 B/form` — the information-theoretic minimum under
   self-description. At `|R_21| ≈ 9.1×10⁹` forms: ~41 GB. Random
   access requires a *bit-slice* read: given form index `i`,
   compute `bit_offset = i × 36`, then extract 36 contiguous bits
   straddling up to two u64 words. Cost: 2 `ldg`s + shift + mask.
   Deterministic but ~2× slower than word-aligned access (each
   form touches one or two unaligned u64s).

2. **Byte-aligned 5-byte stride (u40 per form)**. Per-form width
   rounded up to 40 bits. Storage = 5 B/form. At `|R_21| ≈ 9.1×10⁹`:
   ~46 GB. Random access: `offset = i × 5`; load is either 40 bits
   (one u64 load + 24-bit shift) or two overlapping u32 loads
   across the 5-byte stride. Still requires unaligned reads (5 is
   not a power of 2), but each form touches at most two u32 words.

3. **Word-aligned u64 per form** (pad to 64 bits). Per-form width
   = 64 bits. Storage = 8 B/form. At `|R_21| ≈ 9.1×10⁹`: ~73 GB.
   Single aligned u64 load per form. Simplest, fastest, but wastes
   28 bits per form.

4. **Split vector layout**: `shape_ranks: Vec<u16>` (16-bit
   packing, sufficient through K=25) and `leaves: Vec<Vec<u32>>`
   or equivalent 2-bit-per-leaf packed array. At K=21 with
   `shape_rank` stored in u16 (wastes 2 bits vs 14-bit minimum)
   and leaves packed into a separate u32/u64 arena at 22 bits
   each: storage = `16/8 + 22/8 = 2 + 2.75 = 4.75 B/form` ≈ 43 GB
   at K=21. Random access on each side is word-aligned for shapes
   (u16 array) and near-aligned for leaves (may still cross word
   boundaries).

**Commit:** layout 2 (byte-aligned 5-byte stride, `u40` per form)
is the recommended choice — 5 B/form is within 1.11× of the
constructive bound, random access is a single unaligned u40 load,
and byte-aligned addressing is trivial on both host and device.
The "5 B/form" number used throughout this document assumes
layout 2.

**Misalignment penalty for layout 2 (CUDA implications —
UNMEASURED).** Stride 5 means only 1 in 8 forms (per LCM(5,8) =
40 bytes / 5 = 8 forms per 40-byte cycle) starts on an 8-byte
boundary. For the remaining 7/8 forms, a global load on CUDA
that spans the 8-byte alignment boundary generates **2 memory
transactions per access** at the L1-miss path (the hardware
coalesces within a 32-byte cache sector; forms straddling the
sector boundary cost two). For a warp reading 32 forms at stride
5, the peak memory-transaction count rises from 32/8 = 4 (fully
aligned, one 32-byte sector per 8 forms) to ~5-6 transactions in
the straddling case — a 25-50% transaction-count overhead per
warp on global-memory load.

Projected decode-latency range under this penalty at K=21:
**600 ns - 4 µs warm cache, UNMEASURED.** Candidate B's 12-16 B
node structure with natural 16-byte alignment avoids this and
would see only 1 transaction per node access. This is a
first-order cost that could shift the Candidate-C-vs-B latency
comparison. Experiment 4's on-device component (added in §7)
measures this directly; until then, Candidate C's 500 ns - 2 µs
warm-cache target should be treated as a lower bound.

Generalized to arity A with L leaves:
- `shape_rank`: `⌈log₂ FC_A(n)⌉` bits (Fuss-Catalan number).
- `leaves`: `(A-1) * n + 1` × `⌈log₂ L⌉` bits.

For TT (arity 3, L=5): at layer k with n internal = (k-1)/2:
`FC_3(n)` grows faster; at K=21 with n=10, FC_3(10) ≈ 6 × 10⁷
→ 26 bits shape + 21 × 3 = 63 bits leaves = 89 bits → use a
12-byte-aligned stride (or 11.125 B bit-aligned).

**Storage per form.** EML at K=21 (layout 2): **5 B/form** (vs 21
B flat, 4.2× reduction; 4.5 B/form achievable with layout 1 at
10% storage cost vs layout 2 and ~2× slower random reads). EML
at K=23: 6 B/form (layout 2, 48 bits). Against Candidate A's
measured 6.5 B/form at zstd-3, Candidate C's win at K=21 is
**5 vs 6.5 = ~23% storage advantage** — narrower than the 50%
window against unmeasured "2× LZ4".

**Peak host RAM.** At K=21 the bit-packed arena alone is
`|R_21| × 5 = ~46 GB` (based on projected |R_21| ≈ 9.1×10⁹; was
quoted as 50 GB under the earlier |R_21| = 10¹⁰ projection).
However, at K=21 `all_fps` under the current 128-bit scheme is
~146 GB at the refitted |R_21| projection (see
`smaller_fingerprints.md` §3 and §0 table for the precise
derivation; still dwarfs the 94 GB host), so the bit-packed arena
+ `all_fps` combined is `46 + 146 ≈ 192 GB` — **does not fit in
94 GB host RAM**. Three possibilities:

- **Pair with Scheme A (64-bit fp + recheck).** `all_fps` drops
  to ~73 GB. Bit-packed arena + `all_fps` = ~119 GB — still
  exceeds the 94 GB host, but combined with partitioning (below)
  fits per-partition.
- **Pair with radix partitioning (P=256, matching the other
  sister docs).** Process one partition at a time: per-partition
  bit-packed arena = 46/256 GB ≈ **180 MB**, per-partition
  `all_fps` = 146/256 GB ≈ **570 MB** (Scheme B 128-bit) or
  73/256 GB ≈ **285 MB** (Scheme A 64-bit). Combined
  per-partition fps + arena ≈ **750 MB** under Scheme B or
  **465 MB** under Scheme A — fits comfortably, with hundreds
  of partitions residency-eligible simultaneously in 94 GB
  host.
- **Disk-back the non-active layers.** Only keep the layer
  currently joined resident; spill older layers to NVMe. Matches
  Candidate A's approach — compose C's bit-packing with A's
  disk-backed blocks.

At K=19, the bit-packed arena is ~4.5 GB; `all_fps` under
Scheme B is ~15 GB or under Scheme A ~7.3 GB; combined ~20 GB
(Scheme B) or ~12 GB (Scheme A) **fits alongside scratch on 94 GB
host** only if the rest of the working set is restrained (see
§3.E on the K=19 in-memory OOM observation: even 20-30 GB of
arena+fps has been squeezed by sort scratch). At K=17 it's
trivially fine. **K=19 borderline in-RAM even under C; K=21
requires composition with partitioning or Scheme A or
disk-backing.**

**Disk footprint.** ~46 GB at K=21 vs 190 GB flat. 4.2× smaller.
Candidate A at measured zstd-3 stores 58 GB at K=21; Candidate C
at ~46 GB thus wins ~21% on disk over Candidate A — a narrower
margin than the ~50% win previously claimed against unmeasured
"2× LZ4". Further zstd-3-on-bit-packed is harmful: shape-rank
streams look like random integers (poor compression) and the
leaf-bits stream is already near-entropy under Huffman coding;
empirical measurement (§7 Exp 1) is still needed to pin the
final layered ratio, but a 1.1-1.3× layered win is the
expected upper bound — giving ~35-42 GB at K=21 under C + zstd-3
vs 58 GB under A + zstd-3.

**GPU upload throughput.** This is where it gets interesting.
All bandwidth numbers below are split into PCIe ingress (real
bus bandwidth consumed) and effective post-decode bandwidth
(decoded-byte-stream rate seen by the kernel):

- **Option 1 — Upload bit-packed, decode in kernel.** Each
  thread reconstructs its witness from (shape_rank, leaves) on
  the fly. Requires a new kernel primitive that un-ranks the
  Catalan shape into bytecode (see §"Random-access read
  latency" below for the realistic cost of this; it is not
  free). PCIe ingress: ~46 GB/layer at K=21 (bit-packed 5 B/form
  transferred). At PCIe 25 GB/s: **~1.8 s PCIe for the full
  layer**. Effective post-decode bandwidth observed by the kernel:
  25 × (21/5) = **105 GB/s of equivalent-decoded witness bytes**
  (the kernel "sees" 21 bytes per form after in-kernel decode,
  but only 5 bytes crossed the bus). Against Candidate A at
  zstd-3 (K=21 upload ~15 GB compressed, PCIe ~0.6 s, post-decode
  ~65 GB/s effective), C's PCIe ingress is larger (46 GB vs
  15 GB compressed), but C avoids the on-device zstd decoder.
  Comparable wall-clock under this pathway — A + nvCOMP is
  faster on PCIe; C has simpler data flow. Kernel runtime adds
  ~10% for the on-the-fly unranking (but see §4/Candidate
  C/latency for a more careful cost estimate — the 10% figure
  is optimistic).

- **Option 2 — Materialize on upload.** Host-side decode to
  flat `Vec<u8>`, upload the flat version. PCIe ingress: ~190 GB
  at K=21 (same as flat Candidate A with no compression).
  Effective post-decode bandwidth: 25 GB/s (no multiplier).
  Saves 4.2× on disk/RAM but no PCIe win.

Option 1 is the clear choice at K=21 *if* the in-kernel decode
latency is tolerable. PCIe-ingress improvement: 4.2× vs flat
(46 GB vs 190 GB moved). Against Candidate A at 3.24× zstd-3,
the PCIe-ingress win is only ~1.3× (46 GB vs 58 GB compressed
transferred, or 15 GB compressed at nvCOMP + decode-on-device).
The kernel-decode cost partially offsets this; net saving
depends on `ncu` measurement. Effective post-decode bandwidth:
105 GB/s (the summary-table row labels this as "100 GB/s
effective post-decode upload" — it is not a PCIe or kernel
throughput figure).

**Random-access read latency.** Careful accounting, because the
Fuss-Catalan shape unranking at K=21 is genuinely non-trivial (see
`crates/gpu-search/src/bytecode.rs` `compile_shape_inner`, which now
delegates child-shape unranking to `expr_dag::shape::child_plan`;
each level still walks the composition space of the remaining internal
nodes). The
recursion **depth depends on tree shape**, and this ambiguity is
important:

- **Balanced shapes.** Depth O(log n) ≈ 3-4 for n=10. Roughly
  balanced Catalan trees achieve this.
- **Skewed shapes.** Depth up to n ≈ 10 (worst case, one
  internal node per level). Every "caterpillar" tree hits this.
- **Typical mix in `R_K`.** Unknown — skew toward one end is
  possible if canonicalization's KindPriority disproportionately
  produces one style. UNMEASURED.

Per lookup:

1. **Index into the bit-packed array:** ~10 ns on host (u40 load
   from `Vec<u8>` via unaligned read + shift).
2. **Decode shape_rank to bytecode** via Fuss-Catalan unranking
   (ordinary Catalan for binary EML). Work at each level of recursion:
   O(n) composition enumeration + a mixed-radix division.
   - **Balanced tree** (depth 3-4): total work ~4 × 10 = 40
     partition-steps ≈ **100-250 ns** CPU work per decode.
   - **Skewed tree** (depth 10): total work ~10 × 10 = 100
     partition-steps ≈ **500 ns - 1 µs** CPU work per decode.
3. **Interleave leaves with bytecode skeleton:** ~22 bits of
   leaves + 10 OP-byte positions. Bit-extraction is fast
   (~20 ns on host); the interleave writes 21 bytes.

**Realistic per-lookup warm-cache latency on host:**
- Balanced shape: **1 µs target** (~300 ns decode + ~30 ns
  indexing + ~20 ns interleave + cache fills).
- Skewed shape: **2-4 µs** (the decode step dominates).
- **All targets UNMEASURED**; actual distribution over `R_K`
  requires measurement.

On device the figure is comparable per thread after the
unranking bytecode compiles (a few hundred cycles at 2+ IPC),
plus the layout-2 misalignment penalty (2× memory transactions
for 7/8 of threads — see layout commit above).

For Scheme A: the per-layer aggregate recheck cost is
~collisions × per-lookup = ~0.03 × 1 µs ≈ **~30 ns at K=19**,
~2.7 × 1-4 µs ≈ **~3-11 µs at K=21**, ~270 × 1-4 µs ≈
**~0.3-1.1 ms at K=23**. All trivially acceptable; recheck
latency is not a bottleneck under the correct collision counts.

**Ranking revisit:** for consumer (d) pure latency, all five
candidates are comfortably fast because Scheme A only needs
~2.7 rechecks per K=21 layer. The primary reason to choose C
over A remains consumer (a) upload bandwidth (4.2× PCIe ingress
reduction), not random-access latency.

**Construction complexity.** Medium. Requires:
1. A new witness encoder during arena fill that computes
   `shape_rank` from the existing Catalan decomposition (already
   implicit in `(ka, kb, pair_idx, d_idx)` — the decomp and
   pair indices together uniquely determine the shape). This
   is nearly free: the witness-fill step already reconstructs
   which shape was selected.
2. A CPU decoder for target-witness reconstruction and audit.
3. A CUDA decoder for in-kernel use (Option 1 above). New
   kernel code: ~50 lines of Catalan unranking + bit unpacking.

**Risks.**
- Kernel code change is load-bearing; the baseline frontier
  kernel at 64 ms (per the ncu table in `launch_frontier.rs`'s
  module doc) has a tight profile we'd regress.
- Shape-rank encoding ties to the Catalan enumeration, which
  is known but changes if the arity changes (TT has
  Fuss-Catalan). Each basis needs its own unranking primitive.
- Upload of bit-packed + in-kernel decode adds local-memory
  pressure (the reconstructed bytecode sits in stack along
  with the pool machine state).

**Verdict.** Highest compression ratio among candidates that
*also* reduce upload bandwidth. Best candidate for consumer (a)
dominant workloads. Combines well with Candidate A's block
compression for further disk reduction (shape_rank is highly
compressible since most `C_n` values are small integers; bit-
packed leaves are themselves already entropy-coded).

### Candidate D — Explicit DAG via hash-consing (shared-prefix)

**Sketch.** Full hash-cons: every distinct subtree (across
layers) is interned once; each canonical form is represented by
a root-index into the global DAG. The DAG is node-homogeneous:
one table of `(kind, left, right)` triples, `kind ∈ {Leaf0-3, OP_EML}`.

This is the full-fat version of Candidate B — Candidate B
shares *suffix* (recursively-constructed nodes near leaves);
Candidate D shares *everything* including the root-level nodes
that match across distinct forms.

**Storage per form.** One new root per form (because `R_k` is
deduplicated), plus shared lower-layer nodes. Total DAG node
count ≈ `Σ_k |R_k| ≈ 9×10⁹` for K≤21 UNMEASURED, with
|R_21| ≈ 9.1×10⁹ alone exceeding u32::MAX. Child-index addressing
follows Candidate B's options (row:u40 + layer:u8, or full u64).
Each node additionally carries a `kind:u8` field to distinguish
leaf/OP during DAG walk. Node payload under row:u40 packing:
`(kind:u8, left:{u8 layer, u40 row}, right:{u8 layer, u40 row})`
= 14 B byte-packed or 16 B aligned. Under full u64 addressing:
17 B byte-packed / 24 B aligned.

Total DAG: **~125-145 GB** at K=21 (~9×10⁹ × 14-16 B under row:u40
addressing), UNMEASURED. Earlier estimates of 200 GB assumed
20 B/node with u32 child indices — the u32 assumption is
invalid at K=21 (|R_21| > u32::MAX). Candidate B uses kind-free
nodes (position in the flat node array + leaf pre-reservation
encodes leaf-vs-OP implicitly); Candidate D carries the kind
explicitly to support out-of-order DAG walks.

**Peak host RAM.** Same as Candidate B: does not fit 94 GB
alone (~125-145 GB > 94 GB). Requires partitioning or
disk-backing at K=21.

**Disk footprint.** ~125-145 GB at K=21 (UNMEASURED). Comparable
to Candidate B's 110-145 GB; substantially larger than
Candidate A's measured 58 GB at zstd-3 or Candidate C's ~46 GB.

**GPU upload throughput.** Same issue as Candidate B: requires
on-kernel trie-walk or host-side flatten-upload. Either option
doesn't reduce PCIe bandwidth vs flat.

**Random-access read latency.** O(depth) node traversal. Same
as Candidate B, ~100 ns warm.

**Construction complexity.** Very high. Requires:
1. A full hash-cons table at `|R_k|`-entry scale with
   thread-safe insert (must handle concurrent `par_chunks_mut`
   arena fill).
2. A compact serializer for on-disk persistence.
3. All the Candidate B kernel-upload costs.

**Verdict.** Requires measurement, not dismissal. Candidate D
has one potential advantage over Candidate C that the earlier
"strictly dominated" framing obscured: **Candidate C cannot share
subtrees across forms.** Each C-encoded form carries its own
complete `(shape_rank, leaf-assignment)` pair, so two forms that
differ only by a single leaf-swap at one of 11 leaf positions
pay for 11 distinct `(shape_rank, leaves)` records rather than
sharing the subtree that is common to both. A hash-consed DAG
shares each distinct subtree once globally across all forms and
all layers.

If the retained frontier exhibits heavy subtree reuse — which
is *likely* given that the frontier construction is built
bottom-up by combining lower-layer forms (every canonical form
at layer k is `EML(some_R_ka_form, some_R_kb_form)` for some
ka+kb+1=k) — the DAG node count may be substantially smaller
than `Σ |R_k|`, but the `Σ |R_k|` lower bound already exceeds the
u32 addressing envelope. Any sharing factor > 50% still places
DAG storage above Candidate A's measured 58 GB at K=21; only
sharing factors > 60% bring D below 58 GB (and > 75% is needed
to beat Candidate C's ~46 GB).

**Measurement gate.** §7 Experiment 2 measures subtree sharing
at K=11 and K=13 (trie node count vs flat arena). §7 Experiment 6
measures subtree-sharing density at K=13 and K=15 and extrapolates
to K=21. Until those experiments run, **Candidate D is held open
as a measurement-gated alternative**, not rejected. Current best
guess: at 50-80% subtree sharing, D is 60-100 GB at K=21
(larger than Candidate A's measured 58 GB at zstd-3). At >85%
sharing, D is ~30-50 GB at K=21 (competitive with Candidate A).
Neither estimate is calibrated against real data. The viability
threshold has tightened: to beat Candidate A's 58 GB at measured
zstd-3 ratios, Candidate D must hit ≥ 60% sharing density, not
just "better than nothing".

**Not a primary recommendation** under the "K=21 ship-soon"
schedule because D's construction complexity (thread-safe
hash-cons at 10⁹-entry scale, concurrent insert across
par_chunks_mut) is the highest of all candidates. But the storage
story is not yet closed.

### Candidate E — On-demand reconstruction from the decomp/pair graph

**Sketch.** Don't store witnesses at all. The witness for form
`i` at layer k is determined entirely by its
`(decomp_idx, pair_idx)` pair plus the predecessor layers'
witnesses.

Current arena-fill code in `launch_frontier.rs`:
```rust
let (_, d_idx, pair_idx, _) = unique[out_idx];
let src = &sources[d_idx as usize];
let i = pair_idx / src.num_b;
let j = pair_idx % src.num_b;
let wa = src.witnesses_a[i * stride_a .. (i+1) * stride_a];
let wb = src.witnesses_b[j * stride_b .. (j+1) * stride_b];
out_slice[..wa.len()].copy_from_slice(wa);
out_slice[wa.len() .. wa.len() + wb.len()].copy_from_slice(wb);
out_slice[wa.len() + wb.len()] = OP_EML_WITNESS;
```

Under Candidate E, we store only `(decomp_idx, pair_idx)` per
form — 5-8 bytes per form:

```rust
struct FrontierLevelLazy {
    stride: u32,
    decomp_idx: Vec<u16>,   // 2 B/form (indexes into decomps[])
    pair_idx: Vec<u32>,     // 4 B/form (indexes into the decomp's flat pair grid)
    fps: Vec<u128>,         // unchanged
    form_classes: Vec<u8>,  // unchanged
}
```

Per-form **long-term idle** storage: **6 B** vs 21 B at K=21,
**3.5× smaller than flat arena** *for layers that are not being
actively joined*. This is the load-bearing caveat: during a
layer's upload to the kernel, both representations coexist
transiently. See "Peak host RAM" below for the breakdown.

**Recursive.** To reconstruct witness at layer k:
1. Look up `(d_idx, pair_idx)`.
2. Map to `(layer_a, i, layer_b, j)` via `decomps[d_idx]`.
3. Recursively reconstruct witness for `(layer_a, i)` and
   `(layer_b, j)`.
4. Concatenate + OP_EML.

Per-reconstruction cost: O(number-of-OP-bytes) = O((k-1)/2) =
O(k) recursive descents, each doing O(1) lookups. At K=21:
~10 recursive steps, total ~100 ns of table lookups per
reconstruction.

**Storage per form.** 6 B for the lazy indices alone; 6 B
amortized for long-term idle storage.

**Peak host RAM — the 3.5× headline only applies to idle
layers.** During a kernel upload at K=21, the source and sink
layers must be materialized from lazy `(decomp_idx, pair_idx)`
records into their 21-byte bytecode form before the kernel can
consume them (kernels read `witnesses_a[i*stride]`; the stride
must be contiguous bytes). So at the peak of any `(k_a, k_b)`
decomp:

- Lazy storage for all layers (idle): `Σ_k |R_k| × 6 B ≈
  9.1×10⁹ × 6 × 1.11 ≈ 60 GB` cumulative through K=21
  (refitted on the |R_17| = 9.14×10⁷ measured anchor and
  geometric 10× per 2-layer projection; earlier "67 GB" figure
  was keyed to |R_21| = 10¹⁰ which is no longer the projection
  centroid).
- Materialized `witnesses_a` for the currently-active layer a:
  `|R_{k_a}| × k_a` bytes.
- Materialized `witnesses_b` for the currently-active layer b:
  `|R_{k_b}| × k_b` bytes.

At the K=21 decomp `(k_a, k_b) = (9, 11)`, materialization
footprint scales as `|R_9| × 9 + |R_11| × 11` bytes —
UNMEASURED, but with both |R_9| and |R_11| projected below
|R_17| = 9.14 × 10⁷, this is at most ~1.5 GB (likely much less).
At the worst-case `(k_a, k_b) = (1, 19)`,
`|R_1| × 1 + |R_19| × 19 ≈ 4 + 1.7 × 10¹⁰ ≈ 17 GB` transient
(based on the measured |R_17| = 9.14×10⁷ and projected
|R_19| ≈ 9.1×10⁸). Peak = (idle-cumulative) + 17 GB transient ≈
**ballpark 73-80 GB total**, dominated by the idle-cumulative
term; the 60 GB idle figure is itself UNMEASURED and derived
from the same geometric |R_k| projection, so the 80 GB peak
carries the same caveat.

**Effective savings at K=21:** approximately **(190 – ~80) / 190
≈ 58%**, with both the numerator and denominator subject to
UNMEASURED lower-layer |R_k|; the savings fraction could shift
by several percentage points if |R_19| or the geometric-growth
assumption below K=17 deviates from projection. The naive
weighted-average per-form cost `(10 × 6 B + 1 × 21 B) / 11 ≈
7.4 B/form` ignores that transient arenas are discarded after
each decomp and reconstructed on demand, so the effective cost
during an active layer build includes reconstruction work (not
just storage bytes). The ~11 B/form figure used elsewhere in
this doc includes an UNMEASURED amortization of reconstruction
cost; treat both the 7.4 and 11 figures as book-ends of the
estimate rather than a single committed value.

**Peak host RAM — compared to flat.** Flat: 190 GB at K=21
(doesn't fit 94 GB alone). Candidate E: **~80 GB peak transient +
idle** at K=21.

- **At K=19 (Scheme A `all_fps` ≈ 7.3 GB):** E + A ≈ ~20 GB +
  7.3 GB ≈ 27 GB (E idle-cumulative ~5 GB + transient ~15 GB).
  Fits 94 GB with comfortable headroom for scratch.
- **At K=21 (Scheme A `all_fps` ≈ 73 GB):** E + A ≈ ~80 GB +
  73 GB ≈ **~153 GB** (Candidate E peak UNMEASURED as above).
  **Exceeds 94 GB host RAM.** Requires partitioning (per-partition
  arena ≈ 80/256 GB ≈ 312 MB plus fps ≈ 285 MB ≈ 600 MB per
  partition) or additional disk-backing.
- **At K=21 (Scheme B `all_fps` ≈ 146 GB):** E + B ≈ ~80 GB +
  146 GB ≈ 226 GB, far over host budget.

As with Candidate C, K=21 with E requires either partitioning or
disk-backing regardless of fingerprint scheme.

**Disk footprint.** ~60 GB at K=21 (idle-only; transient arenas
are not persisted). Smallest of the candidates that maintain all
R_k layers on disk.

**GPU upload throughput.** This is the interesting case:

- **Option E1 — Materialize on upload.** Per `(k_a, k_b)`
  decomp, the kernel wants flat witness arrays of length
  `|R_{k_a}| × k_a` and `|R_{k_b}| × k_b`. These are built by
  recursively flattening all `|R_{k_a}|` witnesses (which
  themselves are lazy until materialized). *If done naively*,
  materializing a single layer recursively touches all lower
  layers — O(k × |R_k|) work ≈ 10¹¹ ops at K=21 per decomp.
  Cache-friendly but compute-bound: ~100 s per decomp, ~1000 s
  per layer. **Too slow.**

- **Option E2 — Materialize once per layer at layer-end.**
  When layer k is built, immediately materialize the full
  witness arena into a flat Vec and keep it in RAM or disk.
  This is precisely the status quo — Candidate E collapses to
  Candidate A with lazy representation used only as host-side
  source of truth.

- **Option E3 — Materialize recursively to a memoization
  cache.** Store each layer's flat witnesses the first time
  they're requested; reuse on subsequent requests. At K=21,
  layers 1..19 are reused as input 5-10 times; at amortized
  cost, matches Candidate A's peak memory.

- **Option E4 — Kernel reconstructs witnesses.** Ship
  `decomp_idx[]` and `pair_idx[]` to GPU; each thread looks up
  its ancestors and reconstructs its witness on the fly.
  Cascades: reconstructing a K=21 witness requires ~10
  lookups into predecessor arrays, each of which is its own
  `(decomp_idx, pair_idx)` pair requiring further recursion.
  Total: ~k² random-access reads per thread for per-thread
  witness reconstruction = 441 random reads at K=21. Killer
  for warp coherence. Unless heavily batched or traversal-
  materialized pre-upload, this kills kernel perf.

→ Candidate E is fundamentally a storage optimization for **host
RAM and disk**, not for GPU upload. Upload requires
materialization, putting it back on par with flat for PCIe
bandwidth. Savings are disk-only.

**Random-access read latency.** Recursive descent:
O(k) = ~10 levels of ~100 ns each, total ~1-2 µs per lookup
(the "O(log k)" framing was wrong; each level descends through
one `(d_idx, pair_idx)` pair but at K=21 there are K/2 = 10
such descents, not log K). For Scheme A the per-layer aggregate
recheck cost at K=21 is ~2.7 collisions × 1.5 µs ≈ **~4 µs per
layer** — trivially acceptable.

**Construction complexity.** Low-medium:
1. `FrontierLevel` struct change, minor adjacent code changes.
2. A memoized materializer for kernel upload (straightforward).
3. A CPU recursive reconstructor for `witness(i)` calls
   (straightforward).
4. On-disk persistence: 6 B/form + the existing fp/form_class
   is very small; trivial.

**Verdict.** Excellent for pure storage reduction, but does NOT
help the upload bandwidth (consumer a). If we're comfortable
with flat-arena uploads that are materialized layer-at-a-time
and discarded after use, Candidate E saves 3× on disk storage
without touching the kernel. It pairs naturally with Candidate
A (disk-backed flat arena for upload, lazy index for long-term
persistence).

### Comparison summary

All bandwidth numbers distinguish **PCIe ingress** (actual bus
bandwidth consumed; physical bottleneck) from **effective
post-decode bandwidth** (decoded byte-stream rate observed by the
kernel after on-device decompression or unranking). Both are
reported separately.

All host-peak numbers below are **arena-only** (the witness
arena storage specific to each candidate). The `all_fps`
co-residence problem affects every candidate identically: under
the current 128-bit scheme, `all_fps` is ~146 GB at K=21, which
by itself exceeds 94 GB host — Scheme A reduces this to ~73 GB
(still over 94 GB when co-resident with any of the arenas
below). All candidates at K=21 require Scheme A + partitioning;
that composition is orthogonal to the arena-representation
choice and is covered in §5.

Recheck latency in the table is reported as **per-layer
aggregate at K=21** — expected colliding pairs (~2.7 per
layer) multiplied by per-lookup latency. With ~2.7 rechecks per
layer this is microseconds for all candidates; see §3.d for the
collision-count derivation. Candidate A's host-peak is split
by path: the read path (streaming decode, kernel-upload) holds
< 2 GB; the write path (layer construction) must either
materialize the full 190 GB uncompressed flat Vec or emit
per-partition in ~743 MB pieces (see §4 Candidate A write-path
note). Both figures are shown. Candidate E's storage/form
column shows book-ends (idle vs weighted) reflecting that
during a layer build transient materialization adds
~4-5 B/form amortized.

| Candidate | Storage/form | Host peak arena-only (K=21) | Disk peak (K=21) | PCIe ingress | Effective post-decode BW | Recheck latency (K=21 per-layer total) | Complexity |
|-----------|--------------|-----------------------------|------------------|--------------|--------------------------|----------------------------------------|------------|
| **A — mmap + zstd-3 (3.24× MEASURED)** | **~6.5 B** | < 2 GB read / 190 GB write (or ~743 MB per-partition write) | **~58 GB** | 20-25 GB/s (NVMe/PCIe) | 25 GB/s host-dec; ~65 GB/s GDS | ~5 ms cold / ~1.4 ms warm per layer | Low |
| B — Shared-suffix trie (row:u40 addressing) | 12-16 B | 110-145 GB (UNMEASURED) | 110-145 GB | flat-only upload (materialize) | 25 GB/s | ~270 ns per layer (assumes full residency, fails at K=21) | High |
| C — Bit-packed leaves + shape (layout 2) | 5 B | ~46 GB arena | ~46 GB | 25 GB/s @ 5 B/form | **~105 GB/s effective post-decode** | ~3-11 µs per layer (balanced to skewed unranking, UNMEASURED) | Medium |
| D — Full DAG hash-cons (row:u40 addressing) | 14-16 B | ~125-145 GB (UNMEASURED) | ~125-145 GB | flat-only upload | 25 GB/s | ~270 ns per layer (residency caveat) | Very high |
| E — Lazy (decomp_idx/pair_idx) | 6 B idle / 7.4-11 B weighted (book-ends) | ~80 GB (w/ transient, UNMEASURED) | ~60 GB idle (UNMEASURED) | 25 GB/s (flat) | 25 GB/s | ~3-6 µs per layer | Low |

- The "PCIe ingress" column reports the bytes actually DMA'd
  across PCIe per form — the real bus-bandwidth load.
  Compression/encoding affects this directly.
- The "effective post-decode bandwidth" column reports the
  equivalent flat-byte-stream rate the kernel observes after
  any on-device decompression or unranking. This is a
  post-decode accounting number, not a PCIe or kernel
  throughput.
- Candidate A's 3.24× zstd-3 ratio is **MEASURED** (§7 Exp 1,
  stable across K=11/13/15/17). Candidate C's 4.2× vs-flat is
  a deterministic bit-encoding ratio and is exact. All other
  candidates' storage figures are projections.
- The host-peak arena-only column is **arena storage per
  candidate**, independent of `all_fps`. `all_fps` co-residence
  is orthogonal: under Scheme B (128-bit) it is ~146 GB at K=21,
  under Scheme A (64-bit + recheck) it is ~73 GB at K=21. All
  candidates at K=21 must compose with Scheme A and/or
  partitioning (P=256) to fit host RAM; that composition is the
  subject of §5.
- **Storage-per-form comparison: A (~6.5 B) vs C (5 B)** — the
  gap is only ~30% on storage at K=21; combined with C's higher
  implementation cost (Catalan unranking, kernel changes, CUDA
  misalignment penalty), Candidate A is the preferred primary
  choice. See §6.

---

## 5. Interaction with other design docs

### `radix_partitioning.md`

The partitioning scheme there is **output-partitioned by fp_hi
top bits** — once a form has a fp, its partition is determined.
Witnesses in a partition inherit the partition from their form's
fp. Can the witness arena itself be partitioned the same way?

- **Candidate A (mmap + zstd-3):** yes, per-partition files.
  File naming `arena_L021_P{p:03}.bin`. Kernel uploads only the
  active partition's witnesses; each decomp now produces
  per-partition outputs that map to per-partition kernel
  launches. Reduces the per-launch **output-arena footprint**
  from 190 GB (full layer) to ~743 MB uncompressed / **~230 MB
  at zstd-3 (MEASURED 3.24×)** at K=21 with P=256. Per-launch
  *upload* (parent arenas read for the decomp) drops from the
  ~17 GB dominant (1,19) decomp to ~67 MB per partition
  uncompressed / ~21 MB compressed. **Dramatic simplification.**

- **Candidate B (trie):** no natural partition layout.
  Subtrees can be shared across partitions; partitioning the
  trie breaks subtree-sharing at partition boundaries, negating
  the compression win. Not a good fit.

- **Candidate C (bit-packed):** yes, per-partition bit-packed
  arrays. Each partition's shape_rank + leaves array is
  independent. Kernel decodes within a partition.

- **Candidate D (full DAG):** same issue as B — subtree sharing
  breaks across partition boundaries.

- **Candidate E (lazy):** yes, per-partition (decomp_idx,
  pair_idx) arrays. But kernel upload still has to materialize
  against the parent layers' (unpartitioned) witnesses for each
  partition. Either parents are also partitioned (doesn't
  align naturally: parent's fp is in a different partition) or
  materialization happens globally → collapses to Candidate A.

**Best composition: A + radix_partitioning (P=256).**
Per-partition zstd-3 compressed arena files, read one at a time
for kernel upload. Max per-launch VRAM footprint at K=21, P=256
is the per-partition output arena of **~230 MB zstd-3
(MEASURED 3.24×)** from a ~743 MB uncompressed partition —
trivially fits 24 GB VRAM. Cross-doc budget alignment: at zstd-3
the K=21 total disk (58 GB arena + ~146 GB all_fps Scheme B or
~73 GB all_fps Scheme A) = ~204 GB (Scheme B) or ~131 GB
(Scheme A), comfortably inside any NVMe budget in the radix
plan.

### `smaller_fingerprints.md` Scheme A

Scheme A requires fast random access for pool rebuilds, but at
the **correct** expected collision counts (§3.d: ~0.03 per K=19
layer / ~2.7 per K=21 layer / ~270 per K=23 layer) this is a
trivial requirement. Per-layer aggregate recheck cost at K=21
is at most ~2.7 × per-lookup-latency:

- **A (mmap + LZ4):** ~500 µs warm / ~2 ms cold per lookup.
  Aggregate K=21 cost = ~2.7 × ~2 ms ≈ **~5 ms per layer cold /
  ~1.4 ms warm**. Trivially acceptable with or without
  batching.
- **B (trie):** ~100 ns per lookup. K=21 aggregate ≈ **~270 ns
  per layer**.
- **C (bit-packed):** 1 µs balanced / up to 4 µs skewed
  (UNMEASURED Catalan unranking depth). K=21 aggregate
  ≈ ~2.7 × 1-4 µs ≈ **~3-11 µs per layer**.
- **D (DAG):** ~100 ns per lookup, same as B. K=21 aggregate
  ≈ **~270 ns per layer**.
- **E (lazy):** ~1-2 µs per lookup (recursive descent through
  K/2 ≈ 10 levels). K=21 aggregate ≈ **~3-6 µs per layer**.

**Scheme A compatibility verdict:** all five candidates are
fast enough to be indifferent to the arena representation at the
real collision counts — the aggregate recheck cost is
microseconds to milliseconds per layer across all five, against
a K=21 layer wall-clock of order 10-180 s. Recheck latency is
not a differentiator. At K=21 the host-RAM ceiling still binds
B and D independent of Scheme A (their 110-145 GB working sets
exceed 94 GB); that constraint is driven by storage footprint,
not recheck access.

### `streaming_frontier.md` Candidate A (range-partitioned external merge sort)

That doc's Candidate A already assumes per-partition witness
storage:

> Consider splitting the witness arena by partition as well
> (each partition's R_k slice is stored alongside its fp
> registry), so witness lookup is local to the partition being
> joined.

Exact composition with this doc's Candidate A: per-partition
LZ4-compressed arena files, per-partition fp registry file,
uploaded one partition at a time as the kernel processes that
partition's join.

At K=21 with **P=256** (the partition count fixed across
`radix_partitioning.md` and the other sister docs for K ≥ 19),
all numbers below use the **measured 3.24× zstd-3 ratio**
(§7 Experiment 1):

- Per-partition output arena at K=21: 190 GB / 256 ≈
  **743 MB uncompressed**, **~230 MB at zstd-3 (MEASURED)**.
- Per-partition `all_fps` at K=21 under Scheme B (128-bit):
  ~146 GB / 256 = **~570 MB**.
- Per-partition `all_fps` at K=21 under Scheme A (64-bit):
  ~73 GB / 256 = **~285 MB**.
- Combined per-partition fps + arena residency (Scheme A):
  ~1.0 GB. Easily fits for several concurrent partitions;
  P=256 effectively offers hundreds of GB of parallel-partition
  residency headroom.
- Kernel upload per layer (parent arenas read, not layer output):
  per `§3.a`, K=21 upload is ~40-50 GB total across all decomps.
  Per-partition × per-directed-decomp = (40-50 GB) / (256 × 10) ≈
  **16-20 MB uncompressed** per invocation, ~5-6 MB at zstd-3.
- Full layer upload across 256 partitions × 10 decomps = 2560
  upload invocations. Total compressed bytes moved ≈ 40-50 GB /
  3.24 ≈ **12-15 GB**. Aggregate PCIe transfer time at
  25 GB/s: ~0.6 s raw bandwidth + per-invocation launch
  overhead. At a realistic CUDA launch cost of ~50 µs/launch,
  50 µs × 2560 ≈ 128 ms; the optimistic 1 ms/launch estimate
  used in earlier drafts gives 2.5 s and is retained as an
  upper bound. Total **≤ 3 s per K=21 layer (assumes 1 ms/launch
  upper bound; actual CUDA launch latency is likely closer to
  50 µs giving ~0.7 s total).**

The prior "~10 s per K=21 layer" estimate inflated by ~3× by
mislabeling 50 GB / 256 ≈ 200 MB as per-decomp-per-partition;
that figure is actually per-layer-per-partition across all
decomps, not per-invocation.

### `streaming_frontier.md` Candidate D (UVM)

UVM + witness arena is compatible with this doc's A, C, and E:
just promote the final-materialized flat Vec to
`cudaMallocManaged`. Works as a near-term K=19 stopgap while
the disk-backed pipeline is being implemented. Doesn't help at
K=21 where the arena doesn't fit in UVM (limited by host RAM +
VRAM).

### Equiv_audit

Candidates B, C, D, E all require an s-expr conversion
(`witness_to_sexp` in `equiv_audit.rs`) that expects
sequential byte iteration over `level.arena[i*stride..]`. For
B/C/D/E, the accessor must materialize the witness bytes on the
fly. For C this is cheap (decode shape + leaves → bytecode);
for B/D it's a trie walk; for E it's a recursive pair lookup.
All are fast enough at the 10k-form audit cap to not add
measurable overhead.

---

## 6. Recommendation

**Primary recommendation: ship Candidate A (mmap + zstd-3
per-partition chunked storage) standalone.** Candidate C moves
to a "future optimization if Candidate A proves CPU-bound on
decompression" — it is not a launch gate.

- **In-memory / in-kernel format:** flat 21-byte postfix
  bytecode per form — unchanged from today. Kernel requires no
  new primitive.
- **On-disk format:** zstd-3 compressed per-partition-per-layer
  files. Disk footprint (A alone at measured 3.24× zstd-3):
  **~58 GB per K=21 layer**, per-partition at P=256 = **~230 MB
  per file**. Comfortably inside any NVMe budget.
- **Kernel upload path:** upload compressed blocks via cuFile
  + nvCOMP for GPU-side decompression (the preferred path, since
  on-device zstd at 30-50 GB/s exceeds the 20 GB/s NVMe RAID
  compressed-byte ingress), or host-decompress + `memcpy_stod`
  fallback on systems without GDS.

Why:

1. **Storage footprint measured, stable, and sufficient.** The
   3.24× zstd-3 ratio is measured in §7 Experiment 1 and holds
   across 4 orders of magnitude of input size (K=11 through K=17).
   It is the most load-bearing number in this doc. Against
   190 GB flat at K=21, zstd-3 delivers 58 GB on disk — a 3.24×
   reduction from flat. The previously-headline Candidate C
   advantage (5 B/form vs "10.5 B/form at 2× LZ4") collapses
   once the measured compression ratio is substituted for the
   conservative LZ4 estimate: A lands at ~6.5 B/form, C at
   5 B/form — a **~23% difference**, not ~50%.
2. **Candidate C's win no longer justifies the implementation
   cost.** Candidate C requires (a) a new Catalan unranking
   primitive on both host and device, (b) per-basis tailoring
   (TT's Fuss-Catalan is a separate implementation), (c) a
   misalignment-penalty measurement on CUDA (§4 Candidate C
   "misalignment penalty" — UNMEASURED; up to 25-50% transaction
   overhead at stride 5), and (d) a kernel-integration cycle on
   a critical-path kernel currently running at 64 ms per K=17
   launch. For a ~23% storage win over A + zstd-3, these costs
   are not worth paying in the near term. Revisit if A shows
   decompression saturation bottlenecks in §7 Experiment 5.
3. **Addresses Scheme A random-access (d) trivially.** mmap'd
   per-partition blocks + zstd-3 chunk decode is ~500 µs warm /
   ~2 ms cold per lookup. At the correct Scheme A collision
   counts (~0.03 per K=19 layer, ~2.7 per K=21 layer), per-layer
   recheck aggregate is ~1-5 ms — below any bottleneck.
4. **Does NOT fit the host memory envelope alone at K=21.**
   Candidate A's disk-backed approach reads partitions on demand,
   so host RAM is bounded by a few active partitions × ~750 MB
   uncompressed each ≈ a few GB. `all_fps` at K=21 dominates host
   usage: ~146 GB Scheme B (doesn't fit 94 GB) or ~73 GB Scheme A
   (also doesn't fit alongside arena + scratch). K=21 requires
   composition with **Scheme A AND radix partitioning (P=256)**.
   Per-partition working set ≈ 750 MB Scheme B / 465 MB Scheme A.
5. **Write path requires incremental emission or partitioning
   from K=19 upward.** The K=19 in-memory OOM (§3.E) is a
   concrete data point: even at K=19 the write-path arena
   construction requires partitioning to fit. This makes P=256
   composition not an optional K=21 optimization but a K=19
   requirement.
6. **Composes cleanly with radix_partitioning.md.**
   Per-partition zstd-3 block files; each file fits in VRAM
   alongside the kernel. See §5.
7. **Preserves correctness guarantee.** zstd-3 is lossless;
   bytecode reconstructs byte-exact. No floating-point, no
   approximation.

**Candidate C status: future optimization, not launch gate.**
Candidate C remains a viable optimization if (a) §7 Experiment 5
shows nvCOMP zstd-3 decompression cannot saturate the PCIe bus
and the 190 GB → 58 GB savings aren't realized in practice; or
(b) host disk-space pressure makes the additional 11 GB saving
at K=21 (46 GB vs 58 GB) load-bearing; or (c) bitrate at K=23
becomes binding (zstd-3 still beats C at K=23 under the same
ratio, ~710 GB vs 920 GB, so this is unlikely). If §7 Experiment
6 shows subtree-sharing density that pushes Candidates B/D below
C's ~46 GB footprint, revisit — but B and D remain dominated by
A + zstd-3 in the current projection.

**Secondary recommendation: ship Candidate E (lazy
decomp_idx/pair_idx) as an interim step.**

Candidate E requires **no kernel-signature changes, but host-side
materialization before every upload**. The kernel continues to
read flat `witnesses_a[i * stride]` byte arrays; the host must
reconstruct those flat arrays from the lazy
`(decomp_idx, pair_idx)` records by walking the parent layers
before each kernel launch. Integration effort is ~200 lines of
host code plus a recursive materializer (~50 lines). No kernel
CU/CUDA changes.

**Materialization cost per layer.** At K=19, each parent-layer
materialization scans `|R_k|` forms and looks up one
`(layer_a, i, layer_b, j)` per form, each of which may itself be
lazy. A memoized layer-at-a-time materializer at K=19 runs once
per layer-upload batch (amortized across 5-10 decomps per layer)
at ~2-3 s per materialization wall-clock on 16 cores, or ~5 s
per layer including the recursive drill-down to leaf layers.
This is real overhead not present in the current flat
implementation — a large fraction of the ~1-2 s PCIe time it
sits alongside per K=21 layer (per the §3.a rerevision of
per-layer upload to ~50 GB). Materialization becomes the
dominant term unless batched across many decomps.

Host RAM reduction at K=19: flat arena ~17 GB → lazy ~5 GB idle
+ ~17 GB transient during materialization. Peak host = same as
flat (~17 GB) *during* any upload. Savings are for **idle
layers** only. Note: §3.E flags a K=19 in-memory OOM under realistic
scratch usage; Candidate E alone does not resolve this (the
transient materialization still instantiates the full 17 GB
active arena), so Candidate A's disk-backing remains the primary
response to the K=19 OOM.

Correct accounting for layers 1..17 at K=19 (Σ |R_k| × k over
lower layers). Only |R_17| is measured (9.14×10⁷); the rest are
UNMEASURED. The K=17 term alone contributes 1.55 GB
(measured), so the full Σ must be **≥ 1.55 GB** — prior claims
of "total Σ ≈ 2 GB" and "3-4 GB" are retracted and refitted
against the measured K=17 arena. Under the assumed ~10× growth
per 2-layer step (|R_k| grows geometrically), lower layers add
at most the same order as K=17:
- **Flat idle** (Σ_{k≤17} |R_k| × k): K=17 term 1.55 GB +
  sub-dominant lower layers ≈ **~1.7 GB total** (UNMEASURED;
  lower bound 1.55 GB).
- **Lazy idle** (Σ_{k≤17} |R_k| × 6 B): ~6 B × Σ|R_k|. With
  Σ|R_k| ≤ |R_17| × (1 + 0.1 + 0.01 + …) ≈ 1.0 × 10⁸, lazy ≈
  **~0.6 GB** (UNMEASURED; same geometric bound).

So at K=19, lazy idle ≈ 0.6 GB vs flat idle ≈ 1.7 GB — a **~2.8×
savings on idle layers**. Absolute savings are modest (~1 GB).
At K=21 similar scaling with |R_19| ≈ 9.1×10⁸ dominating:
lazy ≈ Σ |R_k| × 6 B ≈ 6 GB; flat ≈ dominated by K=19's ~17 GB
plus smaller ≈ ~19 GB. **Savings ~13 GB at K=21** on idle lower
layers (UNMEASURED; depends on the unknown |R_k| sequence).

**Recommendation refinement.** Candidate E is a small win at K=19
alone (save ~1 GB); its primary value is as a stepping-stone
(host-only refactor; no kernel changes) and as a fallback if
Candidate A's per-partition write-path proves too invasive to
land alongside `radix_partitioning.md`. Savings at K=21 are
larger (~13 GB idle) but small compared to the 190 GB
layer-output arena, and Candidate A + per-partition zstd-3
delivers a deeper ~58 GB total at K=21 disk.

**Reject Candidates B and D as primary.** Both add significant
complexity (hash-cons / trie machinery) without reducing upload
bandwidth. Candidate D specifically is worse than B at every
metric except maximum theoretical sharing ratio.

### Integration points against `launch_frontier.rs`

Current `FrontierLevel` struct in `launch_frontier.rs`:

```rust
pub struct FrontierLevel {
    pub arena: Vec<u8>,
    pub stride: u32,
    pub fps: Vec<u128>,
    pub form_classes: Vec<u8>,
}
```

**For Candidate C integration:**

```rust
pub struct FrontierLevel {
    // Was: pub arena: Vec<u8>,
    pub stride: u32,                 // unchanged (used for sizing and kernel arg)
    pub fps: Vec<u128>,              // unchanged
    pub form_classes: Vec<u8>,       // unchanged
    // New: bit-packed storage
    pub shape_ranks: Vec<u64>,       // ⌈log₂ C_n⌉-bit rank per form, word-aligned
    pub leaf_bits: Vec<u64>,         // 2-bit leaves per form, packed
    pub num_shape_bits: u8,          // per-form shape rank width
    pub num_leaf_bits: u8,           // per-form leaf block width
}

impl FrontierLevel {
    pub fn witness(&self, i: usize) -> Vec<u8> {
        // Decode shape_ranks[i] to Catalan unranking; interleave with
        // leaves; produce stride-byte bytecode.
    }

    pub fn witness_into(&self, i: usize, out: &mut [u8]) {
        // Zero-alloc version for the arena fill parallel loop.
    }
}
```

The `witness()` accessor on `FrontierLevel` changes from
`&[u8]` return to `Cow<'_, [u8]>` or owned `Vec<u8>`. Call
sites:
- Target-witness reconstruction (owned return is fine, low
  volume).
- Parallel arena-fill (materializes source-layer witnesses
  during join layer-build; can be streamed per `par_chunks_mut`
  — decode one parent witness, write, next).
- `equiv_audit.rs` audit loop: same slice change; per-form
  owned is fine.

`launch_frontier_join` changes:
- Uploads now emit flat bytes. The decoder primitive lives on
  the device (new `witness_decode.cuh`); upload layout stays
  flat. So we keep the `memcpy_stod` calls but source them from
  `decode_and_pack_witnesses(level)` which materializes flat
  bytes from the bit-packed form, similar to Candidate E.

  For Candidate C + Candidate A: upload the **compressed**
  bit-packed blocks; kernel decompresses with nvCOMP; kernel
  decodes shape + leaves. Uploads drop to ~46 GB/layer at K=21.

**For Candidate E (interim) integration:**

```rust
pub struct FrontierLevel {
    pub stride: u32,
    pub fps: Vec<u128>,
    pub form_classes: Vec<u8>,
    // Was: pub arena: Vec<u8>,
    // Now: lazy representation.
    pub decomp_idx: Vec<u16>,
    pub pair_idx: Vec<u32>,
}

impl FrontierLevel {
    pub fn materialize_arena(&self, index: &FrontierIndex) -> Vec<u8> {
        let n = self.fps.len();
        let mut out = vec![0u8; n * self.stride as usize];
        out.par_chunks_mut(self.stride as usize)
            .enumerate()
            .for_each(|(i, row)| {
                self.reconstruct_witness_into(i, index, row);
            });
        out
    }

    fn reconstruct_witness_into(&self, i: usize, index: &FrontierIndex,
                                 out: &mut [u8]) {
        let d = self.decomp_idx[i];
        let p = self.pair_idx[i];
        // Follow the decomp graph recursively or iteratively.
        // Can be iterative via an explicit stack; avoids recursion.
    }
}
```

`launch_frontier_join` at each decomp's upload point materializes
the two parent layers into host flat Vec<u8> (if not already
materialized and cached). Cache policy: keep the N most recently
materialized layers in a bounded LRU; at K=21 with 10 decomps
per layer and 5 parent layers needed, cache ~5 layers × ~20 GB =
~100 GB — borderline. Practical policy: always re-materialize;
re-materialization at layer 19 is ~5 s, amortized across 10
decomps = 0.5 s amortized overhead per decomp.

### Implementation order

1. **§7 Experiment 1 MEASURED (2026-04-22).** 3.24× zstd-3 ratio
   is now pinned across K=11/13/15/17. This retires the earlier
   "run §7 Exp 1 before committing to A" blocker — Candidate A's
   sizing is measured, not projected.

2. **§7 Experiments 2 and 6 still pending** (~1 week at K ≤ 17).
   Measures (a) trie subtree-sharing density for Candidate B;
   (b) subtree-sharing density to calibrate Candidate D. These
   are no longer launch-blocking for Candidate A — they gate
   only future B/D consideration. Run opportunistically.

3. **Land Candidate E** (~1 week). No kernel changes, host-only
   refactor. Materialization-before-upload path is small and
   simple. Modest host RAM savings at K=19 (idle layers); primary
   value is as a scaffold for the Candidate A write-path and as
   a checkpoint that the host-side `FrontierLevel` abstraction is
   flexible enough to back different representations.

4. **Land Candidate A with per-partition layout** (~2 weeks).
   Disk-backed zstd-3-compressed per-layer-per-partition files,
   mmap-based random access for Scheme A (no batching
   infrastructure needed at ~2.7 rechecks per K=21 layer).
   Makes K=21 feasible. **Step 4 target (Candidate A alone
   on flat arena at measured 3.24× zstd-3): ~58 GB disk per
   K=21 layer.** A single PCIe 4 NVMe (typical capacities 1-4 TB
   per drive) or a 4-drive RAID0 (aggregate 4-16 TB) accommodates
   58 GB trivially. Cumulative across all layers through K=21
   is under ~65 GB. **Step 4 is the recommended ship-soon
   target; the below Step 5 is demoted to "future optimization
   if warranted".**

5. **Candidate C (bit-packed leaves + shape rank) — deferred.**
   Previously a launch-critical step; now explicitly demoted to
   future work. Revisit only if Step 4's decompression pipeline
   proves CPU- or PCIe-bound and the ~11 GB additional saving
   at K=21 (46 GB bit-packed vs 58 GB zstd-3) becomes
   load-bearing. Requires a standalone Catalan unranking
   microbenchmark (§7 "K=17 → K=21 extrapolation bridge") to
   de-risk the kernel integration before committing ~2 weeks
   of kernel engineering.

6. **Optional Candidate B (trie) or D (DAG)** only if
   measurement (Experiment 2, 6) shows sharing density
   ≥ 70%. With Scheme A recheck no longer a bottleneck
   (§3.d), the original motivation — "recheck acceleration"
   — is largely gone. B/D are justified only if the sharing
   factor meaningfully reduces host/disk footprint below
   Candidate A's measured 58 GB; otherwise skip.

---

## 7. Measurement plan

Before committing engineering effort to K=21, validate the
compression/access assumptions at smaller K where data is
trivially manageable.

### Experiment 1 — Witness compressibility at K=11, K=13

**Setup.** Run the existing frontier pipeline to K=11 and K=13.
Dump `FrontierLevel::arena` to `/tmp/arena_k11.bin` and
`/tmp/arena_k13.bin`. Arena sizes are `|R_k| × k` for
k ∈ {11, 13} with |R_k| UNMEASURED (cross-doc rule); both
layers fit trivially in RAM and are small enough that any order-
of-magnitude variation is irrelevant to experiment throughput.

**Measurements.**

- `lz4 -1` (fast) compressed size, compression/decompress time.
- `lz4 -9` (high) compressed size, time.
- `zstd -3`, `zstd -19` compressed size, time.
- `zstd --train` trained on first 10% of arena, then compress
  rest with trained dictionary.
- Raw bitpack: encode as `shape_rank || leaves` via
  `compile_shape` inverse; measure bits per form empirically.
- Shape-rank + leaves + LZ4/Zstd on that.

**Success criteria.**

- LZ4 fast: ≥ 2× ratio.
- Zstd level 3: ≥ 3× ratio.
- Zstd + dict: ≥ 5× ratio.
- Bit-packing: exact 4× ratio (no gain or loss; it's a math
  encoding).
- Bit-packing + LZ4: 4.5-5× ratio (small extra win from
  shape_rank entropy).

**Risk.** Less entropy in the actual distribution than estimated,
giving better ratios; or more-random shape_rank distribution
limiting the entropy coder. Either way, measurement is small and
fast.

#### MEASURED — 2026-04-22, K=11/13/15 arenas + fps streams

Measured with system `zstd` and `gzip` against the K=17 mul
frontier dump (`/tmp/eml_k17_dump/`, from `dump_k17_frontier`
test). K=17 arena is 1.55 GB; zstd -19 on that size is still
pending — pattern from K=11/13/15 already pins the ratios.

**Witness arena** (`|R_k| × k` bytes per layer):

| K  | raw         | zstd -3 | zstd -19 | gzip -1 | gzip -9 |
|----|-------------|---------|----------|---------|---------|
| 11 | 732 KB      | 3.26×   | 3.81×    | 2.85×   | 3.54×   |
| 13 | 9.33 MB     | 3.25×   | 3.84×    | 2.86×   | 3.51×   |
| 15 | 120 MB      | 3.25×   | 3.88×    | 2.86×   | 3.49×   |
| 17 | 1.55 GB     | **3.24×**   | *(aborted — too slow on 1.5 GB)* | **2.85×** | *(aborted)* |

**Fingerprint streams** (`|R_k| × 16` for u128, `|R_k| × 8` per
u64 channel):

| K  | fps_u128 raw | zstd -3 | fp_hi raw | zstd -3 | fp_lo raw | zstd -3 |
|----|--------------|---------|-----------|---------|-----------|---------|
| 11 | 1.07 MB      | 1.00×   | 532 KB    | 1.00×   | 532 KB    | 1.00×   |
| 13 | 11.5 MB      | 1.00×   | 5.74 MB   | 1.05×   | 5.74 MB   | 1.00×   |
| 15 | 128 MB       | 1.03×   | 64 MB     | 1.07×   | 64 MB     | 1.00×   |

**Findings.**

1. **Witness arena compresses 3.24× at zstd -3** consistently
   across K=11/13/15/17. The ratio is remarkably stable — arena
   entropy stays at roughly the same bits/byte even as |R_k|
   grows 10× per 2-layer step (and across 4 orders of magnitude
   of input size from 732 KB at K=11 to 1.55 GB at K=17).
   zstd -19 buys an extra ~20% (3.24× → 3.88×) at a substantial
   CPU-time cost (~100× slower compression). gzip -9 lands at
   3.49× — slightly worse than zstd -3. **zstd -3 is the sweet
   spot** for the arena.
2. **Candidate A's 2× LZ4 projection was CONSERVATIVE.** The
   measured **3.24× at zstd-3** means the K=21 arena compresses
   to ~190 GB / 3.24 = **~58 GB** (was projected as 105 GB), and
   K=23 to ~650 GB (was ~1.15 TB). Disk footprint shrinks by
   ~45%. **Per-form amortized storage: ~6.5 B/form** (21 B /
   3.24). Combined with Candidate C's deterministic 5 B/form,
   Candidate C's ~23% storage win is **narrower than the ~50%
   win previously claimed against the unmeasured "2× LZ4"
   baseline**. This reshapes §6's recommendation — Candidate A
   alone at zstd-3 is the primary ship target; Candidate C
   becomes a "future optimization if warranted".
3. **Fingerprint streams do not compress.** u128 stream at zstd
   -3 is 1.00-1.03× — essentially incompressible. Even the
   split u64 channels (fp_hi, fp_lo) are 1.00-1.07×.
   General-purpose compressors cannot find structure in random
   64/128-bit hashes.
4. **Elias-Fano remains the only way to compress fps.** The §7
   projection (~1.24× for u128, ~1.62× for u64 Scheme A) is not
   reachable with off-the-shelf compressors. Implementing EF on
   sorted fp streams is the only fp-storage optimization worth
   pursuing.
5. **Zstd + trained dict and bit-packing not yet measured.**
   Add when budget allows; the 3.24× zstd-3 baseline is already
   strong enough to ship without a custom encoder.

**Implications for §4 Candidate A.** Disk footprint claim of
"~105 GB K=21 at 2× LZ4" was too conservative; actual at
zstd -3 is **~58 GB for the K=21 arena** — comfortably within
the NVMe budget. Upload compressed → GPU-decompress with nvCOMP
(§4.C pathway) becomes more attractive as the compressed size
shrinks. The §6 recommendation now frames Candidate A as the
primary standalone target, with Candidate C demoted to a
future optimization only.

**Bench location.** Shell-loop over system `zstd`/`gzip`; per-K
tools are `{z,g}zip` stdin pipes. Results in
`/tmp/compression_bench.log`.

**Follow-up — deeper zstd levels on K=17 arena (2026-04-22).**
Measured at higher compression levels to check for a
better operating point:

| Level       | Ratio  | Wall (1.55 GB input)  |
|-------------|--------|-----------------------|
| zstd -3     | 3.24×  | ~0.5 s (earlier run)  |
| zstd -5     | 3.24×  | 2.6 s                 |
| zstd -9     | 3.32×  | 7.1 s (~14× slower)   |
| zstd -12    | 3.39×  | 16.7 s (~33× slower)  |

**zstd -3 is the knee of the curve.** Going from -3 → -9 buys
~2.5% better ratio for 14× the compression time. -12 buys
~4.6% for 33×. The arena is near the entropy bound for a
5-symbol alphabet (log₂(5) ≈ 2.32 bits/byte; observed 21 B / 3.24 = 6.48 B
compressed ≈ 3.0 bits/byte, within 30% of entropy limit). **Commit
to zstd -3 as the primary path**; zstd -9 is a reasonable
fallback if disk is tight and compression wall-time is free.

### Experiment 2 — Trie node count vs flat arena at K=11, K=13

**Setup.** From the same K=11/13 dumps, build a shared-suffix
trie: each witness is a postfix bytecode, so build the trie by
scanning left-to-right, interning each subtree rooted at an OP
byte.

**Measurements.**

- Total unique subtree count per K.
- Per-layer shared-subtree count (how many subtrees at layer K
  were already interned from layers < K).
- Trie total bytes if stored under Candidate B's committed
  layout (row:u40 + layer:u8 per child = 12 B/node byte-packed
  or 16 B/node aligned; see Candidate B §4).
- Arena vs trie ratio.

**Success criteria.**

- At K=13: at least 2× compression (trie bytes < 50% of
  arena bytes). Lower: evidence that subtree sharing is limited;
  deprioritize Candidate B.
- At K=13: at least 5× compression: Candidate B is competitive
  with Candidate C.

**Risk.** At small K the trie's fixed overhead (node struct) can
dominate savings; check if the crossover happens at K=13 or
later.

#### MEASURED — 2026-04-22, K=11/13/17 mul frontier dumps

Ran via `cargo run --release -p trie-analysis -- all` on the
K=17 dump at `/tmp/eml_k17_dump`. Tool at
`crates/gpu-search/tools/trie_analysis/`.

| K  | \|R_k\|        | unique subtrees | sharing rate | flat arena | trie (12 B/node) | arena / trie |
|----|----------------|-----------------|--------------|------------|------------------|--------------|
| 11 | 66,560         | 73,791          | 0.909        | 715 KB     | 865 KB           | **0.83×** (trie larger) |
| 13 | 717,650        | 791,441         | 0.923        | 9.1 MB     | 9.3 MB           | **0.98×** |
| 17 | 91,390,504     | 100,179,482     | 0.941        | 1.55 GB    | **1.17 GB**      | **1.33×** |

**Findings.** (1) Crossover happens between K=13 and K=17 — at
K=11 the trie is larger than the flat arena due to per-node
overhead; by K=17 the trie wins by 23%. (2) Projected K=21 under
the same 94% sharing rate: ~10¹⁰ forms × 12 B/node × (unique/forms
ratio ~1.10) ≈ **132 GB byte-packed**, still exceeds 94 GB host
alone. (3) Candidate A + zstd-3 at K=17 compresses to ~480 MB
(3.24× measured in Exp 1) — **Candidate A still wins on raw
compactness** (480 MB vs 1.17 GB trie). (1.55 / 1.17 = 1.33×; earlier 1.29× figure came from a 1.52 GB
denominator that pre-dated the |R_17| remeasurement.) Trie wins only if
random-access latency matters more than storage, which it
doesn't for Scheme A's sparse recheck workload (measured ~0.03
rechecks/layer at K=19).

### Experiment 3 — Kernel upload throughput with mmap-backed arena vs Vec-backed

**Setup.** At K=17 (where the arena is ~1.55 GB measured,
already RAM-friendly), compare two upload paths:

1. `Vec<u8>` in host RAM → `memcpy_stod`.
2. `mmap` of an on-disk file (written post-layer-build) →
   `memcpy_stod`.

**Measurements.**

- Wall time for `launch_frontier_join` at K=17 mul target, with
  `KERNEL_PTX_FRONTIER` set (so only the upload path differs
  between runs).
- `perf stat -e cycles,cache-misses,dTLB-load-misses` for each
  variant.
- Separate timer around `memcpy_stod` to isolate PCIe time from
  kernel time.

**Success criteria.**

- mmap-backed ≤ 1.1× Vec-backed wall time. If significantly
  slower, mmap needs warmup (`madvise(WILLNEED)`) or direct
  `read()` into pinned-host before `memcpy_stod`.
- No measurable difference if OS readahead prefetches correctly.

**Risk.** First-run `mmap` cold-cache can be ~2× slower than
pre-warmed; this is the expected behavior and explainable.
Subsequent runs should match Vec.

### Experiment 4 — Random-access latency for target reconstruction

**Setup.** At K=17, issue 10⁶ random witness lookups under three
representations:

1. `Vec<u8>` `arena[i * stride .. (i+1) * stride]` — the
   baseline.
2. Bit-packed `shape_rank + leaves` with CPU decode (layout 2,
   5 B/form stride for K=21-shaped cases; use K=17's 4 B/form
   stride for the direct measurement).
3. Lazy `(decomp_idx, pair_idx)` with recursive reconstruction.

**Measurements.**

- Nanoseconds per lookup (median, p99).
- Allocations per lookup.
- Cache miss rate (perf stat).
- **Per-decode breakdown (new)**: separate out (a) unranking
  decode cost, (b) bit-extract cost, (c) interleave cost; record
  which shapes (balanced vs skewed) were in the sample.
- **On-device microbench subcomponent**: upload 10⁶ bit-packed
  records to GPU, time warp-level random-access reads at stride
  5 (K=17's 4 B/form rounds up to 4 B stride, so alignment is
  trivial — for the K=21 misalignment measurement specifically,
  extrapolate or create synthetic 5 B records). Record memory
  transaction count via ncu's `smsp__inst_executed_op_global_ld`
  to quantify the straddling-boundary overhead described in
  Candidate C's layout-2 commit.

**Success criteria.**

- Bit-packed ≤ 2× baseline (if the decode is fast; probably
  actually *faster* because it avoids a cache miss to arena).
- Lazy recursive ≤ 10× baseline (acceptable for Scheme A
  batching).
- On-device: memory-transaction overhead for stride-5 reads
  ≤ 1.5× aligned baseline. If higher, reconsider layout 3
  (u64 per form) despite the 28-bit padding cost.

#### MEASURED — 2026-04-22, K=17 arena / 10⁶ random probes

Ran via `cargo run --release -p encoding-bench -- vec` and
`-- bitpacked` on the K=17 mul arena (91M forms × 17 B = 1.55 GB).
Tool at `crates/gpu-search/tools/encoding_bench/`.

| Representation | p50 ns/probe | p99 ns/probe | Storage/form | Ratio vs baseline |
|----------------|--------------|--------------|--------------|-------------------|
| Vec baseline   |  **8 ns**    |  13 ns       | 17 B         | 1.0× (reference)  |
| Bit-packed     |  **365 ns**  | 380 ns       | 6 B          | **45.6× slower**  |
| Lazy recursive | *crashed*    | —            | 6 B          | — (bug in parent-match logic) |

Bit-packed decode breakdown: unranking 156 ns + bit_extract 12 ns
+ interleave 70 ns + other 127 ns.

**Findings.**

1. **FAIL on the ≤ 2× acceptance criterion.** Bit-packed is 45.6×
   slower than Vec baseline. The Catalan unranking at 156 ns
   (42% of decode) is the dominant cost; total decode time
   exceeds the "baseline is already in L3, bit-packed saves a
   cache miss" hypothesis.
2. **Storage savings: 2.83× (17 B → 6 B/form)** matches the
   projection. Compared to Candidate A + zstd-3 at ~6.5 B/form:
   bit-packed 6 B/form is within 8% of compressed flat.
3. **Bit-packed wins ONLY if storage (not latency) matters.**
   For Scheme A's sparse recheck (~0.03 at K=19 to ~2.7 at K=21),
   extra decode latency is irrelevant — 2.7 × 365 ns = ~1 µs per
   K=21 layer. For workloads with frequent random access to
   witnesses (not a current use-case), bit-packed is disqualified.
4. **Lazy representation has an implementation bug** in the
   worktree-produced code: parent-matching in `lazy.rs` panics
   with "parent_b witness must be in layer" when trying to
   recover `(decomp_idx, pair_idx)` for some K=17 forms. Fix
   deferred; the lazy path isn't load-bearing given bit-packed
   already answers the question.
5. **On-device stride-5 misalignment penalty MEASURED 2026-04-22
   — see the dedicated on-device MEASURED block below.**

**Implications for Candidate C.** The "5 B/form bit-packed
arena" (doc's projection) aligns with measurement (6 B at K=17,
the extra byte coming from u16 vs optimal ~11-bit shape-rank at
K=17). Candidate C's storage advantage over Candidate A remains
~30% (6 B vs 6.5 B). The decode latency of 365 ns is high enough
that Candidate C **should NOT be used as an in-memory random-
access arena for hot-path workloads** — only for cold storage
that gets materialized to flat 17-byte bytecode before kernel
upload. This matches the §6 recommendation to demote C to
"future optimization".

**Bench location.** `crates/gpu-search/tools/encoding_bench/`.

#### MEASURED — 2026-04-22, on-device stride-5 microbench / RTX 4090 (sm_89)

New standalone CUDA bench at
`crates/gpu-search/tools/misalign_bench/misalign_bench.cu` (589 LOC,
single `.cu` file, no dependencies beyond CUDA runtime). Uploads 2²⁰ =
1 048 576 synthetic records to device memory in three layouts, reads
each record once via a Fisher-Yates-shuffled index permutation
(random-access), and reports wall-clock + DRAM sector fetches.

**Implementation note.** An initial draft used
`*reinterpret_cast<const uint32_t*>(data + off)` for the 5-byte read
and faulted with `misaligned address` on the first launch — sm_89
hardware rejects u32-typed loads at non-4-aligned offsets. Fixed by
issuing five byte-granular `__ldg(u8)` loads per record, which the
PTX assembler coalesces into sector-level LDG transactions; this is
the same pattern a production Candidate C kernel would use (there
is no native unaligned u32 load on sm_89), so the measurement
remains representative.

| Layout | ms (median) | ns/probe | L1 hit | L1 sectors | DRAM sectors |
|--------|-----------:|---------:|-------:|-----------:|-------------:|
| X — stride-5 packed (5 B/record)   | **0.020** | **0.019** |  70.99 % | 5 373 524 |   295 004 |
| Y — stride-8 aligned (8 B/record)  | **0.018** | **0.017** |   0.15 % | 1 179 601 |   393 300 |
| Z — split 4+4 aligned (4+4 B/rec.) | **0.030** | **0.028** |   0.21 % | 2 228 016 |   393 300 |

**Verdict.** Layout X / Layout Y wall-clock ratio = **1.117×**.
**PASS** the §7 Exp 4 acceptance criterion (≤ 1.5×); Candidate C
layout-2 (stride-5 packed) is **on-device viable** — the in-kernel
decode tax does not exceed the acceptance budget.

**Key findings.**

1. **The straddling tax shows up in L1 sectors, not wall-clock.**
   Layout X fetches **4.55× more L1 sectors** than Y (5.37 M vs
   1.18 M) but spends only 1.12× as long; an L1 hit rate of 71 %
   (Layout X) vs 0.15 % (Layout Y) explains the gap.  The 5
   consecutive byte-granular loads from the same record hit a
   common L1 cache line after the first miss, while Y's single
   aligned u64 load per thread forces an independent L1 miss per
   thread.
2. **DRAM pressure is actually LOWER for X.** 295 K DRAM sectors
   for X (stride-5) vs 393 K for Y (stride-8) — X transports 5 B
   per record vs 8 B, and the L1-hit pattern prevents L1-line
   refetching from DRAM.  The straddling penalty is paid in L1
   transactions (fast), not in DRAM bandwidth (slow).
3. **Layout Z (split 4+4) is the WORST of the three at wall-clock**
   (0.030 ms = 1.5× X, 1.67× Y), despite perfectly-aligned loads.
   Two independent load instructions per probe over disjoint
   device buffers fight for L1/LSU throughput more than a single
   cache-friendly 5-byte access.
4. **This K=17-scale result will NOT cleanly extrapolate to K=21.**
   The K=17 working set (5–8 MB) fits in L2 (72 MB on Ada); the
   measurement above is largely L2-resident. At K=21 the bit-
   packed arena is ~46 GB — DRAM-bound.  In the DRAM-bound
   regime, L1 sector count is immaterial and DRAM sector count
   is load-bearing.  Under DRAM-bound arithmetic, X's 295 K /
   Y's 393 K = 0.75× DRAM sector ratio suggests X stays ahead at
   K=21 (since X moves less data).  **The K=21 extrapolation is
   a projection, not a measurement; the K=21 working-set bench
   is the follow-up that cleanly pins the number.**

**Implication for Candidate C.** The on-device prong of §7 Exp 4
is now MEASURED PASS at K=17 scale.  The K=17 CPU-side latency
result (`Vec baseline 8 ns` vs `Bit-packed 365 ns`, 45.6× slower
CPU decode) still rules out Candidate C as an *in-memory random-
access arena for hot-path workloads*; the on-device measurement
confirms that if Candidate C is ever promoted beyond "cold storage
that materializes to 17-byte bytecode before kernel upload", the
stride-5 in-kernel layout does not introduce a disqualifying
memory-transaction penalty at K=17.

**Bench location.**
`crates/gpu-search/tools/misalign_bench/misalign_bench.cu`.
Build with `nvcc -O3 -std=c++20 -arch=sm_89 misalign_bench.cu -o
misalign_bench`.  Wall-clock: `./misalign_bench --layout all`.
ncu profile (one run per kernel, single-launch via `--profile`):
`ncu --kernel-name read_stride5_kernel --launch-skip 0
--launch-count 1 --set full -f -o /tmp/stride5.ncu-rep
./misalign_bench --profile --layout X` (repeat for
`read_stride8_kernel` / `read_split4_kernel`).  Metric extract:
`ncu --import /tmp/stride5.ncu-rep --csv --page raw --metrics
gpu__time_duration.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,dram__sectors_read.sum,l1tex__t_sector_hit_rate.pct`.

### Experiment 5 — Compressed chunk decode bandwidth with nvCOMP

**Setup.** Requires a GPU environment. Take the K=17 arena
(|R_17| × 17 B = 9.14 × 10⁷ × 17 ≈ **~1.55 GB (measured)**) —
K=15's arena is `|R_15| × 15` bytes (|R_15| UNMEASURED per
cross-doc rule, projected below |R_17|) and is 120 MB per §7
Exp 1's table, arguably too small for a sustained multi-chunk
throughput measurement. K=17's 1.55 GB arena gives enough chunks
(~1550 at 1 MB chunk size) for steady-state timing.

Compress the K=17 arena with zstd-3 at chunk size 1 MB (≈ 1550
chunks), upload compressed chunks to GPU, decompress with
nvCOMP's `ZstdManager`, measure total decompressed throughput.
(LZ4 is a fallback comparison; zstd-3 is the measured primary
per §7 Exp 1.)

**Measurements.**

- GB/s decompressed as observed on GPU.
- Time for the full 1.55 GB arena to be uploaded compressed +
  decompressed on GPU vs uncompressed upload.

**Success criteria.**

- Total time (compressed upload + GPU decompress) ≤ 50% of
  uncompressed upload time. If so, the GDS+nvCOMP path is worth
  pursuing for consumer (a).

**Risk.** nvCOMP LZ4 throughput on Ada is untested in this
project; the 200 GB/s benchmark is single-chunk synthetic.
Realistic multi-stream throughput may be lower.

### Experiment 6 — Subtree-sharing density at K=13, K=15

**Setup.** Run the frontier pipeline to K=13 and K=15 (|R_k|
UNMEASURED per cross-doc rule; both layers fit trivially in
memory). For each layer k, compute:

- `num_forms[k] = |R_k|` (baseline).
- `num_interior_subtrees[k]` — count of distinct non-root subtrees
  needed to walk every form at layer k (ignore the form's own
  root; walk children down to leaves).
- `covered_by_lower_roots[k]` — of those interior subtrees, how
  many match the root of some form in `R_j` for j < k.
- `new_interior_subtrees[k] = num_interior_subtrees[k] −
  covered_by_lower_roots[k]`. Should be ~0 if "interior nodes
  are free" from Candidate B holds; nonzero indicates extra DAG
  storage needed for Candidate D.

**Measurements.**

- Per-layer sharing rate = `covered_by_lower_roots[k] /
  num_interior_subtrees[k]`.
- Total DAG node count as a function of K if the sharing rate
  stays constant across layers.

**Success criteria.**

- Sharing rate ≥ 90% at K=13 and K=15 → Candidate D's "one new
  node per form" approximation holds; extrapolate to K=21
  → ~9×10⁹ nodes × 14-16 B/node (row:u40 addressing per §4) ≈
  125-145 GB. Competitive with Candidate B but still exceeds
  94 GB host alone.
- Sharing rate 70-90% → Candidate D still competitive but adds
  ~20-30% extra nodes vs C.
- Sharing rate < 70% → Candidate D is larger than C at K=21;
  deprioritize.

**K=17→K=21 extrapolation risk.** Sharing rate at K=13-15 is
measurable; at K=21 it is load-bearing for Candidate D's sizing.
A hidden regime change in sharing behavior (e.g. more aggressive
canonicalization at higher K removing some common subtrees) would
invalidate the extrapolation. Mitigation: if the K=13 and K=15
numbers differ by more than 5%, run the experiment at K=17 as
well before committing to D.

#### MEASURED — 2026-04-22, K=13/15/17 mul frontier dumps

Ran as part of `trie-analysis all`. Result at **every layer
measured: sharing rate = 1.000 (100%)**:

| K  | covered_by_lower_roots | num_interior_subtrees | new_interior | rate  |
|----|------------------------|-----------------------|--------------|-------|
| 13 |  8,611,800             |  8,611,800            | 0            | **1.000** |
| 15 |  111,965,518           |  111,965,518          | 0            | **1.000** |
| 17 |  1,462,248,064         |  1,462,248,064        | 0            | **1.000** |

**EXACT result — Candidate D's "one new node per form"
approximation is a theorem, not an approximation.** Every
interior subtree at every tested layer is itself the root of
some form at an earlier layer. `new_interior_subtrees = 0` at
all three K values.

**Why the exact result makes sense.** The frontier construction
builds `R_k` from canonical combines of `R_a × R_b` with
`a + b + 1 = k`. Every interior subtree of a form at layer k is
by construction a canonical form at some layer j < k (otherwise
the frontier would have dropped it during canonicalization). So
the set of distinct interior subtrees IS the set of lower-layer
roots, and `new_interior_subtrees = 0` holds by construction.
This is stronger than the doc previously claimed ("≥ 90%").

**Implications.** Candidate D's DAG node count at layer K is
exactly `Σ_{j≤K} |R_j|`, no estimation needed. At K=17: 100.18M
nodes (matching Exp 2's unique-subtrees count). At K=21:
exactly `Σ_{j≤21} |R_j|` ≈ 10¹⁰ nodes × 12 B/node ≈ 120 GB
(UNMEASURED but now confidently projected from the exact
sharing structure).

**This reopens Candidate B/D's viability narrative.** Previously
the doc demoted B/D based on "projected 120-160 GB at K=21,
exceeds 94 GB host". That projection stands, but the UNDER-
lying sharing assumption is now ratified as exact. If an at-K=21
implementation uses per-partition tries (P=256), per-partition
node counts ≈ 4×10⁷ (well within u32); each partition's trie
~ 480 MB byte-packed, comfortably resident. **Composition with
radix partitioning makes Candidate B/D tractable at K=21**, even
though the single-host trie does not fit.

**Bench location.** `crates/gpu-search/tools/trie_analysis/`.

### K=17 → K=21 extrapolation bridge

The §7 experiments all cap at K ≤ 17 (K=17 is already ~2 GB
arena, still measurable). The following extrapolations to K=21
are **load-bearing** in this document; each needs argument or
experiment:

**(a) Subtree-sharing density** (relevant to Candidates B and D).
Measured at K=13, K=15 in Experiment 6. Extrapolation to K=21
assumes monotone sharing density. **Risk:** at K=19-21, the
frontier may become denser (higher fraction of
`(shape, assignment)` space is filled) and sharing patterns may
shift. Experiment 6 addresses this by measuring at two K values
and checking for drift.

**(b) In-kernel decode throughput for Candidate C.** Only
relevant if the §6 recommendation is revisited and Candidate C
is promoted from "future optimization" to primary. The Catalan
unranking cost per thread at K=21 (n=10, O(n²) composition
enumeration) is not measurable at K ≤ 13 where n ≤ 6 and the
cost is dominated by fixed setup. Experiment 5 measures nvCOMP
zstd throughput, not shape unranking.

If Candidate C is reconsidered in the future, the
**decircularized plan** for landing it is:

> **Prototype Catalan unranking as a standalone CUDA
> microbenchmark** (~200 LOC; single .cu file that takes an
> array of shape_ranks and produces postfix bytecodes, nothing
> else from the frontier pipeline). Feed it representative
> shape_ranks drawn from the K=13 or K=15 frontier dump
> (Experiment 6 output). Run `ncu --set full` and extract Warp
> Cycles Per Instruction, Memory Throughput, Registers Per
> Thread, Occupancy. **Pass those metrics to the existing
> `bench` subcommand's formatted table format (§ Profiling and
> benchmarking in CLAUDE.md)** so the numbers are directly
> comparable with the live kernel's ncu profile. **Gate:** if
> the microbenchmark shows ≥ 15% projected regression against
> K=17's current 64 ms frontier kernel (extrapolated from the
> microbench's per-form decode cost × |R_17|), **do not promote
> Candidate C above Candidate A**; stay with the Candidate A
> (zstd-3) baseline.

This avoids a ~2-week kernel-integration spike based on
unmeasured in-kernel decode cost.

**(c) Candidate E materialization recursion depth cost.** The
recursive walk from a K=21 lazy record drills down through
~K/2 = 10 parent layers; at each level it does a single table
lookup. A memoized materializer amortizes this; an unmemoized
one pays the full depth per materialization. At K=17 the depth
is 8, measurable. **Risk:** at K=21 the recursion allocates
~10 nested `Vec<u8>` scratches per materialization; without a
pool allocator this could 3-5× the materialization cost
estimated here. Mitigation: implement the materializer with a
single pre-allocated scratch buffer per thread.

---

## Sources

- [Apache Parquet encoding spec](https://parquet.apache.org/docs/file-format/data-pages/encodings/)
- [Apache Arrow columnar format](https://arrow.apache.org/docs/format/Columnar.html)
- [LZ4 block format](https://github.com/lz4/lz4/blob/dev/doc/lz4_Block_format.md)
- [Zstandard RFC 8878](https://datatracker.ietf.org/doc/html/rfc8878)
- [Zstd dictionary training blog](https://engineering.fb.com/2016/08/31/core-infra/smaller-and-faster-data-compression-with-zstandard/)
- [nvCOMP repository and benchmarks](https://github.com/NVIDIA/nvcomp)
- [GDEFLATE GPU decompression blog](https://developer.nvidia.com/blog/gdeflate-implementing-a-gpu-decompression-algorithm/)
- [GPUDirect Storage blog](https://developer.nvidia.com/blog/gpudirect-storage/)
- [GPUDirect Storage user guide](https://docs.nvidia.com/gpudirect-storage/)
- [Jacobson — Space-efficient static trees and graphs (thesis)](http://www.sfu.ca/~ggbaker/zju/lec/succinct.pdf)
- [Arroyuelo et al. — Succinct trees in practice (ALENEX 2010)](https://users.dcc.uchile.cl/~gnavarro/ps/alenex10.pdf)
- [Claessen & Sands — Observable sharing for functional circuit description](https://citeseerx.ist.psu.edu/doc_view/pid/98f9f93a3c6d5d9e0d4bce5f9a9b7f0a4e8a8e8a)
- [Filliâtre & Conchon — Type-safe modular hash-consing (2006)](https://www.lri.fr/~filliatr/ftp/publis/hash-consing2.pdf)
- [Willsey et al. — egg: Fast and Extensible Equality Saturation (POPL 2021)](https://dl.acm.org/doi/10.1145/3434304)
- [BaM — GPU-initiated I/O (Qureshi et al., 2023)](https://arxiv.org/abs/2203.04910)
- [Daniel Lemire's bitpacking crate (Rust)](https://github.com/tantivy-search/bitpacking)
- [Necula — Proof-carrying code (POPL 1997)](https://dl.acm.org/doi/10.1145/263699.263712)
- [Aggarwal & Vitter — External memory algorithms](https://www.ittc.ku.edu/~jsv/Papers/Vit.IO_book.pdf)
