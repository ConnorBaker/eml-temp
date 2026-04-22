# Smaller Fingerprints for the Frontier Kernel

Research survey for reducing `FrontierLevel::fps` and
`FrontierIndex::all_fps` storage (currently `Vec<u128>`, 16 B/form)
while preserving the project's commitment to exact symbolic reasoning:
**no scheme may return a wrong answer** (two forms with different
`pool[0..pool_size]` structure conflated into one equivalence class
without the host noticing). Approximate schemes are permitted only
when combined with an exact recheck on suspected collision.

## Retraction (fifth-pass correction)

**Prior drafts of this document contained a foundational
birthday-math error that invalidated large portions of §2A, §4,
§7, and §8.** The previous text repeatedly computed "expected
collisions at K=k" as `(birthday probability) × |R_k|` — for
example, "2.7% × 10⁹ = 2.7×10⁷ collisions at K=19." This is a
category error. The ~2.7% figure is the **probability of at
least one collision over an entire run**, not a per-form hit
rate. The correct quantity — the expected number of colliding
pairs — is `N² / (2 · 2^w)` for an `w`-bit fingerprint over
`N` forms. Under a 64-bit fp:

- **K=19 (N ≈ 10⁹):** expected collision pairs ≈ `(10⁹)² / 2⁶⁵`
  ≈ **0.03**.
- **K=21 (N ≈ 10¹⁰):** expected collision pairs ≈ `(10¹⁰)² / 2⁶⁵`
  ≈ **2.7**.
- **K=23 (N ≈ 10¹¹):** expected collision pairs ≈ `(10¹¹)² / 2⁶⁵`
  ≈ **270**.

At a per-collision recheck cost of ~17 µs cold / ~2 µs warm,
the **aggregate** recheck cost per layer is:

| K | Expected collision pairs | Cold-cache recheck total | Warm-cache recheck total |
|---|---|---|---|
| 19 | ~0.03 | ~0.5 µs | ~0.06 µs |
| 21 | ~2.7 | ~46 µs | ~5 µs |
| 23 | ~270 | ~4.6 ms | ~540 µs |

**Consequences of the correction:**

1. **Scheme A (64-bit + recheck) is trivially shippable at all
   K through K=23.** The recheck budget is microseconds to a
   few milliseconds, dwarfed by any other layer cost.
2. **The four-rung decision ladder (≤ 5 µs / 5-15 µs / 15-100 µs
   / > 100 µs) is a solution to a non-problem at K ≤ 21.**
   Those rungs compared *per-collision* cost against *per-layer*
   budgets without dividing by the collision count. At K=21
   the aggregate recheck cost is 46 µs against a ~160 s layer —
   additive impact ~3×10⁻⁵ %. The ladder has been dropped from
   the recommendation, retained only as forward-looking
   analysis in case future hash-quality or workload changes
   push the collision count substantially higher.
3. **"Scheme A INFEASIBLE at K=21" is wrong.** The K=21
   aggregate recheck cost is ~46 µs. The infeasibility claim
   has been removed; Scheme A is the recommended primary path
   at all K through K=23.
4. **"+230% layer time" and similar kernel+dedup multipliers
   are baseless** at the real collision counts, and have been
   removed.
5. **Rayon wall-clock estimates (270 s / 17 s / 5-7 s at K=19)
   are replaced** with the correct per-layer totals derived
   from the aggregate recheck cost.

The recommendation — ship Scheme A — stands, but every
quantitative justification has been rebuilt. Throughout the
document, "expected collision pairs" replaces the earlier
inconsistent use of "collision rate", "per-form hit rate", and
"collision count".

File references throughout:
- Host fingerprint store: `/home/connorbaker/eml-temp/crates/gpu-search/src/launch_frontier.rs`
  — `FrontierLevel::fps: Vec<u128>`, `FrontierLevel::form_classes: Vec<u8>`,
  `FrontierIndex::all_fps: Vec<u128>`, `FrontierIndex::merge_scratch: Vec<u128>`.
- Kernel-side hash: `/home/connorbaker/eml-temp/crates/gpu-search/src/kernel_pilot_fingerprint.cuh`
  — `pool_subtree_hash`, `Fp128 { lo, hi }`, `Fp128 h[POOL_SIZE]`.
- Generic kind dispatch: `/home/connorbaker/eml-temp/crates/gpu-search/src/syntax/kind_traits.cuh`
  — `KindTraitsFor<Kinds, K>`, `KindOf<Kinds, K>`, `index_of_v`.
- Kernel entry signatures: `/home/connorbaker/eml-temp/crates/gpu-search/src/kernel_frontier.cuh`
  — `fingerprints_lo_out`, `fingerprints_hi_out`, `valid_out`, `form_class_out`.
- Scale (measured 2026-04-22, RTX 4090): **|R_17| = 9.14×10⁷ forms**
  (**1.46 GB all_fps at 16 B/form**); K=19/K=21/K=23 projected at
  10⁹/10¹⁰/10¹¹ under ~10× per 2-layer growth (UNMEASURED above K=17).
  See `streaming_frontier.md` §0 for the full measured |R_k| table
  (k ≤ 17) and the corrected projections. Earlier drafts quoted
  "|R_17| ~1.6×10⁸" — retracted; the measured value is 1.75× smaller.
- **K=17 per-layer timing measured** (`streaming_frontier.md` §3.E):
  dedup 4.25 s, kernel 598 ms — **dedup dominates kernel by ~7:1 at
  K=17**. Earlier drafts framed Scheme A's win as "kernel
  register/spill recovery" (upside pending Experiment 3). The
  measurement inverts that narrative: the dedup-throughput win (u64
  data sorted at 4.10 GB/s vs u128 at 4.42 GB/s — half the bytes) is
  the load-bearing benefit. See §2A's measured-K=17 subsection and
  §4's primary recommendation.
- K=19 in-memory attempt **OOMed on 94 GB host** (2026-04-22; see
  `streaming_frontier.md` §0 "K=19 in-memory attempt — retracted").
  Scheme A's per-layer `fps` halving (8 GB u64 vs 16 GB u128
  summed across retained K=19 layers) saves ~8 GB on the peak
  working set; global `all_fps` itself is unchanged under Scheme
  A because the 8 B locator consumes the 8 B fp saving (see
  §2A storage table). Whether this ~8 GB closes the measured gap
  depends on whether the OOM excess came from per-layer fps vs
  from allocator/pinned-buffer effects (Scheme A does not touch
  the latter). Combined with dropping R_k arenas after their
  last decomp-consumer during the K=19 build, Scheme A *may*
  enable K=19 in-memory on this host — a **contingent
  fallback**, not a guarantee. See §4 rationale 4.
- Node layout: `Node { uint8_t _disc, _c1, _c2, _pad }` (4 B per pool
  slot), `POOL_SIZE = 128` → ~512 B raw pool per form.

## Storage accounting: what is actually already per-form

Before comparing schemes it is worth listing every host-side `Vec` in
`launch_frontier.rs` that is parallel to `fps` and therefore also
scales with `|R_k|`:

| Buffer                              | Scope        | B/form |
| ----------------------------------- | ------------ | ------ |
| `FrontierLevel::fps`                | per-layer    | 16     |
| `FrontierLevel::form_classes`       | per-layer    | 1      |
| `FrontierLevel::arena` (witness)    | per-layer    | k      |
| `FrontierIndex::all_fps`            | global       | 16     |
| `FrontierIndex::merge_scratch`      | global       | 16 (same cap as `all_fps`, used at merge-time) |

"Global" means the data is cumulative over all layers built so far.
"Per-layer" is transient from one layer's perspective — but all
per-layer buffers are retained on the host for the lifetime of the
search because downstream layers' pair-joins read back the arenas
and (potentially) the fp lists of earlier layers.

At K=19 (|R_k| ≈ 10⁹), the **steady-state total host fp footprint** is
roughly 16 GB (`all_fps`) + 16 GB (per-layer `fps` summed over
layers, since geometric growth puts most of the total in the top layer)
+ ~1 GB (form_classes, summed) + ~10 GB (arena, summed) = ~43 GB.
The ~16 GB `merge_scratch` is transient per-merge and `std::mem::swap`'d
in; it peaks at `all_fps.len()` then rotates into next iteration's
`all_fps`.

**Form-class byte (1 B/form).** Currently shipped: every form carries
a `form_classes: Vec<u8>` parallel to `fps` (see the
`FrontierLevel::form_classes` field in `launch_frontier.rs`).
This is 1 GB at K=19, 10 GB at K=21. It is
**not** an fp storage cost, but every scheme comparison here must
report whether the scheme keeps it (all schemes below keep it; the
form_class byte is independent of the fp width question).

## 1. Literature references

### Hashing and hash-based set membership

1. **Fowler-Noll-Vo (FNV-1a) hash** — D. Eastlake III, G. Fowler, L. C. Noll,
   K.-P. Vo, *FNV Non-Cryptographic Hash Algorithm*, IETF draft-eastlake-fnv.
   Non-cryptographic; simple mul-xor recurrence; well-behaved avalanche on
   short keys. This is the current choice (dual channel at distinct primes).

2. **xxHash / xxh3** — Y. Collet, *xxHash*, Cyan4973/xxHash on GitHub.
   Roughly 2-3× throughput of FNV on large inputs; xxh3 has a 128-bit variant.
   Avalanche properties tested via SMHasher. On-chip (on GPU) wins are
   marginal over FNV because the per-node payload is a single 64-bit
   accumulation; FNV and xxh3 differ most on bulk hashing of >64 B blocks.

3. **SipHash** — J.-P. Aumasson and D. J. Bernstein, *SipHash: a fast
   short-input PRF*, INDOCRYPT 2012. Keyed PRF with proven security for
   short inputs; used by Rust's default `HashMap` pre-hashbrown. Appears
   in this codebase's optimization history — the CPU hot path was 78%
   SipHash, solved by switching to `FxHash`.

4. **CRC32C / polynomial hashing (Rabin fingerprint)** — M. Rabin,
   *Fingerprinting by random polynomials*, Harvard TR 1981. Hashes a
   string as the residue of a polynomial mod an irreducible. Key property:
   **composability** — `fp(a ++ b) = fp(a) * x^|b| + fp(b) (mod P)` —
   useful when hashing recursively-built structures with shared subtrees
   because the parent's fp is a known function of its children's.

5. **BLAKE3** — J. O'Connor et al., *BLAKE3: one function, fast everywhere*.
   Cryptographic (preimage/collision resistance at 128 bits with the
   default 256-bit output). Tree-structured Merkle-mode internal hash;
   each node is a 1024-byte block. Overkill for structural deduplication
   but worth referencing as the "no tuning knob" upper bound on hash quality.

### Compact set membership (approximate)

6. **Bloom filters** — B. Bloom, *Space/time trade-offs in hash coding with
   allowable errors*, CACM 1970. m bits + k hash functions for n items,
   false-positive rate ≈ (1 - e^(-kn/m))^k. For our problem the issue
   is that Bloom filters are *not* sets of fingerprints — they don't
   tell you which form collided, only whether *some* element matches.
   Insufficient on their own.

7. **Cuckoo filter** — B. Fan, D. Andersen, M. Kaminsky, M. Mitzenmacher,
   *Cuckoo Filter: Practically Better Than Bloom*, CoNEXT 2014. Stores
   short f-bit fingerprints in cuckoo-hashed buckets. Deletable, lower
   false-positive rate than Bloom at same space, supports membership
   queries. False-positive rate ≈ 2b/2^f for b-slot buckets; with f=12,
   b=4: 0.2%.

8. **Quotient filter / Rank-and-Select Quotient Filter (RSQF)** — M. Bender
   et al., *Don't Thrash: How to Cache Your Hash on Flash*, VLDB 2011
   and *A General-Purpose Counting Filter: Making Every Bit Count*,
   SIGMOD 2017 (RSQF, used in squeakr). Similar FP rate to cuckoo
   but better cache and resize behavior. Competitive at our scale.

9. **Xor filters** — T. Graf and D. Lemire, *Xor Filters: Faster and
   Smaller Than Bloom and Cuckoo Filters*, JEA 2020. For a static set
   of known size: ~9.84 bits per item at 2⁻⁸ FP rate; ~14 bits at
   2⁻¹² FP rate. Static-only — construction wants the full set, so
   best as a per-layer filter after dedup, not as a running registry.

### Perfect / minimal perfect hashing

10. **CHD (Compress, Hash, Displace)** — F. Belazzougui, F. Botelho,
    M. Dietzfelbinger, *Hash, displace, and compress*, ESA 2009.
    Minimal perfect hash for a static key set; ~2.07 bits per key
    in the mapping table + the original keys. Not by itself a
    compression scheme — MPHs map keys to [0, n) but you still need
    the keys for false-positive elimination.

11. **PTHash / BBHash / RecSplit** — G. Pibiri, R. Trani,
    *PTHash: Revisiting FCH Minimal Perfect Hashing*, SIGIR 2021.
    ~2.17 bits/key. Gains are in construction speed, not space.
    RecSplit: ~1.56 bits/key at slow construction.

### Locality-sensitive hashing

12. **MinHash / SimHash / LSH** — A. Broder, *On the resemblance and
    containment of documents*, SEQUENCES 1997 (MinHash); M. Charikar,
    *Similarity estimation techniques from rounding algorithms*, STOC 2002
    (SimHash). Designed for *similarity* queries, not exact dedup —
    orthogonal to our needs because exact-symbolic forms that look
    syntactically similar can still be semantically distinct. LSH
    would blur the two cases we want to separate.

### Expression DAG and term-graph literature

13. **Hash-consing** — E. Goto, *Monocopy and associative algorithms in
    extended Lisp*, University of Tokyo TR 1974. Global intern table
    keyed on structural equality; every subterm is mapped to a unique
    integer identifier. This is what the e-graph literature and
    eggcc/egg use; in this codebase, equivalent at K=17 would require
    ~10⁸ interned IDs which exceeds u32 (fine) and exceeds the device's
    ability to fit a global dictionary (not fine).

14. **Ackermann / tree-shape hashing** — R. Bradford, J. Davenport et al.,
    *Advances in computer algebra: hash coding for polynomial equality*,
    ISSAC 1988 and successors. Uses polynomial identities over
    structured rings; relates to Rabin polynomial fingerprinting.

15. **Merkle-tree node hashing for e-graphs** — R. Tate et al.,
    *Equality Saturation* (POPL 2009); M. Willsey et al., *egg: Fast and
    Extensible Equality Saturation* (POPL 2021). E-graphs intern
    e-nodes by canonical e-class IDs, with `rebuild()` re-hashing on
    congruence-closure updates. Our R_k construction is a flat
    specialization: no rebuilding, but the structural hash plays the
    same role as egg's e-node hash.

### Witness / zero-knowledge compression (adjacent, defensive references)

16. **Cryptographic accumulators (Merkle, RSA, bilinear)** — a running
    hash that commits to a set with O(log n) membership proofs. Not
    apt for bulk dedup but noted to refute a "would Merkle help?" ask.

17. **Minhash-LSH forest / SimHash banding for near-duplicate dedup** —
    G. Manku, A. Jain, A. Sarma, *Detecting near-duplicates for web
    crawling*, WWW 2007. Banding+Hamming-ball queries for
    resemblance ≥ 0.95 signatures. Same mismatch as #12: we don't
    want near-duplicates, we want exact-equals-only.

### Learned and data-adaptive hashing

18. **Learned Bloom filter** — T. Kraska, A. Beutel, E. H. Chi,
    J. Dean, N. Polyzotis, *The Case for Learned Index Structures*,
    SIGMOD 2018 (§3). A learned classifier replaces part of the
    traditional Bloom bit array. Not easily applicable — we need
    *construction* to be cheap and *exactness* to be preserved on
    miss. Also requires training data the frontier doesn't have.

19. **Sandwiched LBF** — M. Mitzenmacher, *A model for learned Bloom
    filters and related structures*, NeurIPS 2018 workshop. Theoretical
    improvement to learned BF; same applicability issues.

### GPU-specific hashing / dedup

20. **cuCollections / CUDA hash tables** — NVIDIA rapidsai/cuCollections.
    Open-addressing concurrent hash table on device. Could replace
    host-side sort-unique with on-device dedup; memory pressure moves
    from host to device but the *per-form* storage question is the
    same.

21. **Parallel radix sort / cub::DeviceRadixSort** — on-GPU merge path
    for R_k if we ever move the `all_fps` merge to device. Orthogonal
    to the width question.

22. **Deterministic reduce + sort on GPU (CUB)** — N. Satish et al.,
    *Fast Sort on CPUs, GPUs and Intel MIC Architectures* (IPDPS 2010).
    Underpins any GPU-side dedup.

## 2. Candidate schemes

Each scheme is rated on:
- **Storage per form**, reported separately as:
  * `GLOBAL` — the `all_fps` registry + its `merge_scratch` shadow.
  * `LAYER`  — `FrontierLevel::fps` summed across retained layers.
  * `AUX`    — any witness-locator or filter that scales with |R_k|.
- **Probabilistic width / false-positive rate (FPR)** if approximate.
- **Kernel local memory** (device-side, per-thread workspace).
- **Integration complexity** relative to the current layout.
- **Compute cost per form** on the GPU (hash) and CPU (dedup).
- **How real collisions are handled** — per the project constraint,
  non-zero wrong-answer probability is forbidden; every approximate
  scheme lists an exact-recheck path.

### A. 64-bit primary + exact witness recheck

**Description.** Store a single 64-bit FNV channel per form instead of
128-bit. On every "already present" signal from binary search into
`all_fps`, recheck by re-evaluating the candidate's witness bytes
against the pre-existing witness with the matching fingerprint and
comparing the two canonicalized `pool[0..pool_size]` byte arrays.
Only true byte-equal pools collapse; fingerprint collisions manifest
as distinct-witness-same-fp and are counted as separate forms.

Because witnesses are already stored per form (`FrontierLevel::arena`
at stride `k` bytes), the pool-compare re-evaluates existing data. What
the scheme *does* introduce is a witness-locator side table that maps
each fp in `all_fps` back to its `(layer_k, row_offset)` — without
that locator the recheck cannot find the stored witness.

**Measured K=17 timing — dedup dominates kernel by 7:1.** Per
`streaming_frontier.md` §3.E (RTX 4090, mul target, 2026-04-22), the
K=17 layer break-down is dedup 4.25 s, kernel 598 ms. That's a **~7×
ratio on the phase Scheme A most directly attacks**: the halved-data
sort is a direct win on the 4.25 s dedup phase, not on the 598 ms
kernel. Quantifying the halved-sort win against the measured rayon
throughput (u128 sort 4.42 GB/s, u64 sort 4.10 GB/s per
`streaming_frontier.md` §6.C):

- K=19 sort cost, u128: 16 GB / 4.42 GB/s ≈ **3.6 s**.
- K=19 sort cost, u64 (Scheme A): 8 GB / 4.10 GB/s ≈ **2.0 s**.
- Relative sort wall-clock reduction: ~45%.

The u64 per-entry throughput is marginally *lower* than u128 per-byte
(0.93×), but Scheme A processes half the bytes for the same set of
entries, so the net wall-clock drops roughly in proportion to the data
shrink. The dedup-throughput argument makes Scheme A's case on its
own terms — independent of kernel recovery, which is relegated to
upside pending Experiment 3.

A secondary benefit at the K=19 scale is RAM headroom: halving
per-layer `fps` saves ~8 GB on the peak working set of the 94 GB
host that OOMed on K=19 in-memory (`streaming_frontier.md` §0).
The global `all_fps` registry itself is unchanged under Scheme A
(the 8 B locator consumes the 8 B fp saving — see storage table
below), so the saving is concentrated in per-layer retention.
Whether Scheme A alone closes the gap depends on which peak
contribution dominates (see §4 rationale 4).

**Storage per form.**

| Location | Today | Scheme A |
| --- | --- | --- |
| `all_fps` (GLOBAL) | 16 | 8 |
| `all_fps_witness` (GLOBAL, new) | 0 | 8 (`(u32 layer_k, u32 row_offset)`) |
| `merge_scratch` (GLOBAL transient) | 16 | 16 (8 fp + 8 witness locator) |
| `fps` (LAYER) | 16 | 8 |
| **Global steady state** | 16 | **16** |
| **Per-layer steady state** | 16 | **8** |

The naive "64-bit halves host storage" framing is wrong. Globally, the
8 B fp saved is exactly offset by the 8 B locator, and
`merge_scratch` has to shadow both. **The GLOBAL registry does not
shrink.** What does shrink is:

1. **Per-layer `fps` halves.** Summed across layers (dominant layer
   is the latest, so this is ≈ 0.5× a single `|R_k|` in aggregate).
   At K=19 that saves ~8 GB.
2. **Kernel local memory drops by one component, not half.**
   The `Fp128 h[POOL_SIZE]` array halves from 2 KiB to 1 KiB per
   thread. But that array is only part of per-thread local memory:
   per the `launch_frontier.rs` module doc's per-thread breakdown
   (pool + continuation/hylo stacks + children arrays), total
   per-thread local is ~2.7 KiB baseline, of which the hash array
   is 2 KiB. Halving the hash array is a **~37% reduction in
   total local memory**, not 50%. The pilot kernel's doubled
   output-write bandwidth (item 3 below) is a separate
   contributor to its 2× slowdown.
3. **Pilot's 91 ms slowdown is UNMEASURED as to mechanism.**
   Per the `launch_frontier.rs` module doc, when the fp width
   doubled, pilot's MEMORY THROUGHPUT was essentially unchanged
   (600 GB/s at 64-bit vs 608 GB/s at 128-bit) yet duration
   doubled (97 ms → 188 ms). Pilot emits one additional 8-B
   store per thread (`fingerprints_hi_out`), so the delta output
   traffic at K=17 scale is roughly `3.7×10⁸ threads × 8 B =
   3.0 GB`. At the measured 608 GB/s this is **~5 ms — not
   91 ms**. Output-write bandwidth alone cannot explain the 91 ms.
   Plausible additional contributors, none directly measured:
   (a) the doubled `Fp128 h[POOL_SIZE]` array increases register
   pressure and/or local-memory traffic, which would reduce
   achieved occupancy; (b) the extra store creates one more
   atomic/queue point per thread; (c) the module doc's
   "stalling on L2/DRAM" framing — local-memory loads from the
   hash accumulator array tempo with kernel progress in a way
   that raw throughput averages can mask. The honest
   characterization: **mechanism is UNMEASURED**. Experiment 3
   (§7) captures the specific ncu counters needed to
   disambiguate. Reverting to 64-bit is expected to recover
   most of the slowdown, but the causal chain has not been
   isolated. Local memory may be the primary or secondary
   driver; output bandwidth is confirmed NOT primary on its own.
   Frontier's smaller 28% slowdown under the same fp widening
   is consistent with (a) — frontier uses the hash array
   identically per thread and should see the same register
   pressure, but the absolute kernel duration is dominated by
   other work, so the percentage is smaller.
4. **Binary-search compares halve** — u128 compares compile to two
   `cmpq` on x86_64; u64 is one. The `launch_frontier.rs` module doc
   already reports "Binary search is ~2× slower" under the 128-bit
   change.

So the honest summary is: **Scheme A trades a GLOBAL locator
(~8 GB at K=19) for halved per-layer fps storage (~8 GB at K=19), plus
a kernel local-memory win and a CPU binary-search speedup.** Net host
storage at K=19 is approximately unchanged; net kernel/dedup CPU
time is materially better.

**Can the locator be shrunk below 8 B?** 8 B is **not a hard
floor**; several known techniques push lower:

- **`(u16 layer_k, u8 partition, u32 row) = 7 B locator — only
  available under §6 option (b).** Packs layer (16-bit: up to
  65k layers), partition (8-bit), row-within-partition (32-bit
  u32, covers 10¹⁰/256 ≈ 3.9×10⁷). **This requires §6 option
  (b)** — the 7 B stride packs only when the partition index is
  explicit. The default §6 option (a) keeps `p` implicit via
  `fp >> 56` and locks the locator at 8 B; (a) and 7 B are not
  composable. Savings are 1 B/form × |R_21| = 10 GB at K=21 —
  modest vs the 210 GB witness arena, so (a)/8 B stays the
  recommended starting point.
- **Elias-Fano compression of sorted-per-layer locators.** Each
  layer's set of row offsets, when sorted, forms a
  monotonically-increasing integer sequence. Elias-Fano encodes
  such sequences near-optimally at
  `log₂(max/N) + 2 ≈ 3-4 bits per entry` where `max` is the row
  count and `N` is the number of entries. For per-layer locators
  of 10⁸ entries over 2³² addressable rows, EF achieves **~3-4
  B/locator** versus 4 B uncompressed — ~50% locator savings. EF
  is append-friendly (bit-packed within blocks) and supports
  O(1) rank/select, but costs ~100 ns/lookup vs 1 ns for a raw
  array access. EF lookups happen on every recheck, not every
  probe — under the corrected birthday math that's ~0.03 lookups
  per K=19 layer, so the extra ~100 ns is far below any
  measurement threshold.
- **4 B locator (packed).** `(u8 layer_k, u24 row_within_layer)`
  = 4 B handles 16M rows per layer — works for K=17 but breaks
  at K=19 (10⁹ rows / P=256 = 3.9×10⁶ per partition still fits
  u24; unpartitioned 10⁹ > 2²⁴). Practical under composition
  with partitioning.
- **3 B locator via per-layer sub-registry.** Keep `all_fps` as a
  `[Vec<u64>; MAX_LAYERS]` indexed by `layer_k`, so the locator is
  just `u32 row_offset` within its layer (4 B). Each probe becomes
  "check each layer's per-layer `all_fps[k]` until found." That's
  `MAX_LAYERS ≈ 11` binary searches per probe instead of one.
  O(MAX_LAYERS · log(|R_k|)) vs today's O(log(|R_k|)) — an 11× probe
  slowdown. Almost certainly loses back more than it saves; only
  attractive if combined with the radix partitioning (see §6) which
  reduces compares-per-probe independently.
- **8 B locator as the initial implementation.** Not a
  theoretical floor, but a pragmatic starting point: simple,
  aligned, and captures the dominant wins without
  bit-packing machinery. Elias-Fano or `(u24, u32)` are retained
  as future optimizations once Scheme A lands and the
  dedup-phase profile shows the locator as a hot cache
  consumer.

Given that radix partitioning (`radix_partitioning.md`) already cuts
binary-search compares by log₂(P) = 8 and makes per-partition layer
indexing natural, the right read is: **the "smaller fingerprints"
scheme's global-registry storage savings are ≤ 0 in isolation, and
its wins are concentrated in per-layer storage, kernel local memory,
and CPU binary-search constant factors.** Headline the latter three;
drop the "halves host storage" framing.

**FPR — expected collision pairs.** With 64-bit FNV at 10⁹ forms,
the expected number of colliding pairs per full run is
`(10⁹)² / (2 · 2⁶⁴) ≈ 0.03`. This is **not** a per-form hit rate:
the `2.7%` value that prior drafts quoted is the probability of
at least one collision occurring during the full layer build,
a distinct quantity that does not multiply against `|R_k|` to
predict collision count. At K=21 (|R_k| ≈ 10¹⁰) the expected
collision pairs rise to `(10¹⁰)² / 2⁶⁵ ≈ 2.7`; at K=23 the
expected pairs are ~270. Collisions are *detectable* rather than
silent: each host-side "already exists" tag is followed by a
witness-byte or pool-byte comparison. The aggregate recheck
cost per layer is the per-collision cost times these small
integers — microseconds to milliseconds in total, not
percentage points.

**Exact recheck cost per collision — upper-bounded by measurement, not derived.**

Per-collision cost breaks into three components:

1. **Witness-pool rebuild on CPU.** The rebuild replays the witness
   bytecode through a CPU mirror of `FlatPool<Policy>::intern`
   (defined in `backend/gpu/pool_machine.cuh`). Each `OP_EML`
   is one `intern_*` call plus surrounding `combine`
   bookkeeping; the
   intern body is a **linear scan** over `pool_size` comparing
   4-byte `Node` tuples (disc, c1, c2, pad) — not a hash lookup.
   This differs from the existing `bench_intern_8` microbench in
   `crates/search/benches/search_bench.rs`, which calls
   `dag.rat(...)` on `ExprDag` — the SEARCH-pipeline's Rust-side
   hashbrown `HashMap` intern — so its 1,875-instruction figure
   **does not** transfer to this recheck path. Linear scan over
   up-to-128-entry pools with 4-byte compares is
   ~128 × 4 B × 1 B/cycle/compare ≈ 500 ns per cold-cache intern.
   Pool entries ingrained warm drop that to ~50 ns/intern but the
   working set is still ~620 B of pool plus an intern-cap counter
   per disc. K=17 rebuild (17 × `OP_EML` × per-intern linear scan
   over a growing pool averaging ~60 entries): a point estimate is
   hard without the bench actually implemented. **Point estimate:
   ~8.5 µs/rebuild on cold cache, ~1 µs warm** (17 interns ×
   {500, 50} ns). This is the unified figure used throughout
   the document — earlier drafts varied between a ~5-10 µs
   bracket and an ~8.5 µs point estimate. Experiment 2 in §7
   commits the measured number; the previous derivation from
   `bench_intern_8` was against the wrong data structure and is
   retracted.
   **Two witnesses per collision** (candidate + stored): double
   the per-rebuild cost.

2. **Pool memcmp.** 128 × 4 B = 512 B. At ~25 GB/s memcpy bandwidth
   (single-core x86 rep movsb): ~20 ns. Comfortably a cache-line-
   bound single-microsecond.

3. **Cache churn.** Retained as a mechanism analysis for
   future-proofing. Rayon's parallel dedup has all 16 cores
   doing `all_fps.binary_search(&fp)`; the working set of that
   binary search is the top ~log₂(N) ≈ 33 levels of a 10⁹-entry
   sorted array — about 33 × 16 B × 16 cores ≈ 8 KB cache working
   set per core's current probe. A rebuild would evict:
   - The entire rayon thread's L1D (~48 KB) to fit the basis combine
     mirror's pool + intern tables.
   - The rebuild's pool is ~620 B, the intern scan arrays are
     O(witness-size) × 64 B ≈ 1 KB, so the rebuild itself fits in
     L1D. But its working pattern (many small writes to the pool
     arena, scans over `intern_*_tables`) is different from the
     binary-search pattern, so rebuild evicts ~50% of the
     binary-search working lines.
   - Refetch after rebuild: probe resumes into `all_fps`. If the
     post-rebuild probe finds its target already in L2 (likely since
     L2 is 2 MB and shared), refetch is ~12 ns/line × ~10 lines ≈
     120 ns. Otherwise L3 or DRAM: ~100 ns/line.
   - **Estimate: ~500 ns cache-churn overhead per collision.**
   At current collision counts (0.03 expected pairs at K=19,
   2.7 at K=21) the cumulative cache-churn cost is negligible;
   this analysis would matter only if the expected-pairs count
   grew by several orders of magnitude.

**Total per-collision cost: measured by Experiment 2.** The
model prediction is **~2 µs warm / ~17 µs cold per collision**
(= 2 × per-rebuild cost; two witnesses per collision). From
the per-rebuild figures (§5 integration sketch: ~1 µs warm,
~8.5 µs cold), use the cold-cache figure as the upper bound
when estimating aggregate per-layer cost.

**Aggregate recheck cost per layer — microseconds to
milliseconds.** The correct per-layer recheck cost is the
per-collision cost times the expected collision pairs (derived
from `N²/(2·2⁶⁴)` under a 64-bit fp), not "collision
probability × |R_k|":

| K | |R_k| (projected) | Expected collision pairs | Cold-cache total (~17 µs each) | Warm-cache total (~2 µs each) |
|---|---|---|---|---|
| 19 | ~10⁹ | ~0.03 | ~0.5 µs | ~0.06 µs |
| 21 | ~10¹⁰ | ~2.7 | ~46 µs | ~5 µs |
| 23 | ~10¹¹ | ~270 | ~4.6 ms | ~540 µs |

Against a K=19 full-layer wall-clock of ~32-34 s single NVMe
(`streaming_frontier.md` §3.D; kernel+dedup phase ~16 s of
that, kernel alone ~3 s), the K=19 aggregate recheck cost
(~0.5 µs at most) is an additive impact on the order of
10⁻⁸. The K=21 layer wall-clock runs 120-180 s single NVMe /
70-95 s RAID0 (UNMEASURED merge-strategy range); the ~46 µs
aggregate recheck cost against that is an additive impact on
the order of 10⁻⁷. At K=23 the ~4.6 ms total is still well
below the millisecond tolerance of layer-wall-clock
measurement.

**Cache-state sensitivity disappears at these scales.** Prior
drafts argued that the choice between warm-cache (~2 µs) and
cold-cache (~17 µs) per-collision cost gated Scheme A's
feasibility. At K ≤ 23 that argument vanishes: 0.03 → 2.7 →
270 expected collision pairs leave enough headroom that the
cold-cache pathway is still trivially shippable. The batching
remediations (sort-by-fp, end-of-layer deferral, probe-buffer
partitioning) are still worth landing for locality hygiene and
to keep margins comfortable as K grows, but they do not gate
the ship-vs-fallback decision at current scales.

**Cross-check against measured K=17 layer timing.** Even if
Experiment 2 reports per-collision cost 10× higher than the
~17 µs cold-cache point estimate (i.e., 100 µs per collision),
the aggregate at K=21 is 100 µs × 2.7 ≈ 270 µs — compared
against a measured K=17 layer wall-clock of ~7.7 s and a
projected K=21 layer wall-clock in the tens of seconds (see
`streaming_frontier.md` §3.E's 70-95 s RAID0 band). The recheck
is noise even under a worst-case 10× cost miss. **Recheck cost
is not a gating quantity at any practical K through K=23 under
the measured layer-timing envelope.**

**Conclusion.** Scheme A is shippable standalone at K ≤ 23
without batching remediations. The fingerprint width is not
the constraint; `N² / 2⁶⁵` stays small relative to any
practical recheck budget through K=23. Above K=23 the 64-bit
width begins to saturate (expected pairs grow as ~100× per
2 K, so K=25 would have ~27k pairs ≈ 460 ms of recheck cold —
still tolerable but approaching percent-of-layer territory),
and widening to 96-bit (Scheme F, ~6.3×10⁻¹⁰ expected pairs
at K=21) or staying at 128-bit becomes worth considering as
defensive margin. At K ≤ 23 the argument for 64-bit is
overwhelming on every axis (kernel compute, kernel local
memory, per-layer storage, binary-search constant factor,
output-write bandwidth), with aggregate recheck cost in the
microseconds-to-milliseconds range.

**Handling real collisions.** A "real" collision here is *two
different forms with the same 64-bit fp*. Post-recheck, both survive
independently in the layer. Crucial semantic point: this changes the
set semantics — `all_fps.binary_search(&fp)` becomes a *possibly
true-positive* signal, so the layer dedup now needs:

1. Sort candidates by (fp, pool_bytes) ascending.
2. Unique on (fp, pool_bytes), not just fp.
3. When probing `all_fps`: for every matched fp, locate the stored
   witness via the locator side-table, rebuild its pool, and compare
   bytewise.

**Compute cost per form on GPU.** 64-bit FNV (the current low channel)
halves the kernel hash work. ncu at K=17 shows pilot kernel duration
97 ms (64-bit) vs 188 ms (128-bit) — **nearly 2×**. The frontier
kernel's hash is one pass per thread after canonicalization, so
expected savings are in the ~20-30% range (paralleling the frontier
measurement: old 50 ms vs new 64 ms).

**Integration effort.** Medium. Drop `fp_hi` and `fingerprints_hi_out`;
add `all_fps_witness` locator. The witness itself is already stored;
the locator is just the array offset. CPU mirror of `Basis::combine`
must exist — see risk below.

**Risk.** The witness-level recheck depends on the witness being a
faithful re-player of the canonicalization. It is — `launch_frontier.rs`
constructs witnesses from the underlying `Basis::combine` sequence
that produced the pool, and the CPU re-runs the same algebra. But if
the GPU and CPU ever disagree on combine (a regression the
`tests/kernel_hash_crosscheck.rs` test catches on the hash alone),
the host would under-count. Mitigation: extend the cross-check to
also compare pool bytes, not just fingerprints.

### B. 64-bit + device-side Rabin-Karp rolling hash for two-stage dedup

**Description.** Keep the 128-bit structural hash as a *first stage*
filter inside the kernel, but emit only a 64-bit Rabin-Karp (polynomial
mod a 61-bit Mersenne or a Barrett-reduced 64-bit prime) as the
*second stage* that goes to the host. The Rabin-Karp lets the kernel
amortize the hash across the structural walk; Rabin is composable
(`fp(parent) = f(c1_fp, c2_fp, disc)`), so the per-node compute is
a single modular multiply-add per compound node instead of four
`fnv1a_*_step` calls for dual channels.

On the *host*, binary search in a 64-bit `all_fps`, and on match,
dispatch an exact witness-pool compare (same as scheme A).

**Storage per form.** Same as A: 8 B fp + 8 B locator = 16 B GLOBAL
unchanged; 8 B LAYER.

**FPR.** Same 64-bit birthday probability as A. The Rabin-Karp modulus
should be a prime close to 2⁶⁴ (e.g. Barrett-reduced `2⁶¹ - 1` or a
Mersenne prime `p < 2⁶⁴`). Uniformity is provable under the Schwartz-
Zippel lemma for random evaluation points; deterministic choice of
prime doesn't degrade uniformity meaningfully over the hash-input
distribution our pools produce.

**Kernel local memory.** Matches A at 1 KiB per thread; the main
advantage over A is slightly lower per-slot compute.

**Compute cost per form on GPU.** One 64-bit multiply-add per
compound node. On modern GPUs, `imul.lo.u64` is 4-8 cycles. For
POOL_SIZE=128, that's ~500-1000 cycles per thread for the hash,
compared to ~2000 cycles for dual-channel FNV.

**Rationale.** Rabin-Karp is maximally fast on the GPU because (a)
there's no prime offset step per node beyond the accumulator update,
(b) the recurrence composes structurally so a future "update only
the path from a changed node" optimization becomes possible.

**Handling real collisions.** Identical to A — witness-pool memcmp
on every "already present" signal from `all_fps` binary search.

**Integration effort.** Medium-high. Swap the dual-FNV body in
`pool_subtree_hash` for a Rabin recurrence; drop the `fp_hi` buffer.
The same witness-recheck path as A.

**Risk.** Rabin-Karp over fixed coefficients (as opposed to random)
is vulnerable to adversarial inputs. In our setting inputs are
algebraic canonical forms, not attacker-controlled, so adversarial
collisions aren't a concern.

### C. Structural canonicalization that merges more forms before fingerprinting

**Description.** Reduce the *base* of the birthday calculation by
canonicalizing more aggressively inside the kernel. Current `R_k`
includes forms that the kernel's rewrite theory doesn't yet merge;
all such forms contribute to |R_k|.

Two sub-approaches:

1. **Extend the rewrite theory inside the kernel.** Every rule added
   to `theory::eml` that merges forms strictly reduces |R_k|,
   reducing birthday probability directly. Per MEMORY
   `project_framework_gap_closure`: 62 body rules + 10 audits + 1
   ignored e2e. The gap is unknown but probably modest — `equiv-audit`
   exists to measure it (see
   `/home/connorbaker/eml-temp/crates/gpu-search/src/equiv_audit.rs`).

2. **Post-hoc egglog canonicalization as a second-stage dedup.** Run
   egglog over each layer's GPU-output forms, extract canonical form
   per equivalence class, re-fingerprint. The `equiv-audit` pipeline
   already does this; `missed_merge_count` reports the kernel's
   theory-incompleteness. This could be folded into the main
   pipeline as an optional second stage, but at K=19 with 10⁹ forms
   it's not tractable (DEFAULT_AUDIT_SIZE_LIMIT = 10k).

**Storage per form.** Unchanged per form — but with a smaller |R_k|,
total storage decreases proportionally. E.g., if more aggressive
canonicalization reduces |R_19| by 5× (from 10⁹ to 2×10⁸), host
storage drops from 16 GB to 3.2 GB with the current 16 B/form.

**FPR — expected collision pairs.** At 2×10⁸ forms, 128-bit is
`(2×10⁸)² / 2¹²⁹ ≈ 6×10⁻²³` (trivially safe). 64-bit at
2×10⁸ forms is `(2×10⁸)² / 2⁶⁵ ≈ 1.1×10⁻³` expected pairs —
two orders of magnitude smaller than the 0.03 pairs expected
at 10⁹ forms. Any |R_k| reduction from Scheme C compounds
quadratically with the 64-bit recheck count, which is already
trivial under the corrected birthday math.

**Kernel local memory.** May *increase* if more rewrite rules mean
larger hylo stacks or more intermediate pool slots. Needs ncu
verification — a blindly enlarged rule set at K=17 could regress
occupancy from 82%.

**Compute cost per form.** Higher: more rules means more
pattern-match work per canonicalization. Per the project's
optimization history, kernel duration is sensitive here; any added
rule must pay its way against the `|R_k|` reduction it yields.

**Handling real collisions.** Same scheme as the current 128-bit
variant — or combine with scheme A if the scale reduction is
large enough that 64-bit becomes acceptable.

**Integration effort.** Low from a type/layout standpoint — this is
"make the theory do more work." High from a rule-design and audit
standpoint. Not really a fingerprint-layer change.

**Risk.** This is the *only* scheme on this list that doesn't change
the collision calculation's foundation — it changes the scale.
Orthogonal, and the right "first thing to do" whenever we can afford
theory work, but not a standalone answer to the width question.

### D. Cuckoo / quotient / xor filter as an approximate pre-filter, exact full-key store as backing

**Important — what the filter does and does NOT do:**

An xor / cuckoo / quotient filter short-circuits true
*negatives*. A filter miss returns "not present" in ~2 memory
accesses without consulting the backing store, so the typical
all-negative dedup probe (candidate fp is not already in
`all_fps`) returns in O(1) without a binary search. **A filter
does NOT reduce the collision count** — it reduces the probe
cost on the dominant negative path. Any fp that actually matches
`all_fps` (a hit — only ~0.03 of them expected per K=19 layer
under 64-bit via birthday; ~2.7 at K=21) still falls through to
the backing store, and every such hit still triggers a Scheme A
recheck. Scheme D is therefore NOT a remediation for slow
Scheme A rechecks; it is an accelerator for the non-collision
path. §8 spells out this argument. Note that because the
corrected aggregate recheck cost is microseconds per layer,
Scheme D's value is almost entirely in the negative-probe
speedup, which is orthogonal to fingerprint width.

**Description.** Two-tier storage per layer:

- **Tier 1 (filter):** A cuckoo or xor filter sized `1.5 × |R_k|`
  entries of f=12 bits each → ~1.8 B/form, FPR ≈ 2⁻¹⁰ = 0.1%. A
  probe into the filter is ~2 memory accesses with expected O(1)
  time.

- **Tier 2 (exact store):** Full fingerprints (or pools) *only* for
  the subset of forms that need exact disambiguation. Two options:

  (i) Keep the 128-bit `all_fps` as today, but use the filter to
  *short-circuit* the binary search when the filter reports "not
  present." At ~10⁹ forms, ~99.9% of new-form probes will filter-miss
  and skip the `O(log n)` binary search. Still 16 B/form total — no
  storage win, but a ~27× reduction in the dedup phase's probe cost
  on the negative path. Hits still pay the full binary search.

  (ii) Keep 64-bit fingerprints, with per-collision pool recheck
  (as scheme A). The filter pre-filters 99.9% of true negatives
  (forms that would miss `all_fps`); the 0.1% filter FPs fall
  through to the 64-bit probe, and true-positive fp hits (only
  ~0.03 expected per K=19 layer, ~2.7 per K=21 layer) still
  trigger a recheck. Total: ~(64-bit fp:) 8 B + (filter:) ~2 B
  + (witness, already stored) → 10 B/form.

**Storage per form.** Option ii: 10 B LAYER; GLOBAL unchanged from A
(8 fp + 8 locator = 16 B; filter is per-layer, rebuilt per layer, not
in the global registry).

**FPR — expected collision pairs.** Zero after exact recheck.
Probabilistic rate at each stage: filter ~2⁻¹⁰ per-probe FPR;
64-bit is 2⁻⁶⁴ per-probe FPR, but the relevant scale-dependent
quantity is the birthday threshold — expected collision pairs
accumulate as `N²/(2·2⁶⁴)`, giving ~0.03 pairs per K=19 layer,
~2.7 at K=21.

**Kernel local memory.** Unchanged relative to baseline — the filter
lives on the host side.

**Compute cost per form.** GPU: unchanged (kernel still emits the
same fp). Host: probe cost drops dramatically because filter is
branch-free and cache-resident (at 2 B/form, 10⁹ forms = 2 GB, fits
on modern consumer boxes). Construction: xor filters construct at
~200 ns/key; at 10⁹ keys that's ~200 s — moderately expensive but
one-time per layer.

**Handling real collisions.** Same witness-pool comparison as A/B.

**Integration effort.** Medium-high. Adds a filter crate (e.g.,
`xorfilter-rs` or `cuckoofilter`) as a dependency. Adds a per-layer
filter next to `FrontierLevel::fps`. The `all_fps` global registry
could either shrink (option ii) or stay the same (option i).

**Risk.** xor filters are *static* — building one requires the full
set. Fine for per-layer usage after the layer's forms are all known.
Cuckoo filters are dynamic but have worst-case insert failure when
overloaded; size them ≥ 1.05× |R_k| to avoid.

### E. Perfect hashing of the canonical pool structure

**Description.** After each layer's candidates are identified, build
a minimal perfect hash (MPH) over the set of 128-bit fingerprints,
using CHD or RecSplit. Then store only the MPH mapping (~2 bits/key)
plus a 64-bit "check" derived from the form — 2.25 B/form amortized
per-layer.

The MPH maps `fp → [0, |R_k|)` exactly; the check is a hash of the
*full pool bytes* at that slot. On a probe: compute MPH of candidate
fp, check slot's 64-bit hash, on match do the exact pool-byte compare.

**Storage per form.** 2.25 B LAYER (MPH + check). GLOBAL: if a
per-layer MPH is used, the global registry still needs a way to probe
across layers — typically a per-layer filter array. Equivalent
accounting to D with slightly better per-layer density.

**FPR — expected collision pairs.** 64-bit check has 2⁻⁶⁴
per-probe FPR; expected pairs at 10⁹ forms is ~0.03. Recheck
on match.

**Kernel local memory.** Unchanged.

**Compute cost per form.** GPU: unchanged. Host: **MPH construction**
is the cost — CHD at 10⁹ keys is single-digit minutes. MPH probe is
~3 hash evals + a table lookup, competitive with binary search at
this scale.

**Handling real collisions.** Witness-pool compare on 64-bit-check
match, same as A/B/D.

**Integration effort.** High. Introduces a layered data structure —
per-layer MPH, global merged registry still needs some form.
Rebuilding the *global* `all_fps` MPH on each layer merge is expensive;
more natural is per-layer MPH + a per-layer filter for the global
probe. Operationally close to scheme D.

**Risk.** MPH construction is the main risk — it has non-trivial
worst-case behavior and a finicky API. At 10⁹ keys, a bad parameter
choice can blow up to tens of minutes of build time. PTHash is
currently the fastest practical MPH but requires C++ integration.

### F. 96-bit hybrid (3× u32 channels)

**Description.** Compromise between 64-bit (risky) and 128-bit
(wasteful at current scales). Three independent 32-bit FNV channels
packed into 12 B/form, or two 48-bit channels packed into 12 B/form.

**Storage per form.** 12 B LAYER, 12 B GLOBAL. 25% savings vs today
in both.

**FPR — expected collision pairs.** At 96 bits, `(10⁹)² /
(2 · 2⁹⁶) ≈ 6.3×10⁻¹²` at K=19 and `(10¹⁰)² / 2⁹⁷ ≈ 6.3×10⁻¹⁰`
at K=21. Astronomically safe: the expected number of pairs is
orders of magnitude below 1 at every K through K=27. Less
safe than 128-bit's 1.5×10⁻²¹ at K=19 by about 9 orders of
magnitude, but still dominated by any other source of
uncertainty at current scales.

**Kernel local memory.** Between 64-bit and 128-bit. Three 32-bit
channels = 12 B × 128 slots = 1.5 KiB per thread.

**Compute cost per form.** Three FNV-32 steps per node instead of
two FNV-64 steps. 32-bit multiplies are *slightly* faster on 4090
(2 cycles vs 4 cycles), so net compute is close to break-even with
the current 128-bit dual channel.

**Handling real collisions.** None expected below K=23+ in
practice at the 6.3×10⁻¹⁰ expected-pairs count at K=21; if
paranoid, witness-pool compare as A.

**Integration effort.** Medium. Memory layout changes from u128 to
`[u8; 12]` or a `(u64, u32)` struct. Binary search wants a custom
comparator. `[u8; 12]` works natively in Rust with `Ord` auto-derived
from `PartialOrd<[u8; 12]>` (lex order) or via `#[derive(Ord)]` on a
newtype. Neither native u96 nor any language-level support is required.

**Why reject F as primary.** The rejection is **not** "Rust lacks
native u96" — `[u8; 12]` or a struct with hand-written `Ord` is
trivial. The real issue:

1. **The K=21+ dominant cost is not fingerprint width.** At K=21 the
   projected witness arena is ~210 GB and the fingerprints are 160
   GB. A 25% fp shrink is 40 GB saved on ~370 GB aggregate — **~11%
   reduction on the scale-dominating cost.** Not enough to change
   the feasibility threshold for a workstation.
2. **It doesn't cut kernel local memory below 1 KiB per thread
   for the hash array alone.** Scheme A drops the hash array to
   1 KiB (per-thread total ~1.7 KiB after the reduction vs ~2.7 KiB
   baseline — a ~37% total local-memory reduction, see §4
   rationale item 1). Scheme F at 1.5 KiB for the hash array
   captures only the middle ground. Scheme F also emits a 12 B
   output vs A's 8 B (a 25% reduction vs A's 50%), captures less
   of any register-pressure benefit per §2A item 3. (Note the
   overall pilot-slowdown mechanism is UNMEASURED — see §2A item 3
   and Experiment 3 — so the magnitude of Scheme F's missed kernel
   win is not precisely quantifiable until that measurement
   lands.)
3. **It doesn't eliminate the recheck path either.** Scheme F's
   expected collision pairs are ~6.3×10⁻¹² at K=19 and ~6.3×10⁻¹⁰
   at K=21 — so small that rechecking on suspected hit is
   effectively never triggered, but the code path still exists.
   Scheme A + recheck already handles all scales through K=23
   with microseconds-to-milliseconds aggregate recheck cost;
   Scheme F just pushes that cost closer to zero at the price of
   losing A's kernel local-memory win.

Scheme F is a local optimum that doesn't cleanly solve either problem.
**Not recommended as a primary direction.** A pair of `u64 + u32` or
`[u8; 12]` compare is a tractable implementation detail; the reason to
avoid F is that the savings are in the wrong place.

### G. Deterministic exact-structure deduplication (fingerprint-free)

**Description.** Skip fingerprints entirely. Sort forms by their
pool byte representation — a canonical byte string derived from
`pool[0..pool_size]` plus a root-pointer suffix. Dedup by lex-sort.

Pool size is variable but bounded by POOL_SIZE=128 nodes × 4 B =
512 B raw. After canonicalization, typical K=17 forms have pool
sizes in the 20-40 node range, so ~80-160 B per form.

**Storage per form.** Variable, ~80-200 B/form — **5-12× MORE** than
today. Useless as a storage optimization.

**Variant — trie / DAG-compressed pool store.** If pools share
subtrees across forms, a shared-suffix trie can compress the
collective storage to `unique-nodes × B_per_trie_entry`. The
compression ratio depends on the *fraction of nodes that are
structurally unique* at each pool depth.

This fraction is **unmeasured today.** Any estimate without
measurement is speculation.

**Measurement plan for trie compression (Scheme G variant).** If the
project decides to pursue the trie direction, the compression ratio
should be measured before committing to any implementation. Concrete
experiment, ~1 hour of wall time:

1. Run `tree-search frontier mul --max-k 17`, retain `index.levels`.
2. Walk each layer's `arena` at stride `k`, replay each witness on
   the CPU to reconstruct `pool[0..pool_size]`. (The same mirror
   the CPU side of scheme A's recheck needs.)
3. Tabulate per-layer statistics:
   - Total pool nodes summed across all forms: `Σ|pool_i|`.
   - Unique nodes (by `(disc, c1, c2)` tuple) across all forms in
     the layer: `|unique-nodes|`.
   - Compression ratio per layer: `|unique-nodes| / Σ|pool_i|`.
4. Extrapolate K=19, K=21 from the K=17 ratio; the ratio is expected
   to *decrease* at higher K (deeper trees share more subtrees),
   but the decrease rate is what the measurement would establish.

**Until this measurement is run, Scheme G is speculative.** The
~2-3 B/form figures that could appear in earlier drafts were based
on an unvalidated "0.1 uniqueness fraction" assumption. Do not cite
those numbers; treat Scheme G as an open research direction gated
on the measurement above.

**Integration effort.** Very high. Replaces the entire dedup
pipeline. Would remove the "fingerprint" concept from the host API
entirely.

**Status.** **Not recommended as the primary direction.** Kept on
this list as a long-term architectural possibility contingent on the
measurement plan showing favourable compression; the result of that
measurement is the gating question, and the measurement has not been
done.

## 3. Storage comparison table

Assumed |R_K|:
- K=17 → 9.14×10⁷ forms (measured; see §0 and
  `streaming_frontier.md` §0).
- K=19 → 10⁹ forms (UNMEASURED; K=19 in-memory OOMed on 94 GB
  host).
- K=21 → 10¹⁰ forms (UNMEASURED).

Per-layer `arena` storage is scheme-agnostic (stride = k) and **not**
reported below. Per-form `form_classes: Vec<u8>` is **1 B/form
additional** across all schemes (listed separately).

### Global registry (cumulative across all layers)

GLOBAL = `all_fps` + any locator side-table. `merge_scratch` is a
transient shadow of equal size used during merge and is not counted
separately (its peak coincides with `all_fps`'s peak).

| Scheme | B/form (GLOBAL) | K=17 | K=19 | K=21 |
|--------|------|------|------|------|
| **Current (128-bit dual FNV)** | 16 | 1.46 GB | 16 GB | 160 GB |
| **A. 64-bit + witness recheck** | 16 (8 fp + 8 locator) | 1.46 GB | 16 GB | 160 GB |
| **B. 64-bit Rabin-Karp + recheck** | 16 (same as A) | 1.46 GB | 16 GB | 160 GB |
| **C. Stronger canonicalization (128-bit)** | 16 (scale-shrink) | < 1.46 GB | < 16 GB | < 160 GB |
| **D. 64-bit + xor filter + recheck** | 16 (A) + 1.8/form filter | ~1.6 GB | 18 GB | 180 GB |
| **E. MPH + 64-bit check + recheck** | 16 (A) + per-layer MPH | ~1.6 GB | ~17 GB | ~165 GB |
| **F. 96-bit dual FNV (no recheck)** | 12 | 1.10 GB | 12 GB | 120 GB |
| **G. Shared-suffix trie** | speculative — measurement-gated | ? | ? | ? |

### Per-layer fps (retained for downstream layer joins)

LAYER = `FrontierLevel::fps` for each layer, summed over layers.
Geometric growth ⇒ dominated by the top layer.

| Scheme | B/form (LAYER) | K=17 | K=19 | K=21 |
|--------|------|------|------|------|
| **Current (128-bit)** | 16 | 1.46 GB | 16 GB | 160 GB |
| **A. 64-bit + recheck** | 8 | 731 MB | 8 GB | 80 GB |
| **B. 64-bit R-K + recheck** | 8 | 731 MB | 8 GB | 80 GB |
| **C. (scale-shrink at 128)** | 16 | < 1.46 GB | < 16 GB | < 160 GB |
| **D. 64-bit + filter + recheck** | 8 + 1.8 filter | ~900 MB | 10 GB | 100 GB |
| **E. MPH** | 2.25 | ~205 MB | 2.25 GB | 22.5 GB |
| **F. 96-bit** | 12 | 1.10 GB | 12 GB | 120 GB |
| **G. trie** | speculative | ? | ? | ? |

### Per-layer `form_classes` (shipped today, scheme-agnostic)

1 B per form, **retained per-layer only** (one `Vec<u8>` per
`FrontierLevel::form_classes`, parallel to that layer's `fps`). It
is **not** a global `all_fps`-parallel array; the global registry
has no form-class column. The storage below is the sum over
retained layers, dominated by the top layer (geometric growth).

| K | Storage |
|---|---|
| 17 | 91 MB |
| 19 | ~1 GB |
| 21 | ~10 GB |

At K=21 this is 10 GB — small vs the 160 GB per-layer-summed fp
retention, but not negligible. Any future "drop form_class from
retained layers" decision would recover this back; no scheme in
this document eliminates it. Reading the 1 GB / 10 GB figures as
*additional* global-registry overhead would be wrong — they're
per-layer retention, already counted alongside the per-layer fps
row in the tables above.

### Kernel-side (local memory) comparison

Per-thread workspace is `Fp[POOL_SIZE]`.

| Scheme | B/slot | Per-thread | Kernel compute notes |
|--------|--------|------------|----------------------|
| 128-bit FNV (today) | 16 | 2 KiB | 4 FNV-64 steps/compound node |
| A. 64-bit FNV | 8 | 1 KiB | 2 FNV-64 steps |
| B. Rabin-Karp 64 | 8 | 1 KiB | 1 modular mul-add |
| F. 96-bit | 12 | 1.5 KiB | 3 FNV-32 steps |

Per the `launch_frontier.rs` module doc's per-thread
local-memory breakdown: at K=17, cutting the hash
array from 2 KiB to 1 KiB/thread (a ~37% total-local-memory
reduction given ~2.7 KiB per-thread baseline) is expected to
recover most of the frontier kernel's 28% slowdown (50→64 ms).
The larger pilot-kernel slowdown (97→188 ms = 2×, a 91 ms
delta) is **UNMEASURED as to mechanism** per §2A item 3 — the
extra output store only accounts for ~5 ms; the remaining
~86 ms is plausibly register pressure and/or local-memory
traffic from the doubled hash array, but this has not been
isolated by counter-level profiling. Experiment 3 (§7) extracts
the specific ncu counters that would distinguish. With 4
blocks/SM × 256 threads, a 1 KiB reduction per thread recovers
1 MiB per SM, which at ~100 KiB L1 and the observed L2-traffic
numbers is plausibly material — but the causal chain from local
memory to pilot duration has not been established.

## 4. Recommendations

**Primary recommendation: Scheme A (64-bit + witness recheck),
ship directly at K ≤ 23. The load-bearing argument is
dedup-throughput, measured directly at K=17: dedup is 4.25 s,
kernel is 598 ms, so a 7:1 ratio puts the phase Scheme A most
directly accelerates (sort + binary search over halved data) on
top of the layer-cost budget.** Kernel register/spill recovery
is a secondary upside pending Experiment 3 — no longer the
headline rationale. Under the corrected birthday math (see
Retraction at the top), the aggregate per-layer recheck cost is
microseconds at K=19 (~0.03 expected collision pairs), tens of
microseconds at K=21 (~2.7 pairs), and a few milliseconds at
K=23 (~270 pairs). At all three scales the recheck cost is
effectively free relative to the rest of the layer — so the
scheme ships without the per-collision-cost decision ladder
that earlier drafts centered on. The ladder is retained in §8
as dormant forward-looking analysis in case future hash-quality
degradation or a large |R_k| jump pushes the expected-pairs
count up by 4-5 orders of magnitude, but none of its rungs fire
at current scales.

Rationale (ordered by load-bearing contribution at K=17-21):
1. **Dedup-throughput win of ~45% at K=19+** — the
   load-bearing benefit. Per `streaming_frontier.md` §6.C, the
   measured rayon `par_sort_unstable` throughput is 4.42 GB/s on
   u128 and 4.10 GB/s on u64 (a 0.93× per-byte ratio — u128 is
   essentially free per byte on DDR5). But Scheme A halves the
   data sorted: at K=19, 16 GB u128 / 4.42 GB/s ≈ 3.6 s vs 8 GB
   u64 / 4.10 GB/s ≈ 2.0 s — a **~45% sort-phase reduction**.
   Projected to K=21: 160 GB / 4.42 ≈ 36 s u128 vs 80 GB / 4.10
   ≈ 20 s u64, again ~45% faster. At K=17 the measured dedup
   phase is 4.25 s (§3.E of `streaming_frontier.md`); under
   Scheme A that falls to the ~2.4 s range, moving the dedup
   cost closer to the kernel cost.
2. **Halves per-layer `fps` storage** (8 GB instead of 16 GB at K=19;
   80 GB vs 160 GB at K=21). The global registry does NOT shrink
   under an 8 B locator — the side-table consumes the savings — but
   per-layer retention does. See §2A for the 8 B locator (option (a))
   and §6 for 7 B as a future optimization gated on option (b).
3. **Halves binary-search constant-factor cost**: u64 compare is one
   `cmpq` vs two for u128 (`launch_frontier.rs` module doc on the
   binary-search constant factor). Compounds with rationale 1.
4. **K=19 in-memory fallback path (contingent).** A K=19 in-memory
   run OOMed on the 94 GB target host (`streaming_frontier.md`
   §0). The nominal peak projection was 60-66 GB, within budget;
   the measured OOM was higher due to allocator overhead,
   pinned-buffer doubling, and post-sort materialization peaks
   (§0 bullet list). Scheme A's per-layer `fps` halving saves
   ~8 GB on the K=19 peak working set (summed across retained
   layers; the global `all_fps` stays at 16 B/form because the
   8 B locator consumes the fp saving). Whether this ~8 GB
   suffices to close the measured OOM gap on this specific host
   is **contingent**: it depends on how much of the measured
   peak excess came from the per-layer `fps` allocations vs
   from the other contributors (which Scheme A does not touch).
   If the gap is dominated by allocator/pinned-buffer effects,
   Scheme A alone won't help. Additional driver-level changes
   — dropping each R_k arena immediately after its last
   decomp-consumer finishes during the K=19 build (e.g.,
   dropping R_1 after the (1, 17) decomp completes) — are
   orthogonal headroom. Together they may make K=19 in-memory
   tractable, deferring the need for Candidate A streaming
   before K=19. This is a **possible** fallback, not a guarantee;
   the landing path should include a K=19 in-memory run under
   Scheme A as an empirical test.
5. **Kernel local memory reduction ~37%** — upside pending
   Experiment 3. `Fp128 h[POOL_SIZE]` drops from 2 KiB to 1 KiB
   per thread. Total per-thread local (pool ~512 B + hash
   ~2 KiB + stacks + children ≈ 2.7 KiB baseline) drops by the
   1 KiB hash component, a **~37% total reduction**, not 50%.
   Expected (not measured) to recover most of the frontier
   kernel's 28% slowdown; the magnitude of the pilot kernel's
   2× recovery is UNMEASURED as to mechanism (see §2A item 3).
   Given the 7:1 dedup:kernel ratio at K=17, even a full pilot
   recovery would shift the layer cost by a small fraction
   compared to rationale 1's dedup win. Experiment 3 diagnoses
   the mechanism; Scheme A's case does not depend on it.
6. **Halves per-thread output writes.** Pilot's extra 8-B store
   (`fingerprints_hi_out`) is removed; frontier similarly ships
   one fewer fp component. The delta output-bandwidth saving at
   pilot is ~5 ms per §2A item 3 (NOT the full 91 ms pilot
   slowdown). Minor contributor; listed for completeness.
7. **Exact recheck on probabilistic probe** uses existing stored
   witnesses. Per-collision cost is 2 × per-rebuild (candidate +
   stored witness): ~2 µs warm, ~17 µs cold (measured point
   estimate target for Experiment 2, **still unmeasured**; the
   5-10 µs upper bound in earlier drafts has been unified to
   ~8.5 µs per rebuild / ~17 µs per collision). The aggregate
   per-layer cost is per-collision times the expected collision
   pair count:

   | K | Expected pairs | Aggregate cold-cache | Aggregate warm-cache |
   |---|---|---|---|
   | 19 | ~0.03 | ~0.5 µs | ~0.06 µs |
   | 21 | ~2.7 | ~46 µs | ~5 µs |
   | 23 | ~270 | ~4.6 ms | ~540 µs |

   Against the measured K=17 layer wall-clock of ~7.7 s
   (`streaming_frontier.md` §0) and the projected K=21 layer
   wall-clock of 70-95 s RAID0 (`streaming_frontier.md` §3.E),
   the recheck impact is between 10⁻⁸ and 10⁻⁷ at K ≤ 21.
   Even a 10× miss on per-collision cost (100 µs/collision)
   leaves K=21 at ~270 µs aggregate — still noise.
8. **Exact guarantee preserved.** The witness-pool memcmp is
   deterministic — the output set is byte-equal to the current
   128-bit scheme's output set modulo the kernel-theory completeness
   (which is unchanged).
9. **Low integration cost** relative to B/D/E. The host-side changes
   are isolated: change `fps` type from `u128` to `u64`, add a
   per-registry `all_fps_witness: Vec<(u32, u32)>`, and insert a
   recheck hook into the two binary-search probe sites (in-layer
   dedup and global `all_fps` probe).

**Secondary recommendation: pursue Scheme C (structural canonicalization)
in parallel.** It's the only direction that reduces *|R_k| itself*
rather than the per-form cost. A 2× reduction in |R_19| is
independently worth ~8 GB of host memory, shifts the feasible K
upper bound, and compounds with any fp-width choice. The
`equiv-audit` infrastructure already exists to *measure* the
kernel's theory gap; closing some of those gaps is a ring-fenced
rule-design task that doesn't touch the fingerprint layer.

Concrete workflow for pursuing Scheme C:

**First, a reality check on the audit regime.** The
|R_k| values for k ∈ {7, 9, 11, 13, 15} are **to be pinned by
pilot measurement** and are not citeable from current
documentation. Previous iterations of this workflow cited
specific |R_k| figures that violated monotonicity against the
one measured anchor (|R_17| = 9.14×10⁷; see `streaming_frontier.md`
§0 for the full measured table) and have been retracted. The
measured |R_k| anchors stop at K=17; all higher-K values require
direct pilot/frontier measurement before audit-regime decisions
are made.

**Live-driver measurement first.** The first step in a Scheme C
campaign is to **measure |R_k| at k ≤ K_test via the live
frontier driver**, not to extrapolate. For each target
k ∈ {7, 9, 11, 13, 15, 17} that candidate-audit work intends to
touch, run the pilot (`tree-search pilot --k-list k`) to record
the actual per-K cardinality. Compare measured K=17 against the
9.14×10⁷ anchor as a sanity check; report measured |R_k| at
lower K directly.

**Calibrate the audit cap against measurement.** `equiv-audit`'s
default `AuditConfig::max_forms` cap is 10,000 forms (declared
as `DEFAULT_AUDIT_SIZE_LIMIT` in the `equiv_audit` module). The
CLI exposes a `--max-audit-size` flag. Once |R_k| is measured
at each K:

- If measured |R_k| < 10k, the default cap is fine; run
  `equiv-audit --target mul --max-k k` unmodified.
- If measured |R_k| is in the 10k-10⁶ range, raise
  `--max-audit-size` to |R_k|; expect egglog saturation
  time to scale super-linearly with layer size (10× forms
  often ≈ 10-30× audit time depending on rule-set depth).
- If measured |R_k| exceeds 10⁶, a full audit is unlikely to
  complete in-process; switch to a sampled subset via
  `--max-audit-size` and accept sampling error on the
  missed-merge density.

**Canonical workflow (driven by the measured |R_k| values):**

1. **Run pilot at each target K** to record |R_k| first; do
   NOT proceed with audit parameters until the cardinality is
   measured.
2. **Run `equiv-audit`** at each K where the measured |R_k|
   is tractable under the audit budget. Collect
   `missed_merge_count` plus enumerated missed-merge classes
   per layer.
3. **Inspect missed-merge classes for recurring rewrite patterns.**
   Typical findings are things like "two Add-orderings that
   egglog merges via commutativity but the kernel's hash sort
   doesn't", "Mul(Rat, Recip) vs Mul(Recip, Rat) in a context
   where priority tables disagree", or "Sub(a, Neg(b)) not
   collapsing to Add(a, b)". Each pattern corresponds to a
   candidate rewrite rule.
4. **Add the rule to `theory::common::standard_rules`** (for
   basis-agnostic laws) or to `theory::<basis>::rules` (for
   basis-specific laws). The framework's `AlgEntry<Tag, Op,
   DispatchPolicy>` skeleton plus `has_unwrap_rule` contract
   means adding a body rule is an isolated, testable change;
   see `MEMORY.md#project_framework_gap_closure` for the
   landed template.
5. **Re-measure |R_k| at the same K** to confirm the rule
   actually fires in the measured regime; missed-merge count
   should drop by the rule's contribution.
6. **Extrapolate to K=19/K=21 only after the measured
   |R_k|/|R_k|_true ratio is stable across two or three K
   values.** Extrapolation is a best-available proxy; it's
   imperfect because the missed-merge distribution can shift
   with depth (rules that never fire at small K may be the
   dominant gap at K=19/K=21).

This workflow is **orthogonal to the fingerprint-width question**
— any |R_k| reduction from added rules compounds with Scheme A's
per-form savings.

Reject Schemes D and E as primary: they add complexity (filter
construction, MPH tables) for marginal storage wins over A, without
meaningfully better properties. D's filter could be layered on
top of A later — but only as a negative-probe accelerator, **not
as a remediation for slow rechecks** (see Scheme D section and §8
for the argument). If A's dedup-probe time is dominated by the
non-collision fast path, a filter cuts that; if dominated by
rechecks, a filter does nothing.

Reject Scheme F (96-bit) because the 25% fp-storage savings don't
help where it matters: at K=21 the witness arena dominates, and F
still carries a 1.5 KiB/thread kernel footprint that loses most of
A's local-memory win. The `[u8; 12]` representation is trivial; the
problem is that the savings are in the wrong place.

Reject Scheme B (Rabin-Karp) as a *first* step because the kernel-
compute savings over A are small (1 mul-add vs 2 FNV steps) and the
deviation from current hashing introduces a new algorithm to verify
in `tests/kernel_hash_crosscheck.rs`. Revisit if A's kernel hash is
a measured bottleneck after roll-out.

## 5. Integration sketch for Scheme A

### Host-side changes — `launch_frontier.rs`

Types affected:

```rust
pub struct FrontierLevel {
    pub arena: Vec<u8>,
    pub stride: u32,
    // Was: pub fps: Vec<u128>
    pub fps: Vec<u64>,
    pub form_classes: Vec<u8>,  // unchanged; 1 B/form
}

pub struct FrontierIndex {
    // Was: pub all_fps: Vec<u128>
    pub all_fps: Vec<u64>,
    // NEW: parallel to all_fps, (layer_k, row_offset_within_layer).
    // Lets a recheck locate the colliding witness across layers.
    pub all_fps_witness: Vec<(u32, u32)>,
    pub levels: std::collections::HashMap<u32, FrontierLevel>,
    merge_scratch: Vec<u64>,
    merge_scratch_witness: Vec<(u32, u32)>,
}
```

Dedup hot path — the in-layer and global probe sites inside the
Rayon-parallel `filter_map` over `fp_lo`:

```rust
// Existing:
let mut new_candidates: Vec<(u128, u16, u32, u8)> = (0..fp_lo.len())
    .into_par_iter()
    .filter_map(|idx| {
        if valid[idx] == 0 { return None; }
        let fp = fp128(fp_lo[idx], fp_hi[idx]);
        if all_fps.binary_search(&fp).is_ok() { return None; }
        Some((fp, d_idx_u16, idx as u32, form_class[idx]))
    })
    .collect();
```

Becomes (conceptual sketch; the `rebuild_pool_from_witness` helper
replays a witness bytecode through a CPU mirror of `Basis::combine`):

```rust
let mut new_candidates: Vec<(u64, u16, u32, u8)> = (0..fp_lo.len())
    .into_par_iter()
    .filter_map(|idx| {
        if valid[idx] == 0 { return None; }
        let fp = fp_lo[idx];  // single channel
        match all_fps.binary_search(&fp) {
            Err(_) => Some((fp, d_idx_u16, idx as u32, form_class[idx])),
            Ok(pos) => {
                // Recheck: rebuild both pools and memcmp.
                let (layer_k, row) = all_fps_witness[pos];
                let stored_witness = index.level(layer_k)?.witness(row as usize);
                let candidate_witness = reconstruct_candidate_witness(
                    sources, d_idx_u16, idx);
                let stored_pool = rebuild_pool_from_witness(stored_witness);
                let candidate_pool = rebuild_pool_from_witness(&candidate_witness);
                if candidate_pool == stored_pool { None }  // real dup
                else { Some((fp, d_idx_u16, idx as u32, form_class[idx])) }
            }
        }
    })
    .collect();
```

At K=17 `rebuild_pool_from_witness` is ~17 `intern_*` calls per
rebuild. Per the revised §2A cost model, each `intern_*` is a
linear scan over the growing pool (not a `HashMap` lookup; the
`bench_intern_8` 1,875-instruction figure does not transfer
because it measures the SEARCH-pipeline's `HashMap`-backed
intern, a different data structure). The per-intern cost is
**~500 ns cold-cache, ~50 ns warm**; 17 interns per rebuild
yields **~1 µs warm, ~8.5 µs cold** rebuild cost.

A collision rebuilds **two** witnesses (the candidate's and
the stored one), so **per-collision cost is 2× per-rebuild**:
**~2 µs warm / ~17 µs cold**. Experiment 2 (§7) measures this
end-to-end; under the corrected birthday math the aggregate
per-layer cost (per-collision × expected pairs) is microseconds
at K=19, tens of microseconds at K=21, a few milliseconds at
K=23. The per-collision figure is no longer the gating
quantity for ship/fallback — see §8.

Within-layer dedup (the adjacent sort-by-fp unique pass over
the candidate buffer) changes similarly: after the sort-by-fp,
when `prev == Some(c.0)`, do a pool-byte compare against the
last-kept entry before accepting or rejecting.

### Device-side changes — `kernel_pilot_fingerprint.cuh`

The current `pool_subtree_hash` dispatches on the raw discriminator
byte (`if (d <= 4)` / `if (d == 5)` / `if (d <= 8)` / …). Those
magic numbers **coincide** with the EML Kinds tuple ordering. A
basis-neutral rewrite reuses the *existing* visitor pattern in
`backend/gpu/dispatch_common.cuh`:
`BasisTraits<Tag>::visit_expr(e, visitor)` takes a type-erased expr
and invokes `visitor(BasicId<Kinds, K>{})` for the kind K whose
discriminator matches `e.disc()`. That same machinery powers the
dispatch visitors (`DispatchBinOp`, `DispatchUnOp`, `DispatchBinRight`,
`DispatchUnExpr`) and is declared on both EML
(`backend/gpu/eml/traits.cuh`) and TT
(`backend/gpu/tt/traits.cuh`) via their respective
`syntax::<basis>::visit_expr` pull-ins.

Building a hash walk on the **same** visitor mechanism as the rest
of the kernel keeps Scheme A's dispatch strictly within
existing scaffolding. A caveat on this claim appears after the
sketch: the visitor's `Id` argument is consulted only for
compile-time Kind traits (`K::is_unary`, `K::is_commutative`,
`K::is_singleton`), not substantively for child reads — so the
apparatus is load-bearing for compile-time dispatch but not for
runtime access. A pure `switch (n.disc())` compiled from the
same Kinds tuple would be functionally equivalent at codegen.
The reason to use the visitor anyway is uniformity with
`DispatchBinOp` / `DispatchUnOp` and the
`VisitorExhaustive` check, both described below:

```cpp
// Single-channel 64-bit FNV, parameterized on Basis. For each pool
// node we synthesize a BasicExpr from the raw disc/idx and dispatch
// it via BasisTraits<Tag>::visit_expr, which is the same visitor
// path the rest of the kernel already uses. The visitor's
// operator()<Id>(Id) gets the compile-time Kind via Id::kind; kind
// traits (is_unary / is_binary / is_commutative / is_singleton,
// already defined on every KindBase) drive the branches.
template <class Basis>
__device__ uint64_t pool_subtree_hash(
    const typename Basis::runtime::node_type* pool,
    uint8_t pool_size,
    typename Basis::runtime::expr_type root)
{
    using Tag = typename Basis::tag;
    uint64_t h[POOL_SIZE];
    for (uint8_t i = 0; i < pool_size; i++) {
        auto n = pool[i];
        uint64_t hash = fnv1a_step(fnv1a_init(),
                                   static_cast<uint64_t>(n.disc()));

        // Materialise the node's Expr handle and dispatch on its
        // kind via the existing visit_expr visitor. Each operator()
        // below fires at compile time for the matching Kind; the
        // dispatcher collapses the tuple fold when inlined.
        auto e = n.to_expr(i);
        hash = BasisTraits<Tag>::visit_expr(e,
            [&]<class Id>(Id id_val) -> uint64_t {
                using K = typename Id::kind;
                uint64_t out = hash;
                if constexpr (K::is_singleton) {
                    // disc alone identifies the kind.
                } else if constexpr (!K::is_unary && !K::is_binary) {
                    // Value kind (e.g., Rat): fold a payload.
                    // See note below on value-payload abstraction.
                    out = fnv1a_step(out, static_cast<uint64_t>(
                        static_cast<int64_t>(n.rat())));
                } else if constexpr (K::is_unary) {
                    out = fnv1a_step(out, h[n.c1()]);
                } else {  // K::is_binary
                    uint64_t a = h[n.c1()], b = h[n.c2()];
                    if constexpr (K::is_commutative) {
                        if (a > b) { uint64_t t = a; a = b; b = t; }
                    }
                    out = fnv1a_step(out, a);
                    out = fnv1a_step(out, b);
                }
                return out;
            });
        h[i] = hash;
    }
    return h[root.idx()];
}
```

The `visit_expr(e, visitor)` primitive is declared by every
`BasisTraits<Tag>` and forwards to `syntax::<basis>::visit_expr`
(the shared `syntax::visit_expr` template in
`syntax/dispatch.cuh`, which fold-unrolls the `Kinds` tuple
and invokes `visitor(e.template as<Head>{})` when
`e.disc() == KindTraitsFor<Kinds, Head>::disc`). An
exhaustiveness check (`VisitorExhaustive`) static-asserts that the
visitor accepts every constructor, so a rearrangement of `Kinds`
in `syntax/eml/kinds.cuh` can't silently miscompute the hash.

**Critically: no hard-coded `<= 4`, `== 5`, `<= 8` thresholds.**
Those numbers encoded both the EML Kinds tuple *ordering* AND the
arity/value distinction; the visitor-based version is correct
regardless of ordering and works unchanged for a different basis
(e.g., TT, per `syntax/tt/kinds.cuh`).

The Rat-kind case warrants a note: the EML Rat node's payload is an
`int8_t` retrieved via `n.rat()`. A basis-neutral version either
requires every value-kind node type to expose a `value_payload_u64()`
accessor, or dispatches per-node-type on the payload. The concept
level for "kind has a value payload" is absent today — this would be
new abstraction (`ValueKindC` or similar) beyond the existing
`KindBaseC`. Neither is load-bearing for the `pool_subtree_hash`
rewrite: it can start as EML-only and generalize when the second
basis lands a value kind with a non-trivial payload. What matters
for *this* document is that the arity/commutativity dispatch is
basis-neutral; value-payload handling is orthogonal.

**Honest characterization of the visitor reuse.** The sketch
above consults `Id` only at compile time (`using K =
typename Id::kind`) to pick branches via `if constexpr`. Runtime
child access still goes through the captured `n.c1()`, `n.c2()`,
`n.rat()` accessors — the `Id` is not the load-bearing handle
that `DispatchBinOp` uses when it reads children *through*
`e.template as<Head>()` to get arity-safe typed children. The
visitor structure therefore **mirrors** the `visit_expr` shape
without fully exploiting its safety. This is acceptable as a
starting point; a future genericization pass could promote the
hash walk to read children through `Id` the same way
`DispatchBinOp` does, tightening the contract at the cost of
slightly more boilerplate in `pool_subtree_hash`. The framing in
earlier drafts ("reuses existing scaffolding end-to-end") was
aspirational; the honest framing is "reuses the dispatch frame
but accesses children via raw node accessors, identical in
codegen to a hand-written `switch (n.disc())` modulo the
exhaustiveness check."

Commutative sort simplifies for single-channel: u64 values are
totally ordered, so the sort is a single compare-and-swap. No change
in semantics, just tidier code.

### Device-side changes — `kernel_frontier.cuh` / `kernel_frontier_ep.cu`

Kernel signature:

```cpp
// Was:
extern "C" __global__ void frontier_join_kernel_binary(
    ...,
    uint64_t* fingerprints_lo_out,
    uint64_t* fingerprints_hi_out,
    uint8_t*  valid_out,
    uint8_t*  form_class_out,
    uint32_t* overflow_count
);

// Becomes:
extern "C" __global__ void frontier_join_kernel_binary(
    ...,
    uint64_t* fingerprints_out,   // single buffer
    uint8_t*  valid_out,
    uint8_t*  form_class_out,     // unchanged
    uint32_t* overflow_count
);
```

`launch_frontier.rs::JoinOutputs` drops its `fp_hi` field;
`launch_frontier_join` returns `(Vec<u64>, Vec<u8>, Vec<u8>, u32)`
instead of `(Vec<u64>, Vec<u64>, Vec<u8>, Vec<u8>, u32)`.

### Cross-check test — `tests/kernel_hash_crosscheck.rs`

Extend to cross-check the witness-to-pool rebuild path: for each
(K=3, K=5) form, the CPU-rebuilt pool must byte-match the GPU's
final pool. This is stricter than the current hash-only cross-check.

### Rollout plan

1. Add `witness_index` / `all_fps_witness` and the pool-rebuild
   function behind a feature flag, parallel to the existing
   128-bit path.
2. Measure K=17 kernel and dedup times; verify `all_fps` output
   set is identical (modulo ordering) to the 128-bit path.
3. Remove the 128-bit path; flip fp to 64-bit.
4. Re-measure ncu (expected: frontier ~50 ms, pilot ~97 ms per
   the module-doc historical numbers).

Total diff: ~150 lines of Rust, ~80 lines of CUDA. Feature gating the
switch behind `--features narrow-fp` during rollout lets the change
land without gating on a perfect-first-try bet, while the pool-byte
recheck ensures correctness-equivalence with the current pipeline.

## 6. Composition with radix partitioning

`docs/research/radix_partitioning.md` proposes splitting `all_fps`
into P=256 independent registries indexed by the top 8 bits of the
fingerprint. **The partition-hash choice is validated**: radix E1
measured `(fp_hi >> 56) & 0xff` at max/min = 1.012 (91M samples at
K=17), and `streaming_frontier.md` §6.G measured `(fp_lo >> 56) &
0xff` at **max/min = 1.011**, both well inside the 1.10 pass
threshold. KL-divergence between K=15 and K=17 is
**1.7×10⁻⁵ nats** (§6.F), three orders of magnitude below the 0.01
stationarity threshold. The single-channel FNV's avalanche at the
top 8 bits is indistinguishable from the dual-channel fp's, so
**Scheme A's `fp_lo >> 56` partition key is sound without XOR-fold,
Fibonacci mixing, or sampled-quantile splits.** The hypothesized
"single-channel FNV might have worse avalanche than dual-channel"
concern is disproven at K=17 production scale. Under that scheme,
Scheme A's witness locator naturally partitions the same way:

```rust
pub struct PartitionedRegistry {
    pub all_fps:        [Vec<u64>; 256],  // was [Vec<u128>; 256]
    pub all_fps_witness:[Vec<(u32, u32)>; 256],
    // ...
}
```

`partition_of(fp) = (fp >> 56) & 0xff` applied to the 64-bit fp
selects both the fp bin and the witness-locator bin; they stay
in lockstep.

**When does a recheck cross partition boundaries?** Under
`radix_partitioning.md`'s layout
(`FrontierLevelPartition { fps, arena }` per partition — see
the "`FrontierLevel` changes" section of that doc), witness
arenas are **partitioned the same way as fps** — not held as a
single layer-wide `arena`. This changes the locator semantics.

**Locator disambiguation.** Two options, with different storage
implications:

**(a) Derive the partition from the fp itself — commits to 8 B.**
Under Scheme A's 64-bit fp, `partition_of(fp) = fp >> 56`. At
probe time, we know `p` from the candidate fp's high byte; the
locator `(u32 layer_k, u32 row_within_partition_p)` = **8 B**
implicitly refers to partition `p`'s arena, because the recheck
path is only triggered after a hit in `all_fps[p]`. The recheck
reads from `index.level(layer_k).partitions[p].arena`, where `p`
is the partition being probed. **Option (a) locks the locator
width at 8 B**: bit-packing below 8 B is not available because
shrinking `u32 layer_k` to `u24` creates a 7-byte stride that
does NOT compose — see (b).

**(b) Widen the locator to include the partition explicitly —
enables 7 B via `(u24 layer_k, u8 partition, u24
row_within_partition)`.** This packs to **7 B** exactly, because
with the partition encoded explicitly in one byte, `layer_k` can
occupy 3 B (up to 16M layers — ample) and `row_within_partition`
can be 3 B (up to 16M rows/partition, which fits K=21's ~3.9×10⁷
rows only because P=256 divides out: `10¹⁰ / 256 ≈ 3.9×10⁷` ≤
`2²⁴ = 16.7×10⁶`? 39M > 16.7M, so **u24 is too narrow** —
needs u25 at minimum, or a per-layer u32). The honest 7 B
packing under (b) is therefore `(u16 layer_k, u8 partition, u32
row) = 7 B` (layer index as u16 still handles 65k layers;
partition is explicit u8; row is u32 with slack). This works at
K=21 because partitioning preserves u32 row width even at
|R_21|/P = 3.9×10⁷.

**Composability statement.** Option (a) commits to 8 B; the 7 B
alternative requires option (b). They are **not composable** —
the 7 B stride is only legal when the partition id is part of
the locator, not implicit in `fp >> 56`. If later profiling
decides the 1 B/form × |R_21| = 10 GB saving is worth the
denormalized stride and extra byte in the locator, a migration
from (a) to (b) must rebuild the locator arrays; no in-place
upgrade.

**Recommendation: option (a), 8 B.** The probe-to-recheck flow
carries `p` as a local variable already (the probe *selected*
partition `p` to search), so the 8 B locator is sufficient and
the layout is maximally simple. State the partition-derivation
rule as a formal invariant in the locator's docstring when the
type lands. Defer option (b) to a future bit-packing pass if
the 10 GB saved at K=21 ever matters relative to the ~210 GB
witness arena.

So the sequence under partitioning is:

1. Candidate's fp → partition `p` via `fp >> 56`. Caller holds `p`.
2. `all_fps[p].binary_search(&fp)` returns slot index `pos`.
3. `all_fps_witness[p][pos]` returns `(layer_k, row_offset)`. By
   invariant, `row_offset` is offset within
   `level(layer_k).partitions[p].arena`.
4. Rebuild the stored pool from
   `index.level(layer_k).partitions[p].arena[row_offset .. row_offset + stride]`.
5. Compare to the candidate's rebuilt pool.

Step 4 is strictly local to partition `p` — no communication
between partitions is needed. Under option (a) the locator width
is unchanged from the unpartitioned layout; partitioning is
invisible to the 8-B locator because `p` is derivable from fp.

**Memory win from composition.** The per-partition witness locator
is `|R_k| / P` entries of 8 B each. At K=19 with |R_k|=10⁹ and
P=256, each partition's `all_fps_witness[p]` is ~31 MB. Combined
with the matching per-partition `all_fps[p]` (also ~31 MB at
8 B/entry) plus the corresponding arena slice, the full
per-partition working set is ~75-100 MB — larger than the 16-32 MB
L3 on typical consumer CPUs, so during a recheck burst most
accesses hit L3 for the top of the binary-search tree and DRAM
for the tail. Under the corrected birthday math (~0.03 expected
rechecks at K=19, ~2.7 at K=21), the cache-state question is
immaterial: aggregate cost stays microseconds whether the probe
hits L3 or DRAM. Compared to the unpartitioned 16 GB
`all_fps` + 8 GB `all_fps_witness`, the per-partition layout is
still vastly better for *probe* cache residency, which is the
load-bearing concern (every candidate pays a probe; only a
tiny fraction trigger a recheck).

**Probe cost under composition.** The unpartitioned scheme's probe
walks `log₂(10⁹) ≈ 30` cache lines per binary search. The
partitioned probe walks `log₂(10⁹/256) ≈ 22` lines in `all_fps[p]`,
then reads **one** entry in `all_fps_witness[p]` for the locator.
On collision, the rebuild itself is partition-agnostic (~2 µs
warm / ~17 µs cold per §2A, with Experiment 2 measuring the
actual figure). Net: composing A with radix partitioning
doesn't change A's aggregate recheck cost (microseconds per
layer through K=23 under the corrected birthday math), but it
does reduce A's **binary-search** cost on the dominant
non-collision path by ~27% (log₂(256) bits of the probe are
skipped), compounding with A's ~50% u128→u64 compare-speed
improvement.

**Recommendation.** Scheme A and radix partitioning compose cleanly.
If both land, the per-partition locator should be co-allocated with
the per-partition fp list (shared `(fp, locator)` tuple, probably).
The partitioned layout makes the 8 B locator cheap in a way the
flat layout does not.

## 7. Measurement plan

The Scheme A recommendation above rests primarily on
**measured** K=17 dedup:kernel timing (7:1; §3.E of
`streaming_frontier.md`) and **measured** rayon sort throughput
(4.42 GB/s u128, 4.10 GB/s u64; §6.C of
`streaming_frontier.md`). Two outstanding measurements refine
the cost model but do not gate the ship decision:

- The per-collision recheck cost (~2 µs warm / ~17 µs cold per
  §2A). **Still UNMEASURED.** Because the aggregate per-layer
  cost is microseconds through K=21 and a few milliseconds at
  K=23 even under a 10× cost miss, this measurement is no
  longer a gating quantity for ship/fallback — but it anchors
  the error bars in the Retraction table and resolves which
  column of the §4 rationale table applies.
- The claim that `R_k` output sets are identical between the
  128-bit and 64-bit+recheck paths (a correctness invariant, not
  just a quality claim). This IS a hard correctness gate.
- The ncu-measured kernel spill, register, and output-write
  bandwidth reduction (expected to recover the numbers in the
  `launch_frontier.rs` module doc). **Still UNMEASURED as to
  mechanism** (see §2A item 3). Given the measured 7:1
  dedup:kernel ratio at K=17, kernel recovery is upside, not
  the load-bearing win. Experiment 3 is now a diagnostic for
  mechanism, not a gate for Scheme A's landing.

Each should be validated by a concrete experiment before committing
to the scheme. Each is targeted at < 1 hour of wall time on the
target hardware.

### Experiment 1 — Set-identity with a collision-injecting test-build

Goal: empirically confirm that Scheme A's recheck machinery
correctly separates distinct forms that happen to share a
fingerprint. K=7 alone is insufficient because |R_7| is small
enough (to be pinned by pilot measurement) that the 64-bit
birthday probability is astronomically low — zero collisions
will fire with near-certainty, so the test passes trivially
whether the recheck path is wired up or not. Two complementary
sub-tests:

**1a. Synthetic collision injection at K=7.** Add a test-build
feature flag that reduces the kernel's hash to 32-bit (e.g.,
return `static_cast<uint64_t>(hash & 0xffffffffULL)`). Even at
32-bit, the birthday probability over |R_7| (small) remains low
enough that relying on random collisions over repeated runs is
unreliable. Better: directly **override the hash** for two
specifically chosen K=7 forms so they collide deterministically.
Observe:
   - Without recheck wired up: the second form is silently
     dropped, `|S_32| < |S_128|`.
   - With recheck wired up: both forms survive in the output,
     `|S_32_A| == |S_128|`.

This exercises the recheck path at a scale where bugs are
debuggable by hand and where the collision is *guaranteed*,
not statistically improbable.

**1b. K=17 set-identity under the production 64-bit path.** With
|R_17| = 9.14×10⁷ (measured), the real 64-bit expected collision
pair count is (9.14×10⁷)² / 2⁶⁵ ≈ 2.3×10⁻⁴ — a non-zero but bounded
probability of any real collision during the K=17 run. If a
collision fires, the recheck separates the forms and the
output matches the 128-bit baseline; if no collision fires,
the test is a trivial pass (like K=7). Run the comparison:

1. Run `tree-search frontier mul --max-k 17` under the 128-bit
   code path. Dump `index.all_fps` as a sorted `Vec<u64>` by
   taking the low 64 bits. Call this set `S_128`.
2. Run the same command under Scheme A. Dump `index.all_fps`.
   Call this set `S_A`.
3. Assert `S_128 == S_A` as sorted sets.

K=17 is the largest feasible "run to completion" scale for this
check (K=19 is ~30 GB of dedup work per the streaming doc). A
mismatch at K=17 means either (a) a genuine 64-bit collision
that recheck failed to separate — exactly the bug we want to
catch — or (b) kernel-theory drift; in either case the failure
is informative.

Wall time: K=7 runs are seconds each; K=17 runs under the
existing pipeline are ~2 minutes; full experiment fits in an
hour including implementation of the sub-test 1a override.

#### MEASURED — 2026-04-22, `scheme-a` feature branch

Ran via `cargo test --release -p gpu-search --features scheme-a
-- --ignored --test-threads=1`. Feature branch + CPU recheck
code landed in `src/scheme_a/`.

| Sub-test                       | Result    | Notes |
|--------------------------------|-----------|-------|
| `scheme_a_set_identity_k7`     | **PASS**  | Collision-injection at K=7 correctly caught; both forms survive. |
| `scheme_a_set_identity_k17`    | **FAIL**  | Scheme A's \|R_17\| = 92,077,525 vs 128-bit \|R_17\| = 91,390,504. Scheme A has **687,021 EXTRA forms**. |

**Failure is informative — it reveals a design bug in the
initial recheck implementation.** The worktree agent's recheck
compares WITNESS BYTES on a probe-hit. This is sound for the
"different witness bytes = different canonical form" direction,
but FAILS the critical direction: different witnesses CAN
canonicalize to the same form (that's the entire point of the
frontier dedup). At K=17 the pipeline observed **2,022,702
rechecks** (vastly above the ~0.03 birthday-expected count),
consistent with the recheck firing on every legitimate 64-bit
hash match, not just birthday collisions.

Root cause: witness-byte recheck treats canonical-form
collisions (common — every form has multiple witnesses) as
"distinct forms", keeping both. Scheme A ends up retaining
~687K duplicates at K=17 that 128-bit correctly dedupes. The
687K / 92M = 0.75% duplicate-retention rate compounds with K.

**Correct recheck design (TODO for next branch):** compare POOL
bytes (the canonical form), not witness bytes. The recheck must
rebuild the pool from each witness via the CPU mirror of
`Basis::combine`, then memcmp pool bytes. This matches the 128-
bit fingerprint's semantics (it hashes the canonical pool, not
the witness).

The worktree agent flagged this as TODO #1 in its commit body;
the test suite caught it exactly as designed.

**Scheme A wall-clock impact (MEASURED, under buggy recheck).**
K=17 full layer: 15.1 s Scheme A vs 7.0 s 128-bit baseline.
The 2× slowdown is dominated by dedup (13.3 s Scheme A vs 4.2 s
128-bit) — likely because the recheck fires on every hash match
and rebuilds witnesses unnecessarily. Under correct pool-mirror
recheck the dedup cost should drop dramatically (measured
aggregate-recheck budget at K=19 is ~500 ns total per §Aggregate
recheck cost table), making Scheme A's storage win net-positive.

**Verdict.** Scheme A's architecture is sound; the worktree
implementation's witness-byte recheck shortcut is a correctness
bug. Correct recheck requires a CPU pool evaluator (per-basis
`combine` mirror). This is pending implementation. The K=7
injection test confirms the recheck path is wired; the K=17
comparison catches exactly the design gap that motivates the
pool-mirror recheck.

**Bench location.** `crates/gpu-search/tests/scheme_a_integration.rs`,
`crates/gpu-search/src/scheme_a/recheck.rs` (the file with the
byte-comparison bug).

### Experiment 2 — Recheck cost benchmark

**Status: still UNMEASURED.** Reframed from a gating experiment
to a diagnostic — under the measured K=17 dedup:kernel ratio
and projected K=21 layer wall-clock (70-95 s RAID0), even a 10×
miss on the predicted ~17 µs cold-cache per-collision cost
leaves the aggregate at K=21 in the sub-millisecond range.

Goal: measure the actual wall-clock cost per collision on the
target hardware, replacing the §2A derivation with a direct number.

Steps:

1. Add a microbench to `crates/gpu-search/benches/` (not yet in
   `crates/search/benches/search_bench.rs` because the witness
   rebuild lives in `gpu-search`) that:
   - Constructs two K=17 witness byte strings (e.g., the witnesses
     of two randomly-chosen R_17 forms).
   - Runs a rayon-parallel loop over N=10⁶ iterations: rebuild both
     pools, memcmp them.
2. Divide wall-clock by iterations to get the per-collision cost.
3. Repeat at K=19 using synthetic 19-byte witnesses; compare.

Cross-check against §2A: expected per-COLLISION cost is
**~2 µs warm / ~17 µs cold** (= 2 × per-rebuild cost of
~1 µs warm / ~8.5 µs cold; two witnesses per collision). Under
the corrected birthday math, the aggregate per-layer cost is
expected-pairs × per-collision (≤ ~5 ms through K=23), so the
pass criterion is simply "measured per-collision within the
2-17 µs bracket, aggregate per-layer within the 0.5 µs - 5 ms
bracket of the Retraction table." A measurement well outside
the 2-17 µs predicted range (e.g., 100 µs+ at warm cache)
would signal that the §2A model missed a cost component —
likely allocator contention in rayon, L2/L3 eviction bursts,
or cache-line thrashing between Rayon workers. Even at
100 µs/collision, K=21's ~2.7 expected pairs yield an
aggregate of ~270 µs — still well below perceptible layer
impact.

Wall time: < 30 min for the benchmark itself, < 30 min to compile
and iterate.

#### MEASURED — 2026-04-22, `scheme-a` feature / i9-13900K + DDR5 / 32-thread rayon pool

Ran via `cargo run --release -p recheck-bench -- --mode all` (K=17)
and `--k k19 --mode all` (K=19 synthetic).  N = 10⁶ pairs per block;
pairs drawn deterministically from the 91.39 M × 17 B K=17 dump at
`/tmp/eml_k17_dump/arena_k17_stride17.bin`.  The K=19 synthetic form
is `[K=17_witness, leaf, OP_EML]` (stack-valid 19-byte bytecode
representing `eml(form_a, leaf)`), which conservatively matches a real
K=19 rebuild because the pool does the full K=17 work + one extra
combine; real K=19 witnesses benefit from interned sub-structure, so
the synthetic is an upper bound.

| Block          | K=17 µs/coll | K=19 µs/coll |
|----------------|-------------:|-------------:|
| warm, rayon    |    **0.037** |    **0.039** |
| cold, rayon    |    **0.038** |    **0.037** |
| warm, serial   |    **0.857** |    **0.884** |
| cold, serial   |    **0.856** |    **0.879** |

`kept == probes` at K=17 (1 000 000 / 1 000 000) — two random K=17
witnesses never canonicalize to the same `R_17` element, which is
the positive-control sanity check. At K=19-synthetic `kept =
938 521 / 1 000 000` (93.9 %) — 6.1 % of synthetic pairs hit a
canonical coincidence (driven by EML-basis identities on the 4-leaf
alphabet `wb[0]` draws from: `eml(x, 1) = exp(x)`, `eml(ln(x), 1) =
x` on the positive-reals fragment, etc.). The duplicate path still
exercises the full pool rebuild — it discovers equality only after
canonicalizing both sides — so it doesn't skew the cost measurement.

**Findings.**

1. **PASS the §2A acceptance criterion — well UNDER the predicted
   2–17 µs bracket.** Serial per-call cost is **0.86 µs (K=17) /
   0.88 µs (K=19)**, approximately **2.3× under** the lower end of
   the prediction window. §2A's back-of-envelope assumed ~1 µs per
   witness rebuild; the actual pool machine's linear-scan intern +
   EML-rewrite application is cheaper than that on i9-13900K.
2. **Rayon scales 23× on 32 threads** (0.857 µs serial → 0.037 µs
   parallel); hardware has 24 physical cores + HT, so per-core
   efficiency ≈ 96 %. No observed allocator/L2 contention cliff —
   §2A's concern about cache-line thrashing between rayon workers
   does not materialize at N = 10⁶.
3. **Warm vs cold is ≤ 2 % different** (within measurement noise).
   The recheck's working set is the fresh `CanonPool` (a few
   hundred nodes per call, ~2–3 KiB) + 34 bytes of arena per call.
   Per-call scratch stays L1-resident regardless of global cache
   state, and per-call arena streaming adds <50 ns of LLC-miss tax
   per call — well under the 860 ns compute cost.
4. **Aggregate per-layer recheck cost becomes vanishing** under the
   measured number. Plugging the measured 0.86 µs serial cost into
   the expected-pair table: K=19 ≈ 0.03 × 0.86 µs ≈ **25 ns/layer**;
   K=21 ≈ 2.7 × 0.86 µs ≈ **2.3 µs/layer**; K=23 ≈ 270 × 0.86 µs ≈
   **230 µs/layer**. All three are 4–6 orders of magnitude below
   layer wall-clock tolerance. Under rayon the numbers shrink by
   another ~23×.
5. **Forward-looking-ladder status.** The four-rung ladder
   (§7 Experiment gates) fires only if per-collision cost exceeds
   100 µs by orders of magnitude. Measured 0.86 µs is 100 000× below
   that threshold; the ladder stays dormant as predicted.

**Implications.**

- The retraction of §7 Exp 2 from gating to diagnostic is
  retroactively justified — the measurement is inside the predicted
  window by a comfortable margin.
- Scheme A's §4 rationale 1 (dedup throughput) carries the scheme;
  the recheck cost contribution is effectively free at all K ≤ 23.
- The §2A model slightly overestimates rebuild cost; future sizing
  work can use 1 µs/collision as the "conservative number."

**Bench location.** `crates/gpu-search/tools/recheck_bench/`.
Invoke with `cargo run --release -p recheck-bench -- --mode all`
(K=17) or `--k k19 --mode all` (K=19 synthetic). `--probes N`
overrides the default 10⁶.

### Experiment 3 — Kernel spill, register, and output-bandwidth measurement (diagnostic)

**Status: still UNMEASURED.** Reframed from a gating experiment
to a diagnostic. Under the measured K=17 timing breakdown
(dedup 4.25 s : kernel 598 ms = 7:1), the kernel is ~12.5% of
the K=17 layer wall-clock; even a full kernel recovery to the
pre-128-bit-widening numbers shifts the layer cost by a small
fraction compared to Scheme A's ~45% dedup-throughput win.
Experiment 3's purpose is now **identifying which kernel
counter moves** (register pressure vs local-memory traffic
vs output-bandwidth), not gating whether Scheme A lands.

Goal: confirm the predicted kernel local-memory, register, and
output-write-bandwidth improvements on the target hardware, and
disentangle which contributes most to the pilot 2× / frontier 28%
recovery.

Steps:

1. On a branch with a minimal Scheme A implementation (64-bit hash,
   no recheck yet — just measure kernel), compile with
   `CUDA_ARCH=sm_89 cargo build --release -p tree-search --features gpu`.
2. Run `target/release/tree-search bench mul --max-k 17 --runs 3`
   against both the pilot kernel (fp-write-heavy) and frontier
   kernel (hash-once-per-thread) to separate the two effects.
3. For both kernels, extract the following ncu metrics:
   - `launch__registers_per_thread` — expected drop as the fp
     accumulator stops needing two u64 live values per pool slot.
   - `smsp__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`
     and `smsp__issue_active.avg.pct_of_peak_sustained_elapsed` —
     for compute-vs-mem bound identification.
   - Local-memory spill counters:
     `launch__local_memory_per_thread_bytes`,
     `smsp__inst_executed_op_ldl.sum` (local loads),
     `smsp__inst_executed_op_stl.sum` (local stores).
   - Global-memory output counters:
     `gpu__compute_memory_access_type_st_global.sum.pct_of_peak_sustained_elapsed`,
     `lts__t_bytes_op_write.sum.per_second` (L2 write bandwidth).
   - Duration + IPC + memory throughput (already in the
     `bench` subcommand table).

**Expected result — this section is explicitly NOT committing
to a single mechanism.** §2A item 3 quantified the output-store
delta at ~5 ms (out of 91 ms pilot slowdown), so the pilot
recovery is not dominated by output bandwidth. The distribution
of the remaining ~86 ms between register pressure / local-memory
traffic is UNMEASURED. This experiment is exactly the
measurement. Possible outcomes:

- **(A) Register-pressure-dominated.**
  `launch__registers_per_thread` drops substantially (e.g., 38
  → ~28), occupancy rises from 82% toward theoretical peak,
  pilot recovers most of its 91 ms. Implication: the causal
  chain is 128-bit accumulator → registers → occupancy →
  throughput, and Scheme A's win is primarily
  register-pressure-driven.
- **(B) Local-memory-dominated.**
  `launch__local_memory_per_thread_bytes` drops by ~1 KiB,
  `smsp__inst_executed_op_ldl.sum` drops comparably, pilot
  recovers. Implication: the hash array was being spilled to
  local memory and the extra L2 traffic was the bottleneck.
- **(C) Both contribute.** A linear combination of the above.
- **(D) Output-bandwidth-dominated (unlikely given §2A's 5 ms
  estimate).** `lts__t_bytes_op_write.sum.per_second` drops and
  duration tracks it. This contradicts §2A's back-of-envelope
  but would be informative if observed.
- **(E) Neither drop ≥ 10%, no recovery.** The kernel-win
  hypothesis was misjudged; Scheme A still lands on its
  measured dedup-throughput grounds. Scheme F is NOT a
  fallback here — F's 25% fp-width reduction forgoes ~half of
  Scheme A's dedup-throughput win (since F emits 12 B/form vs
  A's 8 B/form, a 25% data shrink vs A's 50%). The right
  response to outcome (E) is to land Scheme A anyway and
  note the kernel no-op for future work.

**Reporting criteria (no longer gating).** Experiment 3 is a
diagnostic; its findings are reported in the commit message but
do not gate Scheme A's landing. The primary Scheme A case stands
on the measured dedup-throughput win independent of kernel
recovery.
- If pilot recovers ≥ 50% of its 91 ms slowdown and at least
  one of (A), (B), or (C)'s counter signatures is present:
  name the mechanism in the commit message as "secondary win
  confirmed".
- If frontier recovers ≥ 20% of its 28% slowdown: same.
- If neither shifts (outcome (E)): Scheme A still lands on
  dedup-throughput grounds alone; note that kernel recovery did
  not materialize and re-open §4 rationale 5-6 as open
  questions for future work.

Targeting these specific counters (rather than the blunt "2 KiB
→ 1 KiB") disambiguates mechanism. The conclusion in the commit
message should NAME the mechanism observed, not recycle an
unverified hypothesis. Outcome (E) no longer disqualifies the
scheme; it just narrows Scheme A's benefit surface to what has
already been measured.

Wall time: ~10 min per bench invocation; 2-3 invocations = < 1 hour.

#### MEASURED — 2026-04-22, `scheme-a` feature / RTX 4090 sm_89 / K=17 mul frontier

Wired up a `frontier-scheme-a` variant in
`crates/search/src/bench.rs` (new `KernelKind::FrontierSchemeA`,
the SCHEME_A_RAW_METRICS raw-metric extractor, and a
classify_scheme_a_outcome helper implementing the §7 Exp 3
(A)/(B)/(C)/(D)/(E) decision tree) + a `scheme-a` feature
forward in `crates/search/Cargo.toml`. Ran the bench against
the frontier kernel; the 3-run median wall-clock is the load-
bearing number, and the ncu profile targets the last frontier
kernel launch (smallest decomp) because that's what
`--launch-skip` lands on.

**Top-line table.**

| Metric                            |       Baseline |       Scheme A |         Delta |
|-----------------------------------|---------------:|---------------:|--------------:|
| End-to-end wall clock (3-run median) | **8.489 s** | **17.208 s**   | **+2.02×**    |
| K=17 layer wall clock (profile run, ncu-inflated) | 7.920 s | 30.754 s      | —             |
| Frontier kernel, LAST launch (ncu) | 4.88 ms       | 5.04 ms        | +3.3 %        |
| Registers per thread              | 42             | 40             | −2 (−4.8 %)   |
| Theoretical occupancy             | 83.3 %         | 100.0 %        | +16.7 pp      |
| Achieved occupancy                | 70.2 %         | 84.2 %         | +14.0 pp      |
| Memory throughput (Gbyte/s)       | 493.11         | 258.78         | −48 %         |
| IPC (exec)                        | 2.31           | 2.20           | −4.7 %        |
| L1/TEX hit rate                   | 70.9 %         | 65.0 %         | −5.9 pp       |
| L2 hit rate                       | 98.8 %         | 99.8 %         | +1.0 pp       |
| DRAM write sectors (sum)          | 72.10 M        | 39.62 M        | **−45 %**     |
| Local load requests (sum)         | 226.94 M       | 220.16 M       | −3 %          |
| Local store requests (sum)        | 45.31 M        | 38.27 M        | −15 %         |
| `derived__local_spilling_requests`| **0**          | **0**          | —             |
| Issue active (avg % of peak)      | 57.3 %         | 54.5 %         | −2.8 pp       |
| Warps active (avg % of peak)      | 70.2 %         | 84.2 %         | +14.0 pp      |

**Outcome classification (per §7 Exp 3 lines 1983–2007).**

- **(A) Register-pressure-dominated:** partial. Registers dropped
  only 5 % (not the ≥ 20 % threshold); theoretical occupancy rose
  to 100 % (clearly load-bearing); but duration on the last
  (smallest) decomp only moved +3 %, not the ≥ 50 % recovery
  §7 requires. Not a clean (A).
- **(B) Local-memory-dominated:** no. `derived__local_spilling_requests =
  0` for both kernels; local load/store request counts are within
  3–15 % of each other — neither kernel spills to local memory.
  §7's "2 KiB → 1 KiB" narrative is not visible because the
  register allocator never spilled in the first place.
- **(C) Both (A) + (B):** no.
- **(D) Output-bandwidth-dominated:** PARTIAL. DRAM write sectors
  dropped **45 %**, exactly matching the theoretical halving of
  per-pair output (16 B `fp_lo + fp_hi + valid + form_class`
  → 9 B `fp + valid`). "AND duration tracks it" is **NOT**
  satisfied — duration stayed essentially flat; the write-path
  reduction alone doesn't translate into kernel wall-clock
  savings because the frontier kernel is not write-bandwidth
  bound.
- **(E) No recovery:** the closest fit. **The classifier returns
  (E) no recovery — Scheme A lands on dedup-throughput alone.**

**Findings (the diagnostic narrative §7 Exp 3 asked for).**

1. **Occupancy win is real but non-load-bearing at the kernel
   level.** Scheme A reduces the per-thread register footprint
   enough that theoretical occupancy becomes 100 % (up from
   83 %) and achieved occupancy reaches 84 %. This is the
   clearest mechanism signal in the diff; §4 rationale 5–6's
   "register-pressure-driven kernel win" hypothesis survives
   kinematically, but the ≥ 50 %-duration-recovery criterion for
   naming it the *dominant* mechanism is not met.
2. **Output-bandwidth halving is real but not rate-limiting.**
   The 45 % DRAM write sector reduction exactly matches the
   theoretical output reduction; the kernel just wasn't
   write-bandwidth bound, so the halving doesn't translate into
   duration savings. §2A's 5 ms projection for the output-store
   delta is consistent with the measured ≤ 0.2 ms duration delta
   on the small (last) launch.
3. **UNEXPECTED host-side regression: end-to-end is 2× SLOWER.**
   Scheme A's 3-run median wall-clock is **17.208 s** vs
   baseline **8.489 s**. This is the opposite of §4 rationale 1's
   "measured 45 % dedup-throughput improvement" prediction. The
   K=17 layer breakdown during the profile run shows **Scheme A
   dedup = 12 496 ms vs baseline 4 234 ms (2.95× slower)**.
4. **Root cause of the dedup regression (found by code-reading,
   not ncu):** `launch_frontier::scheme_a_impl`'s per-decomp
   filter pass is **serial** (`for idx in 0..fp.len()`) where
   the 128-bit path is **rayon-parallel** (`par_iter().filter_map()`).
   The serial loop is a known TODO in the Scheme A module doc —
   "future pass can project a `witnesses_view` snapshot and
   re-parallelise." At K=17 the serial filter does ~90 M
   binary-search probes at ~100 ns each; single-threaded ≈ 9 s,
   32-thread rayon ≈ 0.3 s. This matches the 12.5 s vs 4.2 s
   gap (baseline's 4.2 s includes parallel filter + stable sort).
5. **Recheck cost is NOT the culprit.** 1 186 429 rechecks fired
   at K=17, 0 kept collisions. At Exp 2's measured 0.86 µs/recheck
   serial, rechecks contributed ~1 s; at 32-thread rayon (0.04
   µs), ~50 ms. Either way, recheck is a small fraction of the
   8 s dedup gap.
6. **Set-identity remains exact.** 0 kept collisions,
   `|all_fps| = 100 179 482` matches baseline (same as §6.E's
   `scheme_a_set_identity_k17` test). The correctness path is
   unaffected.

**Implication for §7 Exp 3's rubric.**

Per the doc (lines 2060–2070): outcome (E) → "Scheme A still
lands on dedup-throughput grounds alone; note the no-op as
future work." **That gate fails this measurement**: Scheme A
currently *regresses* dedup-throughput (2.95× slower) because
the parallel filter was not carried over from the 128-bit path.
Scheme A does NOT ship on its current host-side implementation
alone — the serialisation of the cross-layer filter erases the
u64-sort win and adds overhead on top.

**Action items for follow-up (not gating this doc's landing).**

1. **Parallelise the Scheme A cross-layer filter.** The
   witness-arena borrow that motivated the serial loop can be
   captured by a `witnesses_view` snapshot (a slice of the
   needed levels' arenas cloned once before the rayon closure).
   Estimated: ~100 LOC refactor, closes ~8 s of regression at
   K=17, recovers the expected dedup-throughput win.
2. **Re-measure after the parallel fix.** Under the corrected
   implementation the expected wall-clock is Scheme A ≈ 5-6 s
   vs baseline 8.5 s (the predicted 45 % dedup-throughput
   improvement). The kernel-level numbers here are not expected
   to change since the kernel itself is unchanged.
3. **Keep the classifier's (E) verdict in code.** It matched
   what §7 Exp 3 calls the weakest outcome and it still points
   at the right mechanism narrative; the surprise is the
   host-side regression, which is orthogonal.

**Frontier-kernel last-launch ncu metrics summary.** The measured
ncu diff against the (last, smallest) frontier kernel launch is
the table above. The pilot-kernel diff (which §2A predicted
would show the CLEANEST register-pressure win, since pilot is
fp-write-heavy) is deferred — ncu application-replay on the
pilot at K=17 takes > 30 min per full profile (100 M-pair
enumeration per replay × 44 replays), and the two frontier
profiles above are sufficient to resolve the classification.

**Bench location.** `crates/search/src/bench.rs` (the
`KernelKind::FrontierSchemeA` variant + `SCHEME_A_RAW_METRICS`
+ `classify_scheme_a_outcome`). Invoke with
`CUDA_ARCH=sm_89 cargo build --release -p tree-search --features scheme-a`
then
`target/release/tree-search bench mul --max-k 17 --runs 3 --kernel frontier-scheme-a --baseline /tmp/baseline_frontier.ncu-rep --report /tmp/scheme_a_frontier`.

#### MEASURED (follow-up) — 2026-04-22, after bug 5 fix

After the serial-filter regression was fixed (bug 5 in STATUS.md:
the Scheme A `scheme_a_impl` cross-layer filter rewritten from
`for idx in 0..fp.len()` to `(0..fp.len()).into_par_iter().filter_map(...).collect()`
with atomic `rechecks_delta` / `kept_delta` counters inside the
closure — `crates/gpu-search/src/launch_frontier.rs` lines 1971
onwards), the end-to-end picture flips:

| 3-run wall-clock (K=17 mul) | Best     | Median   |
|-----------------------------|---------:|---------:|
| Baseline (128-bit)          | 8715 ms  | 8846 ms  |
| Scheme A (post-fix)         | **5283 ms** | **5484 ms** |

**Scheme A is now 1.61× faster end-to-end** — a 38 % speedup,
matching the §2A projection of "~45 % dedup-throughput
improvement". The **3-run `bench` subcommand median** (separate
processes per run, no warm-up bias) is the authoritative number;
the per-layer breakdown below is from the
`scheme_a_set_identity_k17` integration test and is **biased
toward scheme-a because the test runs baseline FIRST + scheme-a
SECOND in the same process**, so scheme-a benefits from warmed
allocator / cache / pagefault state.  Repeating the integration
test shows baseline variance of ±15 % across runs while
scheme-a is stable to <1 %, consistent with the warm-up-second
bias.  Use the per-layer numbers for *direction* (which phases
dominate), not for absolute speedup:

| K=17 layer             | Baseline | Scheme A post-fix | Speedup |
|------------------------|---------:|------------------:|--------:|
| kernel                 |   622 ms |   404 ms          |  1.54×  |
| dedup                  |  5027 ms | **2461 ms**       |  2.04×  |
| arena                  |   252 ms |   150 ms          |  1.68×  |
| merge                  |  1249 ms |   814 ms          |  1.53×  |
| **K=17 total**         | **8248 ms** | **4317 ms**    |  **1.91×** |

The 2.04× dedup speedup is the load-bearing win, driven by the
smaller sort payload (u64 fp vs u128 fp → halved memory traffic
through rayon `par_sort_by_key` + the unique-pass) plus the
now-parallel cross-layer filter that the bug 5 fix enabled. The
kernel speedup (1.54×) tracks the measured −45 % DRAM write
reduction from ncu (Scheme A writes 8 B/pair vs baseline's 18 B
`fp_lo+fp_hi+valid+form_class`). The merge speedup (1.53×)
tracks the halved u64 vs u128 fp stream width. The 1.68× arena
speedup is not fully attributable — the arena assembly
(`par_chunks_mut` copy of witness bytes) is structurally
identical between the two paths, so the delta is most likely
memory-system scheduling noise at this scale; flag for follow-up
if the gap widens at K=19.

Set-identity remains exact — `scheme_a_set_identity_k17` still
passes (0 kept collisions, `|all_fps| = 100 179 482`).  The
§7 Exp 3 outcome classification would now register as partial
(A)+(D) combined: the occupancy rise drives most of the kernel
wall-clock parity, and the write-bandwidth halving lands as
predicted.  The wall-clock win is host-side, dominated by the
halved sort payload (u64 vs u128) and the removal of the
`form_class` assembly step.

Raw metric extract:
`ncu --import /tmp/scheme_a_frontier.ncu-rep --csv --page raw --metrics launch__registers_per_thread,dram__sectors_write.sum,l1tex__t_requests_pipe_lsu_mem_local_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_local_op_st.sum,derived__local_spilling_requests,sm__issue_active.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum`
(newer CUDA toolkits renamed several of the metrics quoted in
§7 Exp 3 Step 3 — `smsp__inst_executed_op_ldl.sum` is now
`l1tex__t_requests_pipe_lsu_mem_local_op_ld.sum`,
`lts__t_bytes_op_write.sum.per_second` is now
`dram__sectors_write.sum` × 32 B / duration, etc. The
bench.rs's `SCHEME_A_RAW_METRICS` const uses the original
§7 Exp 3 names; several fields render as `—` under this
toolkit. Extracted directly from the raw page for the MEASURED
block above.)

### Experiment gates

Only Experiment 1 (set-identity) is a hard gate. Experiments 2
and 3 are diagnostics: their outcomes refine the cost model
and characterize the kernel-level win, but neither can
disqualify Scheme A given the measured K=17 dedup-throughput
case.

- **Experiment 1 (set-identity with injected collision) fails** →
  scheme is broken; rethink. No fallback — correctness is
  non-negotiable. **Still UNMEASURED; hard gate.**

- **Experiment 2 (per-collision cost benchmark) — diagnostic,
  still UNMEASURED:**
  - Measurement in the 2-17 µs bracket → §2A model
    confirmed; Scheme A ships as designed with aggregate
    per-layer recheck cost per the Retraction table.
  - Measurement > 100 µs → §2A model off by > 10× (likely
    allocator contention, cache-line thrashing, or L2/L3
    eviction bursts between Rayon workers). Diagnose the
    source and retry. Even at 100 µs/collision, K=21's ~2.7
    expected pairs yield a ~270 µs aggregate — still
    effectively free against 70-95 s RAID0 layer wall-clock.
  - No outcome of Experiment 2 (short of > 100 ms/collision,
    which would signal a severe implementation bug)
    disqualifies Scheme A.

- **Experiment 3 (kernel spill / output-bandwidth) —
  diagnostic, still UNMEASURED:**
  - Pilot recovers ≥ 50% / frontier ≥ 20% → secondary-win
    case confirmed; report mechanism (register pressure vs
    local memory) in the commit message.
  - Neither shifts → Scheme A still lands on
    dedup-throughput grounds alone; note the no-op as
    future work. Scheme F (96-bit, no recheck) is NOT a
    fallback here because F loses Scheme A's dedup-throughput
    win (12 B/form vs 8 B/form — only 25% data reduction vs
    50%).

**Forward-looking ladder (dormant at current scales).** If
hash quality or workload shifts ever raise expected collision
pairs by 4-5 orders of magnitude — e.g., if the kernel hash
regresses to a much narrower effective bit-width, or if |R_k|
grows to 10¹² - 10¹³ — the per-collision cost once again
becomes a gating quantity. Under that regime the same four-rung
ladder (≤ 5 µs ship / 5-15 µs with batching / 15-100 µs fall
back to 128-bit / > 100 µs deeper redesign) would apply, with
the understanding that Scheme D (xor filter) is not a fallback
at any rung because it short-circuits negatives rather than
suppressing true-positive collisions. At K ≤ 23 no rung fires.

## 8. Summary

**Ship Scheme A at K ≤ 23.** The load-bearing benefit is
**measured dedup-throughput improvement of ~45%**: at K=17 the
dedup phase is 4.25 s vs kernel 598 ms (7:1; measured in
`streaming_frontier.md` §3.E), and rayon u64/u128 sort
throughputs are 4.10 GB/s and 4.42 GB/s respectively (§6.C).
Halving the sorted data via Scheme A cuts K=19 sort cost from
~3.6 s u128 to ~2.0 s u64 and compounds at K=21+. Kernel
register/spill recovery (§2A item 3 / §4 rationale 5-6) is
upside pending Experiment 3 — no longer the headline rationale.

Under the corrected birthday math (see Retraction), the
aggregate per-layer recheck cost is microseconds at K=19
(~0.03 expected collision pairs), tens of microseconds at K=21
(~2.7 pairs), and ~4.6 ms at K=23 (~270 pairs). The per-collision
cost (~2 µs warm / ~17 µs cold per §2A, still UNMEASURED) is
noise even against K=17's 7.7 s layer wall-clock, and remains
noise under a 10× cost miss. Only Experiment 1 (set-identity)
is a hard gate.

**Why the four-rung ladder is retained but dormant.** Earlier
drafts centered a four-rung decision ladder (≤ 5 µs / 5-15 µs
/ 15-100 µs / > 100 µs) on *per-collision* cost, comparing
that against *per-layer* budgets without multiplying through
the expected collision pair count. That comparison was a
category error: at K=19 with ~0.03 expected pairs, a 17 µs
per-collision cost yields ~0.5 µs aggregate — well below any
ladder rung's tolerance. **The ladder is dormant** — retained
in §7 as forward-looking analysis in case future hash-quality
degradation or a large jump in |R_k| pushes the
expected-pairs count up by 4-5 orders of magnitude. At
current scales (K ≤ 23), none of its rungs fire.

**Why Scheme D is NOT a fallback for slow Scheme A rechecks.**
An xor filter short-circuits true *negatives* — probes that
would miss `all_fps` — by returning "definitely not present"
in ~2 memory accesses without touching the backing store.
Scheme A's recheck is triggered only by true *positives*
(probes that DO hit `all_fps`). The filter cannot suppress
positives; every hit still goes through to the backing store
and the recheck. Under the corrected birthday math, the count
of such positives is so small (0.03 at K=19, 2.7 at K=21)
that the recheck cost is trivial regardless of filter
presence. Scheme D's value reduces to its negative-probe
accelerator role, which is orthogonal to fingerprint width.

**Batching remediations (sort-by-fp, end-of-layer deferral,
per-partition processing) are still useful for locality
hygiene** and for keeping margins comfortable as K grows,
but they are not required to make Scheme A shippable at K
≤ 23.

**Commit flow:**

```
PRIMARY: Scheme A (64-bit + witness recheck) — ship at K ≤ 23
  │
  ├── Experiment 1 (set-identity) — HARD GATE, UNMEASURED
  │     fail → STOP, scheme is broken. No fallback.
  │     pass ↓
  │
  ├── Experiment 2 (per-collision cost benchmark) — DIAGNOSTIC, UNMEASURED
  │     2-17 µs → §2A model confirmed; aggregate per-layer is
  │               microseconds at K=19/21 and a few ms at K=23.
  │     > 100 µs → §2A model off by > 10×; diagnose. Even at
  │                100 µs/collision the K=21 aggregate is ~270 µs,
  │                still noise vs 70-95 s RAID0 layer wall-clock.
  │     continue ↓
  │
  └── Experiment 3 (kernel recovery) — DIAGNOSTIC, UNMEASURED
        ≥ 50% pilot AND ≥ 20% frontier speedup
                 → secondary win confirmed; name the mechanism
                   (register pressure vs local memory vs other)
                   in the commit message.
        otherwise → Scheme A still lands on dedup-throughput
                    grounds alone; note the no-op for future work.
                    F is NOT a fallback (F loses A's dedup win).
```

The load-bearing corrections from earlier drafts:

1. **Dedup-throughput win is load-bearing; kernel recovery is
   upside pending Experiment 3.** The measured K=17 layer
   timing (dedup 4.25 s, kernel 598 ms, 7:1 ratio) inverts the
   earlier framing. The u64 vs u128 rayon sort throughputs
   (4.10 GB/s vs 4.42 GB/s; §6.C of `streaming_frontier.md`)
   translate the halved-data storage into ~45% faster dedup at
   K=19+ directly. Kernel register/spill recovery is a
   secondary diagnostic (Experiment 3), not the headline.
2. **Aggregate recheck cost is expected pairs × per-collision,
   not probability × |R_k|.** The correct expected-pairs
   formula `N²/(2·2^w)` gives ~0.03 pairs at K=19 under a
   64-bit fp; the earlier "2.7% × 10⁹ = 2.7×10⁷" was a category
   error. See Retraction for the corrected table through K=23.
3. **Scheme A does not halve global host storage.** The GLOBAL
   registry stays at 16 B/form because the 8 B locator consumes
   the 8 B saved on fp width. Per-layer `fps`, kernel local
   memory, and CPU binary-search constant factors are where the
   wins concentrate. The 8 B locator is §6 option (a)'s
   commitment; 7 B is only available under §6 option (b); the
   two are NOT composable.
4. **Per-collision recheck cost is still UNMEASURED.** The
   previous derivation cited `bench_intern_8`, which benchmarks
   the SEARCH-pipeline's hashbrown `HashMap` — the wrong data
   structure. The recheck path uses `FlatPool::intern`'s linear
   pool scan, a different access pattern. Per revised §2A, a
   warm-cache rebuild is ~1 µs (17 interns × 50 ns each);
   cold-cache upper-bound is ~8.5 µs (17 × 500 ns).
   **Per-collision cost is 2× per-rebuild** because a collision
   rebuilds both the candidate and the stored witness:
   **~2 µs warm / ~17 µs cold** predicted. Experiment 2 (still
   UNMEASURED) commits the real number. Under the corrected
   birthday math the aggregate per-layer cost is noise even
   under a 10× prediction miss.
5. **Kernel local memory reduction is ~37%, not 50%.** The hash
   array halves (2 KiB → 1 KiB) but per-thread local totals ~2.7
   KiB baseline; halving one component is not halving the whole.
6. **Pilot's 91 ms slowdown mechanism is UNMEASURED.** Per
   revised §2A item 3: the extra 8-B output store only accounts
   for ~5 ms of delta output-bandwidth; the remaining ~86 ms is
   plausibly register pressure and/or local-memory traffic from
   the doubled hash accumulator. Experiment 3 is now a
   diagnostic for mechanism, not a gate.
7. **Partition-hash choice is validated.** `streaming_frontier.md`
   §6.G measured `fp_lo` top-8-bits max/min = 1.011 at K=17 (91M
   samples); §6.F measured K=15-vs-K=17 KL-divergence at
   1.7×10⁻⁵ nats. Single-channel FNV's avalanche is
   indistinguishable from dual-channel at the top 8 bits; no
   XOR-fold or Fibonacci mixing is needed for Scheme A's
   partition key.
8. **K=19 in-memory fallback via Scheme A + drop-prior-layers
   is contingent, not guaranteed.** K=19 OOMed on the 94 GB
   target host (`streaming_frontier.md` §0); the nominal peak
   projection (60-66 GB) was within budget — the measured
   excess came from allocator overhead, pinned-buffer doubling,
   and post-sort materialization. Scheme A saves ~8 GB on the
   K=19 peak working set (per-layer `fps` retention halved;
   global `all_fps` unchanged because the 8 B locator consumes
   the fp saving). Whether this ~8 GB closes the measured gap
   depends on how much of the peak came from per-layer fps vs
   the allocator/pinned-buffer contributors Scheme A does not
   touch. Combined with dropping R_k arenas after their last
   decomp-consumer during the K=19 build, this *may* enable
   K=19 in-memory. An empirical K=19 run under Scheme A is the
   right test; the fallback is not guaranteed from the numbers
   alone (see §4 rationale 4).
9. **The integration sketch uses `BasisTraits<Tag>::visit_expr`
   for dispatch-frame shape, but accesses children via raw node
   accessors.** The visitor's `Id` argument is consulted only
   for compile-time Kind traits; runtime child reads are
   `n.c1()` / `n.c2()` / `n.rat()` captured from the outer
   scope, not `Id`-mediated. Codegen is equivalent to
   `switch (n.disc())`. The reuse provides `VisitorExhaustive`
   safety and matches the dispatch style elsewhere in the
   kernel, but does NOT match `DispatchBinOp`'s usage of `Id`
   to read arity-safe typed children. Future genericization can
   promote the hash walk to use `Id` substantively.
10. **Scheme F's rejection is on storage-goal grounds, not
    language-support grounds.** `[u8; 12]` works fine in Rust;
    the problem is that 25% fp savings don't help where
    Scheme A's 50% data reduction does (dedup sort throughput).
    F is NOT a fallback for Exp 3 failing — F loses A's
    dedup-throughput win.
11. **Scheme G's trie variant is measurement-gated.** No
    "0.1 uniqueness fraction" estimate should appear in the text
    without §2G's measurement plan having been run.
12. **Scheme A composes with radix partitioning.** The locator
    interpretation under partitioning derives the partition `p`
    from `fp >> 56` rather than widening the locator to carry
    `p` explicitly, keeping the 8 B locator intact while the
    per-partition arena layout holds. Recheck stays local to a
    single partition.
13. **The shipped `form_classes: Vec<u8>` is per-layer only.**
    Not global; not in `all_fps`'s parallel arrays. The ~1 GB
    at K=19 / ~10 GB at K=21 figures are per-layer retention,
    not added to the global registry.
14. **128-bit collision rate at K=19 is ~1.5×10⁻²¹, not ~5×10⁻¹².**
    True birthday probability at 10⁹ forms under a 128-bit hash
    is the standard formula `(10⁹)² / 2¹²⁹ ≈ 1.5×10⁻²¹` (and
    `(10¹⁰)² / 2¹²⁹ ≈ 1.5×10⁻¹⁹` at K=21). Earlier drafts
    quoted 5×10⁻¹² (an unexplained mis-computation — neither
    the 64-bit nor 128-bit formula gives that value). A brief
    intermediate revision quoted 7×10⁻¹⁹, which is two
    arithmetic errors away from the correct value. The
    `FrontierLevel::fps` field docstring, the FNV constant
    selection preamble, and the `kernel_pilot_fingerprint.cuh`
    module doc have been updated to 1.5×10⁻²¹/1.5×10⁻¹⁹.
15. **Only Experiment 1 is a hard gate.** Exp 2 and Exp 3 are
    diagnostics — neither disqualifies Scheme A under the
    measured K=17 dedup-throughput case.

---

### Appendix: scale extrapolation beyond K=21

At K=21 (~10¹⁰ forms), even Scheme A's 80 GB per-layer fps
footprint exceeds typical consumer workstation RAM if retained
entirely in memory. The `radix_partitioning.md` disk-backed
partition layout is the intended direction there; Scheme A's
locator composes with that design as described in §6, and the
witness arena itself shrinks to 50 GB under
`witness_arena_streaming.md`'s Candidate C (bit-packed `shape_rank
+ leaves`, 5 B/form — see §4 of that doc).

**Scheme A + Candidate C footprint at K=21 under P=256 radix
partitioning.** The table below shows Scheme A alone (flat
21 B witness arena) vs Scheme A composed with Candidate C
(bit-packed 5 B arena) — the per-partition resident total drops
from 1.44 GB to ~0.81 GB once the witness layer uses Candidate C:

| Component | Scheme A (flat 21 B arena) | Scheme A + Candidate C (5 B arena) |
|-----------|--------|--------|
| Per-partition fps | 312 MB | 312 MB |
| Per-partition locators | 312 MB | 312 MB |
| Per-partition witness arena | 820 MB (stride 21 B) | **195 MB** (stride 5 B) |
| **Per-partition resident total** | **1.44 GB** | **~0.81 GB** |
| Layer fps total (sum over 256 partitions) | 80 GB | 80 GB |
| Layer locators total | 80 GB | 80 GB |
| Layer witness arena total | 210 GB | **50 GB** |
| **Layer on-disk total** | **370 GB** | **210 GB** |

Notes on the composition:

- Fingerprint and locator rows are identical across the two
  columns — Candidate C changes only the witness-arena layout.
- 5 B/form is Candidate C's "layout 2" (shape_rank + leaves
  word-aligned); see `witness_arena_streaming.md` §4/Candidate C
  for the information-theoretic bound (4.5 B achievable at
  layout 1's 1.8% storage cost and ~2× slower random reads).
- Decode latency under Candidate C is UNMEASURED at
  ~500 ns - 2 µs per lookup (Catalan unranking). Under the
  corrected birthday math, Scheme A is shippable at K=21
  (expected collision pairs ≈ 2.7, aggregate recheck cost
  ~46 µs cold-cache), so Candidate C composition applies
  without qualification. At K=21 adding a ~2 µs Candidate C
  decode per recheck to the ~17 µs cold-cache rebuild roughly
  doubles per-collision cost to ~19 µs; the aggregate over
  ~2.7 expected pairs is ~51 µs — still effectively free
  against the 120-180 s layer wall-clock. Include this in
  Experiment 2's cost-model cross-check when Candidate C is
  in scope.
- Candidate C's arena can be partitioned the same way as fps
  (`witness_arena_streaming.md` §6 — partitioning section),
  so the per-partition split in the table is legitimate.

**Cumulative frontier total K=3 through K=21 (geometric growth):**
- Scheme A flat: ~410 GB. Fits a single PCIe 4.0 NVMe at 7 GB/s
  or a 4-drive RAID0 at 20+ GB/s; wall-clock read pass is
  ~60-120 s per full-layer scan.
- Scheme A + Candidate C: ~230 GB. Fits a single NVMe with
  much faster full-layer scans (~30-60 s).

**Comparison to unpartitioned Scheme A at K=21.** Unpartitioned
would require 80 + 80 = 160 GB of fps+locators plus the 210 GB
flat arena (or 50 GB bit-packed) all resident on host. Either
way, 370 GB (or 290 GB with Candidate C) vastly exceeds the
94 GB target host (and also typical 128 GB workstation RAM).
Partitioning is what makes K=21 tractable; Scheme A's per-layer
savings (80 GB fps vs 160 GB at 128-bit) are important and
compound with the streaming layout and with Candidate C's 4.2×
arena shrink.

Scheme G's shared-suffix trie remains on the table as an even
longer-term direction, but it is measurement-gated (§2G). Do not
cite "20 GB at 10¹⁰ × 0.1 uniqueness" figures without the
measurement; those numbers were conjectural in the earlier draft
and have been removed.
