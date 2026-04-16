# GPU Kernel Optimization — NCU-Guided Analysis

## Baseline Profile (K=17, mul, sm_89, original per-shape kernel)

Single shape launch (shape 626 of 1430, 262,144 threads):

| Metric | Value |
|--------|-------|
| Duration | 281 µs |
| Memory Throughput | 84% (L2 bottleneck) |
| Compute Throughput | 25% |
| L1/TEX Hit Rate | 75.74% |
| L2 Hit Rate | 93.46% |
| Registers/thread | 29 |
| Block size | 256, Grid: 1024 |
| Achieved Occupancy | 83.9% (100% theoretical) |
| Active threads/warp | 13.9/32 |
| CPI (cycles per instruction) | 78.1 |
| L1TEX scoreboard stalls | 64.9% of stall time (50.7 cycles) |
| Local load utilization | 0.4/32 bytes/sector |
| Local store utilization | 0.4/32 bytes/sector |
| Global load utilization | 3.5/32 bytes/sector |

### Root cause analysis

1. **Local memory scatter (0.4/32 utilization)**: The ~1KB State struct (pool + intern tables) lives in local memory (stack-allocated, backed by L1→L2→DRAM). Each thread accesses `pool[id]` with a thread-divergent `id`, causing each access to generate a separate 32-byte sector transaction. With 32 threads per warp accessing different `id` values, 31 of the 32 bytes per sector are wasted.

2. **L1 cache thrashing**: ~1280 concurrent threads per SM, each with ~1KB local state = ~1.3MB working set. L1 cache is only ~80KB (128KB total - shared memory). Severe eviction pressure.

3. **Branch divergence (13.9/32 active)**: Tag dispatch in normalization functions causes threads to take different paths depending on the tags of their expression nodes. This is inherent to the algorithm.

4. **Tail effect (50% estimated)**: Per-shape launches with 1024 blocks on 128 SMs = 1.33 waves. The partial wave of 256 blocks wastes ~50% of the last wave's GPU capacity.

## Optimization 1: Batched kernel launch

### Approach

Instead of launching one kernel per shape (1430 launches at K=17), pack all shapes' bytecodes contiguously and launch a single kernel covering all shapes × assignments. Each thread computes `shape_idx = global_id / assignments_per_shape` and `assign_id = global_id % assignments_per_shape` to determine which shape and assignment it processes.

### Why it works

- **Eliminates tail effect**: 1430 × 1024 = 1,464,320 blocks in a single launch → 1,907 waves → <0.1% tail waste (was 50%).
- **Eliminates launch overhead**: 1 kernel launch instead of 1430 (saves ~14ms of host-side overhead).
- **Better GPU utilization**: The scheduler always has work available, improving eligible warp counts.

### Results (K=17 mul, batched)

| Metric | Baseline | Batched | Change |
|--------|---------|---------|--------|
| Total K=17 duration | ~402ms est. | 142ms | **2.8x** |
| Memory Throughput | 84% | 97% | +15% |
| Active threads/warp | 13.9 | 20.3 | **+46%** |
| CPI | 78.1 | 75.0 | -4% |
| Waves/SM | 1.33 | 1,907 | Fully utilized |
| Occupancy | 83.9% | 86.3% | +2.4% |
| Scheduler Est. Speedup | 16.0% | 2.8% | Nearly optimal |

Wall-clock: 2.33s total (all K=1..17), down from ~4.8s baseline.

### Implementation notes

- Bytecodes are packed contiguously: `shape_i` starts at `all_bytecodes[i * num_instrs]`.
- All shapes for a given K have the same `num_instrs` (= 2*num_leaves - 1), so no per-shape offset table needed.
- Hit IDs store `global_id` (= shape_idx * assignments_per_shape + assign_id); host decodes shape/assignment.
- Within a block, all threads process the same shape (since assignments_per_shape >> block_size), preserving intra-warp coherence.

## Optimization 2: Fat IDs (tag-embedded return values)

### Approach

Change all `sym_*` function return types from `uint8_t` (pool index) to `uint16_t` ("fat ID" = tag in high byte, pool index in low byte). Callers extract the tag via bit shift (`fat_tag(x) = x >> 8`) — a free register operation — instead of reading `pool[id].tag` from local memory.

### Why it works

Every `sym_*` function starts with `Tag t = ntag(*s, x)` — a pool read to determine what kind of expression the argument is. With fat IDs, the tag travels with the return value in registers, eliminating these reads entirely.

Children's tags still need pool reads (via `pool_to_fat`), but these happen only in normalization branches (LN→EXP unwinding, MUL→RECIP distribution, etc.), not on the common fast path.

**Savings per EML application:**
- sym_exp(left): 1 saved ntag read (tag from fat_tag(left))
- sym_ln(right): 1 saved ntag read
- sym_sub(exp_result, ln_result): 2 saved ntag reads
- Total: 4 saved pool reads per EML, plus savings in recursive normalization

### Results (K=17 mul, batched + fat IDs)

| Metric | Batched only | + Fat IDs | Change |
|--------|-------------|-----------|--------|
| Duration (K=17, all shapes) | 142ms | 140ms | -1.4% |
| IPC Active | 0.55 | 0.58 | **+5.5%** |
| CPI | 75.0 | 70.6 | **-5.9%** |
| L1 Hit Rate | 70.6% | 73.2% | +3.7% |
| Registers/thread | 32 | 34 | +2 (from uint16_t temporaries) |
| Wall-clock (K≤17) | 2.33s | 1.77s | **1.32x** |
| Wall-clock (K≤21) | 24.87s | 24.48s | 1.02x |

K=21 improvement is smaller because the per-thread compute (more EML ops, deeper normalization) dominates over the saved tag reads.

### Implementation notes

- `FatID = uint16_t`, `fat_tag(x) = Tag(x >> 8)`, `fat_idx(x) = x & 0xFF`
- Constants: `FAT_UNDEF`, `FAT_RAT_ZERO`, `FAT_RAT_ONE` encode both tag and pool index
- `pool_to_fat(s, idx)`: reads `pool[idx].tag` and combines with `idx` — used when returning children from normalization branches
- Intern tables still store `uint8_t` pool indices internally (no memory increase)
- Equality comparisons (`a == b`, `a == FAT_RAT_ZERO`) use full FatID comparison, which is correct because same pool ID ↔ same tag ↔ same FatID
- Canonical ordering in `intern_binary` uses pool indices (`fat_idx(c1) < fat_idx(c2)`) to maintain consistency with pool-ID-based dedup

## Approaches considered but not implemented

### Reduced POOL_SIZE/INTERN_CAP (64/16)

Halves the State struct from ~1KB to ~500B. **Problem**: only works for K≤17 (POOL_SIZE=64 overflows at K=19). User requires support for arbitrary K. Could be done as a template parameter with two kernel instantiations, but adds complexity.

NCU results with POOL_SIZE=64 + SoA layout showed 301µs per-kernel (vs 281µs baseline) — slightly *worse* due to SoA splitting tag/c1/c2 across separate cache lines.

### Structure-of-Arrays pool layout

Separate `pool_tag[N]`, `pool_c1[N]`, `pool_c2[N]` arrays instead of `Node pool[N]`. Theory: tag-only accesses touch a dense array instead of striding through 4-byte nodes.

**Problem**: With AoS, accessing `pool[id]` loads tag+c1+c2+pad in one 4-byte cache line. With SoA, accessing tag and c1 requires two separate cache lines. When normalization branches access both tag AND children, SoA is worse. NCU confirmed: 301µs (SoA) vs 281µs (AoS).

### Shared memory for pool

Move the per-thread pool into shared memory to eliminate local memory scatter entirely.

**Problem**: With POOL_SIZE=128 and Node=4B: 128×4 = 512B per thread. With 256 threads: 128KB — exceeds typical shared memory limits. Even with transposed layout (for bank-conflict-free access), the capacity limits occupancy to 1-2 blocks/SM, drastically reducing throughput. The L1 cache thrashing from fewer concurrent blocks might offset the shared memory benefit.

Viable if POOL_SIZE is reduced (e.g., 64 → 24KB per block at 128 threads), but requires K-dependent sizing.

## Optimization 3: Packed node loads (uint32_t instead of byte loads)

### Approach

The CUDA compiler generates separate `ld.local.u8` instructions for each field access
(`nc1`, `nc2`, `nrat`, `ntag`), even when accessing multiple fields of the same pool
entry. PTX analysis showed 1,074 separate byte loads with NO common subexpression
elimination — the same address was loaded 4-5 times in some functions.

Replace all field-level byte accessors with a single `load_node()` that reads the
entire 4-byte Node as a `uint32_t` in one `ld.local.u32` instruction. Fields are
extracted via register shifts and masks (free). Similarly, `store_node()` writes a
packed uint32_t instead of 4 separate byte stores.

Helper functions `child1_fat(s, parent_pnode)` and `child2_fat(s, parent_pnode)` combine
child index extraction (from the pre-loaded parent) with child tag lookup into a single
pool read, replacing the previous 2-read pattern (nc1 + pool_to_fat).

### Why it works

- **Fewer loads**: 1 `ld.local.u32` instead of 3-4 `ld.local.u8` per node access
- **Better sector utilization**: each 4-byte load utilizes 4/32 bytes per sector
  (vs 1/32 for byte loads) — 4x more efficient per transaction
- **CSE-friendly**: the uint32_t value lives in a register, so the compiler can
  naturally reuse it across multiple field extractions
- **Fewer total transactions**: pre-loading the parent node and extracting children
  from registers eliminates redundant loads across branches

### Results (K=17 mul, batched + fat IDs + packed nodes)

| Metric | Previous | +Packed Nodes | Change |
|--------|---------|---------------|--------|
| Duration (K=17, all shapes) | 140ms | 115ms | **-18%** |
| IPC Active | 0.58 | 0.72 | **+24%** |
| CPI | 70.6 | 56.6 | **-20%** |
| Local load utilization | 0.4/32 | 0.5/32 | +25% |
| Local store utilization | 0.4/32 | 0.7/32 | +75% |
| Registers/thread | 34 | 40 | +6 (more data in registers) |
| Wall-clock (K≤17) | 1.77s | 1.73s | -2% |
| Wall-clock (K≤21) | 24.48s | 20.49s | **-16%** |

K=21 benefits more than K=17 because deeper trees do more normalization
(more pool reads per thread), amplifying the savings from packed loads.

## Optimization 4: Pool-scan interning (eliminate intern tables)

### Approach

Replace 6 separate intern table structs (3 UnaryIntern + 3 BinaryIntern = 486B)
with a linear scan of the pool itself. Since every allocated node is already stored
in the pool as a 4-byte packed Node, deduplication becomes a single uint32_t
comparison per entry: `load_node(*s, i) == pack_node(tag, c1, c2)`.

This eliminates ~504B from the State struct (486B intern tables + 17B rat cache +
2B var cache), cutting it from ~1018B to ~514B — a **50% reduction**.

### Why it works

The intern tables were redundant with the pool — they stored (child_id → pool_id)
mappings that are already implicit in the pool's (tag, c1, c2) storage. By scanning
the pool directly with packed uint32_t comparisons, we:

1. **Halve the State footprint**: 514B vs 1018B. With ~1024 threads/SM, total working
   set drops from 1043KB to 527KB. L1 cache (80KB) covers 15% instead of 8%.
2. **Improve L1 hit rate**: 77.3% (was 70.2%) — more of the pool stays cache-resident.
3. **Simpler code**: one `intern()` function replaces 6 separate intern tables + init code.

The pool scan reads more bytes per intern call (up to 128×4B = 512B vs ~32×1B per
table), but the improved cache behavior MORE than offsets this.

### Results (K=17 mul, all optimizations combined)

| Metric | Previous | +Pool-scan | Change |
|--------|---------|------------|--------|
| Duration (K=17, all shapes) | 115ms | 68.8ms | **-40%** |
| IPC Active | 0.72 | 2.23 | **+210%** |
| CPI | 56.6 | 17.1 | **-70%** |
| Memory Throughput | 377 GB/s | 129 GB/s | **No longer mem-bound!** |
| L1 Hit Rate | 70.2% | 77.3% | +10% |
| Local load utilization | 0.5/32 | 1.2/32 | +140% |
| Registers/thread | 40 | 40 | same |
| Wall-clock (K≤17) | 1.73s | 1.63s | -6% |
| Wall-clock (K≤21) | 20.49s | 13.28s | **-35%** |

The kernel's character fundamentally shifted: from memory-bandwidth-bound (97%
throughput, 0.72 IPC) to compute-bound (95% throughput at much lower absolute
bandwidth, 2.23 IPC). The halved State size eliminated enough L1 cache thrashing
to move the bottleneck from memory to compute.

## Overall progression (mul K=17, sm_89)

| Commit | K=17 kernel | IPC | CPI | Compute% | Wall K≤17 | Wall K≤21 |
|--------|-------------|-----|-----|----------|-----------|-----------|
| Baseline | 402ms | 0.51 | 78.1 | 25% | ~4.8s | ~25s |
| +Batched launch | 142ms | 0.55 | 75.0 | ~30% | 2.33s | 24.87s |
| +Fat IDs | 140ms | 0.58 | 70.6 | ~32% | 1.77s | 24.48s |
| +Packed node loads | 115ms | 0.72 | 56.6 | ~40% | 1.73s | 20.49s |
| +Pool-scan intern | 68.8ms | 2.23 | 17.1 | ~65% | 1.63s | 13.28s |
| +Pre-alloc inf, shift opt | — | — | — | — | 1.35s | 13.3s |
| +Overflow fix, stack 1536 | 71.5ms | 2.97 | 13.3 | 74.5% | 1.14s | 14.3s |

## Compiler comparison: nvcc vs clang CUDA

Tested clang 22.1.2 (LLVM) as an alternative CUDA compiler on the
same kernel source. Key findings:

**Struct comparison optimization:**
- Clang merges ALL representations (uint32_t packed, separate fields,
  bitfields) into single-word compares via SROA. nvcc only merges the
  uint32_t form reliably in complex control flow.
- In isolation (simple test kernel), nvcc ALSO merges separate fields.
  The failure is specific to complex CFGs like the hylo trampoline.

**Inlining:**
- nvcc: 1 .func entry (hylo), 54 call instructions. Aggressively inlines
  all algebra functions and helpers into hylo.
- clang: many .func entries, 109 call instructions. Keeps every function
  separate, doubling call overhead.
- clang's ld.local/st.local: 121/165 (vs nvcc's 94/128) from the extra
  call-frame saves.

**Conclusion:** nvcc is the right compiler for this kernel. The uint32_t
packing works around nvcc's weaker struct optimization, while benefiting
from nvcc's stronger inlining. The trade-off is nvcc-specific.

## nvcc/ptxas tuning survey

Exhaustive survey of nvcc (928-line --help) and ptxas (288-line --help)
options. All tested with NCU profiling, not just wall-clock timing.

| Flag | Result |
|------|--------|
| `--jump-table-density=50` | Jump table generated (cmem 36→64B) but kernel identical: 60.9ms vs 61.0ms |
| `--register-usage-level=2/5/8` | 38-39 regs, 0 spills regardless. No room to trade. |
| `--def-load-cache=ca/cg/cs` | Identical NCU profiles. Local memory uses L1 regardless. |
| `--maxrregcount`, `--minnctapersm` | Register count stable at 38-39. |
| `-dlto --gen-opt-lto` | Single-file kernel, link step required — not applicable. |

**Conclusion:** The nvcc/ptxas combination is already at the achievable optimum
for this kernel's PTX structure. Further improvement requires algorithmic changes.

## Remaining bottleneck: local memory access pattern

The local memory utilization (1.1/32 bytes/sector for loads) is still suboptimal.
However, with compute throughput at 74.5% and IPC at 2.97, the kernel is now
**compute-bound** rather than memory-bound. Further memory improvements would
require reducing compute to match.
