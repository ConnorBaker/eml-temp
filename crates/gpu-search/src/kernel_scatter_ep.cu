/**
 * Scatter kernels for radix partitioning (docs/research/radix_partitioning.md
 * §4, §10 experiments E2 / E5).
 *
 * All four entry points take an array of u128 fingerprints (as two
 * parallel u64 arrays, matching the frontier kernel's output layout)
 * plus a validity mask, and bin every valid fingerprint into one of
 * P = NUM_PARTITIONS (256) output bins keyed on
 *   p = (fp_hi >> 56) & 0xff
 * which matches the radix doc's committed partition identity.
 *
 * Bin storage layout: one contiguous output buffer per channel
 * (`bin_fp_lo_out`, `bin_fp_hi_out`), P partitions tiled at fixed
 * `bin_capacity` stride. Slot `slot` of partition `p` lives at index
 * `p * bin_capacity + slot`. Overflow (slot >= bin_capacity) is
 * signalled by `bin_count_out[p] > bin_capacity`; host code sizes
 * `bin_capacity` using the §3 slack formula and retries on overflow.
 *
 * Bin counter `bin_count_out[p]` is an atomic running tally; after
 * the kernel completes, bin_count_out[p] is the final count of
 * emitted entries for partition p (or the *intended* count, if
 * overflow capped the writes).
 *
 * Three scatter strategies compared (E2):
 *   1. scatter_kernel_naive            — per-thread atomicAdd on
 *                                         bin_count_out[p] for every
 *                                         valid lane. Expected
 *                                         L2-line-serialized.
 *   2. scatter_kernel_warp_aggregated  — lanes agree on a leader
 *                                         per distinct partition id,
 *                                         leader does one atomicAdd
 *                                         per group via __popc/
 *                                         __match_any_sync. Expected
 *                                         ~7% intrinsic win at P=256
 *                                         under uniform hashing;
 *                                         larger win under skew.
 *   3. scatter_kernel_count_only       — per-thread atomicAdd into
 *                                         bin_count_out, no writes
 *                                         to the bin buffers. Used
 *                                         as the "count" phase of a
 *                                         CUB-style two-pass
 *                                         histogram+scan+scatter.
 *
 * The third kernel is paired with `scatter_kernel_scatter_offsets`,
 * which re-reads the input + a precomputed exclusive-scan of
 * `bin_count_out` and writes every valid fingerprint to its
 * partition's slot. The host computes the scan (P=256 is tiny) so
 * the GPU side stays simple; CUB's DeviceHistogram/DeviceScan are
 * overkill for a 256-bin histogram that the host can scan in µs.
 *
 * Contract — all kernels assume:
 *   - fp_lo_in / fp_hi_in / valid_in are length `total`.
 *   - bin_count_out has length NUM_PARTITIONS (caller zero-inits).
 *   - bin_fp_{lo,hi}_out have length NUM_PARTITIONS * bin_capacity.
 *   - Slots in bin_fp_*_out are NOT zero-initialized; host must
 *     only read the first bin_count_out[p] slots of partition p.
 */

#include <cstdint>
#include <cuda_runtime.h>

// Partition count. Matches radix_partitioning.md §2 committed P=256.
// Exported to the Rust side via `launch_scatter::NUM_PARTITIONS`.
#ifndef NUM_PARTITIONS
#define NUM_PARTITIONS 256
#endif

static_assert(NUM_PARTITIONS == 256,
              "Scatter kernels hard-code P=256; update if P changes.");

// Warp-aggregated scatter uses `0xFFFFFFFFu` as a sentinel
// partition-id for inactive lanes so they form one peer group
// under `__match_any_sync` without colliding with a real
// partition id. The sentinel is safe as long as NUM_PARTITIONS
// fits in u32 − 1. If a future caller ever raises P to 2^24+
// (e.g., 24-bit radix), revisit the sentinel.
static_assert(NUM_PARTITIONS <= 0xFFFFFFFFu - 1,
              "Warp-aggregated inactive-lane sentinel 0xFFFFFFFFu "
              "must not collide with a real partition id.");

// ---- shared helpers -------------------------------------------------

// Partition id for a 128-bit fingerprint. Top 8 bits of fp_hi, the
// same key exercised by the E1 uniformity measurement. Keep this in
// lockstep with `launch_scatter::partition_of_fp`.
__device__ __forceinline__ uint32_t partition_of(uint64_t fp_hi) {
    return static_cast<uint32_t>((fp_hi >> 56) & 0xffu);
}

// ---- 1. naive per-thread atomicAdd ----------------------------------
//
// Every valid thread independently claims a slot in its partition via
// atomicAdd(&bin_count_out[p], 1). Expected L2-line serialization on
// P=256 at 10^8 threads; this kernel is the baseline E2 compares
// against.
extern "C" __global__ void scatter_kernel_naive(
    const uint64_t* __restrict__ fp_lo_in,
    const uint64_t* __restrict__ fp_hi_in,
    const uint8_t*  __restrict__ valid_in,
    uint64_t                      total,
    uint64_t*       __restrict__ bin_fp_lo_out,
    uint64_t*       __restrict__ bin_fp_hi_out,
    uint32_t*       __restrict__ bin_count_out,
    uint32_t                      bin_capacity
) {
    const uint64_t tid =
        static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    if (valid_in[tid] == 0u) return;

    const uint64_t lo = fp_lo_in[tid];
    const uint64_t hi = fp_hi_in[tid];
    const uint32_t p  = partition_of(hi);

    const uint32_t slot = atomicAdd(&bin_count_out[p], 1u);
    if (slot < bin_capacity) {
        const uint64_t idx = static_cast<uint64_t>(p) * bin_capacity + slot;
        bin_fp_lo_out[idx] = lo;
        bin_fp_hi_out[idx] = hi;
    }
    // else: overflow. Signalled by bin_count_out[p] > bin_capacity.
}

// ---- 2. warp-aggregated atomics -------------------------------------
//
// Within a warp, lanes with the same partition id form a "peer group"
// via __match_any_sync. The group leader (lowest lane) issues a
// single atomicAdd(&bin_count_out[p], group_size); non-leaders derive
// their slot from the leader's returned base plus their rank within
// the group (computed via __popc on the peer mask masked below the
// lane's bit).
//
// Follows NVIDIA's devblog "Cooperative Groups: Warp-Aggregated Atomics"
// (Adinetz 2014) / the example in radix_partitioning.md §4.
extern "C" __global__ void scatter_kernel_warp_aggregated(
    const uint64_t* __restrict__ fp_lo_in,
    const uint64_t* __restrict__ fp_hi_in,
    const uint8_t*  __restrict__ valid_in,
    uint64_t                      total,
    uint64_t*       __restrict__ bin_fp_lo_out,
    uint64_t*       __restrict__ bin_fp_hi_out,
    uint32_t*       __restrict__ bin_count_out,
    uint32_t                      bin_capacity
) {
    const uint64_t tid =
        static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool     in_range = tid < total;
    const bool     active   = in_range && (valid_in[tid] != 0u);

    uint64_t lo = 0, hi = 0;
    // Sentinel: choose a value that no real partition_of() output can
    // take, so inactive lanes never match a real lane's partition id
    // under __match_any_sync. partition_of() returns 0..255, so any
    // value >= 256 works; pick 0xFFFFFFFFu for clarity.
    uint32_t p  = 0xFFFFFFFFu;
    if (active) {
        lo = fp_lo_in[tid];
        hi = fp_hi_in[tid];
        p  = partition_of(hi);
    }

    // __activemask() excludes lanes that have early-returned or are
    // past `total`. Since we don't early-return here (only `active`
    // gates the work), all in-warp lanes participate in the match.
    const uint32_t warp_mask = __activemask();
    const uint32_t peers     = __match_any_sync(warp_mask, p);

    // Leader = lowest lane in the peer group (0-indexed).
    const uint32_t leader = __ffs(peers) - 1u;
    const uint32_t lane   = threadIdx.x & 31u;

    // Rank within the peer group: count peers in strictly lower lanes.
    // `(1u << lane) - 1u` is the mask of lanes < current lane.
    const uint32_t rank  = __popc(peers & ((1u << lane) - 1u));
    const uint32_t count = __popc(peers);

    uint32_t base = 0u;
    if (active && lane == leader) {
        base = atomicAdd(&bin_count_out[p], count);
    }
    // Broadcast `base` from the leader to every lane in the peer
    // group. Third argument is the source lane within `peers`.
    base = __shfl_sync(peers, base, leader);

    if (active) {
        const uint32_t slot = base + rank;
        if (slot < bin_capacity) {
            const uint64_t idx = static_cast<uint64_t>(p) * bin_capacity + slot;
            bin_fp_lo_out[idx] = lo;
            bin_fp_hi_out[idx] = hi;
        }
        // else: overflow; bin_count_out[p] > bin_capacity after the
        // kernel returns.
    }
}

// ---- 3. CUB-histogram two-pass: count phase -------------------------
//
// Counts valid fingerprints per partition without writing the output
// buffers. Host then exclusive-scans `bin_count_out` → offsets for
// pass 2, and resets `bin_count_out` to zero (or keeps the scan as
// `bin_offsets_out` and uses a fresh zero counter).
//
// Could be replaced by CUB's DeviceHistogram::HistogramEven — that
// is ~identical performance on a single-u8 key at scale. Left as a
// hand-written kernel here so E2 compares three apples-to-apples
// scatter implementations without a CUB library dependency on the
// Rust side.
extern "C" __global__ void scatter_kernel_count_only(
    const uint64_t* __restrict__ fp_hi_in,
    const uint8_t*  __restrict__ valid_in,
    uint64_t                      total,
    uint32_t*       __restrict__ bin_count_out
) {
    const uint64_t tid =
        static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    if (valid_in[tid] == 0u) return;

    const uint32_t p = partition_of(fp_hi_in[tid]);
    atomicAdd(&bin_count_out[p], 1u);
}

// ---- 3 (cont.) Pass 2: scatter using host-precomputed offsets -------
//
// Reads input again. For each valid lane, computes p, claims the next
// slot in partition p's region via an atomicAdd on a separate
// counter (`bin_cursor`), and writes into `bin_fp_{lo,hi}_out` at
// (bin_offsets[p] + slot). The cursor is the in-partition write
// index (0..bin_count_out[p]); adding bin_offsets[p] places the
// output in its slot of the dense output buffer.
//
// The dense output layout (no fixed-stride padding per partition)
// matches the two-pass CUB convention. The E5 validator understands
// both conventions — see `validate_partition_assignment`.
extern "C" __global__ void scatter_kernel_scatter_offsets(
    const uint64_t* __restrict__ fp_lo_in,
    const uint64_t* __restrict__ fp_hi_in,
    const uint8_t*  __restrict__ valid_in,
    uint64_t                      total,
    const uint32_t* __restrict__ bin_offsets,
    uint32_t*       __restrict__ bin_cursor,
    uint64_t*       __restrict__ dense_fp_lo_out,
    uint64_t*       __restrict__ dense_fp_hi_out
) {
    const uint64_t tid =
        static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    if (valid_in[tid] == 0u) return;

    const uint64_t lo = fp_lo_in[tid];
    const uint64_t hi = fp_hi_in[tid];
    const uint32_t p  = partition_of(hi);

    const uint32_t cursor = atomicAdd(&bin_cursor[p], 1u);
    const uint64_t idx    = static_cast<uint64_t>(bin_offsets[p]) + cursor;
    dense_fp_lo_out[idx] = lo;
    dense_fp_hi_out[idx] = hi;
}
