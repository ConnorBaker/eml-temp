// misalign_bench.cu — measurement for witness_arena_streaming.md §7 Exp 4
// (on-device subcomponent).
//
// Quantifies the memory-transaction overhead of stride-5 random-access
// reads vs an aligned u64 stride-8 baseline on sm_89. Answers the
// question gating Candidate C layout-2 viability at K=21:
//
//     "memory-transaction overhead for stride-5 reads ≤ 1.5× aligned
//      baseline. If higher, reconsider layout 3 (u64 per form) despite
//      the 28-bit padding cost."
//
// Three layouts:
//
//   Layout X — "stride-5 packed" (the case under test).
//     N × 5 bytes in a flat device array; record i occupies bytes
//     [5i, 5i+5). Reads are unaligned whenever (5i) % 4 ≠ 0, so for
//     5-in-8 records on average the u32 portion straddles a 32-byte
//     sector boundary.
//
//   Layout Y — "stride-8 padded" (the aligned baseline).
//     N × 8 bytes; record i occupies bytes [8i, 8i+8). Every u64 read
//     is naturally aligned. 28 bits of padding per record (the cost
//     Candidate C's layout-3 would pay).
//
//   Layout Z — "stride-4 + stride-4 split-vector".
//     Two arrays of N × 4 bytes: `shape` (u16 / padded to u32 for
//     alignment) + `leaves` (u32). Every read is naturally aligned;
//     this mirrors `BitPackedArena`'s CPU-side split layout.
//
// Acceptance verdict (from §7 Exp 4 on-device subsection):
//   Layout X wall-time / Layout Y wall-time ≤ 1.5× → PASS (stride-5 is
//     on-device viable for Candidate C at K=21)
//   Ratio > 1.5× → FAIL (must reconsider Layout 3 / stride-8)
//
// ncu also reports the specific memory-transaction metric requested
// by §7 Exp 4: `smsp__inst_executed_op_global_ld` quantifies the
// straddling-boundary overhead per layout.
//
// Build:
//     cd /home/connorbaker/eml-temp/crates/gpu-search/tools/misalign_bench && \
//     nvcc -O3 -std=c++20 -arch=sm_89 misalign_bench.cu -o misalign_bench
//
// Wall-clock run (all layouts, median-of-40):
//     ./misalign_bench --layout all
//     ./misalign_bench --layout all --n 1048576 --iters 50
//
// ncu profile of each kernel (single-launch mode via --profile):
//     ncu --target-processes application-only \
//         --kernel-name-base function \
//         --kernel-name read_stride5_kernel \
//         --launch-skip 0 --launch-count 1 \
//         --set full -f -o /tmp/stride5.ncu-rep \
//         ./misalign_bench --profile --layout X
//
//     ncu --target-processes application-only \
//         --kernel-name-base function \
//         --kernel-name read_stride8_kernel \
//         --launch-skip 0 --launch-count 1 \
//         --set full -f -o /tmp/stride8.ncu-rep \
//         ./misalign_bench --profile --layout Y
//
//     ncu --target-processes application-only \
//         --kernel-name-base function \
//         --kernel-name read_split4_kernel \
//         --launch-skip 0 --launch-count 1 \
//         --set full -f -o /tmp/split4.ncu-rep \
//         ./misalign_bench --profile --layout Z
//
// Extract the specific memory-transaction metrics requested by §7 Exp 4
// (run as a single shell line — no line continuations inside --metrics):
//
//     ncu --import /tmp/stride5.ncu-rep --csv --page raw --metrics \
//       smsp__inst_executed_op_global_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_lg.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct
//
//     (repeat for /tmp/stride8.ncu-rep and /tmp/split4.ncu-rep)
//
// Interpret:
//   - smsp__inst_executed_op_global_ld.sum  = global-load instructions
//   - l1tex__data_pipe_lsu_wavefronts_mem_lg.sum = wavefronts (one per
//     warp × per load; repeated issues from replays show up here)
//   - l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum = 32 B sectors
//     actually hit (straddling doubles this)
//   - smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct
//     = % of the 32 B sector's bytes actually consumed; < 50% means
//     a sector was fetched and its second half wasted
//
// The first two divided by each other give the replay factor per
// instruction; the fourth directly quantifies the straddling waste.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <string>
#include <vector>

#define CK(x) do {                                                     \
    cudaError_t err = (x);                                             \
    if (err != cudaSuccess) {                                          \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                   \
                __FILE__, __LINE__, cudaGetErrorString(err));          \
        std::exit(1);                                                  \
    }                                                                  \
} while (0)

// -------- deterministic xorshift --------

static uint64_t xorshift64(uint64_t* s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

// -------- kernels --------

// Layout X: packed 5 B/record. CUDA hardware requires the pointer
// alignment to match the load type, so a direct `*reinterpret_cast<
// const uint32_t*>(data + off)` at a misaligned `off` faults with
// "misaligned address". Use byte-granular loads (`__ldg` on u8) and
// assemble the 5 bytes into the output — the PTX assembler will
// coalesce consecutive byte loads into sector-level LDG transactions,
// so the 32-B-sector straddling cost under test still fires. This
// actually mirrors the natural "pack-of-5 decode" a real Candidate C
// kernel would use (there's no native unaligned u32 load on sm_89
// anyway; the real impl would also be byte-by-byte or use vec loads).
// Accumulating into a distinct sink[tid] prevents DCE.
__global__ void read_stride5_kernel(
    const uint8_t* __restrict__ data,
    const uint32_t* __restrict__ idx,
    uint32_t n_probes,
    uint64_t* __restrict__ sink
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_probes) return;
    uint32_t i = idx[tid];
    uint32_t off = i * 5u;
    uint8_t b0 = __ldg(data + off);
    uint8_t b1 = __ldg(data + off + 1);
    uint8_t b2 = __ldg(data + off + 2);
    uint8_t b3 = __ldg(data + off + 3);
    uint8_t b4 = __ldg(data + off + 4);
    uint64_t v = (static_cast<uint64_t>(b4) << 32)
               | (static_cast<uint64_t>(b3) << 24)
               | (static_cast<uint64_t>(b2) << 16)
               | (static_cast<uint64_t>(b1) <<  8)
               | (static_cast<uint64_t>(b0)      );
    sink[tid] = v;
}

// Layout Y: aligned 8 B/record. Always a single sector per thread
// provided the warp's threads hit contiguous records (which our
// shuffled index buffer does not — the access pattern is random,
// so both kernels see the same "random access" L1 pressure; only
// the alignment differs). This gives us a clean baseline for the
// stride-5 penalty.
__global__ void read_stride8_kernel(
    const uint8_t* __restrict__ data,
    const uint32_t* __restrict__ idx,
    uint32_t n_probes,
    uint64_t* __restrict__ sink
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_probes) return;
    uint32_t i = idx[tid];
    uint64_t v = *reinterpret_cast<const uint64_t*>(data + i * 8u);
    sink[tid] = v;
}

// Layout Z: split 4 B shape + 4 B leaves. Two aligned loads from
// distinct buffers — mirrors `BitPackedArena`'s CPU split layout.
// Each individual load is aligned but we pay for two loads per
// probe; the "aligned dual-load" comparison is what tells us whether
// Candidate C's split-vector version is competitive with layout-3.
__global__ void read_split4_kernel(
    const uint32_t* __restrict__ shape,
    const uint32_t* __restrict__ leaves,
    const uint32_t* __restrict__ idx,
    uint32_t n_probes,
    uint64_t* __restrict__ sink
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_probes) return;
    uint32_t i = idx[tid];
    uint32_t s = shape[i];
    uint32_t l = leaves[i];
    uint64_t v = (static_cast<uint64_t>(l) << 32) | static_cast<uint64_t>(s);
    sink[tid] = v;
}

// -------- host helpers --------

// Fill a byte buffer with deterministic pseudo-random bytes.
static void fill_bytes(uint8_t* buf, size_t nbytes, uint64_t seed) {
    uint64_t s = seed | 1;
    size_t i = 0;
    while (i + 8 <= nbytes) {
        uint64_t w = xorshift64(&s);
        std::memcpy(buf + i, &w, 8);
        i += 8;
    }
    while (i < nbytes) {
        buf[i++] = static_cast<uint8_t>(xorshift64(&s) & 0xff);
    }
}

// Fisher-Yates shuffle of [0, n) using deterministic xorshift. Result
// is a permutation — every record index is probed exactly once per
// kernel launch, eliminating any cache-warmth advantage for any
// layout.
static void build_shuffled_indices(uint32_t* idx, uint32_t n, uint64_t seed) {
    for (uint32_t i = 0; i < n; i++) idx[i] = i;
    uint64_t s = seed | 1;
    for (uint32_t i = n - 1; i > 0; i--) {
        uint32_t j = static_cast<uint32_t>(xorshift64(&s) % (i + 1));
        uint32_t t = idx[i];
        idx[i] = idx[j];
        idx[j] = t;
    }
}

// Median of a double array (modifies input — sorts in place).
static double median(double* xs, int n) {
    std::sort(xs, xs + n);
    if (n % 2 == 1) return xs[n / 2];
    return 0.5 * (xs[n / 2 - 1] + xs[n / 2]);
}

// Struct: timings + bandwidth for one layout.
struct LayoutResult {
    const char* name;
    size_t bytes_per_record;
    size_t total_bytes;
    double median_ms;
    double ns_per_probe;
    double gbps_effective;
};

// -------- drivers --------

// Drive Layout X (stride-5 packed).
static LayoutResult bench_stride5(
    uint32_t n_probes, int iters, int warmup, bool profile_mode
) {
    size_t total_bytes = static_cast<size_t>(n_probes) * 5;

    // Allocate + fill host, copy to device.
    std::vector<uint8_t> host_data(total_bytes);
    fill_bytes(host_data.data(), total_bytes, 0xa11ce5u);

    std::vector<uint32_t> host_idx(n_probes);
    build_shuffled_indices(host_idx.data(), n_probes, 0xb0b1d05u);

    uint8_t*  d_data = nullptr;
    uint32_t* d_idx  = nullptr;
    uint64_t* d_sink = nullptr;
    CK(cudaMalloc(&d_data, total_bytes));
    CK(cudaMalloc(&d_idx,  n_probes * sizeof(uint32_t)));
    CK(cudaMalloc(&d_sink, n_probes * sizeof(uint64_t)));
    CK(cudaMemcpy(d_data, host_data.data(), total_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_idx,  host_idx.data(),
                  n_probes * sizeof(uint32_t), cudaMemcpyHostToDevice));

    dim3 block(256);
    dim3 grid((n_probes + 255) / 256);

    if (profile_mode) {
        // Single launch for ncu.
        CK(cudaDeviceSynchronize());
        read_stride5_kernel<<<grid, block>>>(d_data, d_idx, n_probes, d_sink);
        CK(cudaDeviceSynchronize());
        CK(cudaFree(d_data));
        CK(cudaFree(d_idx));
        CK(cudaFree(d_sink));
        LayoutResult r{};
        r.name = "X (stride-5 packed)";
        r.bytes_per_record = 5;
        r.total_bytes = total_bytes;
        r.median_ms = 0;
        r.ns_per_probe = 0;
        r.gbps_effective = 0;
        return r;
    }

    // Warm-up + timed iterations.
    for (int i = 0; i < warmup; i++) {
        read_stride5_kernel<<<grid, block>>>(d_data, d_idx, n_probes, d_sink);
    }
    CK(cudaDeviceSynchronize());

    std::vector<double> ts(iters);
    for (int i = 0; i < iters; i++) {
        auto s = std::chrono::high_resolution_clock::now();
        read_stride5_kernel<<<grid, block>>>(d_data, d_idx, n_probes, d_sink);
        CK(cudaDeviceSynchronize());
        auto e = std::chrono::high_resolution_clock::now();
        ts[i] = std::chrono::duration<double, std::milli>(e - s).count();
    }
    double med_ms = median(ts.data(), iters);

    CK(cudaFree(d_data));
    CK(cudaFree(d_idx));
    CK(cudaFree(d_sink));

    LayoutResult r{};
    r.name = "X (stride-5 packed)";
    r.bytes_per_record = 5;
    r.total_bytes = total_bytes;
    r.median_ms = med_ms;
    r.ns_per_probe = (med_ms * 1e6) / static_cast<double>(n_probes);
    r.gbps_effective = (static_cast<double>(total_bytes) / 1e9) / (med_ms / 1000.0);
    return r;
}

// Drive Layout Y (stride-8 aligned baseline).
static LayoutResult bench_stride8(
    uint32_t n_probes, int iters, int warmup, bool profile_mode
) {
    size_t total_bytes = static_cast<size_t>(n_probes) * 8;

    std::vector<uint8_t> host_data(total_bytes);
    fill_bytes(host_data.data(), total_bytes, 0xa11ce8u);

    std::vector<uint32_t> host_idx(n_probes);
    build_shuffled_indices(host_idx.data(), n_probes, 0xb0b1d08u);

    uint8_t*  d_data = nullptr;
    uint32_t* d_idx  = nullptr;
    uint64_t* d_sink = nullptr;
    CK(cudaMalloc(&d_data, total_bytes));
    CK(cudaMalloc(&d_idx,  n_probes * sizeof(uint32_t)));
    CK(cudaMalloc(&d_sink, n_probes * sizeof(uint64_t)));
    CK(cudaMemcpy(d_data, host_data.data(), total_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_idx,  host_idx.data(),
                  n_probes * sizeof(uint32_t), cudaMemcpyHostToDevice));

    dim3 block(256);
    dim3 grid((n_probes + 255) / 256);

    if (profile_mode) {
        CK(cudaDeviceSynchronize());
        read_stride8_kernel<<<grid, block>>>(d_data, d_idx, n_probes, d_sink);
        CK(cudaDeviceSynchronize());
        CK(cudaFree(d_data));
        CK(cudaFree(d_idx));
        CK(cudaFree(d_sink));
        LayoutResult r{};
        r.name = "Y (stride-8 aligned)";
        r.bytes_per_record = 8;
        r.total_bytes = total_bytes;
        r.median_ms = 0;
        r.ns_per_probe = 0;
        r.gbps_effective = 0;
        return r;
    }

    for (int i = 0; i < warmup; i++) {
        read_stride8_kernel<<<grid, block>>>(d_data, d_idx, n_probes, d_sink);
    }
    CK(cudaDeviceSynchronize());

    std::vector<double> ts(iters);
    for (int i = 0; i < iters; i++) {
        auto s = std::chrono::high_resolution_clock::now();
        read_stride8_kernel<<<grid, block>>>(d_data, d_idx, n_probes, d_sink);
        CK(cudaDeviceSynchronize());
        auto e = std::chrono::high_resolution_clock::now();
        ts[i] = std::chrono::duration<double, std::milli>(e - s).count();
    }
    double med_ms = median(ts.data(), iters);

    CK(cudaFree(d_data));
    CK(cudaFree(d_idx));
    CK(cudaFree(d_sink));

    LayoutResult r{};
    r.name = "Y (stride-8 aligned)";
    r.bytes_per_record = 8;
    r.total_bytes = total_bytes;
    r.median_ms = med_ms;
    r.ns_per_probe = (med_ms * 1e6) / static_cast<double>(n_probes);
    r.gbps_effective = (static_cast<double>(total_bytes) / 1e9) / (med_ms / 1000.0);
    return r;
}

// Drive Layout Z (stride-4 + stride-4 split-vector).
static LayoutResult bench_split4(
    uint32_t n_probes, int iters, int warmup, bool profile_mode
) {
    size_t shape_bytes  = static_cast<size_t>(n_probes) * 4;
    size_t leaves_bytes = static_cast<size_t>(n_probes) * 4;
    size_t total_bytes  = shape_bytes + leaves_bytes;

    std::vector<uint8_t> host_shape(shape_bytes);
    std::vector<uint8_t> host_leaves(leaves_bytes);
    fill_bytes(host_shape.data(),  shape_bytes,  0xa11ce4au);
    fill_bytes(host_leaves.data(), leaves_bytes, 0xa11ce4bu);

    std::vector<uint32_t> host_idx(n_probes);
    build_shuffled_indices(host_idx.data(), n_probes, 0xb0b1d44u);

    uint32_t* d_shape  = nullptr;
    uint32_t* d_leaves = nullptr;
    uint32_t* d_idx    = nullptr;
    uint64_t* d_sink   = nullptr;
    CK(cudaMalloc(&d_shape,  shape_bytes));
    CK(cudaMalloc(&d_leaves, leaves_bytes));
    CK(cudaMalloc(&d_idx,    n_probes * sizeof(uint32_t)));
    CK(cudaMalloc(&d_sink,   n_probes * sizeof(uint64_t)));
    CK(cudaMemcpy(d_shape,  host_shape.data(),  shape_bytes,  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_leaves, host_leaves.data(), leaves_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_idx,    host_idx.data(),
                  n_probes * sizeof(uint32_t), cudaMemcpyHostToDevice));

    dim3 block(256);
    dim3 grid((n_probes + 255) / 256);

    if (profile_mode) {
        CK(cudaDeviceSynchronize());
        read_split4_kernel<<<grid, block>>>(d_shape, d_leaves, d_idx, n_probes, d_sink);
        CK(cudaDeviceSynchronize());
        CK(cudaFree(d_shape));
        CK(cudaFree(d_leaves));
        CK(cudaFree(d_idx));
        CK(cudaFree(d_sink));
        LayoutResult r{};
        r.name = "Z (split 4+4 aligned)";
        r.bytes_per_record = 8;
        r.total_bytes = total_bytes;
        r.median_ms = 0;
        r.ns_per_probe = 0;
        r.gbps_effective = 0;
        return r;
    }

    for (int i = 0; i < warmup; i++) {
        read_split4_kernel<<<grid, block>>>(d_shape, d_leaves, d_idx, n_probes, d_sink);
    }
    CK(cudaDeviceSynchronize());

    std::vector<double> ts(iters);
    for (int i = 0; i < iters; i++) {
        auto s = std::chrono::high_resolution_clock::now();
        read_split4_kernel<<<grid, block>>>(d_shape, d_leaves, d_idx, n_probes, d_sink);
        CK(cudaDeviceSynchronize());
        auto e = std::chrono::high_resolution_clock::now();
        ts[i] = std::chrono::duration<double, std::milli>(e - s).count();
    }
    double med_ms = median(ts.data(), iters);

    CK(cudaFree(d_shape));
    CK(cudaFree(d_leaves));
    CK(cudaFree(d_idx));
    CK(cudaFree(d_sink));

    LayoutResult r{};
    r.name = "Z (split 4+4 aligned)";
    r.bytes_per_record = 8;
    r.total_bytes = total_bytes;
    r.median_ms = med_ms;
    r.ns_per_probe = (med_ms * 1e6) / static_cast<double>(n_probes);
    r.gbps_effective = (static_cast<double>(total_bytes) / 1e9) / (med_ms / 1000.0);
    return r;
}

// -------- CLI + main --------

static void usage(const char* prog) {
    fprintf(stderr,
        "usage: %s [--n N] [--layout X|Y|Z|all] [--iters K] [--profile]\n"
        "\n"
        "  --n N         number of records (default 1048576 = 2^20)\n"
        "  --layout L    which layout to bench: X, Y, Z, or all (default)\n"
        "  --iters K     timed iterations after warmup (default 50)\n"
        "  --profile     single-launch mode for ncu (skips warmup + stats)\n"
        "\n"
        "Acceptance criterion (witness_arena_streaming §7 Exp 4):\n"
        "  wall_X / wall_Y ≤ 1.5× → PASS\n"
        "  wall_X / wall_Y >  1.5× → FAIL (reconsider stride-8 layout 3)\n",
        prog);
}

int main(int argc, char** argv) {
    uint32_t n_probes = 1u << 20;   // 1,048,576
    int iters  = 50;
    int warmup = 10;
    std::string layout = "all";
    bool profile_mode = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--n" && i + 1 < argc) {
            n_probes = static_cast<uint32_t>(std::atoll(argv[++i]));
        } else if (a == "--layout" && i + 1 < argc) {
            layout = argv[++i];
        } else if (a == "--iters" && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (a == "--profile") {
            profile_mode = true;
        } else if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown arg: %s\n", argv[i]);
            usage(argv[0]);
            return 2;
        }
    }

    int device = 0;
    CK(cudaGetDevice(&device));
    cudaDeviceProp props;
    CK(cudaGetDeviceProperties(&props, device));

    fprintf(stdout,
        "== Stride-5 misalignment microbench "
        "(witness_arena_streaming §7 Exp 4) ==\n");
    fprintf(stdout, "device: %s (cc %d.%d)\n",
            props.name, props.major, props.minor);
    fprintf(stdout, "N = %u probes (%.2f MB stride-5, %.2f MB stride-8)\n",
            n_probes,
            (static_cast<double>(n_probes) * 5) / 1e6,
            (static_cast<double>(n_probes) * 8) / 1e6);
    if (profile_mode) {
        fprintf(stdout, "mode: PROFILE (single-launch, skip timing)\n");
    } else {
        fprintf(stdout, "mode: WALL-CLOCK (warmup=%d, iters=%d, median)\n",
                warmup, iters);
    }
    fprintf(stdout, "\n");

    bool do_x = (layout == "X" || layout == "x" || layout == "all");
    bool do_y = (layout == "Y" || layout == "y" || layout == "all");
    bool do_z = (layout == "Z" || layout == "z" || layout == "all");
    if (!do_x && !do_y && !do_z) {
        fprintf(stderr, "unknown layout '%s' (expected X, Y, Z, or all)\n",
                layout.c_str());
        return 2;
    }

    LayoutResult rx{}, ry{}, rz{};
    bool have_x = false, have_y = false, have_z = false;

    if (do_x) {
        rx = bench_stride5(n_probes, iters, warmup, profile_mode);
        have_x = true;
    }
    if (do_y) {
        ry = bench_stride8(n_probes, iters, warmup, profile_mode);
        have_y = true;
    }
    if (do_z) {
        rz = bench_split4(n_probes, iters, warmup, profile_mode);
        have_z = true;
    }

    if (profile_mode) {
        fprintf(stdout, "-- profile mode: single launch per layout done; use ncu "
                        "to extract metrics --\n");
        return 0;
    }

    // Report table.
    fprintf(stdout, "-- results --\n");
    fprintf(stdout, "%-28s %12s %12s %14s\n",
            "layout", "ms (med)", "ns/probe", "GB/s effective");
    auto report = [&](const LayoutResult& r) {
        fprintf(stdout, "%-28s %12.3f %12.3f %14.2f\n",
                r.name, r.median_ms, r.ns_per_probe, r.gbps_effective);
    };
    if (have_x) report(rx);
    if (have_y) report(ry);
    if (have_z) report(rz);

    // Verdict against the §7 Exp 4 on-device acceptance criterion.
    if (have_x && have_y) {
        double ratio = rx.median_ms / ry.median_ms;
        fprintf(stdout, "\nRatio Layout X / Layout Y: %.3fx\n", ratio);
        if (ratio <= 1.5) {
            fprintf(stdout, "Verdict: PASS (≤ 1.5× — Candidate C layout-2 "
                            "on-device viable)\n");
        } else {
            fprintf(stdout, "Verdict: FAIL (> 1.5× — reconsider layout 3 "
                            "(u64 per form, 28-bit padding))\n");
        }
    }
    if (have_x && have_z) {
        double ratio = rx.median_ms / rz.median_ms;
        fprintf(stdout, "Ratio Layout X / Layout Z: %.3fx "
                        "(stride-5 vs split-4+4 aligned dual-load)\n", ratio);
    }

    return 0;
}
