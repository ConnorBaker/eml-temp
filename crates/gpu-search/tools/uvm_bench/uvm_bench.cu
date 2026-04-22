// uvm_bench.cu — measurement for streaming_frontier.md §6.A.
//
// Allocates a 16 GB u64 buffer three ways — managed (cudaMallocManaged),
// pinned-host (cudaMallocHost) + device staging, and regular malloc —
// and measures:
//
//   (a) kernel-coalesced sequential write bandwidth to each allocation
//   (b) host random binary-search throughput over each allocation
//       (10⁶ probes into a sorted u64 sequence)
//   (c) page-fault round-trip: kernel writes every 4 KiB page, then host
//       reads the same pages and measures per-access latency
//
// Acceptance criteria from streaming §6.A:
//   - Sequential write UVM : pinned within 1.3× → matches Polars baseline
//   - Random probe UVM : pinned within 1.5× → Candidate D viable for all_fps
//   - Random probe UVM > 10× pinned → Candidate D NOT viable for all_fps
//   - Page-fault round-trip ≤ 10 µs → conservative assumption holds
//   - Page-fault round-trip > 15 µs → rework UVM cost model
//
// Build & run (requires CUDA toolkit + nvcc):
//     nvcc -O3 -std=c++20 -arch=sm_89 uvm_bench.cu -o uvm_bench
//     ./uvm_bench
// Or override size: ./uvm_bench 4   (for 4 GB instead of 16 GB)

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <vector>

#define CK(x) do {                                                     \
    cudaError_t err = (x);                                             \
    if (err != cudaSuccess) {                                          \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                   \
                __FILE__, __LINE__, cudaGetErrorString(err));          \
        std::exit(1);                                                  \
    }                                                                  \
} while (0)

// Kernel: each thread writes to one or more positions.
// Coalesced: thread i writes buf[stride*n + i] for each stride.
__global__ void seq_write_kernel(uint64_t* buf, uint64_t n, uint64_t seed) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < n; i += stride) {
        // Write a deterministic value — avoid DCE. xor-shuffle seed with i.
        uint64_t x = seed ^ i;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        buf[i] = x;
    }
}

// Kernel: write one u64 to the first element of each 4 KiB page.
// Used to force pages to be touched by the device (triggers UVM migration
// where applicable).
__global__ void touch_pages_kernel(uint64_t* buf, uint64_t n_pages, uint64_t stride_u64) {
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t grid = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t p = tid; p < n_pages; p += grid) {
        buf[p * stride_u64] = p;
    }
}

static uint64_t xorshift64(uint64_t* s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

// Sort a u64 buffer in place using std::sort on host. Standard library,
// no fancy parallel sort — this is just for the baseline comparison.
static void host_sort_u64(uint64_t* buf, uint64_t n) {
    std::sort(buf, buf + n);
}

// Binary search for n_probes random keys in a sorted u64 buffer.
// Accumulates result to prevent DCE and measures wall-clock.
static double cpu_binary_search_wall(
    const uint64_t* buf, uint64_t n, uint64_t n_probes, uint64_t seed
) {
    auto start = std::chrono::high_resolution_clock::now();
    uint64_t rng = seed;
    uint64_t accumulator = 0;
    for (uint64_t p = 0; p < n_probes; p++) {
        uint64_t key = xorshift64(&rng);
        // std::lower_bound on the sorted array.
        const uint64_t* lb = std::lower_bound(buf, buf + n, key);
        // Accumulate the address to prevent DCE (the compiler shouldn't
        // be able to see through this).
        accumulator ^= static_cast<uint64_t>(lb - buf);
    }
    auto end = std::chrono::high_resolution_clock::now();
    // Sink accumulator so it isn't optimized out.
    if (accumulator == 0xdeadbeef00000000ULL) {
        fprintf(stderr, "impossible\n");
    }
    return std::chrono::duration<double>(end - start).count();
}

// Measure per-access host latency for touching the first element of each page,
// AFTER the device touched the same pages. On a UMA/migration-enabled system
// this forces page-faults back to host; on a non-migration system (x86 hosts
// with PCIe) managed memory stays on host and this should be fast.
static double cpu_page_touch_wall_us_per_page(
    uint64_t* buf, uint64_t n_pages, uint64_t stride_u64
) {
    auto start = std::chrono::high_resolution_clock::now();
    volatile uint64_t sink = 0;
    for (uint64_t p = 0; p < n_pages; p++) {
        sink ^= buf[p * stride_u64];
    }
    auto end = std::chrono::high_resolution_clock::now();
    (void)sink;
    double total_s = std::chrono::duration<double>(end - start).count();
    return (total_s * 1e6) / static_cast<double>(n_pages);
}

int main(int argc, char** argv) {
    // Default 16 GB; override via first arg in GB.
    double gb = 16.0;
    if (argc > 1) {
        gb = std::atof(argv[1]);
    }
    size_t bytes = static_cast<size_t>(gb * 1024.0 * 1024.0 * 1024.0);
    // Round down to u64 count.
    uint64_t n_u64 = bytes / sizeof(uint64_t);
    bytes = n_u64 * sizeof(uint64_t);

    int device;
    CK(cudaGetDevice(&device));
    cudaDeviceProp props;
    CK(cudaGetDeviceProperties(&props, device));
    int concurrent_managed = 0;
    int managed_mem = 0;
    int pageable_access = 0;
    CK(cudaDeviceGetAttribute(&managed_mem, cudaDevAttrManagedMemory, device));
    CK(cudaDeviceGetAttribute(&concurrent_managed,
        cudaDevAttrConcurrentManagedAccess, device));
    CK(cudaDeviceGetAttribute(&pageable_access,
        cudaDevAttrPageableMemoryAccess, device));

    fprintf(stdout, "== UVM random-probe bench (streaming §6.A) ==\n");
    fprintf(stdout, "device: %s (cc %d.%d)\n", props.name, props.major, props.minor);
    fprintf(stdout, "   managedMemory = %d\n", managed_mem);
    fprintf(stdout, "   concurrentManagedAccess = %d\n", concurrent_managed);
    fprintf(stdout, "   pageableMemoryAccess = %d\n", pageable_access);
    fprintf(stdout, "buffer: %.2f GB (%llu u64 entries)\n",
            bytes / 1e9, (unsigned long long)n_u64);

    // -------- allocate three buffers --------
    uint64_t* managed = nullptr;
    uint64_t* pinned_host = nullptr;
    uint64_t* device_buf = nullptr;
    uint64_t* pageable = nullptr;

    fprintf(stdout, "\n-- allocations --\n");
    auto ta = std::chrono::high_resolution_clock::now();
    CK(cudaMallocManaged(reinterpret_cast<void**>(&managed), bytes));
    auto tb = std::chrono::high_resolution_clock::now();
    fprintf(stdout, "  cudaMallocManaged:  %.3f s\n",
            std::chrono::duration<double>(tb - ta).count());

    ta = std::chrono::high_resolution_clock::now();
    CK(cudaMallocHost(reinterpret_cast<void**>(&pinned_host), bytes));
    tb = std::chrono::high_resolution_clock::now();
    fprintf(stdout, "  cudaMallocHost:     %.3f s\n",
            std::chrono::duration<double>(tb - ta).count());

    ta = std::chrono::high_resolution_clock::now();
    cudaError_t dev_err = cudaMalloc(reinterpret_cast<void**>(&device_buf), bytes);
    tb = std::chrono::high_resolution_clock::now();
    bool have_device_buf = (dev_err == cudaSuccess);
    if (have_device_buf) {
        fprintf(stdout, "  cudaMalloc (device): %.3f s\n",
                std::chrono::duration<double>(tb - ta).count());
    } else {
        fprintf(stdout, "  cudaMalloc (device): FAILED (%s) — skipping device-buf path\n",
                cudaGetErrorString(dev_err));
        device_buf = nullptr;
    }

    pageable = static_cast<uint64_t*>(std::malloc(bytes));
    if (!pageable) {
        fprintf(stderr, "malloc of %.2f GB failed\n", bytes / 1e9);
        std::exit(1);
    }

    // -------- warm-touch managed from host --------
    fprintf(stdout, "\n-- warm-touch managed from host --\n");
    ta = std::chrono::high_resolution_clock::now();
    // Write every 4 KiB page to fault it in on host.
    const uint64_t page_bytes = 4096;
    const uint64_t stride_u64 = page_bytes / sizeof(uint64_t);
    const uint64_t n_pages = n_u64 / stride_u64;
    for (uint64_t p = 0; p < n_pages; p++) {
        managed[p * stride_u64] = p;
    }
    tb = std::chrono::high_resolution_clock::now();
    fprintf(stdout, "  touched %llu pages in %.3f s\n",
            (unsigned long long)n_pages,
            std::chrono::duration<double>(tb - ta).count());

    // -------- (a) kernel coalesced sequential write --------
    fprintf(stdout, "\n-- (a) kernel coalesced sequential write --\n");

    dim3 block(256);
    dim3 grid(1024);

    auto bench_kernel_write = [&](const char* label, uint64_t* buf) {
        // 3 runs; report median.
        double ts[3];
        for (int r = 0; r < 3; r++) {
            CK(cudaDeviceSynchronize());
            auto s = std::chrono::high_resolution_clock::now();
            seq_write_kernel<<<grid, block>>>(buf, n_u64, 0x1234567ULL + r);
            CK(cudaDeviceSynchronize());
            auto e = std::chrono::high_resolution_clock::now();
            ts[r] = std::chrono::duration<double>(e - s).count();
        }
        std::sort(ts, ts + 3);
        double wall = ts[1];
        double gbps = bytes / 1e9 / wall;
        fprintf(stdout, "  %-18s wall %.3f s, bandwidth %.2f GB/s\n",
                label, wall, gbps);
        return gbps;
    };

    double bw_managed = bench_kernel_write("managed", managed);
    double bw_device = 0.0;
    if (have_device_buf) {
        bw_device = bench_kernel_write("device", device_buf);
    }
    // For the "pinned + memcpy_stod" baseline we need a device buffer to
    // write into. If we have one, use it; otherwise we skip.
    double bw_pinned_memcpy = 0.0;
    if (have_device_buf) {
        // Kernel writes to device_buf; then memcpy_dtoh to pinned_host.
        CK(cudaDeviceSynchronize());
        double ts[3];
        for (int r = 0; r < 3; r++) {
            auto s = std::chrono::high_resolution_clock::now();
            seq_write_kernel<<<grid, block>>>(device_buf, n_u64, 0x12345678ULL + r);
            CK(cudaMemcpyAsync(pinned_host, device_buf, bytes,
                               cudaMemcpyDeviceToHost, 0));
            CK(cudaDeviceSynchronize());
            auto e = std::chrono::high_resolution_clock::now();
            ts[r] = std::chrono::duration<double>(e - s).count();
        }
        std::sort(ts, ts + 3);
        double wall = ts[1];
        bw_pinned_memcpy = bytes / 1e9 / wall;
        fprintf(stdout, "  %-18s wall %.3f s, bandwidth %.2f GB/s\n",
                "pinned+memcpy", wall, bw_pinned_memcpy);
    }

    fprintf(stdout, "  ratios: managed / device = %.2fx",
            have_device_buf ? bw_managed / bw_device : 0.0);
    if (have_device_buf) {
        fprintf(stdout, " | managed / (pinned+memcpy) = %.2fx",
                bw_managed / bw_pinned_memcpy);
    }
    fprintf(stdout, "\n");

    // -------- prepare sorted buffers for binary search --------
    fprintf(stdout, "\n-- preparing sorted buffers for binary-search bench --\n");
    // Fill each with pseudo-random u64 then sort.
    auto fill_and_sort = [&](uint64_t* buf, uint64_t seed) {
        uint64_t s = seed | 1;
        for (uint64_t i = 0; i < n_u64; i++) {
            buf[i] = xorshift64(&s);
        }
        host_sort_u64(buf, n_u64);
    };
    ta = std::chrono::high_resolution_clock::now();
    fill_and_sort(managed, 0xd00dcafe00000001ULL);
    tb = std::chrono::high_resolution_clock::now();
    fprintf(stdout, "  filled+sorted managed:     %.2f s\n",
            std::chrono::duration<double>(tb - ta).count());

    ta = std::chrono::high_resolution_clock::now();
    fill_and_sort(pinned_host, 0xd00dcafe00000002ULL);
    tb = std::chrono::high_resolution_clock::now();
    fprintf(stdout, "  filled+sorted pinned_host: %.2f s\n",
            std::chrono::duration<double>(tb - ta).count());

    ta = std::chrono::high_resolution_clock::now();
    fill_and_sort(pageable, 0xd00dcafe00000003ULL);
    tb = std::chrono::high_resolution_clock::now();
    fprintf(stdout, "  filled+sorted pageable:    %.2f s\n",
            std::chrono::duration<double>(tb - ta).count());

    // -------- (b) host random binary search --------
    fprintf(stdout, "\n-- (b) host random binary search (10^6 probes) --\n");
    const uint64_t n_probes = 1000000;

    auto bench_binsearch = [&](const char* label, const uint64_t* buf) {
        // 3 runs; report median.
        double ts[3];
        for (int r = 0; r < 3; r++) {
            ts[r] = cpu_binary_search_wall(buf, n_u64, n_probes,
                                           0xf00dface00000000ULL + r);
        }
        std::sort(ts, ts + 3);
        double wall = ts[1];
        double ns_per_probe = (wall * 1e9) / n_probes;
        fprintf(stdout, "  %-18s wall %.3f s, %.0f ns/probe\n",
                label, wall, ns_per_probe);
        return ns_per_probe;
    };

    double ns_managed = bench_binsearch("managed",     managed);
    double ns_pinned  = bench_binsearch("pinned_host", pinned_host);
    double ns_pageable = bench_binsearch("pageable",   pageable);

    fprintf(stdout, "  ratios: managed / pinned = %.2fx | managed / pageable = %.2fx\n",
            ns_managed / ns_pinned, ns_managed / ns_pageable);

    // -------- (c) page-fault round-trip --------
    fprintf(stdout, "\n-- (c) page-fault round-trip (device-touch → host-read) --\n");
    // Have GPU write every page.
    touch_pages_kernel<<<grid, block>>>(managed, n_pages, stride_u64);
    CK(cudaDeviceSynchronize());

    // Host reads every page; measure per-page latency.
    double us_per_page_post_gpu = cpu_page_touch_wall_us_per_page(
        managed, n_pages, stride_u64);

    // Baseline: host reads pageable after first host write (warm).
    double us_per_page_pageable = cpu_page_touch_wall_us_per_page(
        pageable, n_pages, stride_u64);

    fprintf(stdout, "  managed pages (post GPU touch): %.3f µs/page\n", us_per_page_post_gpu);
    fprintf(stdout, "  pageable pages (baseline host): %.3f µs/page\n", us_per_page_pageable);
    double excess_us = us_per_page_post_gpu - us_per_page_pageable;
    fprintf(stdout, "  excess (migration-like overhead): %.3f µs/page\n", excess_us);

    // -------- verdict against acceptance criteria --------
    fprintf(stdout, "\n== Verdict (streaming §6.A acceptance criteria) ==\n");
    // (a) sequential write
    if (have_device_buf && bw_pinned_memcpy > 0.0) {
        double ratio_a = bw_managed / bw_pinned_memcpy;
        fprintf(stdout, "  (a) sequential write UVM/pinned: %.2fx — ", ratio_a);
        if (ratio_a >= 1.0 / 1.3) {
            fprintf(stdout, "WITHIN 1.3x (PASS, matches Polars)\n");
        } else {
            fprintf(stdout, "worse than 1.3x\n");
        }
    }
    // (b) random probe
    double ratio_b = ns_managed / ns_pinned;
    fprintf(stdout, "  (b) random probe UVM/pinned: %.2fx — ", ratio_b);
    if (ratio_b <= 1.5) {
        fprintf(stdout, "VIABLE for all_fps (≤ 1.5x)\n");
    } else if (ratio_b <= 10.0) {
        fprintf(stdout, "MARGINAL (1.5-10x)\n");
    } else {
        fprintf(stdout, "NOT VIABLE for all_fps (> 10x)\n");
    }
    // (c) page-fault
    fprintf(stdout, "  (c) page-fault excess: %.3f µs/page — ", excess_us);
    if (us_per_page_post_gpu <= 10.0) {
        fprintf(stdout, "≤ 10 µs (assumption holds)\n");
    } else if (us_per_page_post_gpu <= 15.0) {
        fprintf(stdout, "10-15 µs (borderline)\n");
    } else {
        fprintf(stdout, "> 15 µs (rework UVM cost model)\n");
    }

    // -------- cleanup --------
    CK(cudaFree(managed));
    CK(cudaFreeHost(pinned_host));
    if (have_device_buf) {
        CK(cudaFree(device_buf));
    }
    std::free(pageable);
    return 0;
}
