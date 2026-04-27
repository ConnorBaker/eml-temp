//! Measurement for `streaming_frontier.md` §6.D — NVMe write-read-merge
//! cycle throughput for the per-partition merge step.
//!
//! Simulates one partition's disk I/O at K=21 P=256: write a 625 MB
//! sorted-u128 file, read it in, merge with a 625 MB in-RAM sorted
//! stream, write the 1.25 GB output. Measures achieved sequential
//! read + merge + write throughput.
//!
//! **All file I/O uses `O_DIRECT`** so the throughput numbers are
//! cold-cache (bypassing both the kernel page cache and ZFS's ARC).
//! Running a warm-cache variant against this same benchmark is not
//! supported; re-running without the flag and with a hot cache would
//! just report ARC throughput, which is a different quantity from
//! "disk can sustain N GB/s end-to-end". The aligned-buffer
//! requirement (page-size alignment on both the memory address and
//! the transfer size) is satisfied by allocating a 4 KiB-aligned
//! scratch buffer via `std::alloc::alloc_zeroed` and sizing transfers
//! to a multiple of the page.
//!
//! Gated behind `#[ignore]` — run with:
//!     cargo test --release -p gpu-search --test bench_nvme_merge -- --ignored --nocapture

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::OpenOptionsExt;

use rayon::prelude::*;

/// Linux `O_DIRECT` value on the supported architectures (x86_64,
/// aarch64 — both 0o40000). Hardcoded to avoid a `libc` dependency
/// on the test crate; the project already builds Linux-only via
/// the `cuda` nix shell, so the cross-arch branch would be dead code.
const O_DIRECT: i32 = 0o40000;

/// Alignment required for `O_DIRECT` memory + transfer sizes. 4 KiB
/// works on every NVMe drive + ZFS configuration we run against; the
/// Linux kernel documentation lists 512 as the theoretical minimum
/// but modern NVMe uses 4 KiB sectors and ZFS volume blocks are also
/// 4 KiB-aligned.
const PAGE: usize = 4096;

/// Page-aligned owned byte buffer used as the source / destination for
/// `O_DIRECT` reads + writes. Manual `alloc` + `dealloc` because
/// `Vec<u8>` is only guaranteed `align_of::<u8>() == 1`.
struct AlignedBuf {
    ptr: *mut u8,
    layout: Layout,
    len: usize,
}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        assert!(
            len % PAGE == 0,
            "AlignedBuf size {len} must be page-multiple"
        );
        let layout = Layout::from_size_align(len, PAGE).expect("valid PAGE layout");
        // `alloc_zeroed` avoids UB when the buffer is read before a
        // full overwrite; the zero init is cheap (one memset call,
        // ~3 GB/s-ish, dwarfed by the disk traffic below).
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "AlignedBuf allocation failed");
        Self { ptr, layout, len }
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

#[inline(always)]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn fill_sorted_u128(buf: &mut [u128], seed: u64) {
    let mut s = seed | 1;
    for x in buf.iter_mut() {
        let hi = xorshift64(&mut s) as u128;
        let lo = xorshift64(&mut s) as u128;
        *x = (hi << 64) | lo;
    }
    // Use rayon if available — but this is bench-only; std sort is fine here.
    buf.sort_unstable();
}

fn write_u128_file(path: &std::path::Path, buf: &[u128]) -> std::io::Result<std::time::Duration> {
    let total_bytes = buf.len() * 16;
    assert!(
        total_bytes % PAGE == 0,
        "write size {total_bytes} must be page-multiple for O_DIRECT"
    );

    // Stage into a page-aligned buffer. u128 is 16-byte aligned, which
    // is not enough for O_DIRECT. Copying once here is the cost of
    // direct I/O + is analogous to the old BufWriter's internal copy.
    let mut aligned = AlignedBuf::new(total_bytes);
    let src: &[u8] = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, total_bytes) };
    aligned.as_mut_slice().copy_from_slice(src);

    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(O_DIRECT)
        .open(path)?;

    let start = std::time::Instant::now();
    file.write_all(aligned.as_slice())?;
    // Force fsync to include durability cost in the measurement. With
    // O_DIRECT most data reaches the drive before this returns, but
    // the filesystem metadata flush is still pending.
    file.sync_all()?;
    Ok(start.elapsed())
}

fn read_u128_file(
    path: &std::path::Path,
    out: &mut Vec<u128>,
) -> std::io::Result<std::time::Duration> {
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(O_DIRECT)
        .open(path)?;
    let len = file.metadata()?.len() as usize;
    assert!(len % 16 == 0);
    assert!(
        len % PAGE == 0,
        "read size {len} must be page-multiple for O_DIRECT"
    );
    let n = len / 16;
    out.clear();
    out.resize(n, 0u128);

    // Read into a page-aligned buffer, then copy into `out`. The copy
    // is the reader-side analog of the writer's stage-in.
    let mut aligned = AlignedBuf::new(len);

    let start = std::time::Instant::now();
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(aligned.as_mut_slice())?;
    let dst: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len) };
    dst.copy_from_slice(aligned.as_slice());
    Ok(start.elapsed())
}

/// Merge two sorted u128 streams into one. Measures pure merge wall.
fn merge_streams(a: &[u128], b: &[u128], out: &mut Vec<u128>) -> std::time::Duration {
    out.clear();
    out.reserve(a.len() + b.len());
    let start = std::time::Instant::now();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i] <= b[j] {
            out.push(a[i]);
            i += 1;
        } else {
            out.push(b[j]);
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    start.elapsed()
}

fn merge_streams_serial_owned(a: &[u128], b: &[u128]) -> (Vec<u128>, std::time::Duration) {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let elapsed = merge_streams(a, b, &mut out);
    (out, elapsed)
}

#[inline]
fn merge_partition(a: &[u128], b: &[u128], diag: usize) -> (usize, usize) {
    debug_assert!(diag <= a.len() + b.len());
    let mut low = diag.saturating_sub(b.len());
    let mut high = diag.min(a.len());
    while low <= high {
        let i = (low + high) / 2;
        let j = diag - i;
        if i > 0 && j < b.len() && a[i - 1] > b[j] {
            high = i - 1;
            continue;
        }
        if j > 0 && i < a.len() && b[j - 1] >= a[i] {
            low = i + 1;
            continue;
        }
        return (i, j);
    }
    unreachable!("merge_partition failed for diag={diag}");
}

fn merge_slices_into(a: &[u128], b: &[u128], out: &mut [u128]) {
    debug_assert_eq!(out.len(), a.len() + b.len());
    let (mut i, mut j, mut k) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] <= b[j] {
            out[k] = a[i];
            i += 1;
        } else {
            out[k] = b[j];
            j += 1;
        }
        k += 1;
    }
    if i < a.len() {
        out[k..].copy_from_slice(&a[i..]);
    } else if j < b.len() {
        out[k..].copy_from_slice(&b[j..]);
    }
}

fn merge_streams_parallel_owned(
    a: &[u128],
    b: &[u128],
    chunks: usize,
) -> (Vec<u128>, std::time::Duration) {
    let total = a.len() + b.len();
    let chunks = chunks.clamp(1, total.max(1));
    let mut out = vec![0u128; total];
    let chunk_bounds: Vec<(usize, usize, usize, usize, usize, usize)> = (0..chunks)
        .map(|idx| {
            let diag_start = idx * total / chunks;
            let diag_end = (idx + 1) * total / chunks;
            let (a_start, b_start) = merge_partition(a, b, diag_start);
            let (a_end, b_end) = merge_partition(a, b, diag_end);
            (diag_start, diag_end, a_start, a_end, b_start, b_end)
        })
        .collect();
    let out_addr = out.as_mut_ptr() as usize;
    let start = std::time::Instant::now();
    chunk_bounds.into_par_iter().for_each(
        |(diag_start, diag_end, a_start, a_end, b_start, b_end)| {
            let dst_len = diag_end - diag_start;
            let a_chunk = &a[a_start..a_end];
            let b_chunk = &b[b_start..b_end];
            debug_assert_eq!(dst_len, a_chunk.len() + b_chunk.len());
            // SAFETY: each chunk writes a disjoint output interval
            // `[diag_start, diag_end)`, so the mutable slices do not
            // alias across rayon workers.
            let dst = unsafe {
                std::slice::from_raw_parts_mut((out_addr as *mut u128).add(diag_start), dst_len)
            };
            merge_slices_into(a_chunk, b_chunk, dst);
        },
    );
    (out, start.elapsed())
}

fn gbs(bytes: usize, elapsed: std::time::Duration) -> f64 {
    (bytes as f64 / 1e9) / elapsed.as_secs_f64()
}

#[test]
#[ignore = "writes ~2 GB to /tmp and reads it back; run via --ignored"]
fn nvme_merge_throughput() {
    const BYTES_PER_STREAM: usize = 625 * 1024 * 1024;
    let n = BYTES_PER_STREAM / 16;

    // Separate tmp dir so we don't stomp anything.
    let tmpdir = std::env::temp_dir().join("eml_nvme_bench");
    std::fs::create_dir_all(&tmpdir).unwrap();

    eprintln!("\n== NVMe write-read-merge cycle (streaming §6.D) ==");
    eprintln!(
        "tmpdir: {}   bytes/stream: {} MB",
        tmpdir.display(),
        BYTES_PER_STREAM / (1024 * 1024)
    );

    // Preallocate + sort two streams.
    let mut a: Vec<u128> = vec![0u128; n];
    let mut b: Vec<u128> = vec![0u128; n];
    fill_sorted_u128(&mut a, 0xE100_2026_1111_1111);
    fill_sorted_u128(&mut b, 0xE100_2026_2222_2222);

    // Run the bench 3 times; median each phase.
    let runs = 3;
    let mut write_times = Vec::new();
    let mut read_times = Vec::new();
    let mut merge_times = Vec::new();
    let mut merge_write_times = Vec::new();

    for i in 0..runs {
        // Drop filesystem cache between runs if we can.
        // (On Linux without root, we can't — but we can force re-read via a fresh file.)
        let old_path_i = tmpdir.join(format!("old_{}.u128", i));
        let merged_path_i = tmpdir.join(format!("merged_{}.u128", i));

        // Phase 1: write the "old partition".
        let t_write = write_u128_file(&old_path_i, &a).unwrap();
        write_times.push(t_write);

        // Phase 2: read it back (cold cache — fresh file path, plus fsync above).
        // On first run the page cache is empty; on later runs the file is
        // newly written so it's in page cache. We measure both.
        let mut a_readback: Vec<u128> = Vec::new();
        let t_read = read_u128_file(&old_path_i, &mut a_readback).unwrap();
        read_times.push(t_read);
        assert_eq!(a_readback.len(), a.len());

        // Phase 3: merge with in-RAM b.
        let mut merged: Vec<u128> = Vec::new();
        let t_merge = merge_streams(&a_readback, &b, &mut merged);
        merge_times.push(t_merge);

        // Phase 4: write merged output.
        let t_mwrite = write_u128_file(&merged_path_i, &merged).unwrap();
        merge_write_times.push(t_mwrite);

        eprintln!(
            "run {i}: write {:5.2} GB/s ({:5.3} s) | read {:5.2} GB/s ({:5.3} s) | \
             merge {:5.2} GB/s ({:5.3} s) | merge-write {:5.2} GB/s ({:5.3} s)",
            gbs(BYTES_PER_STREAM, t_write),
            t_write.as_secs_f64(),
            gbs(BYTES_PER_STREAM, t_read),
            t_read.as_secs_f64(),
            gbs(2 * BYTES_PER_STREAM, t_merge),
            t_merge.as_secs_f64(),
            gbs(2 * BYTES_PER_STREAM, t_mwrite),
            t_mwrite.as_secs_f64(),
        );

        // Clean up between runs (avoid disk fill).
        let _ = std::fs::remove_file(&old_path_i);
        let _ = std::fs::remove_file(&merged_path_i);
    }

    write_times.sort();
    read_times.sort();
    merge_times.sort();
    merge_write_times.sort();
    let mw = write_times[runs / 2];
    let mr = read_times[runs / 2];
    let mm = merge_times[runs / 2];
    let mmw = merge_write_times[runs / 2];

    eprintln!(
        "\nMEDIAN: write {:5.2} GB/s | read {:5.2} GB/s | merge {:5.2} GB/s | merge-write {:5.2} GB/s",
        gbs(BYTES_PER_STREAM, mw),
        gbs(BYTES_PER_STREAM, mr),
        gbs(2 * BYTES_PER_STREAM, mm),
        gbs(2 * BYTES_PER_STREAM, mmw),
    );

    let full_cycle = mw + mr + mm + mmw;
    let full_bytes = BYTES_PER_STREAM * 2 /* write 625+1250 */ + BYTES_PER_STREAM /* read */;
    eprintln!(
        "FULL CYCLE (write old + read + merge + write merged): {:5.2} GB moved in {:5.3} s → {:5.2} GB/s end-to-end",
        full_bytes as f64 / 1e9,
        full_cycle.as_secs_f64(),
        gbs(full_bytes, full_cycle),
    );
    eprintln!("(Acceptance: end-to-end ≥ 3 GB/s on single drive; RAID0 expected 12+ GB/s)");

    // Clean up tmpdir.
    let _ = std::fs::remove_dir_all(&tmpdir);
}

#[test]
#[ignore = "CPU-side rayon merge microbench; run via --ignored"]
fn rayon_parallel_merge_throughput() {
    const BYTES_PER_STREAM: usize = 625 * 1024 * 1024;
    let n = BYTES_PER_STREAM / 16;
    let rayon_threads = rayon::current_num_threads();
    let merge_chunks = rayon_threads.max(1) * 4;

    let mut a: Vec<u128> = vec![0u128; n];
    let mut b: Vec<u128> = vec![0u128; n];
    fill_sorted_u128(&mut a, 0xE100_2026_3333_3333);
    fill_sorted_u128(&mut b, 0xE100_2026_4444_4444);

    eprintln!("\n== Rayon merge microbench (streaming §6.D.1) ==");
    eprintln!(
        "streams: {} MB + {} MB   rayon threads: {}   chunks: {}",
        BYTES_PER_STREAM / (1024 * 1024),
        BYTES_PER_STREAM / (1024 * 1024),
        rayon_threads,
        merge_chunks
    );

    let (reference, warmup_parallel) = merge_streams_parallel_owned(&a, &b, merge_chunks);
    let (warmup_serial, _) = merge_streams_serial_owned(&a, &b);
    assert_eq!(
        reference, warmup_serial,
        "parallel merge must match serial merge on the benchmark corpus"
    );
    eprintln!(
        "warmup parallel: {:5.2} GB/s ({:5.3} s)",
        gbs(2 * BYTES_PER_STREAM, warmup_parallel),
        warmup_parallel.as_secs_f64()
    );

    let runs = 5;
    let mut serial_times = Vec::with_capacity(runs);
    let mut parallel_times = Vec::with_capacity(runs);
    for i in 0..runs {
        let (serial_out, t_serial) = merge_streams_serial_owned(&a, &b);
        let (parallel_out, t_parallel) = merge_streams_parallel_owned(&a, &b, merge_chunks);
        assert_eq!(
            parallel_out, serial_out,
            "run {i}: serial/parallel outputs diverged"
        );
        serial_times.push(t_serial);
        parallel_times.push(t_parallel);
        eprintln!(
            "run {i}: serial {:5.2} GB/s ({:5.3} s) | parallel {:5.2} GB/s ({:5.3} s)",
            gbs(2 * BYTES_PER_STREAM, t_serial),
            t_serial.as_secs_f64(),
            gbs(2 * BYTES_PER_STREAM, t_parallel),
            t_parallel.as_secs_f64(),
        );
    }

    serial_times.sort();
    parallel_times.sort();
    let serial_med = serial_times[runs / 2];
    let parallel_med = parallel_times[runs / 2];
    let speedup = serial_med.as_secs_f64() / parallel_med.as_secs_f64();

    eprintln!(
        "\nMEDIAN: serial {:5.2} GB/s | parallel {:5.2} GB/s | speedup {:4.2}x",
        gbs(2 * BYTES_PER_STREAM, serial_med),
        gbs(2 * BYTES_PER_STREAM, parallel_med),
        speedup,
    );
}
