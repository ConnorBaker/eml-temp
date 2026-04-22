//! Measurement for `streaming_frontier.md` §6.D — NVMe write-read-merge
//! cycle throughput for the per-partition merge step.
//!
//! Simulates one partition's disk I/O at K=21 P=256: write a 625 MB
//! sorted-u128 file, read it in, merge with a 625 MB in-RAM sorted
//! stream, write the 1.25 GB output. Measures achieved sequential
//! read + merge + write throughput.
//!
//! Gated behind `#[ignore]` — run with:
//!     cargo test --release -p gpu-search --test bench_nvme_merge -- --ignored --nocapture

use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};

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
    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(16 * 1024 * 1024, file);
    let bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, buf.len() * 16) };
    let start = std::time::Instant::now();
    w.write_all(bytes)?;
    w.flush()?;
    // Force fsync to include durability cost in the measurement.
    w.get_ref().sync_all()?;
    Ok(start.elapsed())
}

fn read_u128_file(
    path: &std::path::Path,
    out: &mut Vec<u128>,
) -> std::io::Result<std::time::Duration> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len() as usize;
    assert!(len % 16 == 0);
    let n = len / 16;
    out.clear();
    out.resize(n, 0u128);
    let bytes: &mut [u8] =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 16) };
    let start = std::time::Instant::now();
    file.seek(SeekFrom::Start(0))?;
    let mut r = BufReader::with_capacity(16 * 1024 * 1024, file);
    r.read_exact(bytes)?;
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
    let old_path = tmpdir.join("old_partition.u128");
    let merged_path = tmpdir.join("merged_partition.u128");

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
