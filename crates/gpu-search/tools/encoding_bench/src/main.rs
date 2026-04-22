//! encoding-bench — witness_arena_streaming §7 Experiment 4 microbench.
//!
//! Compares three random-access latency representations for the K=17
//! witness arena: the production `Vec<u8>` flat baseline, the bit-packed
//! `shape_rank + leaves` representation (Candidate C layout 2), and the
//! lazy recursive `(decomp_idx, pair_idx)` representation.
//!
//! Usage:
//!
//! ```text
//! encoding-bench <mode> [--dump-dir PATH] [--probes N]
//! ```
//!
//! where `<mode>` is one of:
//!
//! - `vec` — baseline only.
//! - `bitpacked` — bit-packed representation only.
//! - `lazy` — lazy recursive representation only.
//! - `all` — runs all three and prints the Exp 4 table, with the
//!   `bit-packed / baseline` and `lazy / baseline` ratios plus the
//!   PASS/FAIL verdicts (≤ 2× for bit-packed, ≤ 10× for lazy).

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};

use encoding_bench::bench::{
    PROBES, decode_breakdown, gen_indices, run_bitpacked, run_lazy, run_vec,
};
use encoding_bench::bitpacked::BitPackedArena;
use encoding_bench::dump_reader::load as load_dump;
use encoding_bench::lazy::LazyArena;
use encoding_bench::shape;
use encoding_bench::vec_baseline::VecBaseline;

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum Mode {
    Vec,
    Bitpacked,
    Lazy,
    All,
}

#[derive(Parser, Debug)]
#[command(
    name = "encoding-bench",
    about = "Witness-encoding random-access microbench (witness_arena §7 Exp 4)"
)]
struct Args {
    /// Which representation(s) to run.
    #[arg(value_enum)]
    mode: Mode,

    /// Dump directory (written by `cargo test --release -p gpu-search
    /// --test dump_k17_frontier -- --ignored`).
    #[arg(long, default_value = "/tmp/eml_k17_dump")]
    dump_dir: PathBuf,

    /// Number of random-access probes (default: 1 000 000).
    #[arg(long, default_value_t = PROBES)]
    probes: usize,

    /// Sample size for the bit-packed per-decode breakdown
    /// (default: 10 000 probes; fewer than `--probes` because per-probe
    /// `Instant::now()` bracketing adds timer noise).
    #[arg(long, default_value_t = 10_000)]
    breakdown_probes: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();

    // Round `probes` up to a multiple of the batch size used inside
    // the bench (1024); the harness expects exactly that.
    let probes = round_up(args.probes, 1024);
    if probes != args.probes {
        eprintln!(
            "encoding-bench: rounded --probes from {} up to {} (multiple of 1024)",
            args.probes, probes
        );
    }

    eprintln!(
        "encoding-bench: loading dump from {}",
        args.dump_dir.display()
    );
    let load_start = Instant::now();
    let bundle = load_dump(&args.dump_dir).with_context(|| format!("load {:?}", args.dump_dir))?;
    let load_ms = load_start.elapsed().as_millis();
    let k17 = bundle.k17();
    eprintln!(
        "encoding-bench: loaded K=17 arena in {load_ms} ms — {} forms × {} B = {:.2} GB",
        k17.num_forms,
        k17.stride,
        k17.arena.len() as f64 / 1e9
    );

    let indices = gen_indices(probes, k17.num_forms);

    match args.mode {
        Mode::Vec => {
            let baseline = VecBaseline::new(&k17.arena);
            let (pct, total) = run_vec(&baseline, &indices);
            print_line(
                "Vec baseline",
                pct.p50_ns,
                pct.p99_ns,
                pct.mean_ns,
                total,
                probes,
            );
        }
        Mode::Bitpacked => {
            eprintln!("encoding-bench: encoding K=17 arena into bit-packed layout…");
            let build_start = Instant::now();
            let packed = BitPackedArena::from_flat(&k17.arena);
            eprintln!(
                "encoding-bench: bit-pack build {:.2} s, {:.2} B/form ({:.2}× smaller)",
                build_start.elapsed().as_secs_f64(),
                packed.bytes_per_form(),
                shape::K17 as f64 / packed.bytes_per_form()
            );
            let (pct, total) = run_bitpacked(&packed, &indices);
            print_line(
                "Bit-packed",
                pct.p50_ns,
                pct.p99_ns,
                pct.mean_ns,
                total,
                probes,
            );
            let (u, e, i) = decode_breakdown(&packed, &indices, args.breakdown_probes);
            println!(
                "  decode breakdown:    unranking={u:.0}ns  bit_extract={e:.0}ns  interleave={i:.0}ns"
            );
        }
        Mode::Lazy => {
            eprintln!("encoding-bench: building lazy (decomp_idx, pair_idx) table…");
            let build_start = Instant::now();
            let lazy_arena = LazyArena::build(&bundle);
            eprintln!(
                "encoding-bench: lazy build {:.2} s, {:.2} B/form ({:.2}× smaller)",
                build_start.elapsed().as_secs_f64(),
                lazy_arena.bytes_per_form(),
                shape::K17 as f64 / lazy_arena.bytes_per_form()
            );
            let (pct, total, max_depth) = run_lazy(&bundle, &lazy_arena, &indices);
            print_line(
                "Lazy recursive",
                pct.p50_ns,
                pct.p99_ns,
                pct.mean_ns,
                total,
                probes,
            );
            println!("  max_recursion_depth = {max_depth}");
        }
        Mode::All => {
            let baseline = VecBaseline::new(&k17.arena);
            let (pct_vec, total_vec) = run_vec(&baseline, &indices);

            eprintln!("encoding-bench: encoding K=17 arena into bit-packed layout…");
            let packed_build = Instant::now();
            let packed = BitPackedArena::from_flat(&k17.arena);
            let packed_build_s = packed_build.elapsed().as_secs_f64();

            eprintln!("encoding-bench: building lazy (decomp_idx, pair_idx) table…");
            let lazy_build = Instant::now();
            let lazy_arena = LazyArena::build(&bundle);
            let lazy_build_s = lazy_build.elapsed().as_secs_f64();

            let (pct_bp, total_bp) = run_bitpacked(&packed, &indices);
            let (pct_lz, total_lz, max_depth) = run_lazy(&bundle, &lazy_arena, &indices);

            println!("\n== Exp 4 — random-access latency (10^6 probes, K=17 mul arena) ==");
            print_line(
                "Vec baseline",
                pct_vec.p50_ns,
                pct_vec.p99_ns,
                pct_vec.mean_ns,
                total_vec,
                probes,
            );
            print_line(
                "Bit-packed",
                pct_bp.p50_ns,
                pct_bp.p99_ns,
                pct_bp.mean_ns,
                total_bp,
                probes,
            );
            let (u, e, i) = decode_breakdown(&packed, &indices, args.breakdown_probes);
            println!(
                "  decode breakdown:    unranking={u:.0}ns  bit_extract={e:.0}ns  interleave={i:.0}ns"
            );
            print_line(
                "Lazy recursive",
                pct_lz.p50_ns,
                pct_lz.p99_ns,
                pct_lz.mean_ns,
                total_lz,
                probes,
            );
            println!("  max_recursion_depth = {max_depth}");

            // Verdict.
            let baseline_mean = pct_vec.mean_ns.max(1.0);
            let bp_ratio = pct_bp.mean_ns / baseline_mean;
            let lz_ratio = pct_lz.mean_ns / baseline_mean;
            println!("\nStorage:");
            println!("  Vec baseline: 17.00 B/form (flat arena)",);
            println!(
                "  Bit-packed:   {:.2} B/form ({:.2}× smaller, build {:.2} s)",
                packed.bytes_per_form(),
                shape::K17 as f64 / packed.bytes_per_form(),
                packed_build_s
            );
            println!(
                "  Lazy:         {:.2} B/form ({:.2}× smaller, build {:.2} s)",
                lazy_arena.bytes_per_form(),
                shape::K17 as f64 / lazy_arena.bytes_per_form(),
                lazy_build_s
            );

            println!("\nVerdict:");
            let bp_pass = if bp_ratio <= 2.0 { "PASS" } else { "FAIL" };
            let lz_pass = if lz_ratio <= 10.0 { "PASS" } else { "FAIL" };
            println!("  bit-packed / baseline: {bp_ratio:.2}x (≤ 2.0x ? {bp_pass})");
            println!("  lazy     / baseline:   {lz_ratio:.2}x (≤ 10.0x ? {lz_pass})");
        }
    }

    Ok(())
}

fn print_line(label: &str, p50: u64, p99: u64, mean: f64, total: u64, probes: usize) {
    println!(
        "{label:22} {p50:4} ns/probe (p50), {p99:4} ns/probe (p99), mean={mean:.1} ns, total={total_ms} ms over {probes} probes",
        total_ms = total / 1_000_000
    );
}

fn round_up(n: usize, m: usize) -> usize {
    ((n + m - 1) / m) * m
}
