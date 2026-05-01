//! recheck-bench — smaller_fingerprints §7 Experiment 2.
//!
//! Measures wall-clock cost per collision of the Scheme A CPU-side
//! witness recheck (`recheck_collision_for_basis`) on the target host. Two
//! axes of variation:
//!
//! * **Parallelism.** rayon par-iter (production-like) vs. a
//!   single-thread serial loop (disambiguates single-thread cost
//!   from allocator/scheduler contention under parallel rebuild).
//! * **Cache state.** warm (two identical passes over the same pair
//!   stream; second one is timed) vs. cold (a ~128 MiB scratch
//!   memset evicts L2/L3 before the timed pass).
//!
//! The dump-backed workload uses witnesses drawn from the selected basis's
//! profile layer, for example `/tmp/eml_k17_dump/arena_k17_stride17.bin`.
//! The synthetic-next workload builds one layer above that by appending
//! `arity - 1` leaves plus one `OP_BASIS_WITNESS` byte, so the same harness
//! can exercise binary EML, ternary TT, or a generated experiment basis.
//!
//! The harness mirrors the batching/xorshift convention used by
//! `encoding-bench`. See `docs/research/smaller_fingerprints.md`
//! §7 Exp 2 for the acceptance criteria and §2A for the predicted
//! numbers (~2 µs warm / ~17 µs cold per collision).

use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

use expr_dag::kernel_syntax::KernelBasis;
use gpu_search::scheme_a::recheck::{
    RecheckOutcome, recheck_collision_for_basis, recheck_counters, reset_recheck_counters,
};

/// Byte opcode emitted for a basis-combine witness step. Mirrors
/// `OP_BASIS_WITNESS` in `crates/gpu-search/src/launch_frontier.rs`
/// (private to that crate, so the constant is reproduced verbatim here).
/// A drift check is cheap: any change to the kernel's OP byte would break
/// frontier dump arena layout and the `recheck.rs` tests in the same commit.
const OP_BASIS_WITNESS: u8 = 255;

/// xorshift64 — matches `encoding_bench::bench::xorshift64` so pair
/// streams are byte-reproducible across runs.
#[inline(always)]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Same seed as `encoding_bench` so the pair stream is deterministic
/// across runs and across sibling benches.
const RNG_SEED: u64 = 0xE100_C0DE_2026_0422;

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum Mode {
    /// Warm cache + rayon-parallel (production-like).
    WarmRayon,
    /// Cold cache + rayon-parallel (cache-evicted, the §7 Exp 2
    /// predicted-cost worst case).
    ColdRayon,
    /// Warm cache + single-threaded serial (measures per-call cost
    /// without allocator contention).
    WarmSerial,
    /// Cold cache + single-threaded serial.
    ColdSerial,
    /// Run all four and emit the full Exp 2 table.
    All,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum Workload {
    /// Use the selected basis's profile-layer arena dump directly.
    ProfileDump,
    /// Synthesize the next valid layer from the profile dump plus leaves.
    SyntheticNext,
}

#[derive(Parser, Debug)]
#[command(
    name = "recheck-bench",
    about = "Scheme A per-collision recheck-cost microbench (smaller_fingerprints §7 Exp 2)"
)]
struct Args {
    /// Number of collision pairs to evaluate.
    #[arg(long, default_value_t = 1_000_000)]
    probes: usize,

    /// Basis used to interpret OP_BASIS in the witness bytecode.
    #[arg(long, default_value = "eml", value_parser = KernelBasis::parse_name)]
    basis: KernelBasis,

    /// Directory containing `arena_k{profile_k}_stride{profile_k}.bin`.
    /// Defaults to `/tmp/{basis}_k{profile_k}_dump`.
    #[arg(long)]
    dump_dir: Option<PathBuf>,

    /// Witness workload to exercise.
    #[arg(long, value_enum, default_value_t = Workload::ProfileDump)]
    workload: Workload,

    /// Which {warm, cold} × {rayon, serial} mode to run. `all` runs
    /// all four and emits the full table.
    #[arg(long, value_enum, default_value_t = Mode::All)]
    mode: Mode,
}

/// A flat witness arena — stride-N bytes per form, packed contiguously.
/// The dump workload loads a profile-layer arena as-is; the synthetic
/// workload creates the next valid layer by applying the selected basis
/// operator to one dumped form and `arity - 1` leaf forms.
struct Arena {
    stride: usize,
    bytes: Vec<u8>,
}

impl Arena {
    fn num_forms(&self) -> usize {
        self.bytes.len() / self.stride
    }

    fn witness(&self, i: usize) -> &[u8] {
        let off = i * self.stride;
        &self.bytes[off..off + self.stride]
    }
}

fn default_dump_dir(basis: KernelBasis) -> PathBuf {
    PathBuf::from(format!(
        "/tmp/{}_k{}_dump",
        basis.as_str(),
        basis.profile_k()
    ))
}

/// Load the selected basis's profile-layer arena from the dump directory.
fn load_profile_dump(basis: KernelBasis, dump_dir: &PathBuf) -> Result<Arena> {
    let stride = basis.profile_k() as usize;
    let path = dump_dir.join(format!("arena_k{stride}_stride{stride}.bin"));
    let bytes = fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() % stride != 0 {
        bail!(
            "arena {} length {} is not a multiple of stride {}",
            path.display(),
            bytes.len(),
            stride
        );
    }
    Ok(Arena { stride, bytes })
}

/// Build a synthetic next-layer arena. For each target form, pick a random
/// profile-layer witness `wa` and `arity - 1` random leaf bytes (from the
/// first byte of other dumped witnesses, guaranteed valid leaves), then emit
/// `[wa, leaf_1, ..., leaf_{arity-1}, OP_BASIS]`.
///
/// Stack discipline (critical — earlier drafts got the byte ORDER
/// wrong and produced an underflowing bytecode that `evaluate_witness`
/// rejects on the first post-profile byte):
///
/// - After the profile witness: stack = `[form_a]`.
/// - Push `arity - 1` leaves.
/// - `OP_BASIS_WITNESS` pops `arity`, pushes `basis(form_a, leaves...)`.
/// - End-of-witness stack size = 1 ⇒ valid bytecode.
///
/// Note that this is conservatively representative: a real next-layer form's
/// witness shares substructure with its parents via interning
/// (`pool.leaf(byte)` returns the already-interned id on second use), so a
/// real rebuild does slightly less work than an independent profile+leaves
/// composition. The measurement therefore very mildly overestimates cost.
fn build_synthetic_next(basis: KernelBasis, profile: &Arena, num_forms: usize) -> Arena {
    let arity = basis.arity() as usize;
    assert!(arity >= 2, "basis {} must have arity >= 2", basis.as_str());
    let stride = profile.stride + arity;
    let mut bytes = Vec::with_capacity(num_forms * stride);
    let mut state = RNG_SEED ^ 0xBADD_CAFE_DEAD_BEEF;
    let modulus = profile.num_forms() as u64;
    for _ in 0..num_forms {
        let ia = (xorshift64(&mut state) % modulus) as usize;
        let wa = profile.witness(ia);
        // Byte order: [wa, leaves..., OP_BASIS] — NOT [wa, OP_BASIS, leaves...]
        // (which underflows the evaluator stack and returns None).
        bytes.extend_from_slice(wa);
        for _ in 1..arity {
            let ib = (xorshift64(&mut state) % modulus) as usize;
            let wb = profile.witness(ib);
            bytes.push(wb[0]);
        }
        bytes.push(OP_BASIS_WITNESS);
    }
    Arena { stride, bytes }
}

/// Deterministically draw N pairs `(i, j)` of distinct indices into
/// `[0, num_forms)`.
fn gen_pairs(n: usize, num_forms: usize) -> Vec<(u32, u32)> {
    assert!(num_forms >= 2, "need at least 2 forms for a pair");
    let modulus = num_forms as u64;
    let mut state = RNG_SEED | 1;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let a = (xorshift64(&mut state) % modulus) as u32;
        let mut b = (xorshift64(&mut state) % modulus) as u32;
        if b == a {
            // Degenerate case — rotate by 1 to avoid i==j. Rejection
            // sampling loop would introduce RNG-state dependence on
            // num_forms, making the pair stream non-deterministic
            // across dump-backed and synthetic workloads.
            b = ((a as usize + 1) % num_forms) as u32;
        }
        out.push((a, b));
    }
    out
}

/// Evict CPU caches between warm and cold passes. A ~128 MiB write
/// run dwarfs the i9-13900K's 36 MiB L3, forcing the recheck's hot
/// pages out of all levels. Same technique as `bench_rayon_sort.rs`.
const CACHE_FLUSH_MB: usize = 128;

#[inline(never)]
fn flush_caches() -> u64 {
    // Write-then-read sequence with a feedback loop so the compiler
    // can't DCE the writes. Returns a checksum that the caller
    // `black_box`'es to keep LLVM honest.
    let bytes = CACHE_FLUSH_MB * 1024 * 1024;
    let mut scratch = vec![0u8; bytes];
    let mut s: u64 = 0xCAFE_BABE_FEED_FACE;
    for chunk in scratch.chunks_mut(4096) {
        for b in chunk.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 56) as u8;
        }
    }
    // One read pass, summing, so the write pass isn't optimised to a
    // single store under -O3.
    let mut sum: u64 = 0;
    for b in scratch.iter() {
        sum = sum.wrapping_add(*b as u64);
    }
    black_box(sum)
}

/// One pass over `pairs` that simply invokes the recheck and prevents
/// DCE. Used to warm the allocator freelist + the arena's L2/L3
/// residence before a warm measurement.
fn warmup_rayon(basis: KernelBasis, arena: &Arena, pairs: &[(u32, u32)]) -> u64 {
    pairs
        .into_par_iter()
        .map(|&(i, j)| {
            let wa = arena.witness(i as usize);
            let wb = arena.witness(j as usize);
            (recheck_collision_for_basis(basis, wa, wb, false) == RecheckOutcome::KeepCollision)
                as u64
        })
        .sum()
}

fn warmup_serial(basis: KernelBasis, arena: &Arena, pairs: &[(u32, u32)]) -> u64 {
    let mut s: u64 = 0;
    for &(i, j) in pairs {
        let wa = arena.witness(i as usize);
        let wb = arena.witness(j as usize);
        s += (recheck_collision_for_basis(basis, wa, wb, false) == RecheckOutcome::KeepCollision)
            as u64;
    }
    s
}

struct BlockResult {
    label: &'static str,
    probes: usize,
    elapsed_ns: u128,
    keeps: u64,
    fired_delta: u64,
    kept_delta: u64,
    sample_size: u64,
    sample_keeps: u64,
}

impl BlockResult {
    fn per_collision_us(&self) -> f64 {
        self.elapsed_ns as f64 / (self.probes as f64 * 1000.0)
    }
}

fn print_block(r: &BlockResult, basis: KernelBasis, workload: Workload, stride: usize) {
    let workload_label = match workload {
        Workload::ProfileDump => "profile dump",
        Workload::SyntheticNext => "synthetic next",
    };
    println!(
        "== Exp 2 — Scheme A per-collision recheck cost (basis={}, K={}, {}, {}) ==",
        basis.as_str(),
        stride,
        workload_label,
        r.label
    );
    println!("N           = {}", r.probes);
    println!("wall_clock  = {} ms", r.elapsed_ns / 1_000_000);
    println!("per-coll    = {:.3} µs", r.per_collision_us());
    let pct = (r.keeps as f64 / r.probes as f64) * 100.0;
    println!("kept        = {} / {} ({:.1}%)", r.keeps, r.probes, pct);
    println!(
        "validation  = sample={} fired+{} kept+{} sample_keeps={}  (fired==sample? {}, kept==sample_keeps? {})",
        r.sample_size,
        r.fired_delta,
        r.kept_delta,
        r.sample_keeps,
        r.fired_delta == r.sample_size,
        r.kept_delta == r.sample_keeps
    );
    println!();
}

/// Execute one measurement block end-to-end.
///
/// The timed pass runs with `trace=false`. Tracing increments two
/// process-global `AtomicU64` counters on every call; under rayon's
/// 24+-thread pool the resulting cache-line ping-pong dominates the
/// per-call cost we want to measure. After the timed pass we do a
/// small validation pass (4 096 pairs) with `trace=true` to
/// sanity-check that `fired == 4096` and `kept == 4096` for the
/// sampled pair stream. Distinct random forms should rarely canonicalize
/// to the same id; any drop would indicate a recheck soundness hole.
fn run_block(
    label: &'static str,
    cold: bool,
    parallel: bool,
    basis: KernelBasis,
    arena: &Arena,
    pairs: &[(u32, u32)],
) -> BlockResult {
    if parallel {
        warmup_rayon(basis, arena, pairs);
    } else {
        warmup_serial(basis, arena, pairs);
    }

    if cold {
        let _ = flush_caches();
    }

    // Timed pass: trace=false (no atomic contention).
    let (elapsed_ns, keeps) = if parallel {
        time_pass_rayon(basis, arena, pairs)
    } else {
        time_pass_serial(basis, arena, pairs)
    };

    // Validation pass: trace=true on a small slice to confirm the
    // counter semantics line up with the returned outcome distribution.
    // 4 096 calls × ~2 atomic adds = 8 192 atomics — below the noise
    // floor of the timed pass.
    let sample = pairs.len().min(4096);
    let (pre_fired, pre_kept) = recheck_counters();
    let sample_keeps: u64 = if parallel {
        pairs[..sample]
            .into_par_iter()
            .map(|&(i, j)| {
                let wa = arena.witness(i as usize);
                let wb = arena.witness(j as usize);
                match recheck_collision_for_basis(basis, wa, wb, true) {
                    RecheckOutcome::DropDuplicate => 0u64,
                    RecheckOutcome::KeepCollision => 1u64,
                }
            })
            .sum()
    } else {
        let mut s: u64 = 0;
        for &(i, j) in &pairs[..sample] {
            let wa = arena.witness(i as usize);
            let wb = arena.witness(j as usize);
            if recheck_collision_for_basis(basis, wa, wb, true) == RecheckOutcome::KeepCollision {
                s += 1;
            }
        }
        s
    };
    let (post_fired, post_kept) = recheck_counters();

    BlockResult {
        label,
        probes: pairs.len(),
        elapsed_ns,
        keeps,
        fired_delta: post_fired.saturating_sub(pre_fired),
        kept_delta: post_kept.saturating_sub(pre_kept),
        sample_size: sample as u64,
        sample_keeps,
    }
}

/// Timed pass — `trace=false`. Atomic counters stay untouched so the
/// hot loop's cost is the pure recheck-per-call cost.
fn time_pass_rayon(basis: KernelBasis, arena: &Arena, pairs: &[(u32, u32)]) -> (u128, u64) {
    let start = Instant::now();
    let keeps: u64 = pairs
        .into_par_iter()
        .map(|&(i, j)| {
            let wa = arena.witness(i as usize);
            let wb = arena.witness(j as usize);
            match recheck_collision_for_basis(basis, wa, wb, false) {
                RecheckOutcome::DropDuplicate => 0u64,
                RecheckOutcome::KeepCollision => 1u64,
            }
        })
        .sum();
    let elapsed = start.elapsed().as_nanos();
    black_box(keeps);
    (elapsed, keeps)
}

fn time_pass_serial(basis: KernelBasis, arena: &Arena, pairs: &[(u32, u32)]) -> (u128, u64) {
    let start = Instant::now();
    let mut keeps: u64 = 0;
    for &(i, j) in pairs {
        let wa = arena.witness(i as usize);
        let wb = arena.witness(j as usize);
        match recheck_collision_for_basis(basis, wa, wb, false) {
            RecheckOutcome::DropDuplicate => {}
            RecheckOutcome::KeepCollision => keeps += 1,
        }
    }
    let elapsed = start.elapsed().as_nanos();
    black_box(keeps);
    (elapsed, keeps)
}

fn emit_verdict(blocks: &[BlockResult]) {
    println!("== Verdict (§7 Exp 2 acceptance criteria) ==");
    for r in blocks {
        let pc = r.per_collision_us();
        let verdict = if pc < 2.0 {
            "UNDER predicted range (faster than model — investigate overhead floor)"
        } else if pc <= 17.0 {
            "IN 2–17 µs bracket → §2A model CONFIRMED"
        } else if pc <= 100.0 {
            "IN 17–100 µs bracket → §2A off by up to 10× but Scheme A still ships (aggregate < 270 µs at K=21)"
        } else if pc <= 100_000.0 {
            ">100 µs but <100 ms — investigate allocator/cache contention but ship"
        } else {
            ">100 ms — SEVERE implementation bug; diagnose"
        };
        println!("  {:<18} {:>8.3} µs/coll → {}", r.label, pc, verdict);
    }
}

fn main() -> Result<()> {
    let args = Args::parse();

    eprintln!(
        "recheck-bench: probes={} basis={} workload={:?} mode={:?}",
        args.probes,
        args.basis.as_str(),
        args.workload,
        args.mode
    );
    eprintln!(
        "recheck-bench: rayon threads = {}",
        rayon::current_num_threads()
    );

    let dump_dir = args
        .dump_dir
        .clone()
        .unwrap_or_else(|| default_dump_dir(args.basis));
    let load_start = Instant::now();
    let profile = load_profile_dump(args.basis, &dump_dir)?;
    eprintln!(
        "recheck-bench: basis={} profile K={} arena loaded from {} in {} ms — {} forms × {} B = {:.2} GB",
        args.basis.as_str(),
        profile.stride,
        dump_dir.display(),
        load_start.elapsed().as_millis(),
        profile.num_forms(),
        profile.stride,
        profile.bytes.len() as f64 / 1e9
    );

    // Build the working arena (either profile-layer direct, or synthetic next-layer).
    let arena = match args.workload {
        Workload::ProfileDump => profile,
        Workload::SyntheticNext => {
            // Size the synthetic arena to 2× probes so the pair stream
            // can draw from a distinct population (pair_i selects
            // distinct synthetic forms).
            let num = args.probes.saturating_mul(2).max(4);
            let synthetic_stride = profile.stride + args.basis.arity() as usize;
            eprintln!(
                "recheck-bench: synthesising K={} arena ({} forms × {} B = {:.2} MB)...",
                synthetic_stride,
                num,
                synthetic_stride,
                (num * synthetic_stride) as f64 / 1e6
            );
            build_synthetic_next(args.basis, &profile, num)
        }
    };

    eprintln!(
        "recheck-bench: generating {} pairs into [0, {})…",
        args.probes,
        arena.num_forms()
    );
    let pairs = gen_pairs(args.probes, arena.num_forms());

    // Reset counters to zero before the first block so we can read
    // them as absolute values (deltas are still computed per-block).
    reset_recheck_counters();

    let blocks: Vec<BlockResult> = match args.mode {
        Mode::WarmRayon => vec![run_block(
            "warm, rayon",
            false,
            true,
            args.basis,
            &arena,
            &pairs,
        )],
        Mode::ColdRayon => vec![run_block(
            "cold, rayon",
            true,
            true,
            args.basis,
            &arena,
            &pairs,
        )],
        Mode::WarmSerial => vec![run_block(
            "warm, serial",
            false,
            false,
            args.basis,
            &arena,
            &pairs,
        )],
        Mode::ColdSerial => vec![run_block(
            "cold, serial",
            true,
            false,
            args.basis,
            &arena,
            &pairs,
        )],
        Mode::All => vec![
            run_block("warm, rayon", false, true, args.basis, &arena, &pairs),
            run_block("cold, rayon", true, true, args.basis, &arena, &pairs),
            run_block("warm, serial", false, false, args.basis, &arena, &pairs),
            run_block("cold, serial", true, false, args.basis, &arena, &pairs),
        ],
    };

    println!();
    for r in &blocks {
        print_block(r, args.basis, args.workload, arena.stride);
    }
    emit_verdict(&blocks);

    Ok(())
}
