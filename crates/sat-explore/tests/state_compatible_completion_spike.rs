//! State-compatible FTA completion spike — measurement test.
//!
//! Tests the Felgenhauer-Thiemann-style automaton completion procedure
//! prototyped in `src/state_compatible_fta.rs` on two targets:
//!
//! 1. `Sub(Var0, Var1)` at K=11 — the existing per-operator narrowing
//!    benchmark. Compares state count + wall-clock against
//!    `narrowing::NarrowCtx` (current audited release replay: 71.648 µs).
//!
//! 2. A target where per-operator narrowing FAILS to invert — e.g.
//!    `Sub(Var1, Var0)` or other targets in canon_size_class that
//!    return `None` from `narrowing::narrow`. State-compatible
//!    completion SHOULD succeed since it incorporates ALL kernel
//!    rules, not just the first applicable inverse.

use std::time::Instant;

use sat_explore::k5::Canon;
use sat_explore::k15::canon_size_class;
use sat_explore::narrowing::NarrowCtx;
use sat_explore::state_compatible_fta::{canonicalize, complete, extract_tree};

#[test]
fn completion_k1_leaves() {
    let size_class = canon_size_class();
    let result = complete(Canon::Var0, 1, size_class);
    let tree = extract_tree(&result.fta, 1).expect("Var0 at K=1");
    assert_eq!(canonicalize(&tree), Canon::Var0);
}

#[test]
fn completion_k15_add_var0_var1() {
    // The K=15 Add benchmark from `tests/narrowing_k15_add.rs`. Per-operator
    // narrowing achieved a class-change speedup. The old ~50,000× number was
    // pre-fix; current audited K=15 Add release replay is about 7,298×.
    // FTA should match or beat the current wall-clock if the procedure is sane.
    let target = Canon::Add(Box::new(Canon::Var0), Box::new(Canon::Var1));
    let size_class = canon_size_class();

    eprintln!("=== State-compatible FTA completion: K=15 Add(Var0, Var1) ===");

    let t_n = Instant::now();
    let mut ctx = NarrowCtx::new(size_class);
    let narrow_tree = ctx.narrow(&target, 15);
    let n_elapsed = t_n.elapsed();
    eprintln!("Narrowing: {:?}, memo {}", n_elapsed, ctx.memo.len());
    if let Some(t) = &narrow_tree {
        assert_eq!(t.size(), 15);
    }

    let t_f = Instant::now();
    let result = complete(target.clone(), 15, size_class);
    let f_elapsed = t_f.elapsed();
    eprintln!(
        "FTA: {:?}, iters {}, states {}, transitions {}, leaves_seeded {}",
        f_elapsed,
        result.iterations,
        result.fta.num_states(),
        result.fta.num_transitions(),
        result.leaves_seeded
    );
    eprintln!("Timeline: {:?}", result.state_timeline);

    let extracted = extract_tree(&result.fta, 15);
    match extracted {
        Some(tree) => {
            let canon = canonicalize(&tree);
            eprintln!("FTA extract: size {} canon {:?}", tree.size(), canon);
            assert_eq!(tree.size(), 15);
            assert_eq!(canon, target);
        }
        None => {
            eprintln!("FTA extract: None (no size-15 accepting tree)");
        }
    }
}

#[test]
fn completion_ln_var0_k_minimal() {
    // The Ln(Var0) target is K-minimal at K=7. The narrowing-K11 test
    // padded to size 11 via canonicalization-collapse enumeration; the
    // FTA spike does not model collapse chains and so finds only the
    // K-minimal preimage. We test extraction at K=7 (the true K-min).
    let target = Canon::Ln(Box::new(Canon::Var0));
    let size_class = canon_size_class();

    eprintln!("=== State-compatible FTA completion: Ln(Var0) K-min ===");

    let t_f = Instant::now();
    let result = complete(target.clone(), 7, size_class);
    let f_elapsed = t_f.elapsed();
    eprintln!(
        "FTA: {:?}, iters {}, states {}, transitions {}, leaves_seeded {}",
        f_elapsed,
        result.iterations,
        result.fta.num_states(),
        result.fta.num_transitions(),
        result.leaves_seeded
    );
    let extracted = extract_tree(&result.fta, 7);
    match extracted {
        Some(tree) => {
            let canon = canonicalize(&tree);
            eprintln!("FTA extract: size {} canon {:?}", tree.size(), canon);
            assert_eq!(tree.size(), 7);
            assert_eq!(canon, target);
        }
        None => {
            // This is acceptable — the spike's `inverses_for(Ln(arg))`
            // path may need an extra rewrite chain we don't model.
            eprintln!("FTA extract: None at K=7");
        }
    }
}

#[test]
fn completion_k11_sub_var0_var1_vs_narrowing() {
    let target = Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1));
    eprintln!("=== State-compatible FTA completion: K=11 Sub(Var0, Var1) ===");

    // Warm size_class once (shared between the two methods).
    let t_warm = Instant::now();
    let size_class = canon_size_class();
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "canon_size_class warm: {warm_ms:.0} ms ({} canons)",
        size_class.len()
    );

    // --- Per-operator narrowing baseline ---
    let t_narrow = Instant::now();
    let mut ctx = NarrowCtx::new(size_class);
    let narrow_tree = ctx.narrow(&target, 11);
    let narrow_elapsed = t_narrow.elapsed();
    let narrow_memo = ctx.memo.len();
    eprintln!("Narrowing: {:?}, memo {}", narrow_elapsed, narrow_memo);
    let narrow_tree = narrow_tree.expect("narrowing baseline");
    assert_eq!(narrow_tree.size(), 11);
    assert_eq!(narrow_tree.canonicalize(), target);

    // --- State-compatible FTA completion ---
    let t_fta = Instant::now();
    let result = complete(target.clone(), 11, size_class);
    let fta_elapsed = t_fta.elapsed();
    eprintln!(
        "FTA completion: {:?}, iters {}, states {}, transitions {}, hit_budget {}, leaves_seeded {}",
        fta_elapsed,
        result.iterations,
        result.fta.num_states(),
        result.fta.num_transitions(),
        result.hit_budget,
        result.leaves_seeded,
    );
    eprintln!("State timeline: {:?}", result.state_timeline);

    let extracted = extract_tree(&result.fta, 11);
    if let Some(tree) = extracted {
        let canon = canonicalize(&tree);
        eprintln!("Extracted tree size {}, canon {:?}", tree.size(), canon);
        assert_eq!(tree.size(), 11);
        assert_eq!(
            canon, target,
            "FTA extracted tree should canonicalize to target"
        );
    } else {
        eprintln!("FTA extract_tree returned None (no accepting tree of size 11)");
    }

    let ratio = fta_elapsed.as_secs_f64() / narrow_elapsed.as_secs_f64().max(1e-12);
    eprintln!(
        "FTA / narrowing wall-clock ratio: {:.2}x  (>1 means FTA is slower)",
        ratio,
    );
    eprintln!(
        "FTA states ({}) / narrowing memo ({}): {:.2}x",
        result.fta.num_states(),
        narrow_memo.max(1),
        result.fta.num_states() as f64 / narrow_memo.max(1) as f64
    );
}

/// Spike-the-completion-on-hard-targets test: sample a bounded set of
/// canons at small K, check whether per-operator narrowing returns None
/// on them, and if so, see whether FTA completion can recover. Negative
/// result (FTA also fails or blows up) is still useful — it bounds the
/// class-change landscape.
///
/// We cap aggressively (≤ 200 canons probed at K ≤ 11, single-shot per
/// target) so the test runs in seconds, not minutes.
#[test]
fn completion_extends_narrowing_coverage_probe() {
    let size_class = canon_size_class();
    eprintln!("=== Coverage probe: FTA vs narrowing on K-feasible targets ===");

    // Sample up to 200 canons at K ∈ {7, 9, 11}. K=13 is intentionally
    // excluded — at K=13 the narrowing fallback enumeration can take
    // seconds per call (`narrowing.rs` ENUM_FALLBACK_CAP = 13), which
    // blows up the probe.
    const SAMPLE_CAP: usize = 200;
    const K_PROBE_MAX: usize = 11;
    let mut sample: Vec<(Canon, usize)> = Vec::new();
    for (canon, &k) in size_class.iter() {
        if k < 7 || k > K_PROBE_MAX {
            continue;
        }
        if matches!(
            canon,
            Canon::One | Canon::Var0 | Canon::Var1 | Canon::NegInf | Canon::Zero | Canon::Undef
        ) {
            continue;
        }
        sample.push((canon.clone(), k));
        if sample.len() >= SAMPLE_CAP {
            break;
        }
    }
    eprintln!(
        "Sampled {} canons at K ∈ [7, {}] (out of {} in size_class).",
        sample.len(),
        K_PROBE_MAX,
        size_class.len()
    );

    let mut narrow_failures: Vec<(Canon, usize)> = Vec::new();
    let probe_start = Instant::now();
    for (canon, k) in &sample {
        let mut ctx = NarrowCtx::new(size_class);
        if ctx.narrow(canon, *k).is_none() {
            narrow_failures.push((canon.clone(), *k));
        }
    }
    eprintln!(
        "Narrowing probe: {} failures in {:?} ({} probes)",
        narrow_failures.len(),
        probe_start.elapsed(),
        sample.len(),
    );

    if narrow_failures.is_empty() {
        eprintln!("Narrowing covers every probed K-feasible target — no coverage gap to extend.");
        return;
    }

    let mut fta_recovered = 0usize;
    for (canon, k) in narrow_failures.iter().take(8) {
        eprint!("  narrowing-failed target {:?} (K={}): ", canon, k);
        let t = Instant::now();
        let result = complete(canon.clone(), *k, size_class);
        let elapsed = t.elapsed();
        let extracted = extract_tree(&result.fta, *k);
        match extracted {
            Some(tree) if canonicalize(&tree) == *canon && tree.size() == *k => {
                eprintln!(
                    "FTA RECOVERED  ({} states, {:?})",
                    result.fta.num_states(),
                    elapsed
                );
                fta_recovered += 1;
            }
            _ => {
                eprintln!(
                    "FTA also failed ({} states, hit_budget={}, {:?})",
                    result.fta.num_states(),
                    result.hit_budget,
                    elapsed
                );
            }
        }
    }
    eprintln!(
        "Coverage: FTA recovered {}/{} narrowing-failed targets.",
        fta_recovered,
        narrow_failures.len().min(8),
    );
}
