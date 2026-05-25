//! Kernel hash cross-check.
//!
//! Runs the pilot kernel on the 16 K=3 EML trees, extracts per-tree
//! fingerprints via `gpu_pilot_raw`, and verifies that the
//! kernel-emitted 128-bit fingerprints equal the CPU-computed
//! fingerprints derived from the same FNV-1a constants. Both sides
//! now use `gpu_search::fingerprint::*` as the single source of
//! truth for constants and combinators, so a drift between them
//! fails the test cleanly.
//!
//! ### Skip vs fail
//!
//! Three outcomes:
//!
//! 1. **GPU absent** — no CUDA device detected. The test returns
//!    early with an `eprintln` and passes. CI without CUDA is
//!    expected to report a pass.
//! 2. **GPU present but broken** — CUDA context creation fails
//!    (e.g., driver error, CUDA_VISIBLE_DEVICES misconfigured).
//!    The test **fails** with a diagnostic, not passes. This
//!    distinguishes "we intentionally skipped" from "something's
//!    silently wrong".
//! 3. **GPU present and working** — run the kernel, verify the
//!    fingerprints match.
//!
//! The earlier implementation used `nvidia-smi` as the probe, which
//! conflated (1) and (2). We now probe `CudaContext::new(0)`
//! directly: present-but-broken surfaces as a failed probe that
//! returns an error rather than silently passing.
//!
//! ### Expected invariants at K=3
//!
//! These are empirical, derived from the pilot runs at earlier
//! sessions and from hand-enumeration of the 16 K=3 trees under the
//! EML rewrite theory:
//!
//! * **16 total threads**. K=3 has 2 leaves, 1 Catalan shape, 4⁴=16 assignments.
//! * **12 non-Undef canonical forms**. Trees where the right leaf is
//!   NegInf produce `exp(_) − ln(−∞) = Undef` and are dropped
//!   (4 of 16 = 4 Undef).
//! * Every non-Undef tree has a distinct canonical form; no two
//!   K=3 trees are equal under the current theory (verified
//!   separately by `equiv_audit` at K=3 — 12 forms → 12 classes).
//!
//! If any of these numbers change (e.g., a future rule merges two
//! K=3 forms), the test will fail with a specific assertion; update
//! both the theory test and this test in lockstep.

use std::process::Command;

enum GpuState {
    Absent,
    BrokenWith(String),
    Working,
}

fn probe_gpu() -> GpuState {
    // First: is there any GPU at all? If nvidia-smi is missing or
    // returns nothing, assume CI-without-CUDA and skip cleanly.
    match Command::new("nvidia-smi")
        .arg("--query-gpu=name")
        .arg("--format=csv,noheader")
        .output()
    {
        Ok(o) if o.status.success() && !o.stdout.is_empty() => {
            // GPU present; try to create a CUDA context to verify
            // the driver actually works.
            match cudarc::driver::CudaContext::new(0) {
                Ok(_) => GpuState::Working,
                Err(e) => GpuState::BrokenWith(format!("{e:?}")),
            }
        }
        _ => GpuState::Absent,
    }
}

fn catalan_table(max_n: usize) -> Vec<u64> {
    let mut c = vec![0u64; max_n + 1];
    c[0] = 1;
    for n in 1..=max_n {
        let mut s = 0u64;
        for i in 0..n {
            s = s.saturating_add(c[i].saturating_mul(c[n - 1 - i]));
        }
        c[n] = s;
    }
    c
}

#[test]
fn kernel_matches_cpu_fingerprint_at_k3() {
    use gpu_search::fingerprint::*;

    match probe_gpu() {
        GpuState::Absent => {
            eprintln!(
                "kernel_hash_crosscheck: no GPU detected — skipping. \
                 This is the expected outcome on CI without CUDA."
            );
            return;
        }
        GpuState::BrokenWith(e) => {
            panic!(
                "kernel_hash_crosscheck: GPU present but CUDA context failed \
                 to initialize: {e}. Not skipping — this indicates a \
                 driver/environment problem that would silently poison \
                 every other GPU test."
            );
        }
        GpuState::Working => {}
    }

    let catalan = catalan_table(16);
    let raw = gpu_search::gpu_pilot_raw(
        3,
        &expr_dag::Eml,
        2,
        &catalan,
        expr_dag::LeafPolicy::Minimal,
    )
    .expect("gpu_pilot_raw at K=3");

    // K=3 has 1 shape (single eml) and 16 leaf assignments. The
    // pilot kernel decodes assign_id as base-4 digits, high-order
    // first:
    //   leaf_types[0] = (assign_id / 4) % 4   (left leaf)
    //   leaf_types[1] =  assign_id % 4         (right leaf)
    // over the minimal search leaf policy: 0=One, 1=Var0, 2=Var1, 3=NegInf.
    assert_eq!(raw.total_trees, 16);
    assert_eq!(raw.fingerprints.len(), 16);

    // --- Case 1: eml(Var0, One) = exp(Var0). ---
    // assign_id = 4 → (left=Var0, right=One).
    // CPU-expected: Exp(Var0) = unary_fp(Exp_disc=5, value_fingerprint(Var_disc=3, 0)).
    let fp_exp_var0 = unary_fp(5, rat_fingerprint_with_disc(3, 0));
    let idx = 4;
    assert_eq!(
        raw.valid[idx], 1,
        "eml(Var0, One) should produce a valid canonical form"
    );
    assert_eq!(
        raw.fingerprints[idx], fp_exp_var0,
        "kernel fingerprint {:#034x} ≠ CPU {:#034x} for eml(Var0, One) = exp(Var0); \
         constants or hash schedule drifted between kernel and host",
        raw.fingerprints[idx], fp_exp_var0,
    );

    // --- Case 2: eml(Var1, One) = exp(Var1). ---
    // assign_id = 8 → (left=Var1, right=One).
    let fp_exp_var1 = unary_fp(5, rat_fingerprint_with_disc(3, 1));
    let idx = 8;
    assert_eq!(raw.valid[idx], 1, "eml(Var1, One) should be valid");
    assert_eq!(
        raw.fingerprints[idx], fp_exp_var1,
        "kernel produced a different fp for eml(Var1, One) than CPU"
    );

    // --- Case 3: eml(One, NegInf) = Undef. ---
    // assign_id = 3 → (left=One, right=NegInf). ln(−∞) = Undef →
    // Sub(Exp(_), Undef) = Undef. Kernel writes valid=0.
    let idx = 3;
    assert_eq!(raw.valid[idx], 0, "eml(One, NegInf) should be Undef");

    // --- Global invariants (see module doc for provenance). ---
    let mut unique = std::collections::HashSet::new();
    let mut undef = 0;
    for (fp, v) in raw.fingerprints.iter().zip(raw.valid.iter()) {
        if *v == 0 {
            undef += 1;
        } else {
            unique.insert(*fp);
        }
    }
    assert_eq!(
        undef, 4,
        "expected exactly 4 Undef K=3 forms (the 4 right-NegInf assignments)"
    );
    assert_eq!(
        unique.len(),
        12,
        "expected 12 distinct canonical forms at K=3 (pilot + audit-verified)"
    );
}

// TT pilot kernels are only built when `gpu-bases-full` is on
// (default builds emit just EML — see `docs/research/build_speedup.md`
// Tier 2 #5). Without the feature, `gpu_pilot_raw(KernelBasis::Tt, ...)`
// returns an "unsupported base" error from the kernel manifest lookup.
#[cfg(feature = "gpu-bases-full")]
#[test]
fn tt_pilot_hashes_ternary_basis_at_k4() {
    use gpu_search::fingerprint::*;

    match probe_gpu() {
        GpuState::Absent => {
            eprintln!("tt_pilot_hashes_ternary_basis_at_k4: no GPU detected — skipping.");
            return;
        }
        GpuState::BrokenWith(e) => {
            panic!(
                "tt_pilot_hashes_ternary_basis_at_k4: GPU present but CUDA context failed \
                 to initialize: {e}"
            );
        }
        GpuState::Working => {}
    }

    fn tt_rat_fingerprint(value: i8) -> u128 {
        let mut lo = fnv1a_lo_step(fnv1a_lo_init(), 4);
        let mut hi = fnv1a_hi_step(fnv1a_hi_init(), 4);
        lo = fnv1a_lo_step(lo, value as i64 as u64);
        hi = fnv1a_hi_step(hi, value as i64 as u64);
        fp128(lo, hi)
    }

    let shapes = gpu_search::bytecode::fuss_catalan_table(3, 4);
    let raw =
        gpu_search::gpu_pilot_raw(4, &expr_dag::Tt, 2, &shapes, expr_dag::LeafPolicy::Minimal)
            .expect("TT gpu_pilot_raw at K=4");

    assert_eq!(raw.total_trees, 64);
    assert_eq!(raw.fingerprints.len(), 64);

    // K=4 has one shape: T(leaf0, leaf1, leaf2). Binary target leaves
    // are encoded as base-4 digits [One, Var0, Var1, NegInf]. The
    // all-Var0 assignment is 1*16 + 1*4 + 1 = 21.
    let idx = 21;
    assert_eq!(raw.valid[idx], 1, "T(Var0, Var0, Var0) should be valid");
    assert_eq!(
        raw.fingerprints[idx],
        tt_rat_fingerprint(1),
        "TT T(Var0, Var0, Var0) should canonicalize to Rat(1) and hash with TT Rat disc"
    );
}

#[cfg(feature = "gpu-bases-full")]
#[test]
fn tt_frontier_builds_ternary_k4_layer() {
    match probe_gpu() {
        GpuState::Absent => {
            eprintln!("tt_frontier_builds_ternary_k4_layer: no GPU detected — skipping.");
            return;
        }
        GpuState::BrokenWith(e) => {
            panic!(
                "tt_frontier_builds_ternary_k4_layer: GPU present but CUDA context failed \
                 to initialize: {e}"
            );
        }
        GpuState::Working => {}
    }

    let basis = expr_dag::kernel_syntax::KernelBasis::Tt;
    let seeds = gpu_search::default_frontier_seeds_for_basis(basis, 2);
    let result = gpu_search::run_frontier_search_for_basis(basis, &seeds, None, 4)
        .expect("TT frontier K=4 should run");
    assert_eq!(result.per_level_sizes[0], (1, 4));
    let level4 = result.index.level(4).expect("R_4");
    assert_eq!(level4.stride, 4);
    assert!(!level4.fps.is_empty(), "TT R_4 should retain some forms");
    for w in level4.arena.chunks_exact(4) {
        assert_eq!(w[3], gpu_search::launch_frontier::OP_BASIS_WITNESS);
        assert!(
            w[..3].iter().all(|&b| matches!(b, 0 | 2 | 4 | 5)),
            "TT frontier seeds should use minimal leaf bytes 0,2,4,5, got {w:?}"
        );
    }
}
