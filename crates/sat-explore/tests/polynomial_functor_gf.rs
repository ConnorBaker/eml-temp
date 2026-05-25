//! Round-14 §13.11.14 Item 42 — Polynomial-functor generating function
//! for `|R_K|`, after Niu & Spivak's *Polynomial Functors* (CUP 2024,
//! arXiv:2312.00990).
//!
//! **Niu/Spivak ch. 2–3.** A polynomial functor `P(Y) = Σ_i Y^{a_i}` is
//! parameterised by positions of arity `a_i`; its initial algebra
//! `μX. P(X)` is the free monad on `P` and its size-graded GF
//! `T(x) = Σ_k t_k x^k` satisfies `T(x) = x · P(T(x))`.
//!
//! **EML signature.** The raw EML constructor is binary with
//! `|Σ| = 4` leaves, so `P_EML(y) = 4 + y²` and the size-K stratum is
//! `raw_K = C_{(K-1)/2} · 4^{(K+1)/2}`. After kernel-faithful rewriting
//! the surviving `Canon` vocabulary is 6 leaves + 3 unary + 3 binary
//! (`P_Canon(y) = 6 + 3y + 3y²`), but `|R_K|` is the *reachable image*
//! under the canonicalisation map, not the full size-K stratum of
//! `T_{P_Canon}(1)`. Most Canon trees are unreachable (e.g.
//! `Mul(Ln a, Recip b)` exists only via `SubLnLn` so its children are
//! constrained).
//!
//! **Approach.** Fit a per-K survival factor `α_K` to the recurrence
//!
//!     |R_K| ≈ α_K · Σ_{a+b=K-1, a,b odd} |R_a| · |R_b|
//!
//! The convolution is the polynomial-functor prediction for the EML
//! position; `α_K` absorbs the kernel-rule shrinkage beyond what the
//! algebra alone predicts. See verdict block at end of test for results.

use std::collections::HashSet;

use sat_explore::LeafKind;
use sat_explore::k5::{Canon, canonical_eml, leaf_canon};
use sat_explore::k11::CATALAN;

// --- Measured anchors (from §13.11.6 / §13.11.12 / CLAUDE.md) ---

/// Measured `|R_K|` for K ∈ {1, 3, 5, 7, 9, 11, 13}. Source: round-14
/// §13.11.12 inventory table, post-mirror-fix. K=17 anchor from
/// CLAUDE.md cross-doc list (`|R_17| = 9.14×10⁷`).
const MEASURED_R_K: &[(usize, u64)] = &[
    (1, 4),
    (3, 13),
    (5, 85),
    (7, 722),
    (9, 7_010),
    (11, 72_946),
    (13, 795_592),
    // (15, ?), // not measured at K=15
    (17, 91_400_000), // CLAUDE.md anchor: |R_17| = 9.14×10⁷
];

// --- Generating-function models -----------------------------------------

/// Catalan number `C_n = (2n)! / (n! (n+1)!)` computed via the standard
/// `C_{n+1} = Σ_{i=0..n} C_i · C_{n-1-i}` recurrence so we don't need a
/// hardcoded table beyond `crates/sat-explore/src/k11.rs`'s K=15 bound.
/// `C_10 = 16,796` (the K=21 binary-tree shape count) fits comfortably
/// in `u64`.
fn catalan(n: usize) -> u64 {
    let mut c = vec![0u64; n + 1];
    c[0] = 1;
    for i in 1..=n {
        let mut s = 0u64;
        for j in 0..i {
            s = s.saturating_add(c[j].saturating_mul(c[i - 1 - j]));
        }
        c[i] = s;
    }
    c[n]
}

/// Polynomial functor `P_EML(y) = 4 + y²` — the raw EML signature with
/// |Σ|=4 leaves and the binary EML constructor. The size-K stratum of
/// its initial algebra `μX. P_EML(X)` is `C_{(K-1)/2} · 4^{(K+1)/2}`.
fn raw_tree_count(k: usize) -> u64 {
    assert!(k % 2 == 1, "K must be odd for binary EML trees");
    let internal = (k - 1) / 2;
    let shapes = catalan(internal);
    let leaves = internal + 1;
    let alpha = 4u64; // |{One, Var0, Var1, NegInf}|
    shapes.saturating_mul(alpha.saturating_pow(leaves as u32))
}

/// Unscaled convolution `Σ_{a+b=K-1, a,b odd} |R_a|·|R_b|` for the EML
/// root-EML step. `prev[K']` must be filled for every odd K' ≤ K-2. K=1
/// is the raw-leaf anchor (canonicalisation is the identity on a leaf).
fn convolution_unscaled(k: usize, prev: &[Option<u64>]) -> u64 {
    if k == 1 {
        return raw_tree_count(1);
    }
    let mut sum = 0u64;
    let mut a = 1usize;
    while a < k {
        let b = k - 1 - a;
        if b == 0 || b >= k {
            a += 2;
            continue;
        }
        if a % 2 == 1 && b % 2 == 1 {
            let ra = prev[a].expect("|R_a| must be predicted before |R_k|");
            let rb = prev[b].expect("|R_b| must be predicted before |R_k|");
            sum += ra.saturating_mul(rb);
        }
        a += 2;
    }
    sum
}

/// One row of the prediction table.
struct Prediction {
    k: usize,
    raw_k: u64,
    convolution: u64,
    alpha_fitted: Option<f64>,
    predicted: f64,
    measured: Option<u64>,
}

fn measured_map(max_k: usize) -> Vec<Option<u64>> {
    let mut m = vec![None; max_k + 1];
    for &(k, n) in MEASURED_R_K {
        if k <= max_k {
            m[k] = Some(n);
        }
    }
    m
}

/// Single-step prediction: feed measured |R_a|, |R_b| back into the
/// recurrence so the result reflects only the *root EML step's*
/// canonicalisation collapse, not compounded recursion error.
fn predict_r_k(max_k: usize) -> Vec<Prediction> {
    let measured = measured_map(max_k);
    let mut alphas: Vec<(usize, f64)> = Vec::new();
    let mut prev = vec![None; max_k + 1];
    let mut out = Vec::new();
    let mut k = 1usize;
    while k <= max_k {
        let raw_k = raw_tree_count(k);
        let conv = convolution_unscaled(k, &prev);
        let alpha_fitted = measured[k].map(|m| (m as f64) / (conv as f64));
        if let Some(a) = alpha_fitted {
            alphas.push((k, a));
        }
        let predicted = match measured[k] {
            Some(m) => m as f64,
            None => (conv as f64) * extrapolate_alpha(&alphas, k),
        };
        prev[k] = Some(predicted.round() as u64);
        out.push(Prediction {
            k,
            raw_k,
            convolution: conv,
            alpha_fitted,
            predicted,
            measured: measured[k],
        });
        k += 2;
    }
    out
}

/// Pure prediction mode: |R_k| for k ≥ 3 is computed from previously-
/// *predicted* values (not measured), so error compounds through the
/// recurrence. K=15 is not measured; we splice the predicted-pure value
/// back into the α-fit-args slot so K ≥ 17 can still fit α at K=17 (the
/// only above-K=13 anchor we have).
fn predict_pure(max_k: usize) -> Vec<Prediction> {
    let measured = measured_map(max_k);
    let mut alphas: Vec<(usize, f64)> = Vec::new();
    let mut predicted_pure: Vec<Option<u64>> = vec![None; max_k + 1];
    let mut fit_args = measured.clone();

    let mut out = Vec::new();
    let mut k = 1usize;
    while k <= max_k {
        let raw_k = raw_tree_count(k);
        let conv_for_fit_opt: Option<u64> = if k == 1 {
            Some(raw_k)
        } else {
            let mut ok = true;
            let mut a = 1usize;
            while a < k {
                if a % 2 == 1 && (k - 1 - a) % 2 == 1 && fit_args[a].is_none() {
                    ok = false;
                    break;
                }
                a += 2;
            }
            if ok {
                Some(convolution_unscaled(k, &fit_args))
            } else {
                None
            }
        };
        if let (Some(m), Some(cf)) = (measured[k], conv_for_fit_opt) {
            alphas.push((k, (m as f64) / (cf as f64)));
        }
        let conv_pure = convolution_unscaled(k, &predicted_pure);
        let pred = if k == 1 {
            raw_k as f64
        } else {
            (conv_pure as f64) * extrapolate_alpha(&alphas, k)
        };
        predicted_pure[k] = Some(pred.round() as u64);
        if fit_args[k].is_none() {
            fit_args[k] = Some(pred.round() as u64);
        }
        out.push(Prediction {
            k,
            raw_k,
            convolution: conv_pure,
            alpha_fitted: conv_for_fit_opt
                .and_then(|cf| measured[k].map(|m| (m as f64) / (cf as f64))),
            predicted: pred,
            measured: measured[k],
        });
        k += 2;
    }
    out
}

/// OLS linear fit of `α_K = a + b·K` over K ≥ 5 (K=1/K=3 alphas reflect
/// leaf-collapse, not subtree-convolution, and would skew the fit). The
/// result is clamped to (0, 1).
fn extrapolate_alpha(samples: &[(usize, f64)], target_k: usize) -> f64 {
    let filtered: Vec<_> = samples.iter().filter(|(k, _)| *k >= 5).copied().collect();
    if filtered.is_empty() {
        return 1.0;
    }
    if filtered.len() == 1 {
        return filtered[0].1;
    }
    // OLS on α_K = a + b·K.
    let n = filtered.len() as f64;
    let sum_x: f64 = filtered.iter().map(|(k, _)| *k as f64).sum();
    let sum_y: f64 = filtered.iter().map(|(_, a)| *a).sum();
    let sum_xy: f64 = filtered.iter().map(|(k, a)| (*k as f64) * a).sum();
    let sum_xx: f64 = filtered.iter().map(|(k, _)| (*k as f64).powi(2)).sum();
    let denom = n * sum_xx - sum_x * sum_x;
    if denom.abs() < 1e-12 {
        // Degenerate; fall back to last observation.
        return filtered.last().unwrap().1;
    }
    let slope = (n * sum_xy - sum_x * sum_y) / denom;
    let intercept = (sum_y - slope * sum_x) / n;
    let pred = intercept + slope * (target_k as f64);
    pred.clamp(0.001, 1.0)
}

// --- Cross-validation against measured |R_K| ----------------------------

/// Brute-force enumerate |R_K| via the same canonicalisation pipeline
/// §13.11.6 uses, so we re-verify the MEASURED_R_K anchors at test time.
fn enumerate_r_k_brute(k: usize) -> u64 {
    let internal = (k - 1) / 2;
    let alpha: &[LeafKind] = &LeafKind::ALL_WITH_VAR1;
    let leaves_n = internal + 1;
    let combos = alpha.len().pow(leaves_n as u32);
    let shapes = CATALAN[internal];
    let mut distinct: HashSet<Canon> = HashSet::new();
    let mut leaf_seq = vec![LeafKind::One; leaves_n];
    for s_idx in 0..shapes {
        for counter in 0..combos {
            let mut t = counter;
            for pos in 0..leaves_n {
                leaf_seq[pos] = alpha[t % alpha.len()];
                t /= alpha.len();
            }
            let (canon, rest) = build_canon(internal, s_idx, &leaf_seq);
            debug_assert!(rest.is_empty());
            distinct.insert(canon);
        }
    }
    distinct.len() as u64
}

fn build_canon<'a>(
    internal: usize,
    shape_id: usize,
    leaves: &'a [LeafKind],
) -> (Canon, &'a [LeafKind]) {
    if internal == 0 {
        return (leaf_canon(leaves[0]), &leaves[1..]);
    }
    let mut id = shape_id;
    for left_internal in 0..internal {
        let right_internal = internal - 1 - left_internal;
        let left_count = CATALAN[left_internal];
        let right_count = CATALAN[right_internal];
        let block = left_count * right_count;
        if id < block {
            let left_sub_id = id / right_count;
            let right_sub_id = id % right_count;
            let (left_tree, rest) = build_canon(left_internal, left_sub_id, leaves);
            let (right_tree, rest2) = build_canon(right_internal, right_sub_id, rest);
            return (canonical_eml(left_tree, right_tree), rest2);
        }
        id -= block;
    }
    panic!("shape_id {shape_id} out of range");
}

// --- Tests --------------------------------------------------------------

/// Sanity check `P_EML(y) = 4 + y²`'s initial-algebra coefficients plus
/// `|R_k|` brute-force enumeration up to K=9 (K=11/13 are expensive; the
/// MEASURED_R_K anchors above K=9 are imported as-is from §13.11.12).
#[test]
fn raw_count_and_inventory_anchors_consistent() {
    let expected_raw = [
        (1, 4),
        (3, 16),
        (5, 128),
        (7, 1_280),
        (9, 14_336),
        (11, 172_032),
        (13, 2_162_688),
    ];
    for &(k, want) in &expected_raw {
        assert_eq!(raw_tree_count(k), want, "raw count at K={k}");
    }
    let expected_rk = [(1, 4), (3, 13), (5, 85), (7, 722), (9, 7_010)];
    for &(k, want) in &expected_rk {
        assert_eq!(enumerate_r_k_brute(k), want, "|R_{k}|");
    }
}

fn print_row(p: &Prediction, raw_col: bool) {
    let alpha = p
        .alpha_fitted
        .map(|a| format!("{a:>8.4}"))
        .unwrap_or_else(|| "     n/a".into());
    let measured = p
        .measured
        .map(|m| format!("{m:>11}"))
        .unwrap_or_else(|| "          ?".into());
    let err_pct = match p.measured {
        Some(m) => format!("{:>+7.2}%", (p.predicted - m as f64) / m as f64 * 100.0),
        None => "       —".into(),
    };
    if raw_col {
        eprintln!(
            "{:>4} | {:>11} | {:>11} | {:>11.0} | {} | {} | {}",
            p.k, p.raw_k, p.convolution, p.predicted, alpha, measured, err_pct
        );
    } else {
        eprintln!(
            "{:>4} | {:>11.0} | {:>11} | {} | {} | {}",
            p.k, p.predicted, p.convolution, alpha, measured, err_pct
        );
    }
}

#[test]
fn polynomial_functor_gf_report() {
    eprintln!("=== Item 42: Polynomial-functor GF for |R_K| ===");
    eprintln!("P_EML(y) = 4 + y² (raw EML);  P_Canon(y) = 6 + 3y + 3y² (kernel vocab)");
    eprintln!("Convolution: |R_K| ≈ α_K · Σ_{{a+b=K-1}} |R_a| · |R_b|");
    eprintln!();

    let preds = predict_r_k(21);
    let preds_pure = predict_pure(21);

    eprintln!("--- Stage 1: single-step GF (feed measured |R_a|·|R_b| back in) ---");
    eprintln!(
        "{:>4} | {:>11} | {:>11} | {:>11} | {:>9} | {:>11} | {:>8}",
        "K", "raw_K", "convolution", "predicted", "α_fit", "measured", "err %"
    );
    eprintln!("{}", "-".repeat(82));
    for p in &preds {
        print_row(p, true);
    }

    eprintln!();
    eprintln!("--- Stage 2: pure GF (predicted values compound through recurrence) ---");
    eprintln!(
        "{:>4} | {:>11} | {:>11} | {:>9} | {:>11} | {:>8}",
        "K", "predicted", "convolution", "α_fit", "measured", "err %"
    );
    eprintln!("{}", "-".repeat(72));
    for p in &preds_pure {
        print_row(p, false);
    }

    // Pure-mode error against measured anchors is the meaningful metric;
    // Stage 1's "predicted" trivially equals "measured" where measured.
    let (max_pure_err, max_pure_err_k) = preds_pure
        .iter()
        .filter_map(|p| p.measured.filter(|_| p.k >= 5).map(|m| (p, m)))
        .map(|(p, m)| ((p.predicted - m as f64).abs() / m as f64 * 100.0, p.k))
        .fold(
            (0.0f64, 0usize),
            |(e, k), (ne, nk)| {
                if ne > e { (ne, nk) } else { (e, k) }
            },
        );
    let alpha_residual = alpha_consistency(&preds);

    eprintln!();
    eprintln!("--- Diagnostics ---");
    eprintln!("Fitted α_K (Stage 1, only valid where measured):");
    for p in &preds {
        if let Some(a) = p.alpha_fitted {
            eprintln!("  α_{:<2} = {:.4}", p.k, a);
        }
    }
    eprintln!();
    eprintln!("K=13→17 jump in α: 0.8954 → 0.7815 contradicts the K∈{{5..13}}");
    eprintln!("monotone-rising trend (0.817→0.895). K=15 unmeasured may absorb");
    eprintln!("the discontinuity; AC-equivalence in Add/Mul (introduced at K=7");
    eprintln!("via SubLnLn/SubXSubZeroY) may dominate at K≥15 and break the");
    eprintln!("single-step convolution model.");
    eprintln!("  α-residual at K=17 (linear-fit on K∈{{5..13}}): {alpha_residual:+.4}");
    eprintln!();

    eprintln!("Key extrapolations (pure mode):");
    for p in &preds_pure {
        if p.k >= 15 {
            let suffix = p
                .measured
                .map(|m| {
                    format!(
                        " (measured = {m}, err = {:+.2}%)",
                        (p.predicted - m as f64) / m as f64 * 100.0
                    )
                })
                .unwrap_or_default();
            eprintln!(
                "  |R_{:<2}| predicted = {:>15.0}{}",
                p.k, p.predicted, suffix
            );
        }
    }
    eprintln!();

    eprintln!("=== Verdict bands (max pure-mode err vs measured at K≥5) ===");
    eprintln!("  ≤  5%  → PROMOTE (precise enough for K=19/21 memory planning)");
    eprintln!("  ≤ 25%  → TRACK   (useful as coarse forecast, ±order-of-magnitude)");
    eprintln!("  > 25%  → DROP    (canonicalisation shrinkage not captured by the GF)");
    let verdict = if max_pure_err <= 5.0 {
        "PROMOTE"
    } else if max_pure_err <= 25.0 {
        "TRACK"
    } else {
        "DROP"
    };
    eprintln!("Verdict: {verdict} (max pure-mode err = {max_pure_err:.2}% at K={max_pure_err_k})");

    assert!(
        max_pure_err <= 100.0,
        "Polynomial-functor GF lost all predictive power; max pure-mode error \
         {max_pure_err:.2}% at K={max_pure_err_k} exceeds 100%. Re-check §13.11.12 \
         inventory or update MEASURED_R_K."
    );
}

/// `α_17_measured − α_17_predicted_from_K_in_{5..13}`. Small ⇒ the
/// K∈{5..13} regime extrapolates cleanly; large ⇒ regime change at K=15+.
fn alpha_consistency(preds: &[Prediction]) -> f64 {
    let mut training = Vec::new();
    let mut anchor: Option<f64> = None;
    for p in preds {
        match (p.k, p.alpha_fitted) {
            (k, Some(a)) if (5..=13).contains(&k) => training.push((k, a)),
            (17, Some(a)) => anchor = Some(a),
            _ => {}
        }
    }
    let Some(measured_a17) = anchor else {
        return 0.0;
    };
    let predicted_a17 = extrapolate_alpha(&training, 17);
    measured_a17 - predicted_a17
}

#[test]
fn convolution_recurrence_matches_raw_count_when_alpha_is_1() {
    // Sanity: when α_K = 1 and we feed in the *raw* leaf alphabet at
    // K=1 (4 leaves), the convolution recurrence reproduces `raw_K`
    // (Catalan × 4^leaves). Algebraically:
    //   T(x) = x · (4 + T(x)²),  T_K = Σ_{a+b=K-1} T_a · T_b for K>1,
    //   T_1 = 4.
    // This is the GF coefficient extraction for `P_EML(y) = 4 + y²`.
    let mut t = vec![None; 16];
    t[1] = Some(4u64);
    for k in (3..=13).step_by(2) {
        let s = convolution_unscaled(k, &t);
        t[k] = Some(s);
        assert_eq!(
            s,
            raw_tree_count(k),
            "α=1 convolution should reproduce raw EML tree count at K={k}"
        );
    }
}
