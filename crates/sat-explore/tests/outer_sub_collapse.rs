//! Round-13 item 5: outer-Sub-collapse rate measurement (Option B,
//! revised post-adversarial to also include Option A scaling).
//!
//! Round-5 §5.11 Experiment 5: for each (shape, leaves) tuple at
//! K=k, classify the canonical-form root constructor. If <10% of
//! tuples have non-Sub roots, MITM-by-narrowing is salvageable
//! (round-9 §9.6.3 TRACK). If >50%, MITM is permanently dead.
//!
//! This is the CPU-side measurement: we iterate the same (shape,
//! leaves) space that the SAT encoders enumerate and classify the
//! top-level `Canon` variant.

use sat_explore::LeafKind;
use sat_explore::k5::{Canon, K5Shape, build_k5_canon};
use sat_explore::k7::{K7Shape, build_k7_canon};
use sat_explore::k9::{K9Shape, build_k9_canon};
use sat_explore::k11::{K11_LEAVES, K11_SHAPES, build_k11_canon};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum RootKind {
    Sub,
    Exp,
    Ln,
    Recip,
    Mul,
    Add,
    Rat,
    Var0,
    Var1,
    Zero,
    NegInf,
    PosInf,
    One,
    Undef,
}

fn classify(c: &Canon) -> RootKind {
    match c {
        Canon::Sub(_, _) => RootKind::Sub,
        Canon::Exp(_) => RootKind::Exp,
        Canon::Ln(_) => RootKind::Ln,
        Canon::Recip(_) => RootKind::Recip,
        Canon::Mul(_, _) => RootKind::Mul,
        Canon::Add(_, _) => RootKind::Add,
        Canon::Zero => RootKind::Zero,
        Canon::One => RootKind::One,
        Canon::Var0 => RootKind::Var0,
        Canon::Var1 => RootKind::Var1,
        Canon::NegInf => RootKind::NegInf,
        Canon::PosInf => RootKind::PosInf,
        Canon::Undef => RootKind::Undef,
    }
}

fn report_distribution(
    label: &str,
    total: usize,
    hist: &std::collections::HashMap<RootKind, usize>,
) {
    eprintln!("=== {label} ===");
    eprintln!("Total tuples: {total}");
    let mut entries: Vec<(RootKind, usize)> = hist.iter().map(|(k, v)| (*k, *v)).collect();
    entries.sort_by(|a, b| b.1.cmp(&a.1));
    let sub = *hist.get(&RootKind::Sub).unwrap_or(&0);
    let sub_pct = 100.0 * sub as f64 / total as f64;
    let collapse_pct = 100.0 - sub_pct;
    eprintln!(
        "Sub root: {} ({:.2}%); collapsed (non-Sub): {} ({:.2}%)",
        sub,
        sub_pct,
        total - sub,
        collapse_pct
    );
    eprintln!("Breakdown of all root kinds:");
    for (k, v) in &entries {
        let pct = 100.0 * *v as f64 / total as f64;
        eprintln!("  {:?}: {} ({:.2}%)", k, v, pct);
    }
    eprintln!();
    if collapse_pct < 10.0 {
        eprintln!(
            "VERDICT: <10% collapse → MITM-by-narrowing salvageable (round-9 §9.6.3 unblock)"
        );
    } else if collapse_pct < 50.0 {
        eprintln!("VERDICT: 10–50% collapse → MIXED; hybrid strategy needed");
    } else {
        eprintln!("VERDICT: ≥50% collapse → MITM-by-narrowing permanently dead");
    }
    eprintln!();
}

#[test]
fn outer_sub_collapse_k5() {
    let mut hist = std::collections::HashMap::new();
    let mut total = 0;
    for &shape in &K5Shape::ALL {
        for &l0 in &LeafKind::ALL {
            for &l1 in &LeafKind::ALL {
                for &l2 in &LeafKind::ALL {
                    let c = build_k5_canon(shape, l0, l1, l2);
                    *hist.entry(classify(&c)).or_insert(0) += 1;
                    total += 1;
                }
            }
        }
    }
    report_distribution("K=5", total, &hist);
}

#[test]
fn outer_sub_collapse_k7() {
    let mut hist = std::collections::HashMap::new();
    let mut total = 0;
    for &shape in &K7Shape::ALL {
        for &l0 in &LeafKind::ALL {
            for &l1 in &LeafKind::ALL {
                for &l2 in &LeafKind::ALL {
                    for &l3 in &LeafKind::ALL {
                        let c = build_k7_canon(shape, l0, l1, l2, l3);
                        *hist.entry(classify(&c)).or_insert(0) += 1;
                        total += 1;
                    }
                }
            }
        }
    }
    report_distribution("K=7", total, &hist);
}

#[test]
fn outer_sub_collapse_k9() {
    let mut hist = std::collections::HashMap::new();
    let mut total = 0;
    for &shape in &K9Shape::ALL {
        for &l0 in &LeafKind::ALL {
            for &l1 in &LeafKind::ALL {
                for &l2 in &LeafKind::ALL {
                    for &l3 in &LeafKind::ALL {
                        for &l4 in &LeafKind::ALL {
                            let c = build_k9_canon(shape, [l0, l1, l2, l3, l4]);
                            *hist.entry(classify(&c)).or_insert(0) += 1;
                            total += 1;
                        }
                    }
                }
            }
        }
    }
    report_distribution("K=9", total, &hist);
}

#[test]
fn outer_sub_collapse_k11() {
    let mut hist = std::collections::HashMap::new();
    let mut total = 0;
    let alpha = LeafKind::ALL_WITH_VAR1;
    for s_idx in 0..K11_SHAPES {
        for counter in 0..alpha.len().pow(K11_LEAVES as u32) {
            let mut t = counter;
            let mut leaves = [LeafKind::One; K11_LEAVES];
            for pos in 0..K11_LEAVES {
                leaves[pos] = alpha[t % alpha.len()];
                t /= alpha.len();
            }
            let c = build_k11_canon(s_idx as u8, leaves);
            *hist.entry(classify(&c)).or_insert(0) += 1;
            total += 1;
        }
    }
    report_distribution("K=11 (4-leaf alphabet)", total, &hist);
}
