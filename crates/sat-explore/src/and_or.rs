//! Minimal AND/OR certificate scaffolding for K-minimal synthesis.
//!
//! This is deliberately small: it models the proof shape we can now check
//! mechanically for the K=11 `Sub(Var0, Var1)` case. The OR side is a witness
//! at some exact odd size. The AND side is the closed frontier of every smaller
//! exact odd size, with the heavy evidence stored externally in proof manifests.

use std::error::Error;
use std::fmt;

use crate::k5::Canon;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FrontierEvidence {
    ExternalManifest {
        manifest_path: String,
        checker: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactSizeLowerBound {
    pub target_hash: u64,
    pub excluded_exact_sizes: Vec<usize>,
    pub evidence: FrontierEvidence,
}

impl ExactSizeLowerBound {
    pub fn closed_odd_frontier_before(
        witness_k: usize,
        target_hash: u64,
        evidence: FrontierEvidence,
    ) -> Self {
        Self {
            target_hash,
            excluded_exact_sizes: (1..witness_k).step_by(2).collect(),
            evidence,
        }
    }

    pub fn lower_bound_if_contiguous(&self) -> Option<usize> {
        let mut expected = 1;
        for &k in &self.excluded_exact_sizes {
            if k != expected {
                return None;
            }
            expected += 2;
        }
        Some(expected)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthesisWitness {
    pub k: usize,
    pub term: Canon,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MinimalityCertificate {
    pub target: Canon,
    pub lower_bound: ExactSizeLowerBound,
    pub witness: SynthesisWitness,
}

impl MinimalityCertificate {
    pub fn new(
        target: Canon,
        lower_bound: ExactSizeLowerBound,
        witness: SynthesisWitness,
    ) -> Result<Self, CertificateError> {
        if witness.k == 0 || witness.k % 2 == 0 {
            return Err(CertificateError::InvalidWitnessSize(witness.k));
        }
        if lower_bound.target_hash != target.hash() {
            return Err(CertificateError::TargetHashMismatch {
                expected: target.hash(),
                actual: lower_bound.target_hash,
            });
        }
        if witness.term != target {
            return Err(CertificateError::WitnessTargetMismatch);
        }
        let closed_lower = lower_bound
            .lower_bound_if_contiguous()
            .ok_or(CertificateError::FrontierGap)?;
        if closed_lower != witness.k {
            return Err(CertificateError::LowerBoundDoesNotMeetWitness {
                lower_bound: closed_lower,
                witness_k: witness.k,
            });
        }

        Ok(Self {
            target,
            lower_bound,
            witness,
        })
    }

    pub fn minimal_k(&self) -> usize {
        self.witness.k
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CertificateError {
    InvalidWitnessSize(usize),
    TargetHashMismatch {
        expected: u64,
        actual: u64,
    },
    WitnessTargetMismatch,
    FrontierGap,
    LowerBoundDoesNotMeetWitness {
        lower_bound: usize,
        witness_k: usize,
    },
}

impl fmt::Display for CertificateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CertificateError::InvalidWitnessSize(k) => {
                write!(f, "witness size must be a positive odd K, got {k}")
            }
            CertificateError::TargetHashMismatch { expected, actual } => write!(
                f,
                "lower-bound target hash mismatch: expected {expected}, got {actual}"
            ),
            CertificateError::WitnessTargetMismatch => {
                write!(f, "witness term does not match the certificate target")
            }
            CertificateError::FrontierGap => write!(f, "lower-bound frontier has a size gap"),
            CertificateError::LowerBoundDoesNotMeetWitness {
                lower_bound,
                witness_k,
            } => write!(
                f,
                "closed lower bound K={lower_bound} does not meet witness K={witness_k}"
            ),
        }
    }
}

impl Error for CertificateError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn sub_target() -> Canon {
        Canon::Sub(Box::new(Canon::Var0), Box::new(Canon::Var1))
    }

    #[test]
    fn k11_sub_certificate_shape_closes_frontier() {
        let target = sub_target();
        let lower_bound = ExactSizeLowerBound::closed_odd_frontier_before(
            11,
            target.hash(),
            FrontierEvidence::ExternalManifest {
                manifest_path: "target-audit/proof-smoke/k11_sub_minimality/manifest.tsv"
                    .to_owned(),
                checker: "drat-trim -i -L".to_owned(),
            },
        );
        let witness = SynthesisWitness {
            k: 11,
            term: target.clone(),
        };

        let cert = MinimalityCertificate::new(target, lower_bound, witness)
            .expect("closed K<11 frontier plus K=11 witness should certify minimality");

        assert_eq!(cert.minimal_k(), 11);
    }

    #[test]
    fn certificate_rejects_frontier_gap() {
        let target = sub_target();
        let lower_bound = ExactSizeLowerBound {
            target_hash: target.hash(),
            excluded_exact_sizes: vec![1, 3, 7, 9],
            evidence: FrontierEvidence::ExternalManifest {
                manifest_path: "missing-k5.tsv".to_owned(),
                checker: "drat-trim -i -L".to_owned(),
            },
        };
        let witness = SynthesisWitness {
            k: 11,
            term: target.clone(),
        };

        assert_eq!(
            MinimalityCertificate::new(target, lower_bound, witness).unwrap_err(),
            CertificateError::FrontierGap
        );
    }
}
