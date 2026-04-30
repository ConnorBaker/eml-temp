//! Generated kernel-rule reduction support for `tree-search`.

use expr_dag::Base;
use expr_dag::cost::CostModel;
use expr_dag::egglog_runner;
use expr_dag::kernel_syntax::{is_kernel_expr_for_basis, search_sexp_to_kernel};
use expr_dag::sexp::parse;
use expr_dag::target_catalog;

use crate::basis::SearchBasis;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReductionMode {
    /// Generated kernel-rule oracle for the selected basis.
    Kernel(SearchBasis),
    /// Caller provided explicit rule files. This preserves the old
    /// Herbie/custom-rule path, but it is no longer the default.
    CustomRules,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReductionCacheMeta {
    pub mode: String,
    pub basis: String,
    pub rule_hash: String,
}

impl ReductionMode {
    pub fn input_sexp(self, sexp: &str) -> Result<String, String> {
        match self {
            Self::Kernel(basis) => search_sexp_to_kernel(sexp, basis.kernel_basis()),
            Self::CustomRules => Ok(sexp.to_string()),
        }
    }

    pub fn cache_meta(self, base_name: &str, preamble: &str) -> ReductionCacheMeta {
        let target_hash = target_context_fingerprint();
        let rule_hash = match self {
            Self::Kernel(basis) => stable_hash_hex(
                format!(
                    "kernel-cache-v3\n{}\n{}\n{}",
                    target_hash,
                    basis.kernel_basis().conversion_cache_fingerprint(),
                    preamble
                )
                .as_bytes(),
            ),
            Self::CustomRules => {
                stable_hash_hex(format!("custom-cache-v2\n{target_hash}\n{preamble}").as_bytes())
            }
        };
        ReductionCacheMeta {
            mode: match self {
                Self::Kernel(_) => "kernel-approx".to_string(),
                Self::CustomRules => "custom".to_string(),
            },
            basis: base_name.to_string(),
            rule_hash,
        }
    }

    pub fn cache_entry_compatible(
        self,
        meta: Option<&ReductionCacheMeta>,
        current: &ReductionCacheMeta,
        reduction: &str,
    ) -> bool {
        match (self, meta) {
            (Self::Kernel(_), Some(meta)) => {
                meta == current
                    && parse(reduction).is_ok_and(|expr| match self {
                        Self::Kernel(basis) => {
                            is_kernel_expr_for_basis(&expr, basis.kernel_basis())
                        }
                        Self::CustomRules => unreachable!("matched kernel mode"),
                    })
            }
            // Unversioned custom-rule rows predate rule hashing. They are
            // readable for migration/debugging, but not compatible: otherwise
            // an old reduction from an unknown rule set can be silently
            // re-stamped as proven under today's explicit rules.
            (Self::CustomRules, None) => false,
            (Self::CustomRules, Some(meta)) => meta == current,
            (Self::Kernel(_), None) => false,
        }
    }

    pub fn reduce(self, preamble: &str, sexp: &str) -> Result<String, String> {
        match self {
            Self::Kernel(_) => egglog_runner::reduce_kernel(preamble, sexp, true),
            Self::CustomRules => egglog_runner::reduce(preamble, sexp),
        }
    }
}

pub fn build_reduction_preamble(
    base: &dyn Base,
    cost_model: &CostModel,
    rule_files: &[String],
) -> Result<(String, ReductionMode), String> {
    if rule_files.is_empty() {
        let basis = SearchBasis::parse(base.name())?;
        let path = basis.kernel_rule_path()?;
        let preamble =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        return Ok((preamble, ReductionMode::Kernel(basis)));
    }

    Ok((
        egglog_runner::assemble_preamble(base, cost_model, rule_files),
        ReductionMode::CustomRules,
    ))
}

fn stable_hash_hex(bytes: &[u8]) -> String {
    let mut hash = 0xcbf29ce484222325u64;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

fn target_context_fingerprint() -> String {
    stable_hash_hex(
        format!(
            "target-context-v1\n{}\n{}",
            target_catalog::catalog_cache_fingerprint(),
            include_str!("targets.rs")
        )
        .as_bytes(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use expr_dag::kernel_syntax::{KernelBasis, is_kernel_expr_for_basis, search_sexp_to_kernel};

    #[test]
    fn eml_search_tree_converts_to_kernel_vocabulary() {
        let converted =
            search_sexp_to_kernel("(EML (Var 0) (EML (One) (Var 1)))", KernelBasis::Eml).unwrap();
        assert_eq!(
            converted,
            "(Sub (Exp (Var0)) (Ln (Sub (Exp (Rat (bigrat (bigint 1) (bigint 1)))) (Ln (Var1)))))"
        );
        let parsed = parse(&converted).unwrap();
        assert!(is_kernel_expr_for_basis(&parsed, KernelBasis::Eml));
    }

    #[test]
    fn tt_search_tree_converts_to_kernel_vocabulary() {
        let converted =
            search_sexp_to_kernel("(T (Var 0) (Var 1) (Var 2))", KernelBasis::Tt).unwrap();
        assert_eq!(
            converted,
            "(Mul (Mul (Exp (Var0)) (Recip (Exp (Var1)))) \
             (Mul (Ln (Var2)) (Recip (Ln (Var0)))))"
        );
    }

    #[test]
    fn kernel_mode_uses_structural_cache_metadata() {
        let mode = ReductionMode::Kernel(SearchBasis::Eml);
        let current = ReductionCacheMeta {
            mode: "kernel-approx".to_string(),
            basis: "eml".to_string(),
            rule_hash: "abc".to_string(),
        };
        assert!(!mode.cache_entry_compatible(None, &current, "(Exp (Var0))"));
        assert!(!mode.cache_entry_compatible(
            Some(&ReductionCacheMeta {
                rule_hash: "def".to_string(),
                ..current.clone()
            }),
            &current,
            "(Exp (Var0))"
        ));
        assert!(!mode.cache_entry_compatible(Some(&current), &current, "(EML (Var 0) (Var 1))"));
        assert!(!mode.cache_entry_compatible(Some(&current), &current, "(Var2)"));
        assert!(mode.cache_entry_compatible(Some(&current), &current, "(Exp (Var0))"));
    }

    #[test]
    fn kernel_cache_metadata_includes_converter_fingerprint() {
        let preamble = "(rewrite dummy dummy)";
        let rule_only_hash = stable_hash_hex(preamble.as_bytes());
        let eml = ReductionMode::Kernel(SearchBasis::Eml).cache_meta("eml", preamble);
        let tt = ReductionMode::Kernel(SearchBasis::Tt).cache_meta("tt", preamble);
        let custom = ReductionMode::CustomRules.cache_meta("eml", preamble);

        assert_ne!(eml.rule_hash, rule_only_hash);
        assert_ne!(eml.rule_hash, tt.rule_hash);
        assert_ne!(custom.rule_hash, rule_only_hash);
    }

    #[test]
    fn custom_rule_cache_requires_versioned_metadata() {
        let mode = ReductionMode::CustomRules;
        let current = ReductionCacheMeta {
            mode: "custom".to_string(),
            basis: "eml".to_string(),
            rule_hash: "abc".to_string(),
        };
        assert!(!mode.cache_entry_compatible(None, &current, "(Exp (Var 0))"));
        assert!(mode.cache_entry_compatible(Some(&current), &current, "(Exp (Var 0))"));
    }
}
