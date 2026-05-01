//! Shared basis metadata for CLI, benchmark, and search dispatch.
//!
//! This is intentionally not a hot-path abstraction. It centralizes the
//! user-facing basis registry while callers still dispatch to concrete,
//! monomorphized CPU/GPU specializations after parsing.

use expr_dag::Base;
use expr_dag::kernel_syntax::KernelBasis;

macro_rules! search_basis_items {
    ($m:ident) => {
        $m! {
            (
                Eml,
                expr_dag::Eml,
                expr_dag::Eml,
                expr_dag::Eml::ARITY,
                expr_dag::Eml::UNDEF_PROPAGATES_LEFT
            ),
            (
                Tt,
                expr_dag::Tt,
                expr_dag::Tt,
                expr_dag::Tt::ARITY,
                expr_dag::Tt::UNDEF_PROPAGATES_LEFT
            ),
        }
    };
}

pub(crate) use search_basis_items;

macro_rules! search_basis_consts {
    ($(($variant:ident, $base_ty:ty, $base_expr:expr, $arity:expr, $undef_left:expr)),+ $(,)?) => {
        $(
            #[allow(non_upper_case_globals)]
            pub const $variant: Self = Self(KernelBasis::$variant);
        )+
    };
}

macro_rules! search_basis_all {
    ($(($variant:ident, $base_ty:ty, $base_expr:expr, $arity:expr, $undef_left:expr)),+ $(,)?) => {
        &[$(Self::$variant),+]
    };
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SearchBasis(KernelBasis);

impl SearchBasis {
    search_basis_items!(search_basis_consts);
    pub const ALL: &'static [Self] = search_basis_items!(search_basis_all);
    pub const EXPECTED: &'static str = KernelBasis::EXPECTED;

    pub fn parse(name: &str) -> Result<Self, String> {
        KernelBasis::parse_name(name)
            .map(Self::from_kernel_basis)
            .map_err(|_| format!("unknown base '{name}'; expected {}", Self::EXPECTED))
    }

    pub fn from_kernel_basis(basis: KernelBasis) -> Self {
        Self(basis)
    }

    pub fn as_str(self) -> &'static str {
        self.kernel_basis().as_str()
    }

    pub fn arity(self) -> u32 {
        self.kernel_basis().arity()
    }

    pub fn valid_k(self, k: u32) -> bool {
        k >= 1 && (k - 1) % self.arity() == 0
    }

    pub fn boxed_base(self) -> Box<dyn Base> {
        match self.kernel_basis() {
            KernelBasis::Eml => Box::new(expr_dag::Eml),
            KernelBasis::Tt => Box::new(expr_dag::Tt),
        }
    }

    pub fn sexp_tag(self) -> &'static str {
        self.kernel_basis().sexp_tag()
    }

    pub fn default_basis_ops(self) -> &'static [&'static str] {
        self.kernel_basis().default_basis_ops()
    }

    pub fn default_basis_leaves(self) -> &'static [&'static str] {
        self.kernel_basis().default_basis_leaves()
    }

    pub fn kernel_basis(self) -> KernelBasis {
        self.0
    }

    pub fn kernel_rule_rel(self) -> &'static str {
        self.kernel_basis().kernel_rule_rel()
    }

    pub fn kernel_rule_path(self) -> Result<std::path::PathBuf, String> {
        self.kernel_basis().kernel_rule_path()
    }
}

pub fn resolve_base(name: &str) -> Result<Box<dyn Base>, String> {
    SearchBasis::parse(name).map(SearchBasis::boxed_base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_basis_parse_name_and_arity_stay_aligned() {
        assert_eq!(SearchBasis::parse("eml"), Ok(SearchBasis::Eml));
        assert_eq!(SearchBasis::parse("tt"), Ok(SearchBasis::Tt));
        assert!(SearchBasis::parse("bogus").is_err());
        assert_eq!(SearchBasis::Eml.as_str(), "eml");
        assert_eq!(SearchBasis::Tt.as_str(), "tt");
        assert_eq!(SearchBasis::Eml.arity(), 2);
        assert_eq!(SearchBasis::Tt.arity(), 3);
        assert!(SearchBasis::Eml.valid_k(17));
        assert!(SearchBasis::Tt.valid_k(13));
        assert!(!SearchBasis::Tt.valid_k(17));
        assert_eq!(SearchBasis::Eml.sexp_tag(), "EML");
        assert_eq!(SearchBasis::Tt.sexp_tag(), "T");
        assert_eq!(SearchBasis::Eml.default_basis_ops(), ["EML"]);
        assert_eq!(SearchBasis::Tt.default_basis_ops(), ["T"]);
        assert_eq!(SearchBasis::Eml.default_basis_leaves(), ["One", "NegInf"]);
        assert_eq!(SearchBasis::Tt.default_basis_leaves(), ["One", "NegInf"]);
        assert_eq!(SearchBasis::Eml.kernel_basis(), KernelBasis::Eml);
        assert_eq!(SearchBasis::Tt.kernel_basis(), KernelBasis::Tt);
        assert_eq!(
            SearchBasis::Eml.kernel_rule_rel(),
            "bases/eml/kernel_rules.egg"
        );
        assert_eq!(SearchBasis::Tt.kernel_rule_rel(), "bases/tt/rules.egg");
    }

    #[test]
    fn search_basis_metadata_matches_boxed_base() {
        for &basis in SearchBasis::ALL {
            let base = basis.boxed_base();
            assert_eq!(basis.as_str(), base.name());
            assert_eq!(basis.arity() as usize, base.arity());
            assert_eq!(basis.sexp_tag(), base.sexp_tag());
        }
    }
}
