//! Shared basis metadata for CLI, benchmark, and search dispatch.
//!
//! This is intentionally not a hot-path abstraction. It centralizes the
//! user-facing basis registry while callers still dispatch to concrete,
//! monomorphized CPU/GPU specializations after parsing.

use expr_dag::{Base, Eml, Tt};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SearchBasis {
    Eml,
    Tt,
}

impl SearchBasis {
    pub const ALL: [Self; 2] = [Self::Eml, Self::Tt];
    pub const EXPECTED: &'static str = "eml | tt";

    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "eml" => Ok(Self::Eml),
            "tt" => Ok(Self::Tt),
            other => Err(format!(
                "unknown base '{other}'; expected {}",
                Self::EXPECTED
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eml => "eml",
            Self::Tt => "tt",
        }
    }

    pub fn arity(self) -> u32 {
        match self {
            Self::Eml => 2,
            Self::Tt => 3,
        }
    }

    pub fn valid_k(self, k: u32) -> bool {
        k >= 1 && (k - 1) % self.arity() == 0
    }

    pub fn boxed_base(self) -> Box<dyn Base> {
        match self {
            Self::Eml => Box::new(Eml),
            Self::Tt => Box::new(Tt),
        }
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
    }
}
