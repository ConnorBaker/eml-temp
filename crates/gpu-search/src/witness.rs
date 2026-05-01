//! Concrete witness byte alphabet shared by frontier kernels, host
//! decoding, and audits.
//!
//! This is not the same encoding as search/pilot shape bytecode:
//! search bytecode stores leaf positions plus a per-thread assignment
//! vector, while frontier witnesses store concrete basis-local leaf
//! bytes and can be replayed without extra context.

use expr_dag::kernel_syntax::KernelBasis;

/// Basis witness opcode: pop the basis arity's children, combine.
pub const OP_BASIS_WITNESS: u8 = 255;
/// OP_EML: pop two, combine.
pub const OP_EML_WITNESS: u8 = OP_BASIS_WITNESS;
/// OP_TT: pop three, combine.
pub const OP_TT_WITNESS: u8 = OP_BASIS_WITNESS;

/// Leaf-kind byte in an EML witness bytecode.
pub const LEAF_ONE: u8 = 0;
pub const LEAF_VAR0: u8 = 1;
pub const LEAF_VAR1: u8 = 2;
pub const LEAF_NEGINF: u8 = 3;

/// TT-only leaf-kind bytes. TT has a third variable, so NegInf shifts
/// from EML's byte 3 to byte 4.
pub const LEAF_TT_VAR2: u8 = 3;
pub const LEAF_TT_NEGINF: u8 = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WitnessSyntax {
    basis: KernelBasis,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WitnessLeaf {
    One,
    Var(u8),
    NegInf,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WitnessAlphabet {
    pub op_name: &'static str,
    pub arity: usize,
    pub var_count: u8,
    pub neginf_leaf: u8,
    pub op_byte: u8,
}

impl WitnessSyntax {
    #[allow(non_upper_case_globals)]
    pub const Eml: Self = Self {
        basis: KernelBasis::Eml,
    };
    #[allow(non_upper_case_globals)]
    pub const Tt: Self = Self {
        basis: KernelBasis::Tt,
    };

    pub const fn for_basis(basis: KernelBasis) -> Self {
        Self { basis }
    }

    pub const fn basis(self) -> KernelBasis {
        self.basis
    }

    pub fn alphabet(self) -> WitnessAlphabet {
        let var_count = self.basis.max_vars();
        assert!(
            var_count <= u8::MAX as usize - 2,
            "witness leaf encoding supports at most 253 variables"
        );
        WitnessAlphabet {
            op_name: self.basis.sexp_tag(),
            arity: self.basis.arity() as usize,
            var_count: var_count as u8,
            neginf_leaf: 1 + var_count as u8,
            op_byte: OP_BASIS_WITNESS,
        }
    }

    pub fn op_name(self) -> &'static str {
        self.alphabet().op_name
    }

    pub fn matches_op_name(self, name: &str) -> bool {
        self.basis.matches_sexp_tag(name)
    }

    pub fn arity(self) -> usize {
        self.alphabet().arity
    }

    pub fn var_to_leaf(self, idx: u32) -> Option<u8> {
        self.alphabet().var_to_leaf(idx)
    }

    pub fn neginf_leaf(self) -> u8 {
        self.alphabet().neginf_leaf
    }

    pub fn decode_leaf(self, leaf: u8) -> Option<WitnessLeaf> {
        self.alphabet().decode_leaf(leaf)
    }

    pub fn leaf_to_sexp(self, leaf: u8) -> String {
        self.alphabet().leaf_to_sexp(leaf)
    }
}

impl WitnessAlphabet {
    pub const fn var_to_leaf(self, idx: u32) -> Option<u8> {
        if idx < self.var_count as u32 {
            Some(1 + idx as u8)
        } else {
            None
        }
    }

    pub const fn decode_leaf(self, leaf: u8) -> Option<WitnessLeaf> {
        if leaf == LEAF_ONE {
            Some(WitnessLeaf::One)
        } else if leaf >= LEAF_VAR0 && leaf <= self.var_count {
            Some(WitnessLeaf::Var(leaf - LEAF_VAR0))
        } else if leaf == self.neginf_leaf {
            Some(WitnessLeaf::NegInf)
        } else {
            None
        }
    }

    pub fn leaf_to_sexp(self, leaf: u8) -> String {
        match self.decode_leaf(leaf) {
            Some(WitnessLeaf::One) => "(One)".to_string(),
            Some(WitnessLeaf::Var(idx)) => format!("(Var {idx})"),
            Some(WitnessLeaf::NegInf) => "(NegInf)".to_string(),
            None => "(?)".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eml_and_tt_wire_alphabets_are_distinct() {
        assert_eq!(WitnessSyntax::Eml.var_to_leaf(0), Some(LEAF_VAR0));
        assert_eq!(WitnessSyntax::Eml.var_to_leaf(1), Some(LEAF_VAR1));
        assert_eq!(WitnessSyntax::Eml.var_to_leaf(2), None);
        assert_eq!(WitnessSyntax::Eml.neginf_leaf(), LEAF_NEGINF);

        assert_eq!(WitnessSyntax::Tt.var_to_leaf(2), Some(LEAF_TT_VAR2));
        assert_eq!(WitnessSyntax::Tt.neginf_leaf(), LEAF_TT_NEGINF);
        assert_eq!(
            WitnessSyntax::Tt.decode_leaf(LEAF_TT_VAR2),
            Some(WitnessLeaf::Var(2))
        );
        assert_eq!(
            WitnessSyntax::Tt.decode_leaf(LEAF_TT_NEGINF),
            Some(WitnessLeaf::NegInf)
        );
    }
}
