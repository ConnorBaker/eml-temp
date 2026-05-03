//! Cost models for hardware-informed basis exploration.
//!
//! A cost model assigns an approximate instruction cost to each canonical
//! operation. Survey regeneration lives in `rewrite-tools survey`; generated
//! Rust code can query these models when ranking candidate bases.

use std::collections::HashMap;

mod generated {
    include!(concat!(env!("OUT_DIR"), "/cost_models_generated.rs"));
}

/// Maps constructor names to costs.
pub struct CostModel {
    costs: HashMap<String, u32>,
    default: u32,
}

impl CostModel {
    pub fn new(default: u32) -> Self {
        Self {
            costs: HashMap::new(),
            default,
        }
    }

    pub fn set(&mut self, name: &str, cost: u32) -> &mut Self {
        self.costs.insert(name.to_string(), cost);
        self
    }

    pub fn cost(&self, name: &str) -> u32 {
        self.costs.get(name).copied().unwrap_or(self.default)
    }

    fn from_generated(default: u32, entries: &[(&str, u32)]) -> Self {
        let mut model = Self::new(default);
        for &(name, cost) in entries {
            model.set(name, cost);
        }
        model
    }

    /// Uniform cost model: every constructor costs 1.
    /// Use for mathematical simplification (fewest nodes).
    pub fn uniform() -> Self {
        Self::from_generated(generated::UNIFORM_DEFAULT, generated::UNIFORM_ENTRIES)
    }

    /// CPU instruction cost model generated from survey/cost_models.json.
    pub fn cpu_instructions() -> Self {
        Self::from_generated(generated::CPU_DEFAULT, generated::CPU_ENTRIES)
    }

    /// GPU SASS instruction cost model (f64) generated from survey/cost_models.json.
    pub fn gpu_f64_instructions() -> Self {
        Self::from_generated(generated::GPU_F64_DEFAULT, generated::GPU_F64_ENTRIES)
    }

    /// GPU SASS instruction cost model (f32, SFU fast-math) generated from
    /// survey/cost_models.json.
    pub fn gpu_f32_fast() -> Self {
        Self::from_generated(
            generated::GPU_F32_FAST_DEFAULT,
            generated::GPU_F32_FAST_ENTRIES,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_models_penalize_unknown_constructors() {
        assert_eq!(CostModel::uniform().cost("__unknown__"), 1);
        assert!(CostModel::cpu_instructions().cost("__unknown__") >= 1_000_000);
        assert!(CostModel::gpu_f64_instructions().cost("__unknown__") >= 1_000_000);
        assert!(CostModel::gpu_f32_fast().cost("__unknown__") >= 1_000_000);
    }

    #[test]
    fn gpu_models_cover_codegen_binary_ops_that_used_to_default() {
        let gpu = CostModel::gpu_f64_instructions();
        assert!(gpu.cost("Ln") < 1_000_000);
        assert!(gpu.cost("Recip") < 1_000_000);
        assert!(gpu.cost("Copysign") < 1_000_000);
        assert!(gpu.cost("Remainder") < 1_000_000);

        let fast = CostModel::gpu_f32_fast();
        assert!(fast.cost("Ln") < 1_000_000);
        assert!(fast.cost("Recip") < 1_000_000);
        assert!(fast.cost("Fabs") < 1_000_000);
        assert!(fast.cost("Atan2") < 1_000_000);
        assert!(fast.cost("Copysign") < 1_000_000);
        assert!(fast.cost("Remainder") < 1_000_000);
    }

    #[test]
    fn hardware_models_cover_kernel_leaf_vocabulary() {
        for model in [
            CostModel::cpu_instructions(),
            CostModel::gpu_f64_instructions(),
            CostModel::gpu_f32_fast(),
        ] {
            for name in [
                "NegInf", "PosInf", "Undef", "Zero", "One", "Rat", "Num", "Var",
            ] {
                assert_eq!(model.cost(name), 0, "{name}");
            }
        }
    }
}
