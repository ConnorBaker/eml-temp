//! Cost models for expression extraction.
//!
//! A cost model assigns a cost to each constructor in the expression datatype.
//! The egglog extractor uses these costs to pick the cheapest equivalent form.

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

    /// GPU PTX instruction cost model (f64) generated from survey/cost_models.json.
    pub fn gpu_f64_instructions() -> Self {
        Self::from_generated(generated::GPU_F64_DEFAULT, generated::GPU_F64_ENTRIES)
    }

    /// GPU PTX instruction cost model (f32, SFU fast-math) generated from
    /// survey/cost_models.json.
    pub fn gpu_f32_fast() -> Self {
        Self::from_generated(
            generated::GPU_F32_FAST_DEFAULT,
            generated::GPU_F32_FAST_ENTRIES,
        )
    }

    /// Generate the egglog datatype declaration with these costs.
    /// `extra_constructors` allows bases to add their own (e.g., EML).
    pub fn to_egglog_datatype(&self, extra_constructors: &[(&str, &str)]) -> String {
        let mut out = String::from("(datatype Expr\n");

        // Core constructors — matches the full set needed by Herbie rules.
        // Names use mathematical conventions matching bases/bench_c/ files.
        for (name, args) in [
            // Constants and variables
            ("One", ""),
            ("Var", " i64"),
            ("Num", " i64"),
            ("E", ""),
            ("PI", ""),
            // Arithmetic
            ("Add", " Expr Expr"),
            ("Sub", " Expr Expr"),
            ("Mul", " Expr Expr"),
            ("Div", " Expr Expr"),
            ("Neg", " Expr"),
            // Exponential / logarithmic
            ("Exp", " Expr"),
            ("Log", " Expr"),
            ("Exp2", " Expr"),
            ("Log2", " Expr"),
            ("Expm1", " Expr"),
            ("Log1p", " Expr"),
            // Trigonometric
            ("Sin", " Expr"),
            ("Cos", " Expr"),
            ("Tan", " Expr"),
            ("Arcsin", " Expr"),
            ("Arccos", " Expr"),
            ("Arctan", " Expr"),
            ("Atan2", " Expr Expr"),
            // Hyperbolic
            ("Sinh", " Expr"),
            ("Cosh", " Expr"),
            ("Tanh", " Expr"),
            ("Arcsinh", " Expr"),
            ("Arccosh", " Expr"),
            ("Arctanh", " Expr"),
            // Power / root
            ("Pow", " Expr Expr"),
            ("Sqrt", " Expr"),
            ("Cbrt", " Expr"),
            // Special
            ("Erf", " Expr"),
            ("Erfc", " Expr"),
            // Floating-point
            ("Fabs", " Expr"),
            ("Fmin", " Expr Expr"),
            ("Fmax", " Expr Expr"),
            ("Copysign", " Expr Expr"),
            ("Remainder", " Expr Expr"),
            ("Fma", " Expr Expr Expr"),
            // Transparent coercion wrapping Exp/Log results
            ("Lift", " Expr"),
        ] {
            out.push_str(&format!("  ({name}{args} :cost {})\n", self.cost(name)));
        }

        // Extra constructors from the base
        for (name, args) in extra_constructors {
            out.push_str(&format!("  ({name}{args} :cost {})\n", self.cost(name)));
        }

        out.push_str(")\n\n");
        out.push_str("(constructor NegInf () Expr :unextractable)\n");
        out.push_str("(constructor PosInf () Expr :unextractable)\n");
        out
    }
}

pub fn resolve_cost_model(name: &str) -> Result<CostModel, String> {
    match name {
        "uniform" => Ok(CostModel::uniform()),
        "cpu" => Ok(CostModel::cpu_instructions()),
        "gpu_f64" => Ok(CostModel::gpu_f64_instructions()),
        "gpu_f32_fast" => Ok(CostModel::gpu_f32_fast()),
        _ => Err(format!(
            "Unknown cost model: {name}. Available: uniform, cpu, gpu_f64, gpu_f32_fast"
        )),
    }
}
