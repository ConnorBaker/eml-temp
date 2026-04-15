//! Cost models for expression extraction.
//!
//! A cost model assigns a cost to each constructor in the expression datatype.
//! The egglog extractor uses these costs to pick the cheapest equivalent form.

use std::collections::HashMap;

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

    /// Uniform cost model: every constructor costs 1.
    /// Use for mathematical simplification (fewest nodes).
    pub fn uniform() -> Self {
        Self::new(1)
    }

    /// CPU instruction cost model from survey data.
    /// Costs approximate the effective x86-64 instruction count.
    pub fn cpu_instructions() -> Self {
        let mut m = Self::new(1);
        // Constants and variables are free
        m.set("One", 0);
        m.set("Var", 0);
        // Hardware arithmetic (1-2 instructions)
        m.set("Add", 2);
        m.set("Sub", 2);
        m.set("Mul", 2);
        m.set("Div", 2);
        m.set("Neg", 2);
        // Hardware special
        m.set("Sqrt", 6);
        m.set("Fma", 2);
        // Software transcendental (glibc FMA-optimized, f64)
        m.set("Exp", 136);
        m.set("Log", 157);
        m.set("Sin", 462);
        m.set("Cos", 467);
        m.set("Tan", 487);
        m.set("Asin", 468);
        m.set("Acos", 469);
        m.set("Atan", 236);
        m.set("Sinh", 127);
        m.set("Cosh", 36);
        m.set("Tanh", 110);
        m.set("Pow", 454);
        m.set("Exp2", 42);
        m.set("Log2", 161);
        m.set("Log10", 33);
        m.set("Erf", 372);
        m
    }

    /// GPU PTX instruction cost model (f64).
    pub fn gpu_f64_instructions() -> Self {
        let mut m = Self::new(1);
        m.set("One", 0);
        m.set("Var", 0);
        m.set("Add", 5);
        m.set("Sub", 5);
        m.set("Mul", 5);
        m.set("Div", 5);
        m.set("Neg", 4);
        m.set("Sqrt", 4);
        m.set("Exp", 62);
        m.set("Log", 83);
        m.set("Sin", 61);
        m.set("Cos", 62);
        m.set("Tan", 84);
        m.set("Sinh", 93);
        m.set("Cosh", 60);
        m.set("Tanh", 87);
        m.set("Pow", 98);
        m.set("Exp2", 64);
        m.set("Log2", 86);
        m.set("Erf", 99);
        m
    }

    /// GPU PTX instruction cost model (f32, SFU fast-math).
    pub fn gpu_f32_fast() -> Self {
        let mut m = Self::new(1);
        m.set("One", 0);
        m.set("Var", 0);
        m.set("Add", 5);
        m.set("Sub", 5);
        m.set("Mul", 5);
        m.set("Div", 5);
        m.set("Neg", 4);
        m.set("Sqrt", 4);
        m.set("Exp", 5);
        m.set("Log", 5);
        m.set("Sin", 4);
        m.set("Cos", 4);
        m.set("Tan", 6);
        m.set("Pow", 7);
        m
    }

    /// Generate the egglog datatype declaration with these costs.
    /// `extra_constructors` allows bases to add their own (e.g., EML).
    pub fn to_egglog_datatype(&self, extra_constructors: &[(&str, &str)]) -> String {
        let mut out = String::from("(datatype Expr\n");

        // Core constructors
        for (name, args) in [
            ("One", ""),
            ("Var", " i64"),
            ("Exp", " Expr"),
            ("Log", " Expr"),
            ("Neg", " Expr"),
            ("Add", " Expr Expr"),
            ("Sub", " Expr Expr"),
            ("Mul", " Expr Expr"),
            ("Div", " Expr Expr"),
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
