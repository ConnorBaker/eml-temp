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
        let mut m = Self::new(1);
        m.set("Lift", 0); // Lift is transparent coercion
        m
    }

    /// CPU instruction cost model from survey data (survey/cpu/results.csv).
    /// Costs approximate the effective x86-64 instruction count.
    pub fn cpu_instructions() -> Self {
        let mut m = Self::new(1);
        // Constants and variables are free
        m.set("One", 0);
        m.set("Var", 0);
        m.set("Num", 0);
        m.set("E", 0);
        m.set("PI", 0);
        // Hardware arithmetic (1-2 instructions)
        m.set("Add", 2);
        m.set("Sub", 2);
        m.set("Mul", 2);
        m.set("Div", 2);
        m.set("Neg", 2);
        m.set("Fabs", 2);
        // Hardware special
        m.set("Sqrt", 6);
        m.set("Fma", 2);
        // Software transcendental (glibc FMA-optimized, f64)
        m.set("Exp", 136);
        m.set("Log", 157);
        m.set("Exp2", 42);
        m.set("Log2", 161);
        m.set("Expm1", 278);
        m.set("Log1p", 219);
        m.set("Sin", 462);
        m.set("Cos", 467);
        m.set("Tan", 487);
        m.set("Arcsin", 468);
        m.set("Arccos", 469);
        m.set("Arctan", 236);
        m.set("Atan2", 647);
        m.set("Sinh", 127);
        m.set("Cosh", 36);
        m.set("Tanh", 110);
        m.set("Arcsinh", 102);
        m.set("Arccosh", 15);
        m.set("Arctanh", 76);
        m.set("Pow", 454);
        m.set("Cbrt", 102);
        m.set("Erf", 372);
        m.set("Erfc", 407);
        // Library calls without survey data
        m.set("Fmin", 23);
        m.set("Fmax", 23);
        m.set("Copysign", 2);
        m.set("Remainder", 25);
        m.set("Lift", 0);
        m
    }

    /// GPU PTX instruction cost model (f64, from survey/gpu/results.csv).
    pub fn gpu_f64_instructions() -> Self {
        let mut m = Self::new(1);
        m.set("One", 0);
        m.set("Var", 0);
        m.set("Num", 0);
        m.set("E", 0);
        m.set("PI", 0);
        m.set("Add", 5);
        m.set("Sub", 5);
        m.set("Mul", 5);
        m.set("Div", 5);
        m.set("Neg", 4);
        m.set("Fabs", 4);
        m.set("Sqrt", 4);
        m.set("Fma", 6);
        m.set("Exp", 62);
        m.set("Log", 83);
        m.set("Exp2", 64);
        m.set("Log2", 86);
        m.set("Expm1", 69);
        m.set("Log1p", 116);
        m.set("Sin", 61);
        m.set("Cos", 62);
        m.set("Tan", 84);
        m.set("Arcsin", 99);
        m.set("Arccos", 117);
        m.set("Arctan", 65);
        m.set("Atan2", 97);
        m.set("Sinh", 93);
        m.set("Cosh", 60);
        m.set("Tanh", 87);
        m.set("Arcsinh", 230);
        m.set("Arccosh", 221);
        m.set("Arctanh", 128);
        m.set("Pow", 98);
        m.set("Cbrt", 61);
        m.set("Erf", 99);
        m.set("Erfc", 147);
        m.set("Fmin", 5);
        m.set("Fmax", 5);
        m.set("Lift", 0);
        m
    }

    /// GPU PTX instruction cost model (f32, SFU fast-math).
    pub fn gpu_f32_fast() -> Self {
        let mut m = Self::new(1);
        m.set("One", 0);
        m.set("Var", 0);
        m.set("Num", 0);
        m.set("Add", 5);
        m.set("Sub", 5);
        m.set("Mul", 5);
        m.set("Div", 5);
        m.set("Neg", 4);
        m.set("Sqrt", 4);
        m.set("Fma", 6);
        m.set("Exp", 5);
        m.set("Log", 5);
        m.set("Sin", 4);
        m.set("Cos", 4);
        m.set("Tan", 6);
        m.set("Pow", 7);
        m.set("Lift", 0);
        m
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
