//! Offline survey regeneration for cost-model artifacts.

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const SURVEY_SCHEMA_VERSION: u32 = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub enum SurveyTarget {
    All,
    Cpu,
    Gpu,
}

#[derive(Debug, Serialize, Deserialize)]
struct SurveyArtifacts {
    schema_version: u32,
    #[serde(default)]
    surveys: BTreeMap<String, SurveyData>,
    #[serde(default)]
    models: BTreeMap<String, StoredCostModel>,
}

impl Default for SurveyArtifacts {
    fn default() -> Self {
        Self {
            schema_version: SURVEY_SCHEMA_VERSION,
            surveys: BTreeMap::new(),
            models: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct SurveyData {
    #[serde(default)]
    metadata: BTreeMap<String, String>,
    #[serde(default)]
    measurements: Vec<Measurement>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Measurement {
    function: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    constructor: Option<String>,
    precision: String,
    instructions: u32,
    hardware: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredCostModel {
    default: u32,
    entries: BTreeMap<String, u32>,
}

#[derive(Clone, Copy)]
struct CpuSpec {
    function: &'static str,
    constructor: Option<&'static str>,
    expr: &'static str,
    signature: &'static str,
}

const CPU_SPECS: &[CpuSpec] = &[
    CpuSpec {
        function: "add",
        constructor: Some("Add"),
        expr: "a + b",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "sub",
        constructor: Some("Sub"),
        expr: "a - b",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "mul",
        constructor: Some("Mul"),
        expr: "a * b",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "div",
        constructor: Some("Div"),
        expr: "a / b",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "recip",
        constructor: Some("Recip"),
        expr: "1.0 / a",
        signature: "double a",
    },
    CpuSpec {
        function: "neg",
        constructor: Some("Neg"),
        expr: "-a",
        signature: "double a",
    },
    CpuSpec {
        function: "fma",
        constructor: Some("Fma"),
        expr: "fma(a, b, c)",
        signature: "double a, double b, double c",
    },
    CpuSpec {
        function: "fabs",
        constructor: Some("Fabs"),
        expr: "fabs(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "copysign",
        constructor: Some("Copysign"),
        expr: "copysign(a, b)",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "fmin",
        constructor: Some("Fmin"),
        expr: "fmin(a, b)",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "fmax",
        constructor: Some("Fmax"),
        expr: "fmax(a, b)",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "fdim",
        constructor: None,
        expr: "fdim(a, b)",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "remainder",
        constructor: Some("Remainder"),
        expr: "remainder(a, b)",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "fmod",
        constructor: None,
        expr: "fmod(a, b)",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "ceil",
        constructor: None,
        expr: "ceil(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "floor",
        constructor: None,
        expr: "floor(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "round",
        constructor: None,
        expr: "round(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "trunc",
        constructor: None,
        expr: "trunc(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "rint",
        constructor: None,
        expr: "rint(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "nearbyint",
        constructor: None,
        expr: "nearbyint(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "sqrt",
        constructor: Some("Sqrt"),
        expr: "sqrt(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "exp",
        constructor: Some("Exp"),
        expr: "exp(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "exp2",
        constructor: Some("Exp2"),
        expr: "exp2(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "expm1",
        constructor: Some("Expm1"),
        expr: "expm1(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "log",
        constructor: Some("Log"),
        expr: "log(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "log2",
        constructor: Some("Log2"),
        expr: "log2(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "log10",
        constructor: None,
        expr: "log10(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "log1p",
        constructor: Some("Log1p"),
        expr: "log1p(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "sin",
        constructor: Some("Sin"),
        expr: "sin(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "cos",
        constructor: Some("Cos"),
        expr: "cos(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "tan",
        constructor: Some("Tan"),
        expr: "tan(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "asin",
        constructor: Some("Arcsin"),
        expr: "asin(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "acos",
        constructor: Some("Arccos"),
        expr: "acos(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "atan",
        constructor: Some("Arctan"),
        expr: "atan(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "atan2",
        constructor: Some("Atan2"),
        expr: "atan2(a, b)",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "sinh",
        constructor: Some("Sinh"),
        expr: "sinh(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "cosh",
        constructor: Some("Cosh"),
        expr: "cosh(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "tanh",
        constructor: Some("Tanh"),
        expr: "tanh(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "asinh",
        constructor: Some("Arcsinh"),
        expr: "asinh(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "acosh",
        constructor: Some("Arccosh"),
        expr: "acosh(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "atanh",
        constructor: Some("Arctanh"),
        expr: "atanh(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "pow",
        constructor: Some("Pow"),
        expr: "pow(a, b)",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "cbrt",
        constructor: Some("Cbrt"),
        expr: "cbrt(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "hypot",
        constructor: None,
        expr: "hypot(a, b)",
        signature: "double a, double b",
    },
    CpuSpec {
        function: "erf",
        constructor: Some("Erf"),
        expr: "erf(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "erfc",
        constructor: Some("Erfc"),
        expr: "erfc(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "tgamma",
        constructor: None,
        expr: "tgamma(a)",
        signature: "double a",
    },
    CpuSpec {
        function: "lgamma",
        constructor: None,
        expr: "lgamma(a)",
        signature: "double a",
    },
];

#[derive(Clone, Copy)]
enum Precision {
    F64,
    F32,
    F32Fast,
}

impl Precision {
    fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::F32 => "f32",
            Self::F32Fast => "f32_fast",
        }
    }
}

#[derive(Clone, Copy)]
struct GpuSpec {
    symbol: &'static str,
    function: &'static str,
    constructor: Option<&'static str>,
    precision: Precision,
    return_ty: &'static str,
    params: &'static str,
    body: &'static str,
}

const GPU_SPECS: &[GpuSpec] = &[
    GpuSpec {
        symbol: "d_add",
        function: "add",
        constructor: Some("Add"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a, double b",
        body: "return a + b;",
    },
    GpuSpec {
        symbol: "f_addf",
        function: "addf",
        constructor: Some("Add"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a, float b",
        body: "return a + b;",
    },
    GpuSpec {
        symbol: "d_sub",
        function: "sub",
        constructor: Some("Sub"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a, double b",
        body: "return a - b;",
    },
    GpuSpec {
        symbol: "f_subf",
        function: "subf",
        constructor: Some("Sub"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a, float b",
        body: "return a - b;",
    },
    GpuSpec {
        symbol: "d_mul",
        function: "mul",
        constructor: Some("Mul"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a, double b",
        body: "return a * b;",
    },
    GpuSpec {
        symbol: "f_mulf",
        function: "mulf",
        constructor: Some("Mul"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a, float b",
        body: "return a * b;",
    },
    GpuSpec {
        symbol: "d_div",
        function: "div",
        constructor: Some("Div"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a, double b",
        body: "return a / b;",
    },
    GpuSpec {
        symbol: "f_divf",
        function: "divf",
        constructor: Some("Div"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a, float b",
        body: "return a / b;",
    },
    GpuSpec {
        symbol: "f___divf",
        function: "divf",
        constructor: Some("Div"),
        precision: Precision::F32Fast,
        return_ty: "float",
        params: "float a, float b",
        body: "return __fdividef(a, b);",
    },
    GpuSpec {
        symbol: "d_recip",
        function: "recip",
        constructor: Some("Recip"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return 1.0 / a;",
    },
    GpuSpec {
        symbol: "f_recipf",
        function: "recipf",
        constructor: Some("Recip"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return 1.0f / a;",
    },
    GpuSpec {
        symbol: "f___recipf",
        function: "recipf",
        constructor: Some("Recip"),
        precision: Precision::F32Fast,
        return_ty: "float",
        params: "float a",
        body: "return __fdividef(1.0f, a);",
    },
    GpuSpec {
        symbol: "d_neg",
        function: "neg",
        constructor: Some("Neg"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return -a;",
    },
    GpuSpec {
        symbol: "f_negf",
        function: "negf",
        constructor: Some("Neg"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return -a;",
    },
    GpuSpec {
        symbol: "d_fma",
        function: "fma",
        constructor: Some("Fma"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a, double b, double c",
        body: "return fma(a, b, c);",
    },
    GpuSpec {
        symbol: "f_fmaf",
        function: "fmaf",
        constructor: Some("Fma"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a, float b, float c",
        body: "return fmaf(a, b, c);",
    },
    GpuSpec {
        symbol: "d_fabs",
        function: "fabs",
        constructor: Some("Fabs"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return fabs(a);",
    },
    GpuSpec {
        symbol: "f_fabsf",
        function: "fabsf",
        constructor: Some("Fabs"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return fabsf(a);",
    },
    GpuSpec {
        symbol: "d_copysign",
        function: "copysign",
        constructor: Some("Copysign"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a, double b",
        body: "return copysign(a, b);",
    },
    GpuSpec {
        symbol: "f_copysignf",
        function: "copysignf",
        constructor: Some("Copysign"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a, float b",
        body: "return copysignf(a, b);",
    },
    GpuSpec {
        symbol: "d_fmin",
        function: "fmin",
        constructor: Some("Fmin"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a, double b",
        body: "return fmin(a, b);",
    },
    GpuSpec {
        symbol: "f_fminf",
        function: "fminf",
        constructor: Some("Fmin"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a, float b",
        body: "return fminf(a, b);",
    },
    GpuSpec {
        symbol: "d_fmax",
        function: "fmax",
        constructor: Some("Fmax"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a, double b",
        body: "return fmax(a, b);",
    },
    GpuSpec {
        symbol: "f_fmaxf",
        function: "fmaxf",
        constructor: Some("Fmax"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a, float b",
        body: "return fmaxf(a, b);",
    },
    GpuSpec {
        symbol: "d_remainder",
        function: "remainder",
        constructor: Some("Remainder"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a, double b",
        body: "return remainder(a, b);",
    },
    GpuSpec {
        symbol: "f_remainderf",
        function: "remainderf",
        constructor: Some("Remainder"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a, float b",
        body: "return remainderf(a, b);",
    },
    GpuSpec {
        symbol: "d_ceil",
        function: "ceil",
        constructor: None,
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return ceil(a);",
    },
    GpuSpec {
        symbol: "f_ceilf",
        function: "ceilf",
        constructor: None,
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return ceilf(a);",
    },
    GpuSpec {
        symbol: "d_floor",
        function: "floor",
        constructor: None,
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return floor(a);",
    },
    GpuSpec {
        symbol: "f_floorf",
        function: "floorf",
        constructor: None,
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return floorf(a);",
    },
    GpuSpec {
        symbol: "d_round",
        function: "round",
        constructor: None,
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return round(a);",
    },
    GpuSpec {
        symbol: "f_roundf",
        function: "roundf",
        constructor: None,
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return roundf(a);",
    },
    GpuSpec {
        symbol: "d_trunc",
        function: "trunc",
        constructor: None,
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return trunc(a);",
    },
    GpuSpec {
        symbol: "f_truncf",
        function: "truncf",
        constructor: None,
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return truncf(a);",
    },
    GpuSpec {
        symbol: "d_rint",
        function: "rint",
        constructor: None,
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return rint(a);",
    },
    GpuSpec {
        symbol: "f_rintf",
        function: "rintf",
        constructor: None,
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return rintf(a);",
    },
    GpuSpec {
        symbol: "d_sqrt",
        function: "sqrt",
        constructor: Some("Sqrt"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return sqrt(a);",
    },
    GpuSpec {
        symbol: "f_sqrtf",
        function: "sqrtf",
        constructor: Some("Sqrt"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return sqrtf(a);",
    },
    GpuSpec {
        symbol: "d_rsqrt",
        function: "rsqrt",
        constructor: None,
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return rsqrt(a);",
    },
    GpuSpec {
        symbol: "f_rsqrtf",
        function: "rsqrtf",
        constructor: None,
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return rsqrtf(a);",
    },
    GpuSpec {
        symbol: "d_exp",
        function: "exp",
        constructor: Some("Exp"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return exp(a);",
    },
    GpuSpec {
        symbol: "f_expf",
        function: "expf",
        constructor: Some("Exp"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return expf(a);",
    },
    GpuSpec {
        symbol: "f___expf",
        function: "expf",
        constructor: Some("Exp"),
        precision: Precision::F32Fast,
        return_ty: "float",
        params: "float a",
        body: "return __expf(a);",
    },
    GpuSpec {
        symbol: "d_exp2",
        function: "exp2",
        constructor: Some("Exp2"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return exp2(a);",
    },
    GpuSpec {
        symbol: "f_exp2f",
        function: "exp2f",
        constructor: Some("Exp2"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return exp2f(a);",
    },
    GpuSpec {
        symbol: "d_expm1",
        function: "expm1",
        constructor: Some("Expm1"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return expm1(a);",
    },
    GpuSpec {
        symbol: "f_expm1f",
        function: "expm1f",
        constructor: Some("Expm1"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return expm1f(a);",
    },
    GpuSpec {
        symbol: "d_log",
        function: "log",
        constructor: Some("Log"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return log(a);",
    },
    GpuSpec {
        symbol: "f_logf",
        function: "logf",
        constructor: Some("Log"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return logf(a);",
    },
    GpuSpec {
        symbol: "f___logf",
        function: "logf",
        constructor: Some("Log"),
        precision: Precision::F32Fast,
        return_ty: "float",
        params: "float a",
        body: "return __logf(a);",
    },
    GpuSpec {
        symbol: "d_log2",
        function: "log2",
        constructor: Some("Log2"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return log2(a);",
    },
    GpuSpec {
        symbol: "f_log2f",
        function: "log2f",
        constructor: Some("Log2"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return log2f(a);",
    },
    GpuSpec {
        symbol: "d_log10",
        function: "log10",
        constructor: None,
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return log10(a);",
    },
    GpuSpec {
        symbol: "f_log10f",
        function: "log10f",
        constructor: None,
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return log10f(a);",
    },
    GpuSpec {
        symbol: "d_log1p",
        function: "log1p",
        constructor: Some("Log1p"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return log1p(a);",
    },
    GpuSpec {
        symbol: "f_log1pf",
        function: "log1pf",
        constructor: Some("Log1p"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return log1pf(a);",
    },
    GpuSpec {
        symbol: "d_sin",
        function: "sin",
        constructor: Some("Sin"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return sin(a);",
    },
    GpuSpec {
        symbol: "f_sinf",
        function: "sinf",
        constructor: Some("Sin"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return sinf(a);",
    },
    GpuSpec {
        symbol: "f___sinf",
        function: "sinf",
        constructor: Some("Sin"),
        precision: Precision::F32Fast,
        return_ty: "float",
        params: "float a",
        body: "return __sinf(a);",
    },
    GpuSpec {
        symbol: "d_cos",
        function: "cos",
        constructor: Some("Cos"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return cos(a);",
    },
    GpuSpec {
        symbol: "f_cosf",
        function: "cosf",
        constructor: Some("Cos"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return cosf(a);",
    },
    GpuSpec {
        symbol: "f___cosf",
        function: "cosf",
        constructor: Some("Cos"),
        precision: Precision::F32Fast,
        return_ty: "float",
        params: "float a",
        body: "return __cosf(a);",
    },
    GpuSpec {
        symbol: "d_tan",
        function: "tan",
        constructor: Some("Tan"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return tan(a);",
    },
    GpuSpec {
        symbol: "f_tanf",
        function: "tanf",
        constructor: Some("Tan"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return tanf(a);",
    },
    GpuSpec {
        symbol: "f___tanf",
        function: "tanf",
        constructor: Some("Tan"),
        precision: Precision::F32Fast,
        return_ty: "float",
        params: "float a",
        body: "return __tanf(a);",
    },
    GpuSpec {
        symbol: "d_sincos",
        function: "sincos",
        constructor: None,
        precision: Precision::F64,
        return_ty: "void",
        params: "double a, double *s, double *c",
        body: "sincos(a, s, c);",
    },
    GpuSpec {
        symbol: "f_sincosf",
        function: "sincosf",
        constructor: None,
        precision: Precision::F32,
        return_ty: "void",
        params: "float a, float *s, float *c",
        body: "sincosf(a, s, c);",
    },
    GpuSpec {
        symbol: "f___sincosf",
        function: "sincosf",
        constructor: None,
        precision: Precision::F32Fast,
        return_ty: "void",
        params: "float a, float *s, float *c",
        body: "__sincosf(a, s, c);",
    },
    GpuSpec {
        symbol: "d_asin",
        function: "asin",
        constructor: Some("Arcsin"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return asin(a);",
    },
    GpuSpec {
        symbol: "f_asinf",
        function: "asinf",
        constructor: Some("Arcsin"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return asinf(a);",
    },
    GpuSpec {
        symbol: "d_acos",
        function: "acos",
        constructor: Some("Arccos"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return acos(a);",
    },
    GpuSpec {
        symbol: "f_acosf",
        function: "acosf",
        constructor: Some("Arccos"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return acosf(a);",
    },
    GpuSpec {
        symbol: "d_atan",
        function: "atan",
        constructor: Some("Arctan"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return atan(a);",
    },
    GpuSpec {
        symbol: "f_atanf",
        function: "atanf",
        constructor: Some("Arctan"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return atanf(a);",
    },
    GpuSpec {
        symbol: "d_atan2",
        function: "atan2",
        constructor: Some("Atan2"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a, double b",
        body: "return atan2(a, b);",
    },
    GpuSpec {
        symbol: "f_atan2f",
        function: "atan2f",
        constructor: Some("Atan2"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a, float b",
        body: "return atan2f(a, b);",
    },
    GpuSpec {
        symbol: "d_sinh",
        function: "sinh",
        constructor: Some("Sinh"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return sinh(a);",
    },
    GpuSpec {
        symbol: "f_sinhf",
        function: "sinhf",
        constructor: Some("Sinh"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return sinhf(a);",
    },
    GpuSpec {
        symbol: "d_cosh",
        function: "cosh",
        constructor: Some("Cosh"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return cosh(a);",
    },
    GpuSpec {
        symbol: "f_coshf",
        function: "coshf",
        constructor: Some("Cosh"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return coshf(a);",
    },
    GpuSpec {
        symbol: "d_tanh",
        function: "tanh",
        constructor: Some("Tanh"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return tanh(a);",
    },
    GpuSpec {
        symbol: "f_tanhf",
        function: "tanhf",
        constructor: Some("Tanh"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return tanhf(a);",
    },
    GpuSpec {
        symbol: "d_asinh",
        function: "asinh",
        constructor: Some("Arcsinh"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return asinh(a);",
    },
    GpuSpec {
        symbol: "f_asinhf",
        function: "asinhf",
        constructor: Some("Arcsinh"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return asinhf(a);",
    },
    GpuSpec {
        symbol: "d_acosh",
        function: "acosh",
        constructor: Some("Arccosh"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return acosh(a);",
    },
    GpuSpec {
        symbol: "f_acoshf",
        function: "acoshf",
        constructor: Some("Arccosh"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return acoshf(a);",
    },
    GpuSpec {
        symbol: "d_atanh",
        function: "atanh",
        constructor: Some("Arctanh"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return atanh(a);",
    },
    GpuSpec {
        symbol: "f_atanhf",
        function: "atanhf",
        constructor: Some("Arctanh"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return atanhf(a);",
    },
    GpuSpec {
        symbol: "d_pow",
        function: "pow",
        constructor: Some("Pow"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a, double b",
        body: "return pow(a, b);",
    },
    GpuSpec {
        symbol: "f_powf",
        function: "powf",
        constructor: Some("Pow"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a, float b",
        body: "return powf(a, b);",
    },
    GpuSpec {
        symbol: "f___powf",
        function: "powf",
        constructor: Some("Pow"),
        precision: Precision::F32Fast,
        return_ty: "float",
        params: "float a, float b",
        body: "return __powf(a, b);",
    },
    GpuSpec {
        symbol: "d_cbrt",
        function: "cbrt",
        constructor: Some("Cbrt"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return cbrt(a);",
    },
    GpuSpec {
        symbol: "f_cbrtf",
        function: "cbrtf",
        constructor: Some("Cbrt"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return cbrtf(a);",
    },
    GpuSpec {
        symbol: "d_hypot",
        function: "hypot",
        constructor: None,
        precision: Precision::F64,
        return_ty: "double",
        params: "double a, double b",
        body: "return hypot(a, b);",
    },
    GpuSpec {
        symbol: "f_hypotf",
        function: "hypotf",
        constructor: None,
        precision: Precision::F32,
        return_ty: "float",
        params: "float a, float b",
        body: "return hypotf(a, b);",
    },
    GpuSpec {
        symbol: "d_erf",
        function: "erf",
        constructor: Some("Erf"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return erf(a);",
    },
    GpuSpec {
        symbol: "f_erff",
        function: "erff",
        constructor: Some("Erf"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return erff(a);",
    },
    GpuSpec {
        symbol: "d_erfc",
        function: "erfc",
        constructor: Some("Erfc"),
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return erfc(a);",
    },
    GpuSpec {
        symbol: "f_erfcf",
        function: "erfcf",
        constructor: Some("Erfc"),
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return erfcf(a);",
    },
    GpuSpec {
        symbol: "d_tgamma",
        function: "tgamma",
        constructor: None,
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return tgamma(a);",
    },
    GpuSpec {
        symbol: "f_tgammaf",
        function: "tgammaf",
        constructor: None,
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return tgammaf(a);",
    },
    GpuSpec {
        symbol: "d_lgamma",
        function: "lgamma",
        constructor: None,
        precision: Precision::F64,
        return_ty: "double",
        params: "double a",
        body: "return lgamma(a);",
    },
    GpuSpec {
        symbol: "f_lgammaf",
        function: "lgammaf",
        constructor: None,
        precision: Precision::F32,
        return_ty: "float",
        params: "float a",
        body: "return lgammaf(a);",
    },
];

const CPU_ARITHMETIC: &[&str] = &["add", "sub", "mul", "div", "neg"];

const UNKNOWN_HARDWARE_COST: u32 = 1_000_000;

const GPU_NUMERIC_SASS_OP_PREFIXES: &[&str] = &[
    "DADD", "FADD", "DMUL", "FMUL", "DSET", "FSET", "DSETP", "FSETP", "DFMA", "FFMA", "DMNMX",
    "FMNMX", "MUFU", "RRO", "FSEL", "DSEL", "F2F", "F2I", "I2F", "D2F", "F2D", "D2I", "I2D",
    "LOP3",
];

pub fn cmd_survey(target: SurveyTarget, out: &str, gpu_arch: &str) -> Result<()> {
    let out_path = Path::new(out);
    let mut artifacts = load_artifacts(out_path)?;
    artifacts.schema_version = SURVEY_SCHEMA_VERSION;
    artifacts
        .models
        .insert("uniform".to_string(), uniform_model());

    match target {
        SurveyTarget::All | SurveyTarget::Cpu => {
            let cpu = measure_cpu()?;
            let model = build_cpu_model(&cpu.measurements)?;
            artifacts.surveys.insert("cpu".to_string(), cpu);
            artifacts.models.insert("cpu".to_string(), model);
        }
        SurveyTarget::Gpu => {}
    }

    match target {
        SurveyTarget::All | SurveyTarget::Gpu => {
            let gpu = measure_gpu(gpu_arch)?;
            let gpu_f64 = build_gpu_f64_model(&gpu.measurements)?;
            let gpu_f32_fast = build_gpu_f32_fast_model(&gpu.measurements)?;
            artifacts.surveys.insert("gpu".to_string(), gpu);
            artifacts.models.insert("gpu_f64".to_string(), gpu_f64);
            artifacts
                .models
                .insert("gpu_f32_fast".to_string(), gpu_f32_fast);
        }
        SurveyTarget::Cpu => {}
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
    }

    let json = serde_json::to_string_pretty(&artifacts).context("serializing survey JSON")?;
    fs::write(out_path, format!("{json}\n"))
        .with_context(|| format!("writing {}", out_path.display()))?;
    println!("Wrote {}", out_path.display());
    Ok(())
}

fn load_artifacts(path: &Path) -> Result<SurveyArtifacts> {
    if !path.exists() {
        return Ok(SurveyArtifacts::default());
    }
    let json = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let artifacts: SurveyArtifacts =
        serde_json::from_str(&json).with_context(|| format!("parsing {}", path.display()))?;
    if artifacts.schema_version != SURVEY_SCHEMA_VERSION {
        return Ok(SurveyArtifacts::default());
    }
    Ok(artifacts)
}

fn measure_cpu() -> Result<SurveyData> {
    ensure_command("gcc")?;
    ensure_command("objdump")?;

    let gcc_version = first_line(command_stdout(
        Command::new("gcc").arg("--version"),
        "gcc --version",
    )?);
    let libm_path = resolve_libm_path()?;
    let objdump = command_stdout(
        Command::new("objdump").arg("-d").arg(&libm_path),
        "objdump -d libm",
    )?;
    let symbol_counts = parse_objdump_symbol_counts(&objdump);

    let tempdir = TempDir::new("cpu-survey")?;
    let c_path = tempdir.path().join("test.c");
    let asm_path = tempdir.path().join("test.s");
    let mut measurements = Vec::with_capacity(CPU_SPECS.len());

    for spec in CPU_SPECS {
        let source = format!(
            "#include <math.h>\n\
             double test({}) {{ return {}; }}\n",
            spec.signature, spec.expr
        );
        fs::write(&c_path, source).with_context(|| format!("writing {}", c_path.display()))?;
        run_status(
            Command::new("gcc")
                .arg("-O2")
                .arg("-mfma")
                .arg("-S")
                .arg("-o")
                .arg(&asm_path)
                .arg(&c_path)
                .arg("-lm"),
            &format!("gcc -O2 -mfma -S {}", c_path.display()),
        )?;
        let asm = fs::read_to_string(&asm_path)
            .with_context(|| format!("reading {}", asm_path.display()))?;
        let body = extract_asm_body(&asm, "test")
            .with_context(|| format!("extracting test body for {}", spec.function))?;
        let gcc_insns = count_asm_instructions(&body);
        let hardware = classify_cpu_hardware(&body);
        let effective = if CPU_ARITHMETIC.contains(&spec.function) || hardware.starts_with("yes:") {
            gcc_insns
        } else {
            count_libm_instructions(&symbol_counts, spec.function).unwrap_or(gcc_insns)
        };

        measurements.push(Measurement {
            function: spec.function.to_string(),
            constructor: spec.constructor.map(ToString::to_string),
            precision: "f64".to_string(),
            instructions: effective,
            hardware,
        });
    }

    let mut metadata = BTreeMap::new();
    metadata.insert("gcc_version".to_string(), gcc_version);
    metadata.insert(
        "libm".to_string(),
        libm_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string(),
    );
    metadata.insert(
        "instruction_metric".to_string(),
        "assembly_body_instructions_excluding_ret_and_padding".to_string(),
    );

    Ok(SurveyData {
        metadata,
        measurements,
    })
}

fn measure_gpu(arch: &str) -> Result<SurveyData> {
    ensure_command("nvcc")?;
    ensure_command("nvdisasm")?;

    let nvcc_version = command_stdout(Command::new("nvcc").arg("--version"), "nvcc --version")?;
    let nvdisasm_version = command_stdout(
        Command::new("nvdisasm").arg("--version"),
        "nvdisasm --version",
    )?;
    let tempdir = TempDir::new("gpu-survey")?;
    let cu_path = tempdir.path().join("gpu_math.cu");
    let cubin_path = tempdir.path().join("gpu_math.cubin");

    fs::write(&cu_path, render_gpu_source())
        .with_context(|| format!("writing {}", cu_path.display()))?;
    run_status(
        Command::new("nvcc")
            .arg("--cubin")
            .arg("--device-c")
            .arg("-arch")
            .arg(arch)
            .arg("-o")
            .arg(&cubin_path)
            .arg(&cu_path),
        &format!("nvcc --cubin --device-c -arch {arch} {}", cu_path.display()),
    )?;

    let sass = command_stdout(
        Command::new("nvdisasm").arg(&cubin_path),
        &format!("nvdisasm {}", cubin_path.display()),
    )?;
    let mut measurements = Vec::with_capacity(GPU_SPECS.len());

    for spec in GPU_SPECS {
        let (op_histogram, sass_calls) = sass_op_histogram_with_callees(&sass, spec.symbol)
            .with_context(|| format!("extracting SASS for {}", spec.symbol))?;
        let instructions = op_histogram.values().copied().sum();
        measurements.push(Measurement {
            function: spec.function.to_string(),
            constructor: spec.constructor.map(ToString::to_string),
            precision: spec.precision.as_str().to_string(),
            instructions,
            hardware: classify_gpu_hardware(&op_histogram, !sass_calls.is_empty()),
        });
    }

    let mut metadata = BTreeMap::new();
    metadata.insert("nvcc_version".to_string(), first_line(nvcc_version));
    metadata.insert("nvdisasm_version".to_string(), first_line(nvdisasm_version));
    metadata.insert("arch".to_string(), arch.to_string());
    metadata.insert(
        "instruction_metric".to_string(),
        "recursive_sass_body_instructions_excluding_ret_and_padding".to_string(),
    );

    Ok(SurveyData {
        metadata,
        measurements,
    })
}

#[derive(Clone, Copy)]
struct ModelEntrySpec {
    constructor: &'static str,
    function: &'static str,
    precision: &'static str,
}

macro_rules! model_entry {
    ($constructor:literal, $function:literal, $precision:literal) => {
        ModelEntrySpec {
            constructor: $constructor,
            function: $function,
            precision: $precision,
        }
    };
}

const F64_MODEL_ENTRIES: &[ModelEntrySpec] = &[
    model_entry!("Add", "add", "f64"),
    model_entry!("Sub", "sub", "f64"),
    model_entry!("Mul", "mul", "f64"),
    model_entry!("Div", "div", "f64"),
    model_entry!("Recip", "recip", "f64"),
    model_entry!("Neg", "neg", "f64"),
    model_entry!("Fabs", "fabs", "f64"),
    model_entry!("Copysign", "copysign", "f64"),
    model_entry!("Sqrt", "sqrt", "f64"),
    model_entry!("Fma", "fma", "f64"),
    model_entry!("Exp", "exp", "f64"),
    model_entry!("Ln", "log", "f64"),
    model_entry!("Log", "log", "f64"),
    model_entry!("Exp2", "exp2", "f64"),
    model_entry!("Log2", "log2", "f64"),
    model_entry!("Expm1", "expm1", "f64"),
    model_entry!("Log1p", "log1p", "f64"),
    model_entry!("Sin", "sin", "f64"),
    model_entry!("Cos", "cos", "f64"),
    model_entry!("Tan", "tan", "f64"),
    model_entry!("Arcsin", "asin", "f64"),
    model_entry!("Arccos", "acos", "f64"),
    model_entry!("Arctan", "atan", "f64"),
    model_entry!("Atan2", "atan2", "f64"),
    model_entry!("Sinh", "sinh", "f64"),
    model_entry!("Cosh", "cosh", "f64"),
    model_entry!("Tanh", "tanh", "f64"),
    model_entry!("Arcsinh", "asinh", "f64"),
    model_entry!("Arccosh", "acosh", "f64"),
    model_entry!("Arctanh", "atanh", "f64"),
    model_entry!("Pow", "pow", "f64"),
    model_entry!("Cbrt", "cbrt", "f64"),
    model_entry!("Erf", "erf", "f64"),
    model_entry!("Erfc", "erfc", "f64"),
    model_entry!("Fmin", "fmin", "f64"),
    model_entry!("Fmax", "fmax", "f64"),
    model_entry!("Remainder", "remainder", "f64"),
];

const GPU_F32_FAST_MODEL_ENTRIES: &[ModelEntrySpec] = &[
    model_entry!("Add", "addf", "f32"),
    model_entry!("Sub", "subf", "f32"),
    model_entry!("Mul", "mulf", "f32"),
    model_entry!("Div", "divf", "f32_fast"),
    model_entry!("Recip", "recipf", "f32_fast"),
    model_entry!("Neg", "negf", "f32"),
    model_entry!("Fabs", "fabsf", "f32"),
    model_entry!("Copysign", "copysignf", "f32"),
    model_entry!("Sqrt", "sqrtf", "f32"),
    model_entry!("Fma", "fmaf", "f32"),
    model_entry!("Exp", "expf", "f32_fast"),
    model_entry!("Ln", "logf", "f32_fast"),
    model_entry!("Log", "logf", "f32_fast"),
    model_entry!("Exp2", "exp2f", "f32"),
    model_entry!("Log2", "log2f", "f32"),
    model_entry!("Expm1", "expm1f", "f32"),
    model_entry!("Log1p", "log1pf", "f32"),
    model_entry!("Sin", "sinf", "f32_fast"),
    model_entry!("Cos", "cosf", "f32_fast"),
    model_entry!("Tan", "tanf", "f32_fast"),
    model_entry!("Arcsin", "asinf", "f32"),
    model_entry!("Arccos", "acosf", "f32"),
    model_entry!("Arctan", "atanf", "f32"),
    model_entry!("Atan2", "atan2f", "f32"),
    model_entry!("Sinh", "sinhf", "f32"),
    model_entry!("Cosh", "coshf", "f32"),
    model_entry!("Tanh", "tanhf", "f32"),
    model_entry!("Arcsinh", "asinhf", "f32"),
    model_entry!("Arccosh", "acoshf", "f32"),
    model_entry!("Arctanh", "atanhf", "f32"),
    model_entry!("Pow", "powf", "f32_fast"),
    model_entry!("Cbrt", "cbrtf", "f32"),
    model_entry!("Erf", "erff", "f32"),
    model_entry!("Erfc", "erfcf", "f32"),
    model_entry!("Fmin", "fminf", "f32"),
    model_entry!("Fmax", "fmaxf", "f32"),
    model_entry!("Remainder", "remainderf", "f32"),
];

fn build_cpu_model(measurements: &[Measurement]) -> Result<StoredCostModel> {
    build_model(measurements, F64_MODEL_ENTRIES)
}

fn build_gpu_f64_model(measurements: &[Measurement]) -> Result<StoredCostModel> {
    build_model(measurements, F64_MODEL_ENTRIES)
}

fn build_gpu_f32_fast_model(measurements: &[Measurement]) -> Result<StoredCostModel> {
    build_model(measurements, GPU_F32_FAST_MODEL_ENTRIES)
}

fn build_model(measurements: &[Measurement], specs: &[ModelEntrySpec]) -> Result<StoredCostModel> {
    let mut entries = BTreeMap::new();
    insert_constants(&mut entries, true);
    for spec in specs {
        insert_entry(
            &mut entries,
            spec.constructor,
            measurement_cost(measurements, spec.function, spec.precision)?,
        );
    }
    insert_entry(&mut entries, "Lift", 0);
    Ok(StoredCostModel {
        default: UNKNOWN_HARDWARE_COST,
        entries,
    })
}

fn uniform_model() -> StoredCostModel {
    let mut entries = BTreeMap::new();
    entries.insert("Lift".to_string(), 0);
    StoredCostModel {
        default: 1,
        entries,
    }
}

fn measurement_cost(measurements: &[Measurement], function: &str, precision: &str) -> Result<u32> {
    measurements
        .iter()
        .find(|m| m.function == function && m.precision == precision)
        .map(|m| m.instructions)
        .with_context(|| format!("missing measurement for {function}/{precision}"))
}

fn insert_constants(entries: &mut BTreeMap<String, u32>, include_named_constants: bool) {
    entries.insert("NegInf".to_string(), 0);
    entries.insert("PosInf".to_string(), 0);
    entries.insert("Undef".to_string(), 0);
    entries.insert("Zero".to_string(), 0);
    entries.insert("One".to_string(), 0);
    entries.insert("Var".to_string(), 0);
    entries.insert("Num".to_string(), 0);
    entries.insert("Rat".to_string(), 0);
    if include_named_constants {
        entries.insert("E".to_string(), 0);
        entries.insert("PI".to_string(), 0);
    }
}

fn insert_entry(entries: &mut BTreeMap<String, u32>, name: &str, cost: u32) {
    entries.insert(name.to_string(), cost);
}

fn resolve_libm_path() -> Result<PathBuf> {
    let raw = command_stdout(
        Command::new("gcc").arg("-print-file-name=libm.so"),
        "gcc -print-file-name=libm.so",
    )?;
    let raw = raw.trim();
    if raw.is_empty() {
        bail!("gcc -print-file-name=libm.so returned an empty path");
    }

    let mut candidate = PathBuf::from(raw);
    if candidate.is_file() {
        if let Ok(contents) = fs::read_to_string(&candidate) {
            if let Some(real_path) = contents
                .split_whitespace()
                .find(|part| part.starts_with('/') && part.contains("libm.so."))
            {
                candidate = PathBuf::from(real_path);
            }
        }
    }

    fs::canonicalize(&candidate).with_context(|| format!("resolving {}", candidate.display()))
}

fn parse_objdump_symbol_counts(disasm: &str) -> BTreeMap<String, u32> {
    let mut counts = BTreeMap::new();
    let mut current_symbol: Option<String> = None;
    let mut current_count = 0u32;

    for line in disasm.lines() {
        if let Some(symbol) = parse_objdump_header(line) {
            if let Some(prev) = current_symbol.replace(symbol) {
                counts.insert(prev, current_count);
            }
            current_count = 0;
            continue;
        }

        if current_symbol.is_some() {
            if line.trim().is_empty() {
                if let Some(prev) = current_symbol.take() {
                    counts.insert(prev, current_count);
                }
                current_count = 0;
            } else if is_counted_objdump_instruction_line(line) {
                current_count += 1;
            }
        }
    }

    if let Some(prev) = current_symbol {
        counts.insert(prev, current_count);
    }

    counts
}

fn parse_objdump_header(line: &str) -> Option<String> {
    let start = line.find('<')?;
    let rest = &line[start + 1..];
    let end = rest.find(">:")?;
    Some(rest[..end].to_string())
}

fn is_counted_objdump_instruction_line(line: &str) -> bool {
    objdump_instruction_mnemonic(line).is_some_and(is_counted_cpu_instruction)
}

fn objdump_instruction_mnemonic(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let token = trimmed.split_whitespace().next().unwrap_or("");
    let hex = token.strip_suffix(':')?;
    if hex.is_empty() || !hex.chars().all(|ch| ch.is_ascii_hexdigit()) {
        return None;
    }
    let after_addr = trimmed.split_once(':')?.1.trim_start();
    after_addr
        .split_whitespace()
        .skip_while(|part| is_objdump_byte(part))
        .next()
        .map(|part| part.trim_end_matches(','))
}

fn is_objdump_byte(part: &str) -> bool {
    part.len() == 2 && part.chars().all(|ch| ch.is_ascii_hexdigit())
}

fn count_libm_instructions(symbol_counts: &BTreeMap<String, u32>, func: &str) -> Option<u32> {
    let candidates = [
        SymbolMatcher::Exact(format!("__ieee754_{func}_fma")),
        SymbolMatcher::Exact(format!("__{func}_fma")),
        SymbolMatcher::Exact(format!("__{func}_fma3")),
        SymbolMatcher::Exact(format!("__{func}_fma4")),
        SymbolMatcher::Exact(format!("__{func}_sse41")),
        SymbolMatcher::Exact(format!("__{func}_avx")),
        SymbolMatcher::Exact(format!("__ieee754_{func}")),
        SymbolMatcher::Exact(format!("__{func}")),
        SymbolMatcher::Exact(func.to_string()),
        SymbolMatcher::Prefix(format!("{func}@@GLIBC_")),
        SymbolMatcher::Prefix(format!("{func}@GLIBC_")),
    ];

    for candidate in candidates {
        match candidate {
            SymbolMatcher::Exact(sym) => {
                if let Some(count) = symbol_counts.get(&sym) {
                    return Some(*count);
                }
            }
            SymbolMatcher::Prefix(prefix) => {
                if let Some((_, count)) = symbol_counts
                    .iter()
                    .find(|(sym, _)| sym.starts_with(&prefix))
                {
                    return Some(*count);
                }
            }
        }
    }
    None
}

fn extract_asm_body(asm: &str, label: &str) -> Result<String> {
    let mut found = false;
    let mut lines = Vec::new();
    let start = format!("{label}:");

    for line in asm.lines() {
        if !found {
            if line.trim() == start {
                found = true;
                lines.push(line.to_string());
            }
            continue;
        }

        lines.push(line.to_string());
        if line.contains(".size") && line.contains(label) {
            return Ok(lines.join("\n"));
        }
    }

    bail!("label {label} not found in assembly")
}

fn count_asm_instructions(body: &str) -> u32 {
    body.lines()
        .filter_map(gcc_asm_mnemonic)
        .filter(|mnemonic| is_counted_cpu_instruction(mnemonic))
        .count() as u32
}

fn gcc_asm_mnemonic(line: &str) -> Option<&str> {
    if !line.starts_with('\t') {
        return None;
    }
    let mnemonic = line.trim_start().split_whitespace().next()?;
    mnemonic
        .chars()
        .next()
        .is_some_and(|ch| ch.is_ascii_alphabetic())
        .then_some(mnemonic.trim_end_matches(','))
}

fn is_counted_cpu_instruction(mnemonic: &str) -> bool {
    !matches!(
        mnemonic,
        "ret" | "retq" | "nop" | "nopl" | "nopw" | "endbr64" | "int3" | "hlt"
    )
}

fn classify_cpu_hardware(body: &str) -> String {
    if contains_any(body, &["vsqrtsd", "sqrtsd"]) {
        "yes:sqrt".to_string()
    } else if contains_any(body, &["vfmadd", "vfmsub", "vfnmadd", "vfnmsub"]) {
        "yes:fma".to_string()
    } else if contains_any(body, &["vroundsd", "roundsd"]) {
        "yes:round".to_string()
    } else if contains_any(body, &["vminsd", "vmaxsd", "minsd", "maxsd"]) {
        "yes:minmax".to_string()
    } else if contains_any(body, &["vandpd", "vxorpd", "andpd", "xorpd"]) {
        "yes:bitop".to_string()
    } else if contains_any(
        body,
        &[
            "vaddsd", "addsd", "vsubsd", "subsd", "vmulsd", "mulsd", "vdivsd", "divsd",
        ],
    ) {
        "yes:arith".to_string()
    } else if body.contains("@PLT") && contains_any(body, &["\tcall", "\tjmp"]) {
        "no:call".to_string()
    } else {
        "no".to_string()
    }
}

fn render_gpu_source() -> String {
    let mut out = String::from("#include <math.h>\n\n");
    for spec in GPU_SPECS {
        out.push_str("extern \"C\" __device__ ");
        out.push_str(spec.return_ty);
        out.push(' ');
        out.push_str(spec.symbol);
        out.push('(');
        out.push_str(spec.params);
        out.push_str(") { ");
        out.push_str(spec.body);
        out.push_str(" }\n");
    }
    out
}

fn extract_sass_body(disasm: &str, symbol: &str) -> Result<String> {
    let text_label = format!(".text.{symbol}:");
    let mut found = false;
    let mut lines = Vec::new();

    for line in disasm.lines() {
        if !found {
            if line.trim() == text_label {
                found = true;
            }
            continue;
        }

        if line.starts_with("//---------------------") {
            break;
        }
        lines.push(line.to_string());
    }

    if found {
        Ok(lines.join("\n"))
    } else {
        bail!("SASS body for {symbol} not found")
    }
}

fn sass_op_histogram(body: &str) -> BTreeMap<String, u32> {
    let mut ops = BTreeMap::new();
    for line in body.lines() {
        let Some(op) = parse_sass_mnemonic(line) else {
            continue;
        };
        if op.starts_with("RET") {
            break;
        }
        if op == "NOP" {
            continue;
        }
        *ops.entry(op).or_insert(0) += 1;
    }
    ops
}

fn sass_op_histogram_with_callees(
    disasm: &str,
    symbol: &str,
) -> Result<(BTreeMap<String, u32>, BTreeSet<String>)> {
    let mut stack = BTreeSet::new();
    let mut memo = BTreeMap::new();
    let mut calls = BTreeSet::new();
    let ops =
        sass_op_histogram_with_callees_inner(disasm, symbol, &mut stack, &mut memo, &mut calls)?;
    Ok((ops, calls))
}

fn sass_op_histogram_with_callees_inner(
    disasm: &str,
    symbol: &str,
    stack: &mut BTreeSet<String>,
    memo: &mut BTreeMap<String, BTreeMap<String, u32>>,
    calls: &mut BTreeSet<String>,
) -> Result<BTreeMap<String, u32>> {
    if let Some(cached) = memo.get(symbol) {
        return Ok(cached.clone());
    }
    if !stack.insert(symbol.to_string()) {
        return Ok(BTreeMap::new());
    }
    let result: Result<BTreeMap<String, u32>> = (|| {
        let body = extract_sass_body(disasm, symbol)?;
        let mut ops = sass_op_histogram(&body);
        for target in sass_call_targets(&body) {
            calls.insert(target.clone());
            let callee = sass_op_histogram_with_callees_inner(disasm, &target, stack, memo, calls)?;
            merge_histogram(&mut ops, callee);
        }
        Ok(ops)
    })();
    stack.remove(symbol);

    let ops = result?;
    memo.insert(symbol.to_string(), ops.clone());
    Ok(ops)
}

fn sass_call_targets(body: &str) -> Vec<String> {
    let mut targets = Vec::new();
    for line in body.lines() {
        let Some(op) = parse_sass_mnemonic(line) else {
            continue;
        };
        if op.starts_with("RET") {
            break;
        }
        if !op.starts_with("CALL") {
            continue;
        }
        if let Some(target) = parse_sass_call_target(line) {
            targets.push(target);
        }
    }
    targets
}

fn parse_sass_call_target(line: &str) -> Option<String> {
    let (_, after_tick) = line.split_once('`')?;
    let start = after_tick.find('(')?;
    let rest = &after_tick[start + 1..];
    let end = rest.find(')')?;
    Some(rest[..end].to_string())
}

fn merge_histogram(into: &mut BTreeMap<String, u32>, from: BTreeMap<String, u32>) {
    for (op, count) in from {
        *into.entry(op).or_insert(0) += count;
    }
}

fn parse_sass_mnemonic(line: &str) -> Option<String> {
    let (_, rest) = line.split_once("*/")?;
    let mut rest = rest.trim_start();
    while let Some(after_predicate) = rest.strip_prefix('@') {
        let (_, after_token) = after_predicate.split_once(char::is_whitespace)?;
        rest = after_token.trim_start();
    }
    let mnemonic = rest.split_whitespace().next()?;
    if mnemonic.starts_with('.') || mnemonic.ends_with(':') {
        return None;
    }
    Some(mnemonic.trim_end_matches(';').to_string())
}

fn classify_gpu_hardware(op_histogram: &BTreeMap<String, u32>, has_call: bool) -> String {
    if op_histogram.is_empty() {
        "no".to_string()
    } else {
        let ops = op_histogram
            .keys()
            .filter(|op| {
                GPU_NUMERIC_SASS_OP_PREFIXES
                    .iter()
                    .any(|prefix| op.starts_with(prefix))
            })
            .cloned()
            .collect::<Vec<_>>();
        let prefix = if has_call {
            "yes:sass+call:"
        } else {
            "yes:sass:"
        };
        if ops.is_empty() {
            format!(
                "{prefix}{}",
                op_histogram.keys().cloned().collect::<Vec<_>>().join(";")
            )
        } else {
            format!("{prefix}{}", ops.join(";"))
        }
    }
}

fn ensure_command(program: &str) -> Result<()> {
    if find_on_path(program).is_some() {
        Ok(())
    } else {
        bail!("{program} not found in PATH. Use the appropriate `nix develop` shell first.")
    }
}

fn find_on_path(program: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(program);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn run_status(command: &mut Command, description: &str) -> Result<()> {
    let output = command
        .output()
        .with_context(|| format!("spawning `{description}`"))?;
    if output.status.success() {
        return Ok(());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    bail!(
        "`{description}` failed with status {}.\nstdout:\n{}\nstderr:\n{}",
        output.status,
        stdout.trim(),
        stderr.trim()
    )
}

fn command_stdout(command: &mut Command, description: &str) -> Result<String> {
    let output = command
        .output()
        .with_context(|| format!("spawning `{description}`"))?;
    if output.status.success() {
        return Ok(String::from_utf8_lossy(&output.stdout).into_owned());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    bail!(
        "`{description}` failed with status {}.\nstderr:\n{}",
        output.status,
        stderr.trim()
    )
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

fn first_line(text: String) -> String {
    text.lines().next().unwrap_or("").trim().to_string()
}

enum SymbolMatcher {
    Exact(String),
    Prefix(String),
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .context("system clock before unix epoch")?
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "rewrite-tools-{prefix}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).with_context(|| format!("creating {}", path.display()))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sass_histogram_counts_body_instructions_before_ret_and_padding() {
        let body = "\
        /*0000*/                   DADD R4, R4, R6 ;\n\
        /*0010*/              @!P0 BRA `(.L_x_1) ;\n\
        /*0020*/                   RET.ABS.NODEC R20 0x0 ;\n\
        /*0030*/                   BRA `(.L_x_2) ;\n\
        /*0040*/                   NOP;\n";
        let ops = sass_op_histogram(body);
        assert_eq!(ops.get("DADD"), Some(&1));
        assert_eq!(ops.get("BRA"), Some(&1));
        assert!(!ops.contains_key("RET.ABS.NODEC"));
        assert!(!ops.contains_key("NOP"));
    }

    #[test]
    fn cpu_instruction_count_excludes_return_and_padding() {
        let body = "\
test:\n\
\tvaddsd\t%xmm1, %xmm0, %xmm0\n\
\tret\n\
\tnop\n\
\tendbr64\n";
        assert_eq!(count_asm_instructions(body), 1);

        assert!(is_counted_objdump_instruction_line(
            "  10:\tc5 fb 58 c1          \tvaddsd %xmm1,%xmm0,%xmm0"
        ));
        assert!(!is_counted_objdump_instruction_line(
            "  15:\tc3                   \tret"
        ));
        assert!(!is_counted_objdump_instruction_line(
            "  16:\t0f 1f 40 00          \tnopl   0x0(%rax)"
        ));
    }

    #[test]
    fn stale_schema_artifacts_are_not_preserved() {
        let tempdir = TempDir::new("survey-test").unwrap();
        let path = tempdir.path().join("cost_models.json");
        fs::write(
            &path,
            r#"{
              "schema_version": 1,
              "surveys": {"gpu": {"measurements": []}},
              "models": {"gpu_f64": {"default": 1, "entries": {"Add": 1}}}
            }"#,
        )
        .unwrap();

        let artifacts = load_artifacts(&path).unwrap();
        assert_eq!(artifacts.schema_version, SURVEY_SCHEMA_VERSION);
        assert!(artifacts.surveys.is_empty());
        assert!(artifacts.models.is_empty());
    }

    #[test]
    fn gpu_hardware_classifier_uses_sass_histogram() {
        let mut ops = BTreeMap::new();
        ops.insert("DADD".to_string(), 1);
        assert_eq!(classify_gpu_hardware(&ops, false), "yes:sass:DADD");

        ops.insert("CALL.REL.NOINC".to_string(), 1);
        assert_eq!(classify_gpu_hardware(&ops, true), "yes:sass+call:DADD");

        let mut move_only = BTreeMap::new();
        move_only.insert("MOV".to_string(), 1);
        assert_eq!(classify_gpu_hardware(&move_only, false), "yes:sass:MOV");
    }

    #[test]
    fn sass_call_targets_extracts_direct_callees_before_ret() {
        let body = "\
        /*0000*/                   CALL.ABS.NOINC `(__cuda_div) ;\n\
        /*0010*/                   RET.ABS.NODEC R20 0x0 ;\n\
        /*0020*/                   CALL.ABS.NOINC `(__cuda_padding) ;\n";
        assert_eq!(sass_call_targets(body), vec!["__cuda_div"]);
    }

    #[test]
    fn recursive_sass_histogram_counts_repeated_calls_with_multiplicity() {
        let disasm = "\
.text.entry:\n\
        /*0000*/                   CALL.ABS.NOINC `(helper) ;\n\
        /*0010*/                   CALL.ABS.NOINC `(helper) ;\n\
        /*0020*/                   RET.ABS.NODEC R20 0x0 ;\n\
//--------------------- .text.helper --------------------------\n\
.text.helper:\n\
        /*0000*/                   DADD R4, R4, R6 ;\n\
        /*0010*/                   RET.ABS.NODEC R20 0x0 ;\n\
//--------------------- done --------------------------\n";
        let (ops, calls) = sass_op_histogram_with_callees(disasm, "entry").unwrap();
        assert_eq!(calls, BTreeSet::from(["helper".to_string()]));
        assert_eq!(ops.get("CALL.ABS.NOINC"), Some(&2));
        assert_eq!(ops.get("DADD"), Some(&2));
    }
}
