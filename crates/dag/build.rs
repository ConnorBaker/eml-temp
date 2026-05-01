use serde::Deserialize;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

#[derive(Deserialize)]
struct SurveyArtifacts {
    models: BTreeMap<String, StoredCostModel>,
}

#[derive(Deserialize)]
struct StoredCostModel {
    default: u32,
    entries: BTreeMap<String, u32>,
}

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    write_basis_registry(&manifest_dir);

    let survey_path = manifest_dir.join("../../survey/cost_models.json");
    println!("cargo:rerun-if-changed={}", survey_path.display());

    let json = fs::read_to_string(&survey_path).unwrap_or_else(|err| {
        panic!("failed to read {}: {err}", survey_path.display());
    });
    let artifacts: SurveyArtifacts = serde_json::from_str(&json).unwrap_or_else(|err| {
        panic!("failed to parse {}: {err}", survey_path.display());
    });

    let mut generated = String::new();
    for model_name in ["uniform", "cpu", "gpu_f64", "gpu_f32_fast"] {
        let model = artifacts.models.get(model_name).unwrap_or_else(|| {
            panic!(
                "model `{model_name}` missing from {}",
                survey_path.display()
            );
        });
        let ident = model_ident(model_name);
        writeln!(
            &mut generated,
            "pub const {ident}_DEFAULT: u32 = {};",
            model.default
        )
        .unwrap();
        writeln!(
            &mut generated,
            "pub const {ident}_ENTRIES: &[(&str, u32)] = &["
        )
        .unwrap();
        for (name, cost) in &model.entries {
            writeln!(&mut generated, "    ({name:?}, {cost}),").unwrap();
        }
        writeln!(&mut generated, "];\n").unwrap();
    }

    let out_path =
        PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("cost_models_generated.rs");
    fs::write(&out_path, generated).unwrap_or_else(|err| {
        panic!("failed to write {}: {err}", out_path.display());
    });
}

fn write_basis_registry(manifest_dir: &std::path::Path) {
    let out_path =
        PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("basis_registry_generated.rs");

    const REGISTRY_ENV: &str = "KERNEL_BASIS_REGISTRY_RS";
    const LEGACY_REGISTRY_ENV: &str = "EML_BASIS_REGISTRY_RS";
    println!("cargo:rerun-if-env-changed={REGISTRY_ENV}");
    println!("cargo:rerun-if-env-changed={LEGACY_REGISTRY_ENV}");

    let registry_path = match (
        std::env::var(REGISTRY_ENV).ok(),
        std::env::var(LEGACY_REGISTRY_ENV).ok(),
    ) {
        (Some(path), Some(legacy_path)) if path != legacy_path => {
            panic!("{REGISTRY_ENV} and deprecated {LEGACY_REGISTRY_ENV} are both set differently")
        }
        (Some(path), _) => Some(path),
        (None, Some(path)) => {
            println!("cargo:warning={LEGACY_REGISTRY_ENV} is deprecated; use {REGISTRY_ENV}");
            Some(path)
        }
        (None, None) => None,
    };

    if let Some(path) = registry_path {
        println!("cargo:rerun-if-changed={path}");
        let registry = fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("failed to read basis registry {path}: {err}"));
        fs::write(&out_path, registry)
            .unwrap_or_else(|err| panic!("failed to write {}: {err}", out_path.display()));
        return;
    }

    println!(
        "cargo:rerun-if-changed={}",
        manifest_dir.join("build.rs").display()
    );
    fs::write(&out_path, default_basis_registry())
        .unwrap_or_else(|err| panic!("failed to write {}: {err}", out_path.display()));
}

fn default_basis_registry() -> &'static str {
    r##"basis_registry! {
    expected: "eml | tt";
    entries: [
        (
            Eml,
            0,
            name: "eml",
            sexp_tag: "EML",
            sexp_aliases: [],
            arity: 2,
            max_vars: 2,
            c_template: "eml({0}, {1})",
            c_header: "#pragma once\n#include <math.h>\n\nstatic inline double eml(double a, double b) {\n  return exp(a) - log(b);\n}\n",
            egglog_constructor_args: " Expr Expr",
            default_basis_ops: ["EML"],
            default_basis_leaves: ["One", "NegInf"],
            search_kernel_target_vars: [1, 2],
            pilot_kernel_target_vars: [1, 2],
            kernel_rule_rel: "bases/eml/kernel_rules.egg",
            operator: BasisExpr::Sub(&BasisExpr::Exp(&BasisExpr::Arg(0)), &BasisExpr::Ln(&BasisExpr::Arg(1))),
            undef_propagates_left: true,
            profile_k: 17,
        ),
        (
            Tt,
            1,
            name: "tt",
            sexp_tag: "T",
            sexp_aliases: ["TT"],
            arity: 3,
            max_vars: 3,
            c_template: "tt({0}, {1}, {2})",
            c_header: "#pragma once\n#include <math.h>\n\nstatic inline double tt(double a, double b, double c) {\n  return exp(a) * log(c) / (log(a) * exp(b));\n}\n",
            egglog_constructor_args: " Expr Expr Expr",
            default_basis_ops: ["T"],
            default_basis_leaves: ["One", "NegInf"],
            search_kernel_target_vars: [1, 2],
            pilot_kernel_target_vars: [1, 2, 3],
            kernel_rule_rel: "bases/tt/rules.egg",
            operator: BasisExpr::Mul(
                &BasisExpr::Mul(
                    &BasisExpr::Exp(&BasisExpr::Arg(0)),
                    &BasisExpr::Recip(&BasisExpr::Exp(&BasisExpr::Arg(1))),
                ),
                &BasisExpr::Mul(
                    &BasisExpr::Ln(&BasisExpr::Arg(2)),
                    &BasisExpr::Recip(&BasisExpr::Ln(&BasisExpr::Arg(0))),
                ),
            ),
            undef_propagates_left: true,
            profile_k: 13,
        ),
    ];
}
"##
}

fn model_ident(name: &str) -> String {
    name.chars()
        .map(|ch| match ch {
            'a'..='z' => ch.to_ascii_uppercase(),
            'A'..='Z' | '0'..='9' => ch,
            _ => '_',
        })
        .collect()
}
