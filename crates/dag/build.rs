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
    write_target_registry(&manifest_dir);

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
    println!("cargo:rerun-if-env-changed={REGISTRY_ENV}");

    if let Ok(path) = std::env::var(REGISTRY_ENV) {
        println!("cargo:rerun-if-changed={path}");
        let registry = fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("failed to read basis registry {path}: {err}"));
        fs::write(&out_path, registry)
            .unwrap_or_else(|err| panic!("failed to write {}: {err}", out_path.display()));
        return;
    }

    let registry_path = manifest_dir.join("src/basis_registry.rs");
    println!("cargo:rerun-if-changed={}", registry_path.display());
    let registry = fs::read_to_string(&registry_path).unwrap_or_else(|err| {
        panic!(
            "failed to read checked-in basis registry {}: {err}",
            registry_path.display()
        );
    });
    fs::write(&out_path, registry)
        .unwrap_or_else(|err| panic!("failed to write {}: {err}", out_path.display()));
}

fn write_target_registry(manifest_dir: &std::path::Path) {
    let out_path =
        PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("target_registry_generated.rs");

    const REGISTRY_ENV: &str = "KERNEL_TARGET_REGISTRY_RS";
    println!("cargo:rerun-if-env-changed={REGISTRY_ENV}");

    if let Ok(path) = std::env::var(REGISTRY_ENV) {
        println!("cargo:rerun-if-changed={path}");
        let registry = fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("failed to read target registry {path}: {err}"));
        fs::write(&out_path, registry)
            .unwrap_or_else(|err| panic!("failed to write {}: {err}", out_path.display()));
        return;
    }

    let registry_path = manifest_dir.join("src/target_registry.rs");
    println!("cargo:rerun-if-changed={}", registry_path.display());
    let registry = fs::read_to_string(&registry_path).unwrap_or_else(|err| {
        panic!(
            "failed to read checked-in target registry {}: {err}",
            registry_path.display()
        );
    });
    fs::write(&out_path, registry)
        .unwrap_or_else(|err| panic!("failed to write {}: {err}", out_path.display()));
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
