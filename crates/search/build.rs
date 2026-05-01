use std::fmt::Write as _;
use std::path::PathBuf;

use expr_dag::kernel_syntax::KernelBasis;

fn main() {
    println!("cargo:rerun-if-env-changed=KERNEL_BASIS_REGISTRY_RS");
    println!("cargo:rerun-if-env-changed=EML_BASIS_REGISTRY_RS");

    let mut generated = String::new();
    writeln!(
        &mut generated,
        "macro_rules! search_basis_items {{\n    ($m:ident) => {{\n        $m! {{"
    )
    .unwrap();

    for &basis in KernelBasis::ALL {
        let ident = basis.rust_ident();
        writeln!(
            &mut generated,
            "            ({ident}, expr_dag::{ident}, expr_dag::{ident}, {}, {}),",
            basis.arity(),
            basis.spec().undef_propagates_left,
        )
        .unwrap();
    }

    writeln!(
        &mut generated,
        "        }}\n    }};\n}}\n\npub(crate) use search_basis_items;"
    )
    .unwrap();

    let path = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("search_basis_items.rs");
    std::fs::write(&path, generated)
        .unwrap_or_else(|err| panic!("failed to write {}: {err}", path.display()));
}
