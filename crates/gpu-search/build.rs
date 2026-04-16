fn main() {
    let arch = std::env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_70".to_string());
    let out_dir = std::env::var("OUT_DIR").unwrap();

    let ptx_path = format!("{out_dir}/kernel_rewrite.ptx");
    let status = std::process::Command::new("nvcc")
        .args([
            "-ptx",
            &format!("-arch={arch}"),
            "-O3",
            "--expt-relaxed-constexpr",
            "--extra-device-vectorization",
            "-Xptxas",
            "--allow-expensive-optimizations=true",
            "-o",
            &ptx_path,
            "src/kernel_rewrite.cu",
        ])
        .status()
        .unwrap_or_else(|_| panic!("nvcc not found — build with `nix develop .#cuda`"));
    assert!(
        status.success(),
        "nvcc compilation of kernel_rewrite.cu failed"
    );
    println!("cargo:rerun-if-changed=src/kernel_rewrite.cu");
}
