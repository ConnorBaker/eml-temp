fn main() {
    let arch = std::env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_70".to_string());
    let out_dir = std::env::var("OUT_DIR").unwrap();

    // Compile both kernels
    for kernel in ["kernel", "kernel_rewrite"] {
        let ptx_path = format!("{out_dir}/{kernel}.ptx");
        let status = std::process::Command::new("nvcc")
            .args([
                "-ptx",
                &format!("-arch={arch}"),
                "-O3",
                "-o",
                &ptx_path,
                &format!("src/{kernel}.cu"),
            ])
            .status()
            .unwrap_or_else(|_| panic!("nvcc not found — build with `nix develop .#cuda`"));
        assert!(status.success(), "nvcc compilation of {kernel}.cu failed");
        println!("cargo:rerun-if-changed=src/{kernel}.cu");
    }
}
