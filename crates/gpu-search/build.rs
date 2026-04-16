fn main() {
    let arch = std::env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_70".to_string());
    let out_dir = std::env::var("OUT_DIR").unwrap();
    let compiler = std::env::var("CUDA_CC").unwrap_or_else(|_| "nvcc".to_string());

    let ptx_path = format!("{out_dir}/kernel_rewrite.ptx");

    let status = if compiler == "clang" {
        // Clang CUDA: LLVM NVPTX backend. Requires CUDA_PATH pointing to a
        // directory containing bin/ptxas (set by the flake's shellHook).
        let cuda_path =
            std::env::var("CUDA_PATH").expect("CUDA_CC=clang requires CUDA_PATH to be set");
        std::process::Command::new("clang++")
            .args([
                &format!("--cuda-gpu-arch={arch}"),
                "-O3",
                "-std=c++20",
                &format!("--cuda-path={cuda_path}"),
                "-Wno-unknown-cuda-version",
                // Aggressive inlining: default threshold (~275 at O3) is too
                // conservative for GPU — raise it so all algebra functions and
                // helpers are inlined into hylo without needing __forceinline__.
                "-mllvm",
                "-inline-threshold=10000",
                // 32-bit pointers for local/shared address spaces. Our State
                // struct lives in local memory; 32-bit ptrs halve pointer math.
                "-fcuda-short-ptr",
                // Don't require structured CFG. The default structured-CFG
                // lowering inserts extra BSSY/BSYNC warp convergence barriers
                // in the hylo trampoline's switch/goto control flow (+117%
                // more barriers vs nvcc). Disabling this halves PRMT count.
                "-mllvm",
                "-disable-nvptx-require-structured-cfg",
                // Schedule for register pressure — reduces spills at cost of ILP.
                "-mllvm",
                "-nvptx-sched4reg",
                // Enable MAD wide optimization for address arithmetic.
                "-mllvm",
                "-nvptx-mad-wide-opt",
                // Aggressively fold phi nodes into select instructions.
                // Default=2 is conservative; raising it converts the phi copies
                // at the hylo loop header into select+mov pairs, which ptxas
                // can then optimize into predicated moves.
                "-mllvm",
                "-phi-node-folding-threshold=8",
                "-mllvm",
                "-two-entry-phi-node-folding-threshold=8",
                // ptxas flags
                "-Xcuda-ptxas",
                "--allow-expensive-optimizations=true",
                "--cuda-device-only",
                "-S",
                "-o",
                &ptx_path,
                "src/kernel_rewrite.cu",
            ])
            // Disable nix wrapper hardening flags that break NVPTX compilation.
            .env("NIX_HARDENING_ENABLE", "")
            .status()
            .unwrap_or_else(|_| panic!("clang not found — install clang with CUDA support"))
    } else {
        // nvcc: NVIDIA's compiler. Produces PTX via NVVM.
        std::process::Command::new("nvcc")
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
            .unwrap_or_else(|_| panic!("nvcc not found — build with `nix develop .#cuda`"))
    };
    assert!(status.success(), "CUDA kernel compilation failed");
    println!("cargo:rerun-if-changed=src/kernel_rewrite.cu");
    println!("cargo:rerun-if-env-changed=CUDA_CC");
}
