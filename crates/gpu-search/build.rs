fn main() {
    let arch = std::env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());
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
                // --- LLVM inlining ---
                "-mllvm",
                "-inline-threshold=10000",
                // --- NVPTX-specific ---
                "-fcuda-short-ptr",
                "-mllvm",
                "-disable-nvptx-require-structured-cfg",
                "-mllvm",
                "-nvptx-sched4reg",
                "-mllvm",
                "-nvptx-mad-wide-opt",
                // --- Structured CFG relaxation ---
                "-mllvm",
                "-structurizecfg-skip-uniform-regions",
                "-mllvm",
                "-structurizecfg-relaxed-uniform-regions",
                // --- Type coercion / PRMT reduction ---
                "-mllvm",
                "-aggressive-ext-opt",
                "-mllvm",
                "-enable-subreg-liveness",
                "-mllvm",
                "-cgp-type-promotion-merge",
                "-mllvm",
                "-cgp-optimize-phi-types",
                "-mllvm",
                "-indvars-widen-indvars",
                // --- Copy/register optimization ---
                "-mllvm",
                "-join-globalcopies",
                "-mllvm",
                "-enable-spill-copy-elim",
                "-mllvm",
                "-aggressive-machine-cse",
                "-mllvm",
                "-hoist-cheap-insts",
                "-mllvm",
                "-sink-insts-to-avoid-spills",
                // --- Control flow optimization ---
                "-mllvm",
                "-enable-gvn-hoist",
                "-mllvm",
                "-gvn-hoist-max-bbs=20",
                "-mllvm",
                "-enable-dfa-jump-thread",
                "-mllvm",
                "-jump-threading-threshold=20",
                "-mllvm",
                "-jump-threading-across-loop-headers",
                "-mllvm",
                "-early-ifcvt-limit=30",
                "-mllvm",
                "-branch-fold-placement",
                "-mllvm",
                "-tail-merge-threshold=30",
                "-mllvm",
                "-block-placement-predecessor-limit=30",
                // --- Scheduling ---
                "-mllvm",
                "-misched-regpressure",
                "-mllvm",
                "-combiner-global-alias-analysis",
                // --- Speculation ---
                "-mllvm",
                "-spec-exec-only-if-divergent-target",
                "-mllvm",
                "-spec-exec-max-speculation-cost=20",
                // --- PHI optimization ---
                "-mllvm",
                "-phi-node-folding-threshold=8",
                "-mllvm",
                "-two-entry-phi-node-folding-threshold=8",
                // --- ptxas ---
                "-Xcuda-ptxas",
                "--allow-expensive-optimizations=true",
                // --- output ---
                "--cuda-device-only",
                "-S",
                "-o",
                &ptx_path,
                "src/kernel_rewrite.cu",
            ])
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
                "-std=c++20",
                "--expt-relaxed-constexpr",
                "--extra-device-vectorization",
                "-Xptxas",
                "--allow-expensive-optimizations=true",
                // Diagnostics: surface any silent nvcc warning early and
                // print enough template backtrace to debug deep
                // metaprogramming. __launch_bounds__ is suppressed because
                // the batched kernels intentionally leave register/occupancy
                // tuning to ptxas; re-enable (remove suppression) if those
                // bounds ever become load-bearing.
                "-Wreorder",
                "-Wext-lambda-captures-this",
                "-Xcompiler",
                "-Wall,-Wextra",
                "--display-error-number",
                "--ftemplate-backtrace-limit",
                "50",
                "--ftemplate-depth",
                "4096",
                "-diag-suppress",
                "20238", // __launch_bounds__ missing — intentional
                "-o",
                &ptx_path,
                "src/kernel_rewrite.cu",
            ])
            .status()
            .unwrap_or_else(|_| panic!("nvcc not found — build with `nix develop .#cuda`"))
    };
    assert!(status.success(), "CUDA kernel compilation failed");

    // Re-run whenever any source file under src/ changes. Covers both legacy
    // .cuh files and the new layered headers under syntax/, rewrite/,
    // backend/, theory/.
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-env-changed=CUDA_CC");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
}
