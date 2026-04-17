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
                "-fcuda-short-ptr", // 32-bit ptrs for local/shared
                "-mllvm",
                "-disable-nvptx-require-structured-cfg", // reduce BSSY/BSYNC barriers
                "-mllvm",
                "-nvptx-sched4reg", // schedule for register pressure
                "-mllvm",
                "-nvptx-mad-wide-opt", // MAD wide optimization
                // --- Structured CFG relaxation ---
                "-mllvm",
                "-structurizecfg-skip-uniform-regions",
                "-mllvm",
                "-structurizecfg-relaxed-uniform-regions",
                // --- Type coercion / PRMT reduction ---
                "-mllvm",
                "-aggressive-ext-opt", // eliminate redundant zext/sext
                "-mllvm",
                "-enable-subreg-liveness", // 16-bit subregister tracking
                "-mllvm",
                "-cgp-type-promotion-merge", // merge redundant sign extensions
                "-mllvm",
                "-cgp-optimize-phi-types", // fix type mismatches at PHIs
                "-mllvm",
                "-indvars-widen-indvars", // widen loop IVs
                // --- Copy/register optimization ---
                "-mllvm",
                "-join-globalcopies", // coalesce cross-block copies
                "-mllvm",
                "-enable-spill-copy-elim", // eliminate spill-related copies
                "-mllvm",
                "-aggressive-machine-cse", // aggressive machine CSE
                "-mllvm",
                "-hoist-cheap-insts", // hoist cheap insts from hot loop
                "-mllvm",
                "-sink-insts-to-avoid-spills", // sink to reduce live ranges
                // --- Control flow optimization ---
                "-mllvm",
                "-enable-gvn-hoist", // hoist common computations
                "-mllvm",
                "-gvn-hoist-max-bbs=20", // allow hoisting across many BBs
                "-mllvm",
                "-enable-dfa-jump-thread", // DFA-based switch threading
                "-mllvm",
                "-jump-threading-threshold=20",
                "-mllvm",
                "-jump-threading-across-loop-headers",
                "-mllvm",
                "-early-ifcvt-limit=30", // if-convert larger blocks
                "-mllvm",
                "-branch-fold-placement", // fold branches during placement
                "-mllvm",
                "-tail-merge-threshold=30", // merge more tail blocks
                "-mllvm",
                "-block-placement-predecessor-limit=30",
                // --- Scheduling ---
                "-mllvm",
                "-misched-regpressure", // pressure-aware scheduling
                "-mllvm",
                "-combiner-global-alias-analysis", // better alias analysis
                // --- Speculation ---
                "-mllvm",
                "-spec-exec-only-if-divergent-target", // speculate divergent branches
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
                "-o",
                &ptx_path,
                "src/kernel_rewrite.cu",
            ])
            .status()
            .unwrap_or_else(|_| panic!("nvcc not found — build with `nix develop .#cuda`"))
    };
    assert!(status.success(), "CUDA kernel compilation failed");
    println!("cargo:rerun-if-changed=src/kernel_rewrite.cu");
    println!("cargo:rerun-if-changed=src/rewrite_kernel_config.cuh");
    println!("cargo:rerun-if-changed=src/term_rewrite_core.cuh");
    println!("cargo:rerun-if-changed=src/eml_rewrite_language.cuh");
    println!("cargo:rerun-if-changed=src/term_rewrite_dispatch.cuh");
    println!("cargo:rerun-if-changed=src/flat_pool_machine.cuh");
    println!("cargo:rerun-if-changed=src/eml_rewrite_theory.cuh");
    println!("cargo:rerun-if-changed=src/eml_search_basis.cuh");
    println!("cargo:rerun-if-changed=src/rewrite_search_kernel.cuh");
    println!("cargo:rerun-if-env-changed=CUDA_CC");
}
