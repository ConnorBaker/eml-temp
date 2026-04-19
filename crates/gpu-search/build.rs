/// Parse the count of types in `using library_primitives = std::tuple<...>;`
/// from src/rewrite/computes.cuh. Used by the Rust-side test coverage
/// manifest so adding a primitive to C++ without updating Rust fails
/// at test time (rather than passing with stale counts).
///
/// The parser is angle-bracket-aware: `std::tuple<A, Compose<B, C>, D>`
/// correctly reports 3 entries (not 4) by only splitting on commas at
/// the top nesting level.
fn library_primitive_count() -> usize {
    let src = std::fs::read_to_string("src/rewrite/computes.cuh")
        .expect("src/rewrite/computes.cuh not found");
    let needle = "using library_primitives = std::tuple<";
    let start = src
        .find(needle)
        .expect("library_primitives declaration not found in computes.cuh")
        + needle.len();

    // Walk forward tracking angle-bracket nesting; the outer-tuple's
    // closing `>` is the one where depth returns to 0.
    let mut depth: i32 = 1; // already inside the outer `<`
    let mut end = start;
    let bytes = src.as_bytes();
    while end < bytes.len() {
        match bytes[end] {
            b'<' => depth += 1,
            b'>' => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            _ => {}
        }
        end += 1;
    }
    assert!(
        depth == 0 && end < bytes.len(),
        "unclosed std::tuple<...> in library_primitives"
    );
    let body = &src[start..end];

    // Top-level comma split, again respecting angle brackets.
    let mut count = 0usize;
    let mut any_content = false;
    let mut inner_depth: i32 = 0;
    for b in body.bytes() {
        match b {
            b'<' => inner_depth += 1,
            b'>' => inner_depth -= 1,
            b',' if inner_depth == 0 => {
                if any_content {
                    count += 1;
                }
                any_content = false;
            }
            c if !c.is_ascii_whitespace() => any_content = true,
            _ => {}
        }
    }
    if any_content {
        count += 1;
    }
    count
}

fn main() {
    let arch = std::env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());
    let out_dir = std::env::var("OUT_DIR").unwrap();
    let compiler = std::env::var("CUDA_CC").unwrap_or_else(|_| "nvcc".to_string());

    // Expose the C++-side library_primitives tuple count so the Rust
    // coverage manifest can check equality at compile time.
    let lib_prim_count = library_primitive_count();
    println!("cargo:rustc-env=LIBRARY_PRIMITIVE_COUNT={lib_prim_count}");
    println!("cargo:rerun-if-changed=src/rewrite/computes.cuh");

    // Opt-in device-side rule tracing. Each fired declarative rule
    // printf's its Meta::name. Slow; for debugging only.
    let rule_tracing = std::env::var("CARGO_FEATURE_RULE_TRACING").is_ok();

    // Per-kernel hit-buffer cap. Overridable via KERNEL_MAX_HITS; the
    // default matches the header's baked-in constant so unset envs
    // reproduce prior behavior exactly.
    let max_hits = std::env::var("KERNEL_MAX_HITS").unwrap_or_else(|_| "1048576".to_string());
    let max_hits_flag = format!("-DKERNEL_MAX_HITS={max_hits}");

    let ptx_path = format!("{out_dir}/kernel_rewrite.ptx");
    // Expose the PTX path to integration tests so they can read the
    // artifact produced by THIS build's features — `target/release/
    // build/gpu-search-<hash>/` gets a different <hash> per feature
    // set, and naively walking that directory at test time picks up
    // stale variants (e.g., rule-tracing builds leaving vprintf PTX
    // behind that breaks the `default_build_has_no_vprintf` probe).
    println!("cargo:rustc-env=GPU_SEARCH_KERNEL_PTX={ptx_path}");

    let status = if compiler == "clang" {
        // Clang CUDA: LLVM NVPTX backend. Requires CUDA_PATH pointing to a
        // directory containing bin/ptxas (set by the flake's shellHook).
        let cuda_path =
            std::env::var("CUDA_PATH").expect("CUDA_CC=clang requires CUDA_PATH to be set");
        let mut cmd = std::process::Command::new("clang++");
        if rule_tracing {
            cmd.arg("-DKERNEL_TRACE_RULES");
        }
        cmd.arg(&max_hits_flag);
        cmd.args([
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
        let mut cmd = std::process::Command::new("nvcc");
        if rule_tracing {
            cmd.arg("-DKERNEL_TRACE_RULES");
        }
        cmd.arg(&max_hits_flag);
        cmd.args([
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
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_RULE_TRACING");
    println!("cargo:rerun-if-env-changed=KERNEL_MAX_HITS");
}
