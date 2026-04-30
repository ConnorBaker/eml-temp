use expr_dag::kernel_syntax::KernelBasis;
use expr_dag::target_catalog::{
    self, KernelTargetBinaryOp, KernelTargetExpr, KernelTargetExprFolder, KernelTargetUnaryOp,
    TargetKind,
};

/// Parse the `#define FORM_CLASS_*` constants from
/// `src/kernel_frontier.cuh` and check them against the hard-coded
/// values the Rust side uses (`launch_frontier::FORM_CLASS_*`).
/// Build fails if the two drift — catches the "change one side,
/// forget the other" failure that would otherwise manifest as
/// silent misclassification at runtime.
///
/// Kept in lockstep with `pub const FORM_CLASS_*` in
/// `src/launch_frontier.rs`. The Rust side is the "source of truth"
/// for the ordering convention; the C++ side must match.
fn check_form_class_constants() {
    let src = std::fs::read_to_string("src/kernel_frontier.cuh")
        .expect("src/kernel_frontier.cuh not found");
    // Canonical values — match the `pub const FORM_CLASS_*` in
    // launch_frontier.rs. These are the Rust-side source of truth.
    let expected: &[(&str, u8)] = &[
        ("FORM_CLASS_COMPOUND", 0),
        ("FORM_CLASS_POS_RAT", 1),
        ("FORM_CLASS_ZERO", 2),
        ("FORM_CLASS_NEG_RAT", 3),
        ("FORM_CLASS_NEGINF", 4),
        ("FORM_CLASS_POSINF", 5),
    ];
    for &(name, expected_val) in expected {
        let needle = format!("#define {name} ");
        let pos = src
            .find(&needle)
            .unwrap_or_else(|| panic!("{name} not defined in kernel_frontier.cuh"));
        let after = &src[pos + needle.len()..];
        let eol = after
            .find(|c: char| c == '\n' || c == '/')
            .unwrap_or(after.len());
        let val_str = after[..eol].trim();
        let val: u8 = val_str
            .parse()
            .unwrap_or_else(|_| panic!("{name} value '{val_str}' is not a u8"));
        assert_eq!(
            val, expected_val,
            "form-class constant drift: C++ has {name}={val}, Rust expects {expected_val}. \
             Update either kernel_frontier.cuh or launch_frontier.rs so the two agree."
        );
    }
    println!("cargo:rerun-if-changed=src/kernel_frontier.cuh");
}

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
    split_top_level_comma_list(body).len()
}

fn search_targets() -> impl Iterator<Item = TargetKind> {
    target_catalog::gpu_rewrite_targets()
}

struct SearchTargetBuildSpec {
    kind: TargetKind,
    name: &'static str,
    device_ty: String,
    target_vars: usize,
}

fn search_target_specs() -> Vec<SearchTargetBuildSpec> {
    search_targets()
        .map(|kind| SearchTargetBuildSpec {
            kind,
            name: kind.name(),
            device_ty: device_ty(kind),
            target_vars: kind.target_vars(),
        })
        .collect()
}

fn device_ty(target: TargetKind) -> String {
    target
        .kernel_expr()
        .unwrap_or_else(|| panic!("GPU target {} missing kernel expression", target.name()));
    let name = target.name();
    let mut ty = String::from("Target");
    let mut capitalize_next = true;
    for ch in name.chars() {
        if ch == '_' || ch == '-' {
            capitalize_next = true;
        } else if capitalize_next {
            ty.extend(ch.to_uppercase());
            capitalize_next = false;
        } else {
            ty.push(ch);
        }
    }
    ty
}

struct CudaTargetExprRenderer;

impl KernelTargetExprFolder for CudaTargetExprRenderer {
    type Output = String;

    fn var(&mut self, idx: u8) -> Self::Output {
        format!("var<Basis, {idx}>()")
    }

    fn rat(&mut self, value: i8) -> Self::Output {
        match value {
            0 => "zero<Basis>()".to_string(),
            1 => "one<Basis>()".to_string(),
            value => format!("rat<Basis>(s, static_cast<int8_t>({value}))"),
        }
    }

    fn unary(&mut self, op: KernelTargetUnaryOp, child: Self::Output) -> Self::Output {
        format!("Basis::runtime::{}(s, {child})", op.kernel_name())
    }

    fn binary(
        &mut self,
        op: KernelTargetBinaryOp,
        left: Self::Output,
        right: Self::Output,
    ) -> Self::Output {
        format!("Basis::runtime::{}(s, {left}, {right})", op.kernel_name())
    }
}

fn render_target_expr(expr: &KernelTargetExpr) -> String {
    expr.fold(&mut CudaTargetExprRenderer)
}

fn render_target_builder(target: TargetKind) -> String {
    let ty = device_ty(target);
    let expr = target.kernel_expr().unwrap_or_else(|| {
        panic!(
            "CPU-only target {} reached GPU target generation",
            target.name()
        )
    });
    let body = render_target_expr(expr);
    format!(
        "template <class Basis>\n\
         struct {ty} {{\n\
         \x20\x20\x20\x20[[nodiscard]] __forceinline__ __device__\n\
         \x20\x20\x20\x20static typename Basis::expr_type build(typename Basis::state_type* s) {{\n\
         \x20\x20\x20\x20\x20\x20\x20\x20return {body};\n\
         \x20\x20\x20\x20}}\n\
         }};"
    )
}

#[derive(Clone, Copy)]
enum KernelWorkloadSpec {
    Search,
    Pilot,
}

impl KernelWorkloadSpec {
    fn variant(self) -> &'static str {
        match self {
            Self::Search => "Search",
            Self::Pilot => "Pilot",
        }
    }
}

fn kernel_const(basis: KernelBasis, workload: KernelWorkloadSpec, target_vars: usize) -> String {
    let workload_name = match workload {
        KernelWorkloadSpec::Search => "SEARCH",
        KernelWorkloadSpec::Pilot => "PILOT",
    };
    match basis {
        KernelBasis::Eml => format!("{workload_name}_VARS{target_vars}"),
        KernelBasis::Tt => format!("TT_{workload_name}_VARS{target_vars}"),
    }
}

fn kernel_specializations()
-> impl Iterator<Item = (KernelWorkloadSpec, &'static str, usize, String)> {
    KernelBasis::ALL.into_iter().flat_map(|basis| {
        basis
            .search_kernel_target_vars()
            .iter()
            .map(move |&target_vars| (KernelWorkloadSpec::Search, basis, target_vars))
            .chain(
                basis
                    .pilot_kernel_target_vars()
                    .iter()
                    .map(move |&target_vars| (KernelWorkloadSpec::Pilot, basis, target_vars)),
            )
            .map(|(workload, basis, target_vars)| {
                (
                    workload,
                    basis.as_str(),
                    target_vars,
                    kernel_const(basis, workload, target_vars),
                )
            })
    })
}

fn check_search_basis_targets(path: &str, basis_ty: &str) {
    let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path} not found: {e}"));
    let compact: String = src.chars().filter(|c| !c.is_whitespace()).collect();
    let expected = format!("usingTargets=search_basis::StandardTargets<{basis_ty}>;");
    assert!(
        compact.contains(&expected),
        "{path} must define Targets through search_basis::StandardTargets<{basis_ty}>; \
         expr_dag::target_catalog is the source for host target names/vars and device target order"
    );
    println!("cargo:rerun-if-changed={path}");
}

fn parse_static_const_u32(src: &str, path: &str, name: &str) -> u32 {
    for line in src.lines() {
        if !line.contains("static constexpr") || !line.contains(name) {
            continue;
        }
        let Some((_, rhs)) = line.split_once('=') else {
            panic!("{path}: constexpr {name} declaration is missing '='");
        };
        return rhs
            .split(';')
            .next()
            .unwrap_or(rhs)
            .trim()
            .parse()
            .unwrap_or_else(|e| panic!("{path}: constexpr {name} value is not u32: {e}"));
    }
    panic!("{path}: missing static constexpr {name}");
}

fn check_search_basis_metadata(path: &str, basis: KernelBasis) {
    let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path} not found: {e}"));
    let arity = parse_static_const_u32(&src, path, "ARITY");
    let max_target_vars = parse_static_const_u32(&src, path, "MAX_TARGET_VARS");
    assert_eq!(
        arity,
        basis.arity(),
        "{path} ARITY={arity} drifted from KernelBasis::{basis:?}"
    );
    assert_eq!(
        max_target_vars,
        basis.max_vars() as u32,
        "{path} MAX_TARGET_VARS={max_target_vars} drifted from KernelBasis::{basis:?}"
    );
    println!("cargo:rerun-if-changed={path}");
}

fn split_top_level_comma_list(body: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut inner_depth: i32 = 0;
    let mut start = 0usize;
    for (idx, b) in body.bytes().enumerate() {
        match b {
            b'<' => inner_depth += 1,
            b'>' => inner_depth -= 1,
            b',' if inner_depth == 0 => {
                let part = body[start..idx].trim();
                if !part.is_empty() {
                    parts.push(part);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = body[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

fn rewrite_kernel_max_leaves() -> u32 {
    let src = std::fs::read_to_string("src/rewrite_kernel_config.cuh")
        .expect("src/rewrite_kernel_config.cuh not found");
    let needle = "inline constexpr uint32_t MAX_LEAVES =";
    let start = src
        .find(needle)
        .expect("MAX_LEAVES declaration not found in rewrite_kernel_config.cuh")
        + needle.len();
    let after = &src[start..];
    let end = after
        .find(';')
        .expect("MAX_LEAVES declaration missing trailing semicolon");
    after[..end]
        .trim()
        .parse()
        .expect("MAX_LEAVES is not a u32 literal")
}

fn write_generated_kernel_config(
    out_dir: &str,
    max_hits: usize,
    max_leaves: u32,
    search_targets: &[SearchTargetBuildSpec],
) {
    let path = std::path::Path::new(out_dir).join("kernel_config.rs");
    let target_names = search_targets
        .iter()
        .map(|target| format!("{:?}", target.name))
        .collect::<Vec<_>>()
        .join(", ");
    let targets = search_targets
        .iter()
        .map(|target| {
            format!(
                "SearchTargetSpec {{ name: {:?}, device_ty: {:?}, target_vars: {} }}",
                target.name, target.device_ty, target.target_vars
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let kernel_specializations = kernel_specializations()
        .map(|(workload, base_name, target_vars, kernel_const)| {
            format!(
                "KernelSpecialization {{ workload: KernelWorkload::{}, base_name: {:?}, \
                 target_vars: {}, kernel_name: crate::kernels::{} }}",
                workload.variant(),
                base_name,
                target_vars,
                kernel_const
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let contents = format!(
        "pub(crate) const MAX_HITS: usize = {max_hits};\n\
         pub(crate) const MAX_LEAVES: u32 = {max_leaves};\n\
         #[derive(Clone, Copy, Debug, Eq, PartialEq)]\n\
         pub(crate) struct SearchTargetSpec {{\n\
             pub(crate) name: &'static str,\n\
             pub(crate) device_ty: &'static str,\n\
             pub(crate) target_vars: usize,\n\
         }}\n\
         pub(crate) const SEARCH_TARGETS: &[SearchTargetSpec] = &[{targets}];\n\
         pub(crate) const SEARCH_TARGET_NAMES: &[&str] = &[{target_names}];\n\
         #[derive(Clone, Copy, Debug, Eq, PartialEq)]\n\
         pub(crate) enum KernelWorkload {{ Search, Pilot }}\n\
         #[derive(Clone, Copy, Debug, Eq, PartialEq)]\n\
         pub(crate) struct KernelSpecialization {{\n\
             pub(crate) workload: KernelWorkload,\n\
             pub(crate) base_name: &'static str,\n\
             pub(crate) target_vars: usize,\n\
             pub(crate) kernel_name: &'static str,\n\
         }}\n\
         pub(crate) const KERNEL_SPECIALIZATIONS: &[KernelSpecialization] = &[{kernel_specializations}];\n"
    );
    std::fs::write(&path, contents)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
}

fn write_generated_search_targets(out_dir: &str, search_targets: &[SearchTargetBuildSpec]) {
    let path = std::path::Path::new(out_dir).join("generated_search_targets.cuh");
    let target_builders = search_targets
        .iter()
        .map(|target| render_target_builder(target.kind))
        .collect::<Vec<_>>()
        .join("\n\n");
    let target_types = search_targets
        .iter()
        .map(|target| format!("    {}<Basis>", target.device_ty))
        .collect::<Vec<_>>()
        .join(",\n");
    let contents = format!(
        "// Generated by build.rs from expr_dag::target_catalog; do not edit.\n\
{target_builders}\n\n\
template <class Basis>\n\
using StandardTargets = std::tuple<\n{target_types}>;\n"
    );
    std::fs::write(&path, contents)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
}

fn emit_expr_dag_rerun_inputs() {
    // These shared Rust modules drive generated CUDA target builders,
    // host target manifests, and AOT kernel specializations. Make the
    // dependency explicit so incremental gpu-search builds refresh
    // generated outputs when the shared catalog changes.
    println!("cargo:rerun-if-changed=../dag/src/target_catalog.rs");
    println!("cargo:rerun-if-changed=../dag/src/kernel_syntax.rs");
}

#[derive(Clone, Copy)]
struct KernelBuildSpec {
    module_ident: &'static str,
    module_name: &'static str,
    src: &'static str,
    ptx_name: &'static str,
    cubin_name: &'static str,
    env_suffix: &'static str,
    scheme_a: bool,
}

impl KernelBuildSpec {
    fn ptx_env_var(self) -> String {
        format!("GPU_SEARCH_KERNEL_{}_PTX", self.env_suffix)
    }

    fn cubin_env_var(self) -> String {
        format!("GPU_SEARCH_KERNEL_{}_CUBIN", self.env_suffix)
    }
}

fn write_generated_kernel_modules(out_dir: &str, kernels: &[KernelBuildSpec]) {
    let path = std::path::Path::new(out_dir).join("kernel_modules.rs");
    let modules = kernels
        .iter()
        .map(|kernel| {
            format!(
                "pub(crate) static {ident}: KernelModuleSpec = KernelModuleSpec {{\n\
                    name: {name:?},\n\
                    cubin_env: \"KERNEL_CUBIN_{suffix}\",\n\
                    ptx_env: \"KERNEL_PTX_{suffix}\",\n\
                    embedded_cubin: include_bytes!(env!(\"GPU_SEARCH_KERNEL_{suffix}_CUBIN\")),\n\
                }};\n",
                ident = kernel.module_ident,
                name = kernel.module_name,
                suffix = kernel.env_suffix,
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, modules)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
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

    // Cross-check form-class constants between kernel_frontier.cuh and
    // launch_frontier.rs. Fails the build if they drift.
    emit_expr_dag_rerun_inputs();
    check_form_class_constants();
    check_search_basis_targets("src/eml_search_basis.cuh", "EmlSearchBasis");
    check_search_basis_targets("src/tt_search_basis.cuh", "TtSearchBasis");
    check_search_basis_metadata("src/eml_search_basis.cuh", KernelBasis::Eml);
    check_search_basis_metadata("src/tt_search_basis.cuh", KernelBasis::Tt);

    // Opt-in device-side rule tracing. Each fired declarative rule
    // printf's its Meta::name. Slow; for debugging only.
    let rule_tracing = std::env::var("CARGO_FEATURE_RULE_TRACING").is_ok();

    // Per-kernel hit-buffer cap. Overridable via KERNEL_MAX_HITS. The
    // parsed value is also generated into Rust so host allocation and
    // kernel writes cannot drift when the env var is set.
    let max_hits = std::env::var("KERNEL_MAX_HITS").unwrap_or_else(|_| "1048576".to_string());
    let max_hits_value: usize = max_hits
        .parse()
        .expect("KERNEL_MAX_HITS must be a usize decimal literal");
    assert!(
        max_hits_value <= u32::MAX as usize,
        "KERNEL_MAX_HITS must fit in the kernel's u32 hit counter"
    );
    let max_hits_flag = format!("-DKERNEL_MAX_HITS={max_hits}");

    let max_leaves = rewrite_kernel_max_leaves();
    let search_targets = search_target_specs();
    write_generated_kernel_config(&out_dir, max_hits_value, max_leaves, &search_targets);
    write_generated_search_targets(&out_dir, &search_targets);
    println!("cargo:rustc-env=GPU_SEARCH_GENERATED_INCLUDE_DIR={out_dir}");
    println!("cargo:rerun-if-changed=src/rewrite_kernel_config.cuh");

    // Separate kernel source files → separate PTX artifacts
    // plus exact-arch CUBIN images. PTX stays available for text
    // invariants and source inspection; runtime launchers load CUBIN
    // by default to avoid first-use driver JIT.
    //
    // `kernel_scatter_ep.cu` (radix_partitioning.md §4) is a standalone
    // file for the three scatter strategies compared by experiment E2.
    // Kept separate from the frontier TU so it can compile without
    // dragging in the frontier kernel's template instantiations.
    //
    // `scheme-a` feature adds a conditional extra: a 64-bit fingerprint
    // variant of the frontier kernel (see
    // `docs/research/smaller_fingerprints.md` §2A). Compiled with
    // `-DSCHEME_A` so `kernel_pilot_fingerprint.cuh` exposes its
    // `pool_subtree_hash_fp64` helper.
    let mut kernel_sources = vec![
        KernelBuildSpec {
            module_ident: "SEARCH",
            module_name: "search",
            src: "src/kernel_search.cu",
            ptx_name: "kernel_search.ptx",
            cubin_name: "kernel_search.cubin",
            env_suffix: "SEARCH",
            scheme_a: false,
        },
        KernelBuildSpec {
            module_ident: "TT_SEARCH",
            module_name: "tt-search",
            src: "src/kernel_tt.cu",
            ptx_name: "kernel_tt.ptx",
            cubin_name: "kernel_tt.cubin",
            env_suffix: "TT_SEARCH",
            scheme_a: false,
        },
        KernelBuildSpec {
            module_ident: "PILOT",
            module_name: "pilot",
            src: "src/kernel_pilot.cu",
            ptx_name: "kernel_pilot.ptx",
            cubin_name: "kernel_pilot.cubin",
            env_suffix: "PILOT",
            scheme_a: false,
        },
        KernelBuildSpec {
            module_ident: "TT_PILOT",
            module_name: "tt-pilot",
            src: "src/kernel_tt_pilot.cu",
            ptx_name: "kernel_tt_pilot.ptx",
            cubin_name: "kernel_tt_pilot.cubin",
            env_suffix: "TT_PILOT",
            scheme_a: false,
        },
        KernelBuildSpec {
            module_ident: "FRONTIER",
            module_name: "frontier",
            src: "src/kernel_frontier_ep.cu",
            ptx_name: "kernel_frontier.ptx",
            cubin_name: "kernel_frontier.cubin",
            env_suffix: "FRONTIER",
            scheme_a: false,
        },
        KernelBuildSpec {
            module_ident: "TT_FRONTIER",
            module_name: "tt-frontier",
            src: "src/kernel_tt_frontier_ep.cu",
            ptx_name: "kernel_tt_frontier.ptx",
            cubin_name: "kernel_tt_frontier.cubin",
            env_suffix: "TT_FRONTIER",
            scheme_a: false,
        },
        KernelBuildSpec {
            module_ident: "SCATTER",
            module_name: "scatter",
            src: "src/kernel_scatter_ep.cu",
            ptx_name: "kernel_scatter.ptx",
            cubin_name: "kernel_scatter.cubin",
            env_suffix: "SCATTER",
            scheme_a: false,
        },
    ];
    if std::env::var("CARGO_FEATURE_SCHEME_A").is_ok() {
        kernel_sources.push(KernelBuildSpec {
            module_ident: "SCHEME_A",
            module_name: "scheme-a",
            src: "src/kernel_scheme_a.cu",
            ptx_name: "kernel_scheme_a.ptx",
            cubin_name: "kernel_scheme_a.cubin",
            env_suffix: "SCHEME_A",
            scheme_a: true,
        });
    }
    write_generated_kernel_modules(&out_dir, &kernel_sources);
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SCHEME_A");
    // Integration tests read the PTX paths via rustc-env vars
    // rather than re-deriving OUT_DIR at test time. One var per
    // kernel, matching the runtime KERNEL_{PTX,CUBIN}_* override
    // names so the build-time and runtime manifests stay aligned.
    for kernel in &kernel_sources {
        let ptx_path = format!("{out_dir}/{}", kernel.ptx_name);
        let cubin_path = format!("{out_dir}/{}", kernel.cubin_name);
        println!("cargo:rustc-env={}={ptx_path}", kernel.ptx_env_var());
        println!("cargo:rustc-env={}={cubin_path}", kernel.cubin_env_var());
    }

    // Parallelize nvcc: each kernel TU is a ~2 min single-threaded
    // template instantiation, so running them concurrently is bounded
    // by the slowest TU instead of the sum of every TU. Each nvcc can
    // reach ~2 GB RAM during instantiation; on a machine with
    // <8 GB RAM, drop to serial by setting GPU_SEARCH_SERIAL_NVCC=1.
    let serial = std::env::var("GPU_SEARCH_SERIAL_NVCC").is_ok();
    println!("cargo:rerun-if-env-changed=GPU_SEARCH_SERIAL_NVCC");
    let ptxas = find_ptxas();
    if serial {
        for kernel in &kernel_sources {
            let ptx_path = format!("{out_dir}/{}", kernel.ptx_name);
            let cubin_path = format!("{out_dir}/{}", kernel.cubin_name);
            compile_kernel(
                kernel.src,
                &ptx_path,
                &cubin_path,
                &out_dir,
                &arch,
                &compiler,
                &ptxas,
                rule_tracing,
                &max_hits_flag,
                kernel.scheme_a,
            );
        }
    } else {
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(kernel_sources.len());
            for kernel in &kernel_sources {
                let ptx_path = format!("{out_dir}/{}", kernel.ptx_name);
                let cubin_path = format!("{out_dir}/{}", kernel.cubin_name);
                let arch_ref = &arch;
                let compiler_ref = &compiler;
                let ptxas_ref = &ptxas;
                let generated_include_dir_ref = out_dir.as_str();
                let max_hits_flag_ref = &max_hits_flag;
                let kernel = *kernel;
                handles.push(scope.spawn(move || {
                    compile_kernel(
                        kernel.src,
                        &ptx_path,
                        &cubin_path,
                        generated_include_dir_ref,
                        arch_ref,
                        compiler_ref,
                        ptxas_ref,
                        rule_tracing,
                        max_hits_flag_ref,
                        kernel.scheme_a,
                    );
                }));
            }
            for h in handles {
                // Surface a kernel-compile panic as a build.rs panic
                // rather than silently ignoring it.
                h.join().expect("parallel kernel compile panicked");
            }
        });
    }

    // Re-run ONLY when a CUDA source (.cu / .cuh) changes. A blanket
    // `rerun-if-changed=src` treats `.rs` edits as build-script
    // triggers too, and because this script always rebuilds every
    // PTX, a one-line Rust change would pay the full ~3× nvcc cost.
    // Cargo's regular dependency tracking handles `.rs` files.
    emit_cuda_rerun(std::path::Path::new("src"));
    println!("cargo:rerun-if-env-changed=CUDA_CC");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=PTXAS");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_RULE_TRACING");
    println!("cargo:rerun-if-env-changed=KERNEL_MAX_HITS");
}

/// Emit `cargo:rerun-if-changed=` directives for every `.cu` / `.cuh`
/// file found recursively below `dir`. Using std's `read_dir` avoids
/// a walkdir dep for what's a simple two-extension filter.
fn emit_cuda_rerun(dir: &std::path::Path) {
    let Ok(iter) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in iter.flatten() {
        let path = entry.path();
        if path.is_dir() {
            emit_cuda_rerun(&path);
        } else if let Some(ext) = path.extension() {
            if ext == "cu" || ext == "cuh" {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
}

fn find_ptxas() -> String {
    if let Ok(path) = std::env::var("PTXAS") {
        return path;
    }
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        let candidate = std::path::Path::new(&cuda_path).join("bin").join("ptxas");
        if candidate.exists() {
            return candidate.display().to_string();
        }
    }
    "ptxas".to_string()
}

fn compile_kernel(
    src: &str,
    ptx_path: &str,
    cubin_path: &str,
    generated_include_dir: &str,
    arch: &str,
    compiler: &str,
    ptxas: &str,
    rule_tracing: bool,
    max_hits_flag: &str,
    scheme_a: bool,
) {
    let compiler_name = std::path::Path::new(compiler)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(compiler);
    let status = if compiler_name == "clang" || compiler_name == "clang++" {
        // Clang CUDA: LLVM NVPTX backend. Requires CUDA_PATH pointing to a
        // directory containing bin/ptxas (set by the flake's shellHook).
        let cuda_path =
            std::env::var("CUDA_PATH").expect("CUDA_CC=clang requires CUDA_PATH to be set");
        let mut cmd = std::process::Command::new(compiler);
        if rule_tracing {
            cmd.arg("-DKERNEL_TRACE_RULES");
        }
        if scheme_a {
            cmd.arg("-DSCHEME_A");
        }
        cmd.arg(&max_hits_flag);
        cmd.arg("-I").arg(generated_include_dir);
        cmd.args([
            &format!("--cuda-gpu-arch={arch}"),
            "-O3",
            "-gline-tables-only",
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
            ptx_path,
            src,
        ])
        .env("NIX_HARDENING_ENABLE", "")
        .status()
        .unwrap_or_else(|_| panic!("{compiler} not found — install clang with CUDA support"))
    } else {
        // nvcc: NVIDIA's compiler. Produces PTX via NVVM.
        let mut cmd = std::process::Command::new(compiler);
        if rule_tracing {
            cmd.arg("-DKERNEL_TRACE_RULES");
        }
        if scheme_a {
            cmd.arg("-DSCHEME_A");
        }
        cmd.arg(&max_hits_flag);
        cmd.arg("-I").arg(generated_include_dir);
        cmd.args([
            "-ptx",
            &format!("-arch={arch}"),
            "-O3",
            "-lineinfo",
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
            ptx_path,
            src,
        ])
        .status()
        .unwrap_or_else(|_| panic!("{compiler} not found — build with `nix develop .#cuda`"))
    };
    assert!(status.success(), "CUDA kernel compilation failed for {src}");

    let status = std::process::Command::new(ptxas)
        .args([
            &format!("-arch={arch}"),
            "-lineinfo",
            "--allow-expensive-optimizations=true",
            "-o",
            cubin_path,
            ptx_path,
        ])
        .status()
        .unwrap_or_else(|_| panic!("{ptxas} not found — build with `nix develop .#cuda`"));
    assert!(status.success(), "ptxas CUBIN assembly failed for {src}");
}
