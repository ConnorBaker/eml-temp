use expr_dag::LeafPolicy;
use expr_dag::kernel_syntax::{BasisExpr, KernelBasis};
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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

fn workload_name(workload: KernelWorkloadSpec) -> &'static str {
    match workload {
        KernelWorkloadSpec::Search => "search",
        KernelWorkloadSpec::Pilot => "pilot",
    }
}

fn basis_pascal(basis: KernelBasis) -> String {
    basis.rust_ident().to_string()
}

fn basis_code_ident(basis: KernelBasis) -> String {
    basis.rust_ident().to_ascii_lowercase()
}

fn basis_const_prefix(basis: KernelBasis) -> String {
    basis.rust_ident().to_ascii_uppercase()
}

fn basis_search_ty(basis: KernelBasis) -> String {
    format!("{}SearchBasis", basis_pascal(basis))
}

fn basis_theory_ty(basis: KernelBasis) -> String {
    format!("{}Theory", basis_pascal(basis))
}

fn basis_runtime_ty(basis: KernelBasis) -> String {
    format!("{}Runtime", basis_pascal(basis))
}

const AOT_LEAF_POLICIES: &[LeafPolicy] = &[LeafPolicy::Minimal, LeafPolicy::FullExtendedReal];

fn leaf_policy_code_ident(policy: LeafPolicy) -> &'static str {
    match policy {
        LeafPolicy::Minimal => "minimal",
        LeafPolicy::FullExtendedReal => "full",
    }
}

fn leaf_policy_const_part(policy: LeafPolicy) -> &'static str {
    match policy {
        LeafPolicy::Minimal => "MINIMAL",
        LeafPolicy::FullExtendedReal => "FULL",
    }
}

fn leaf_policy_rust_expr(policy: LeafPolicy) -> &'static str {
    match policy {
        LeafPolicy::Minimal => "expr_dag::LeafPolicy::Minimal",
        LeafPolicy::FullExtendedReal => "expr_dag::LeafPolicy::FullExtendedReal",
    }
}

fn leaf_policy_cuda_expr(policy: LeafPolicy) -> &'static str {
    match policy {
        LeafPolicy::Minimal => "LeafPolicy::Minimal",
        LeafPolicy::FullExtendedReal => "LeafPolicy::FullExtendedReal",
    }
}

fn kernel_entry_name(
    basis: KernelBasis,
    workload: KernelWorkloadSpec,
    target_vars: usize,
    leaf_policy: LeafPolicy,
) -> String {
    let policy = leaf_policy_code_ident(leaf_policy);
    match workload {
        KernelWorkloadSpec::Search => {
            format!(
                "search_kernel_{}_{policy}_vars{target_vars}_batched",
                basis_code_ident(basis),
            )
        }
        KernelWorkloadSpec::Pilot => format!(
            "pilot_fingerprint_kernel_{}_{policy}_vars{target_vars}_batched",
            basis_code_ident(basis),
        ),
    }
}

fn kernel_const_ident(
    basis: KernelBasis,
    workload: KernelWorkloadSpec,
    target_vars: usize,
    leaf_policy: LeafPolicy,
) -> String {
    let workload_name = match workload {
        KernelWorkloadSpec::Search => "SEARCH",
        KernelWorkloadSpec::Pilot => "PILOT",
    };
    let policy = leaf_policy_const_part(leaf_policy);
    format!(
        "{}_{workload_name}_{policy}_VARS{target_vars}",
        basis_const_prefix(basis)
    )
}

/// Return the set of `KernelBasis` variants for which generated nvcc TUs should
/// be emitted. Defaults to `[Eml]` only (five generated EML kernels; the
/// standalone scatter kernel is emitted separately). With `gpu-bases-full`,
/// emits all 14 bases × 5 generated kernel kinds = 70 generated TUs, plus
/// scatter.
///
/// See `docs/research/build_speedup.md` Tier 2 #5. Default-off because cold
/// `cargo build -p gpu-search` time is dominated by these nvcc invocations
/// (~2.5 min × 70 generated TUs unbounded; bounded by recent commit 8b78a55).
fn kernel_bases_to_build() -> &'static [KernelBasis] {
    if std::env::var("CARGO_FEATURE_GPU_BASES_FULL").is_ok() {
        KernelBasis::ALL
    } else {
        const EML_ONLY: &[KernelBasis] = &[KernelBasis::Eml];
        EML_ONLY
    }
}

fn basis_kernel_specializations() -> impl Iterator<
    Item = (
        KernelWorkloadSpec,
        KernelBasis,
        usize,
        LeafPolicy,
        String,
        String,
    ),
> {
    kernel_bases_to_build().iter().copied().flat_map(|basis| {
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
            .flat_map(|(workload, basis, target_vars)| {
                AOT_LEAF_POLICIES
                    .iter()
                    .copied()
                    .map(move |leaf_policy| (workload, basis, target_vars, leaf_policy))
            })
            .map(|(workload, basis, target_vars, leaf_policy)| {
                (
                    workload,
                    basis,
                    target_vars,
                    leaf_policy,
                    kernel_const_ident(basis, workload, target_vars, leaf_policy),
                    kernel_entry_name(basis, workload, target_vars, leaf_policy),
                )
            })
    })
}

fn generated_entrypoint_src_name(
    basis: KernelBasis,
    workload: KernelWorkloadSpec,
    leaf_policy: LeafPolicy,
) -> String {
    format!(
        "generated_kernel_{}_{}_{}.cu",
        basis_code_ident(basis),
        workload_name(workload),
        leaf_policy_code_ident(leaf_policy),
    )
}

fn generated_frontier_src_name(basis: KernelBasis) -> String {
    format!("generated_kernel_{}_frontier.cu", basis_code_ident(basis))
}

fn generated_frontier_fp64_src_name(basis: KernelBasis) -> String {
    format!(
        "generated_kernel_{}_frontier_fp64.cu",
        basis_code_ident(basis)
    )
}

fn kernel_image_stem(
    basis: KernelBasis,
    workload: KernelWorkloadSpec,
    leaf_policy: LeafPolicy,
) -> String {
    format!(
        "kernel_{}_{}_{}",
        basis_code_ident(basis),
        workload_name(workload),
        leaf_policy_code_ident(leaf_policy),
    )
}

fn kernel_module_name(
    basis: KernelBasis,
    workload: KernelWorkloadSpec,
    leaf_policy: LeafPolicy,
) -> String {
    format!(
        "{}-{}-{}",
        basis.as_str(),
        workload_name(workload),
        leaf_policy_code_ident(leaf_policy),
    )
}

fn frontier_entry_name(basis: KernelBasis) -> Option<String> {
    if basis.arity() < 2 {
        return None;
    }
    Some(format!(
        "frontier_join_kernel_{}_arity{}",
        basis_code_ident(basis),
        basis.arity()
    ))
}

fn frontier_fp64_entry_name(basis: KernelBasis) -> Option<String> {
    if basis.arity() < 2 {
        return None;
    }
    Some(format!(
        "frontier_join_kernel_{}_arity{}_fp64",
        basis_code_ident(basis),
        basis.arity()
    ))
}

fn frontier_kernel_const_ident(basis: KernelBasis) -> Option<String> {
    if basis.arity() < 2 {
        return None;
    }
    Some(format!(
        "{}_FRONTIER_ARITY{}",
        basis_const_prefix(basis),
        basis.arity()
    ))
}

fn frontier_fp64_kernel_const_ident(basis: KernelBasis) -> Option<String> {
    if basis.arity() < 2 {
        return None;
    }
    Some(format!(
        "{}_FRONTIER_ARITY{}_FP64",
        basis_const_prefix(basis),
        basis.arity()
    ))
}

fn frontier_kernel_image_stem(basis: KernelBasis) -> Option<String> {
    frontier_entry_name(basis).map(|_| format!("kernel_{}_frontier", basis_code_ident(basis)))
}

fn frontier_fp64_kernel_image_stem(basis: KernelBasis) -> Option<String> {
    frontier_fp64_entry_name(basis)
        .map(|_| format!("kernel_{}_frontier_fp64", basis_code_ident(basis)))
}

fn frontier_module_ident_for(basis: KernelBasis) -> Option<String> {
    frontier_entry_name(basis).map(|_| format!("{}_FRONTIER", basis_const_prefix(basis)))
}

fn frontier_fp64_module_ident_for(basis: KernelBasis) -> Option<String> {
    frontier_fp64_entry_name(basis).map(|_| format!("{}_FRONTIER_FP64", basis_const_prefix(basis)))
}

fn frontier_module_name(basis: KernelBasis) -> Option<String> {
    frontier_entry_name(basis).map(|_| format!("{}-frontier", basis.as_str()))
}

fn frontier_fp64_module_name(basis: KernelBasis) -> Option<String> {
    frontier_fp64_entry_name(basis).map(|_| format!("{}-frontier-fp64", basis.as_str()))
}

fn frontier_kernel_build_specs(out_dir: &str) -> Vec<KernelBuildSpec> {
    kernel_bases_to_build()
        .iter()
        .copied()
        .filter_map(|basis| {
            let stem = frontier_kernel_image_stem(basis)?;
            Some(KernelBuildSpec {
                module_ident: frontier_module_ident_for(basis)?,
                module_name: frontier_module_name(basis)?,
                src: std::path::Path::new(out_dir)
                    .join(generated_frontier_src_name(basis))
                    .display()
                    .to_string(),
                ptx_name: format!("{stem}.ptx"),
                cubin_name: format!("{stem}.cubin"),
                env_suffix: frontier_module_ident_for(basis)?,
            })
        })
        .collect()
}

fn frontier_fp64_kernel_build_specs(out_dir: &str) -> Vec<KernelBuildSpec> {
    kernel_bases_to_build()
        .iter()
        .copied()
        .filter_map(|basis| {
            let stem = frontier_fp64_kernel_image_stem(basis)?;
            Some(KernelBuildSpec {
                module_ident: frontier_fp64_module_ident_for(basis)?,
                module_name: frontier_fp64_module_name(basis)?,
                src: std::path::Path::new(out_dir)
                    .join(generated_frontier_fp64_src_name(basis))
                    .display()
                    .to_string(),
                ptx_name: format!("{stem}.ptx"),
                cubin_name: format!("{stem}.cubin"),
                env_suffix: frontier_fp64_module_ident_for(basis)?,
            })
        })
        .collect()
}

fn rewrite_kernel_build_specs(out_dir: &str) -> Vec<KernelBuildSpec> {
    kernel_bases_to_build()
        .iter()
        .copied()
        .flat_map(|basis| {
            [KernelWorkloadSpec::Search, KernelWorkloadSpec::Pilot]
                .into_iter()
                .flat_map(move |workload| {
                    AOT_LEAF_POLICIES
                        .iter()
                        .copied()
                        .map(move |leaf_policy| (workload, leaf_policy))
                })
                .map(move |(workload, leaf_policy)| {
                    let stem = kernel_image_stem(basis, workload, leaf_policy);
                    let module_ident = module_ident_for(basis, workload, leaf_policy);
                    KernelBuildSpec {
                        module_ident: module_ident.clone(),
                        module_name: kernel_module_name(basis, workload, leaf_policy),
                        src: std::path::Path::new(out_dir)
                            .join(generated_entrypoint_src_name(basis, workload, leaf_policy))
                            .display()
                            .to_string(),
                        ptx_name: format!("{stem}.ptx"),
                        cubin_name: format!("{stem}.cubin"),
                        env_suffix: module_ident,
                    }
                })
        })
        .collect()
}

fn render_cuda_basis_expr(expr: &BasisExpr, basis_ty: &str) -> String {
    match expr {
        BasisExpr::Arg(idx) => format!("children[{idx}]"),
        BasisExpr::Rat(0) => format!("search_basis::zero<{basis_ty}>()"),
        BasisExpr::Rat(1) => format!("search_basis::one<{basis_ty}>()"),
        BasisExpr::Rat(value) => {
            format!("search_basis::rat<{basis_ty}>(s, static_cast<int8_t>({value}))")
        }
        BasisExpr::NegInf => format!("search_basis::neginf<{basis_ty}>()"),
        BasisExpr::PosInf => format!("search_basis::posinf<{basis_ty}>()"),
        BasisExpr::Undef => {
            format!("backend::gpu::BasisTraits<typename {basis_ty}::tag>::undef_expr()")
        }
        BasisExpr::Exp(child) => {
            format!(
                "runtime::exp(s, {})",
                render_cuda_basis_expr(child, basis_ty)
            )
        }
        BasisExpr::Ln(child) => {
            format!(
                "runtime::ln(s, {})",
                render_cuda_basis_expr(child, basis_ty)
            )
        }
        BasisExpr::Recip(child) => {
            format!(
                "runtime::recip(s, {})",
                render_cuda_basis_expr(child, basis_ty)
            )
        }
        BasisExpr::Add(left, right) => format!(
            "runtime::add(s, {}, {})",
            render_cuda_basis_expr(left, basis_ty),
            render_cuda_basis_expr(right, basis_ty)
        ),
        BasisExpr::Sub(left, right) => format!(
            "runtime::sub(s, {}, {})",
            render_cuda_basis_expr(left, basis_ty),
            render_cuda_basis_expr(right, basis_ty)
        ),
        BasisExpr::Mul(left, right) => format!(
            "runtime::mul(s, {}, {})",
            render_cuda_basis_expr(left, basis_ty),
            render_cuda_basis_expr(right, basis_ty)
        ),
    }
}

fn render_var_list(namespace: &str, max_vars: usize) -> String {
    if max_vars == 0 {
        String::new()
    } else {
        format!("syntax::{namespace}::Var")
    }
}

fn render_leaf_enum(max_vars: usize) -> String {
    let mut leaves = vec![
        "NEGINF".to_string(),
        "ZERO".to_string(),
        "ONE".to_string(),
        "POSINF".to_string(),
    ];
    leaves.extend((0..max_vars).map(|idx| format!("VAR{idx}")));
    leaves.push("NUM_LEAVES_".to_string());
    leaves.join(", ")
}

fn generated_basis_kind_specs() -> Vec<(String, String, u8, u8)> {
    let mut specs = Vec::new();
    for &basis in kernel_bases_to_build() {
        let base = basis.as_str().to_string();
        let mut disc = 0u8;
        for kind in ["Undef", "NegInf", "PosInf"] {
            specs.push((base.clone(), kind.to_string(), disc, 0));
            disc += 1;
        }
        specs.push((base.clone(), "Var".to_string(), disc, 2));
        disc += 1;
        for (kind, priority) in [
            ("Rat", 1u8),
            ("Exp", 3),
            ("Ln", 3),
            ("Recip", 3),
            ("Sub", 3),
            ("Add", 3),
            ("Mul", 3),
        ] {
            specs.push((base.clone(), kind.to_string(), disc, priority));
            disc += 1;
        }
    }
    specs
}

fn write_generated_basis_kind_tables(out_dir: &str) {
    let path = std::path::Path::new(out_dir).join("basis_kind_tables.rs");
    let pool_size = rewrite_kernel_config_const_u32("POOL_SIZE") as usize;
    let intern_cap = rewrite_kernel_config_const_u32("INTERN_CAP") as usize;
    let specs = generated_basis_kind_specs()
        .into_iter()
        .map(|(base_name, kind_name, disc, priority)| {
            format!(
                "BasisKindSpec {{ base_name: {base_name:?}, kind_name: {kind_name:?}, \
                 disc: {disc}, priority: {priority} }}"
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let contents = format!(
        "#[derive(Clone, Copy, Debug, Eq, PartialEq)]\n\
         pub struct BasisKindSpec {{\n\
             pub base_name: &'static str,\n\
             pub kind_name: &'static str,\n\
             pub disc: u8,\n\
             pub priority: u8,\n\
         }}\n\
         pub const POOL_SIZE: usize = {pool_size};\n\
         pub const INTERN_CAP: usize = {intern_cap};\n\
         pub const BASIS_KIND_SPECS: &[BasisKindSpec] = &[{specs}];\n"
    );
    std::fs::write(&path, contents)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
}

fn write_generated_basis_headers(out_dir: &str) {
    for &basis in kernel_bases_to_build() {
        write_generated_include_wrappers(out_dir, basis);
        write_generated_search_basis(out_dir, basis);
        write_generated_syntax_kinds(out_dir, basis);
        write_generated_syntax_arity(out_dir, basis);
        write_generated_syntax_expr(out_dir, basis);
        write_generated_syntax_dispatch(out_dir, basis);
        write_generated_theory_seeds(out_dir, basis);
        write_generated_theory_domains(out_dir, basis);
        write_generated_theory_compute_properties(out_dir, basis);
        write_generated_theory_plan_properties(out_dir, basis);
        write_generated_theory(out_dir, basis);
        write_generated_theory_audits(out_dir, basis);
        write_generated_backend_alg(out_dir, basis);
        write_generated_backend_pool(out_dir, basis);
        write_generated_backend_traits(out_dir, basis);
        write_generated_backend_handlers(out_dir, basis);
        write_generated_backend_rewrite_logic(out_dir, basis);
        write_generated_backend_supported_shapes(out_dir, basis);
    }
}

fn write_file(out_dir: &str, filename: String, contents: String) {
    let path = std::path::Path::new(out_dir).join(filename);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .unwrap_or_else(|e| panic!("failed to create {}: {e}", parent.display()));
    }
    std::fs::write(&path, contents)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
}

fn write_generated_include_wrapper(out_dir: &str, path: String, generated_header: String) {
    write_file(
        out_dir,
        path,
        format!(
            "#pragma once\n\
             \n\
             // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
             \n\
             #include \"{generated_header}\"\n"
        ),
    );
}

fn write_generated_include_wrappers(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    for (path, generated_header) in [
        (
            format!("syntax/{ns}/kinds.cuh"),
            format!("generated_syntax_{ns}_kinds.cuh"),
        ),
        (
            format!("syntax/{ns}/arity.cuh"),
            format!("generated_syntax_{ns}_arity.cuh"),
        ),
        (
            format!("syntax/{ns}/expr.cuh"),
            format!("generated_syntax_{ns}_expr.cuh"),
        ),
        (
            format!("syntax/{ns}/dispatch.cuh"),
            format!("generated_syntax_{ns}_dispatch.cuh"),
        ),
        (
            format!("theory/{ns}/seeds.cuh"),
            format!("generated_theory_{ns}_seeds.cuh"),
        ),
        (
            format!("theory/{ns}/domains.cuh"),
            format!("generated_theory_{ns}_domains.cuh"),
        ),
        (
            format!("theory/{ns}/compute_properties.cuh"),
            format!("generated_theory_{ns}_compute_properties.cuh"),
        ),
        (
            format!("theory/{ns}/plan_properties.cuh"),
            format!("generated_theory_{ns}_plan_properties.cuh"),
        ),
        (
            format!("theory/{ns}/theory.cuh"),
            format!("generated_theory_{ns}_theory.cuh"),
        ),
        (
            format!("theory/{ns}/audits.cuh"),
            format!("generated_theory_{ns}_audits.cuh"),
        ),
        (
            format!("backend/gpu/{ns}/alg.cuh"),
            format!("generated_backend_{ns}_alg.cuh"),
        ),
        (
            format!("backend/gpu/{ns}/pool.cuh"),
            format!("generated_backend_{ns}_pool.cuh"),
        ),
        (
            format!("backend/gpu/{ns}/traits.cuh"),
            format!("generated_backend_{ns}_traits.cuh"),
        ),
        (
            format!("backend/gpu/{ns}/handlers.cuh"),
            format!("generated_backend_{ns}_handlers.cuh"),
        ),
        (
            format!("backend/gpu/{ns}/rewrite_logic.cuh"),
            format!("generated_backend_{ns}_rewrite_logic.cuh"),
        ),
        (
            format!("backend/gpu/{ns}/supported_shapes.cuh"),
            format!("generated_backend_{ns}_supported_shapes.cuh"),
        ),
    ] {
        write_generated_include_wrapper(out_dir, path, generated_header);
    }
}

fn write_generated_search_basis(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let ty = basis_search_ty(basis);
    let runtime_ty = basis_runtime_ty(basis);
    let combine = render_cuda_basis_expr(basis.spec().operator, &ty);
    let leaf_enum = render_leaf_enum(basis.max_vars());
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include <cstdint>\n\
         \n\
         #include \"backend/gpu/{ns}/traits.cuh\"\n\
         #include \"backend/gpu/{ns}/handlers.cuh\"\n\
         #include \"theory/{ns}/theory.cuh\"\n\
         #include \"rewrite_kernel_config.cuh\"\n\
         #include \"search_basis_common.cuh\"\n\
         \n\
         struct {ty} : search_basis::StandardOps<{ty}> {{\n\
             using runtime    = backend::gpu::{ns}::{runtime_ty};\n\
             using state_type = typename runtime::state_type;\n\
             using expr_type  = typename runtime::expr_type;\n\
             using tag        = backend::gpu::{ns}::{ns}_tag;\n\
         \n\
             static constexpr int ARITY = {arity};\n\
             static constexpr uint32_t MAX_TARGET_VARS = {max_vars};\n\
         \n\
             enum class Leaf : uint8_t {{ {leaf_enum} }};\n\
         \n\
             using Targets = search_basis::StandardTargets<{ty}>;\n\
         \n\
             [[nodiscard]] __forceinline__ __device__\n\
             static expr_type combine(state_type* s, const expr_type* children) {{\n\
                 return {combine};\n\
             }}\n\
         }};\n\
         \n\
         static_assert(search_basis::all_targets_valid<{ty}>({ty}::Targets{{}}),\n\
                       \"every generated Target must implement build(State*) -> Expr\");\n",
        arity = basis.arity(),
        max_vars = basis.max_vars(),
    );
    write_file(
        out_dir,
        format!("generated_search_basis_{ns}.cuh"),
        contents,
    );
}

fn write_generated_syntax_kinds(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let table_items = [
        "kind_priority_v<Undef>".to_string(),
        "kind_priority_v<NegInf>".to_string(),
        "kind_priority_v<PosInf>".to_string(),
        "kind_priority_v<Var>".to_string(),
        "kind_priority_v<Rat>".to_string(),
        "kind_priority_v<Exp>".to_string(),
        "kind_priority_v<Ln>".to_string(),
        "kind_priority_v<Recip>".to_string(),
        "kind_priority_v<Sub>".to_string(),
        "kind_priority_v<Add>".to_string(),
        "kind_priority_v<Mul>".to_string(),
    ]
    .into_iter()
    .collect::<Vec<_>>()
    .join(",\n        ");
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include <string_view>\n\
         #include <tuple>\n\
         #include <type_traits>\n\
         \n\
         #include \"syntax/core.cuh\"\n\
         #include \"syntax/kind_traits.cuh\"\n\
         \n\
         namespace syntax::{ns} {{\n\
         \n\
         struct Undef  : NullaryKind<nonfinite_t> {{ static constexpr std::string_view egglog_name = \"Undef\"; }};\n\
         struct NegInf : NullaryKind<nonfinite_t> {{ static constexpr std::string_view egglog_name = \"NegInf\"; }};\n\
         struct PosInf : NullaryKind<nonfinite_t> {{ static constexpr std::string_view egglog_name = \"PosInf\"; }};\n\
         struct Var    : ValueKind<finite_t> {{ static constexpr std::string_view egglog_name = \"Var\"; }};\n\
         struct Rat    : ValueKind<finite_t> {{ static constexpr std::string_view egglog_name = \"Rat\"; }};\n\
         struct Exp    : UnaryKind<finite_t> {{ static constexpr std::string_view egglog_name = \"Exp\"; }};\n\
         struct Ln     : UnaryKind<finite_t> {{ static constexpr std::string_view egglog_name = \"Ln\"; }};\n\
         struct Recip  : UnaryKind<finite_t> {{ static constexpr std::string_view egglog_name = \"Recip\"; }};\n\
         struct Sub    : BinaryKind<finite_t> {{ static constexpr std::string_view egglog_name = \"Sub\"; }};\n\
         struct Add    : BinaryKind<finite_t, commutative_t> {{ static constexpr std::string_view egglog_name = \"Add\"; }};\n\
         struct Mul    : BinaryKind<finite_t, commutative_t> {{ static constexpr std::string_view egglog_name = \"Mul\"; }};\n\
         \n\
         using Kinds = std::tuple<Undef, NegInf, PosInf, Var, Rat, Exp, Ln, Recip, Sub, Add, Mul>;\n\
         \n\
         template <class K>\n\
         using KindTraits = syntax::KindTraitsFor<Kinds, K>;\n\
         \n\
         template <class K>\n\
         concept Kind = syntax::KindOf<Kinds, K>;\n\
         \n\
         static_assert(syntax::all_kinds<Kinds>(Kinds{{}}),\n\
                       \"every type in Kinds must satisfy KindOf<Kinds, K>\");\n\
         \n\
         template <Kind K> inline constexpr uint8_t disc_v           = KindTraits<K>::disc;\n\
         template <Kind K> inline constexpr bool    is_unary_v       = KindTraits<K>::is_unary;\n\
         template <Kind K> inline constexpr bool    is_binary_v      = KindTraits<K>::is_binary;\n\
         template <Kind K> inline constexpr bool    is_commutative_v = KindTraits<K>::is_commutative;\n\
         template <Kind K> inline constexpr bool    is_finite_v      = KindTraits<K>::is_finite;\n\
         template <Kind K> inline constexpr bool    is_infinite_v    = !KindTraits<K>::is_finite && !std::is_same_v<K, Undef>;\n\
         template <Kind K> inline constexpr bool    is_singleton_v   = KindTraits<K>::is_singleton;\n\
         \n\
         template <class K> struct KindPriority : std::integral_constant<uint8_t, 3> {{}};\n\
         template <> struct KindPriority<Undef>  : std::integral_constant<uint8_t, 0> {{}};\n\
         template <> struct KindPriority<NegInf> : std::integral_constant<uint8_t, 0> {{}};\n\
         template <> struct KindPriority<PosInf> : std::integral_constant<uint8_t, 0> {{}};\n\
         template <> struct KindPriority<Var>    : std::integral_constant<uint8_t, 2> {{}};\n\
         template <> struct KindPriority<Rat>    : std::integral_constant<uint8_t, 1> {{}};\n\
         \n\
         template <Kind K> inline constexpr uint8_t kind_priority_v = KindPriority<K>::value;\n\
         \n\
         [[nodiscard]] __forceinline__ __host__ __device__\n\
         constexpr uint8_t priority_of_disc(uint8_t disc) {{\n\
             constexpr uint8_t table[{kind_count}] = {{\n\
                 {table_items},\n\
             }};\n\
             return table[disc];\n\
         }}\n\
         \n\
         [[nodiscard]] __forceinline__ __host__ __device__\n\
         constexpr bool commutative_needs_swap(uint8_t a_disc, uint8_t a_idx,\n\
                                               uint8_t b_disc, uint8_t b_idx) {{\n\
             const uint8_t a_pri = priority_of_disc(a_disc);\n\
             const uint8_t b_pri = priority_of_disc(b_disc);\n\
             return (a_pri > b_pri) || (a_pri == b_pri && a_idx > b_idx);\n\
         }}\n\
         \n\
         static_assert(priority_of_disc(disc_v<Undef>)  == 0, \"Undef priority\");\n\
         static_assert(priority_of_disc(disc_v<NegInf>) == 0, \"NegInf priority\");\n\
         static_assert(priority_of_disc(disc_v<PosInf>) == 0, \"PosInf priority\");\n\
         static_assert(priority_of_disc(disc_v<Rat>)    == 1, \"Rat priority\");\n\
         static_assert(priority_of_disc(disc_v<Var>)    == 2, \"Var priority\");\n\
         static_assert(priority_of_disc(disc_v<Mul>)    == 3, \"Mul priority\");\n\
         static_assert(priority_of_disc(disc_v<Recip>)  == 3, \"Recip priority\");\n\
         static_assert(!commutative_needs_swap(disc_v<Rat>, 9, disc_v<Mul>, 0),\n\
                       \"Rat must precede compound kinds even with a higher pool idx\");\n\
         static_assert( commutative_needs_swap(disc_v<Mul>, 0, disc_v<Rat>, 9),\n\
                       \"Compound kinds must swap past Rat\");\n\
         static_assert(!commutative_needs_swap(disc_v<Mul>, 3, disc_v<Recip>, 7),\n\
                       \"Within a priority band, lower pool idx wins\");\n\
         static_assert( commutative_needs_swap(disc_v<Recip>, 7, disc_v<Mul>, 3),\n\
                       \"Within a priority band, higher pool idx swaps\");\n\
         static_assert(!commutative_needs_swap(disc_v<Var>, 5, disc_v<Var>, 7),\n\
                       \"Var0 idx 5 precedes Var1 idx 7 within variable priority band\");\n\
         static_assert( commutative_needs_swap(disc_v<Var>, 7, disc_v<Var>, 5),\n\
                       \"Var1 idx 7 must swap past Var0 idx 5\");\n\
         static_assert(!commutative_needs_swap(disc_v<Rat>, 7, disc_v<Rat>, 7),\n\
                       \"identical (disc, idx) must not trigger swap\");\n\
         \n\
         }}  // namespace syntax::{ns}\n",
        kind_count = 11,
    );
    write_file(
        out_dir,
        format!("generated_syntax_{ns}_kinds.cuh"),
        contents,
    );
}

fn write_generated_syntax_arity(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let pascal = basis_pascal(basis);
    let vars = render_var_list(&ns, basis.max_vars());
    let comma_vars = if vars.is_empty() {
        String::new()
    } else {
        format!("{vars},\n            ")
    };
    let kind_allowed_specializations = ["Mul", "Sub", "Add", "Ln", "Exp", "Recip"]
        .into_iter()
        .map(|op| {
            format!(
                "template <> struct KindsAllowed<syntax::{ns}::{op}> : KindsAllowed_{pascal}<syntax::{ns}::{op}> {{}};"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include \"syntax/{ns}/kinds.cuh\"\n\
         #include \"rewrite/signature.cuh\"\n\
         \n\
         namespace rewrite {{\n\
         \n\
         template <> struct ArityOf<syntax::{ns}::Mul>   {{ using type = binary_t; }};\n\
         template <> struct ArityOf<syntax::{ns}::Sub>   {{ using type = binary_t; }};\n\
         template <> struct ArityOf<syntax::{ns}::Add>   {{ using type = binary_t; }};\n\
         template <> struct ArityOf<syntax::{ns}::Ln>    {{ using type = unary_t;  }};\n\
         template <> struct ArityOf<syntax::{ns}::Exp>   {{ using type = unary_t;  }};\n\
         template <> struct ArityOf<syntax::{ns}::Recip> {{ using type = unary_t;  }};\n\
         \n\
         template <> struct IsCommutative<syntax::{ns}::Mul> : std::true_type {{}};\n\
         template <> struct IsCommutative<syntax::{ns}::Add> : std::true_type {{}};\n\
         \n\
         template <class Op>\n\
         struct KindsAllowed_{pascal} {{\n\
             using type = std::tuple<\n\
                 syntax::{ns}::Rat,\n\
                 {comma_vars}syntax::{ns}::Undef, syntax::{ns}::NegInf, syntax::{ns}::PosInf,\n\
                 syntax::{ns}::Mul, syntax::{ns}::Sub, syntax::{ns}::Add,\n\
                 syntax::{ns}::Ln, syntax::{ns}::Exp, syntax::{ns}::Recip>;\n\
         }};\n\
         \n\
         {kind_allowed_specializations}\n\
         \n\
         }}  // namespace rewrite\n"
    );
    write_file(
        out_dir,
        format!("generated_syntax_{ns}_arity.cuh"),
        contents,
    );
}

fn write_generated_syntax_expr(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include \"syntax/expr.cuh\"\n\
         #include \"syntax/{ns}/kinds.cuh\"\n\
         \n\
         namespace syntax::{ns} {{\n\
         \n\
         using Expr = syntax::BasicExpr<Kinds>;\n\
         \n\
         template <Kind K>\n\
         using Id = syntax::BasicId<Kinds, K>;\n\
         \n\
         using Node = syntax::Node<Kinds>;\n\
         \n\
         }}  // namespace syntax::{ns}\n"
    );
    write_file(out_dir, format!("generated_syntax_{ns}_expr.cuh"), contents);
}

fn write_generated_syntax_dispatch(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include \"syntax/dispatch.cuh\"\n\
         #include \"syntax/{ns}/expr.cuh\"\n\
         \n\
         namespace syntax::{ns} {{\n\
         \n\
         using syntax::visit_expr;\n\
         \n\
         }}  // namespace syntax::{ns}\n"
    );
    write_file(
        out_dir,
        format!("generated_syntax_{ns}_dispatch.cuh"),
        contents,
    );
}

fn write_generated_theory_seeds(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let max_vars = basis.max_vars();
    let var_aliases = (0..max_vars)
        .map(|idx| {
            let seed_idx = idx + 5;
            format!("using CanonVar{idx} = CanonicalSeed<syntax::{ns}::Var, {seed_idx}, {idx}>;")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let canonical_nodes = [
        "CanonUndef::node()".to_string(),
        "CanonRatZero::node()".to_string(),
        "CanonRatOne::node()".to_string(),
        "CanonNegInf::node()".to_string(),
        "CanonPosInf::node()".to_string(),
    ]
    .into_iter()
    .chain((0..max_vars).map(|idx| format!("CanonVar{idx}::node()")))
    .collect::<Vec<_>>()
    .join(",\n    ");
    let var_idx_asserts = (0..max_vars)
        .map(|idx| format!("static_assert(CanonVar{idx}::idx == {});", idx + 5))
        .collect::<Vec<_>>()
        .join("\n");
    let var_exprs = (0..max_vars)
        .map(|idx| {
            format!(
                "static constexpr __device__ syntax::{ns}::Expr EXPR_VAR{idx} = CanonVar{idx}::expr();"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let self_asserts = [
        "CanonUndef".to_string(),
        "CanonRatZero".to_string(),
        "CanonRatOne".to_string(),
        "CanonNegInf".to_string(),
        "CanonPosInf".to_string(),
    ]
    .into_iter()
    .chain((0..max_vars).map(|idx| format!("CanonVar{idx}")))
    .map(|name| {
        format!(
            "static_assert(theory::common::canonical_seed_self_consistent<syntax::{ns}::Kinds, {name}>());"
        )
    })
    .collect::<Vec<_>>()
    .join("\n");
    let array_asserts = [
        "CanonUndef".to_string(),
        "CanonRatZero".to_string(),
        "CanonRatOne".to_string(),
        "CanonNegInf".to_string(),
        "CanonPosInf".to_string(),
    ]
    .into_iter()
    .chain((0..max_vars).map(|idx| format!("CanonVar{idx}")))
    .map(|name| format!("static_assert(CANONICAL_NODES[{name}::idx] == {name}::node());"))
    .collect::<Vec<_>>()
    .join("\n");
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include \"syntax/{ns}/expr.cuh\"\n\
         #include \"theory/common/canonical_seed.cuh\"\n\
         \n\
         namespace theory::{ns} {{\n\
         \n\
         template <syntax::{ns}::Kind K, uint8_t Index, int8_t C1 = 0, uint8_t C2 = 0>\n\
         using CanonicalSeed = theory::common::CanonicalSeed<syntax::{ns}::Kinds, K, Index, C1, C2>;\n\
         \n\
         using CanonUndef   = CanonicalSeed<syntax::{ns}::Undef,  0>;\n\
         using CanonRatZero = CanonicalSeed<syntax::{ns}::Rat,    1, 0, 0>;\n\
         using CanonRatOne  = CanonicalSeed<syntax::{ns}::Rat,    2, 1, 0>;\n\
         using CanonNegInf  = CanonicalSeed<syntax::{ns}::NegInf, 3>;\n\
         using CanonPosInf  = CanonicalSeed<syntax::{ns}::PosInf, 4>;\n\
         {var_aliases}\n\
         \n\
         static constexpr __device__ syntax::{ns}::Node CANONICAL_NODES[] = {{\n\
             {canonical_nodes},\n\
         }};\n\
         \n\
         static constexpr uint8_t CANONICAL_COUNT =\n\
             static_cast<uint8_t>(sizeof(CANONICAL_NODES) / sizeof(CANONICAL_NODES[0]));\n\
         \n\
         static_assert(CanonUndef::idx == 0);\n\
         static_assert(CanonRatZero::idx == 1);\n\
         static_assert(CanonRatOne::idx == 2);\n\
         static_assert(CanonNegInf::idx == 3);\n\
         static_assert(CanonPosInf::idx == 4);\n\
         {var_idx_asserts}\n\
         static_assert(CANONICAL_COUNT == {canonical_count});\n\
         \n\
         static constexpr __device__ syntax::{ns}::Expr EXPR_UNDEF    = CanonUndef::expr();\n\
         static constexpr __device__ syntax::{ns}::Expr EXPR_RAT_ZERO = CanonRatZero::expr();\n\
         static constexpr __device__ syntax::{ns}::Expr EXPR_RAT_ONE  = CanonRatOne::expr();\n\
         static constexpr __device__ syntax::{ns}::Expr EXPR_NEGINF   = CanonNegInf::expr();\n\
         static constexpr __device__ syntax::{ns}::Expr EXPR_POSINF   = CanonPosInf::expr();\n\
         {var_exprs}\n\
         \n\
         {self_asserts}\n\
         \n\
         {array_asserts}\n\
         \n\
         }}  // namespace theory::{ns}\n",
        canonical_count = max_vars + 5,
    );
    write_file(
        out_dir,
        format!("generated_theory_{ns}_seeds.cuh"),
        contents,
    );
}

fn write_generated_theory_domains(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include <string_view>\n\
         #include <tuple>\n\
         #include <type_traits>\n\
         \n\
         #include \"syntax/{ns}/kinds.cuh\"\n\
         #include \"rewrite/domain.cuh\"\n\
         \n\
         namespace theory::{ns}::domain {{\n\
         \n\
         namespace detail {{\n\
         template <class T, class Tuple> struct contains;\n\
         template <class T> struct contains<T, std::tuple<>> : std::false_type {{}};\n\
         template <class T, class H, class... Ts>\n\
         struct contains<T, std::tuple<H, Ts...>>\n\
             : std::conditional_t<std::is_same_v<T, H>, std::true_type, contains<T, std::tuple<Ts...>>> {{}};\n\
         template <class T, class Tuple>\n\
         inline constexpr bool contains_v = contains<T, Tuple>::value;\n\
         }}  // namespace detail\n\
         \n\
         struct HasUndef {{\n\
             using tag = HasUndef;\n\
             template <class Arity, class Kinds>\n\
             static constexpr bool covers = detail::contains_v<syntax::{ns}::Undef, Kinds>;\n\
             static constexpr bool egglog_decidable_from_kinds = true;\n\
             static constexpr std::string_view egglog_predicate = \"has-undef\";\n\
             static constexpr bool egglog_is_conjunction = false;\n\
         }};\n\
         \n\
         struct FiniteDomain {{\n\
             using tag = FiniteDomain;\n\
             template <class Arity, class Kinds>\n\
             static constexpr bool covers =\n\
                 !detail::contains_v<syntax::{ns}::NegInf, Kinds> &&\n\
                 !detail::contains_v<syntax::{ns}::PosInf, Kinds> &&\n\
                 !detail::contains_v<syntax::{ns}::Undef,  Kinds>;\n\
             static constexpr bool egglog_decidable_from_kinds = true;\n\
             static constexpr std::string_view egglog_predicate = \"finite-kind\";\n\
             static constexpr bool egglog_is_conjunction = true;\n\
         }};\n\
         \n\
         struct HasOneInfinite {{\n\
             using tag = HasOneInfinite;\n\
             template <class Arity, class Kinds>\n\
             static constexpr bool covers =\n\
                 detail::contains_v<syntax::{ns}::NegInf, Kinds> ||\n\
                 detail::contains_v<syntax::{ns}::PosInf, Kinds>;\n\
             static constexpr bool egglog_decidable_from_kinds = true;\n\
             static constexpr std::string_view egglog_predicate = \"has-one-infinite\";\n\
             static constexpr bool egglog_is_conjunction = false;\n\
         }};\n\
         \n\
         }}  // namespace theory::{ns}::domain\n\
         \n\
         namespace rewrite::domain {{\n\
         \n\
         template <> struct Intersect<theory::{ns}::domain::FiniteDomain,\n\
                                      theory::{ns}::domain::HasOneInfinite>\n\
             {{ using type = NeverDomain; }};\n\
         template <> struct Intersect<theory::{ns}::domain::HasOneInfinite,\n\
                                      theory::{ns}::domain::FiniteDomain>\n\
             {{ using type = NeverDomain; }};\n\
         template <> struct Intersect<theory::{ns}::domain::FiniteDomain,\n\
                                      theory::{ns}::domain::HasUndef>\n\
             {{ using type = NeverDomain; }};\n\
         template <> struct Intersect<theory::{ns}::domain::HasUndef,\n\
                                      theory::{ns}::domain::FiniteDomain>\n\
             {{ using type = NeverDomain; }};\n\
         \n\
         }}  // namespace rewrite::domain\n"
    );
    write_file(
        out_dir,
        format!("generated_theory_{ns}_domains.cuh"),
        contents,
    );
}

fn write_generated_theory_compute_properties(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let theory_ty = basis_theory_ty(basis);
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include <tuple>\n\
         \n\
         #include \"rewrite/computes.cuh\"\n\
         #include \"rewrite/plan.cuh\"\n\
         #include \"backend/gpu/{ns}/pool.cuh\"\n\
         #include \"syntax/{ns}/expr.cuh\"\n\
         #include \"theory/{ns}/seeds.cuh\"\n\
         \n\
         namespace theory::{ns} {{\n\
         struct {theory_ty};\n\
         }}\n\
         \n\
         namespace rewrite::plan {{\n\
         \n\
         template <>\n\
         struct BackendInternFor<backend::gpu::{ns}::State> {{\n\
             template <class Op, class... Args>\n\
             [[nodiscard]] __forceinline__ __device__\n\
             static syntax::{ns}::Expr for_op(backend::gpu::{ns}::State* s, Args... args) {{\n\
                 return backend::gpu::{ns}::intern_for<Op>(s, args...);\n\
             }}\n\
         }};\n\
         \n\
         }}  // namespace rewrite::plan\n\
         \n\
         namespace rewrite::computes {{\n\
         \n\
         template <>\n\
         struct OverflowPolicy<backend::gpu::{ns}::State> {{\n\
             [[nodiscard]] __forceinline__ __device__\n\
             static syntax::{ns}::Expr undef_expr() {{\n\
                 return theory::{ns}::CanonUndef::expr();\n\
             }}\n\
         }};\n\
         \n\
         template <>\n\
         struct BackendRatIntern<backend::gpu::{ns}::State> {{\n\
             [[nodiscard]] __forceinline__ __device__\n\
             static syntax::{ns}::Expr intern_rat(backend::gpu::{ns}::State* s, int8_t v) {{\n\
                 return backend::gpu::{ns}::intern(s, syntax::{ns}::disc_v<syntax::{ns}::Rat>, v, 0);\n\
             }}\n\
         }};\n\
         \n\
         template <>\n\
         struct theory_properties_of<RatAdd_<syntax::{ns}::Rat>, theory::{ns}::{theory_ty}> {{\n\
             using type = std::tuple<\n\
                 properties::IdentityOn<theory::{ns}::CanonRatZero>>;\n\
         }};\n\
         \n\
         template <>\n\
         struct theory_properties_of<RatSub_<syntax::{ns}::Rat>, theory::{ns}::{theory_ty}> {{\n\
             using type = std::tuple<\n\
                 properties::RightIdentityOn<theory::{ns}::CanonRatZero>>;\n\
         }};\n\
         \n\
         template <>\n\
         struct theory_properties_of<RatMul_<syntax::{ns}::Rat>, theory::{ns}::{theory_ty}> {{\n\
             using type = std::tuple<\n\
                 properties::IdentityOn<theory::{ns}::CanonRatOne>,\n\
                 properties::AbsorberOn<theory::{ns}::CanonRatZero>>;\n\
         }};\n\
         \n\
         static_assert(ComputePrimitiveConsistent_v<RatAdd_<syntax::{ns}::Rat>, theory::{ns}::{theory_ty}>,\n\
                       \"RatAdd full property set must be well-formed\");\n\
         static_assert(ComputePrimitiveConsistent_v<RatSub_<syntax::{ns}::Rat>, theory::{ns}::{theory_ty}>,\n\
                       \"RatSub full property set must be well-formed\");\n\
         static_assert(ComputePrimitiveConsistent_v<RatMul_<syntax::{ns}::Rat>, theory::{ns}::{theory_ty}>,\n\
                       \"RatMul full property set must be well-formed\");\n\
         static_assert(ComputePrimitiveConsistent_v<RatNeg_<syntax::{ns}::Rat>, theory::{ns}::{theory_ty}>,\n\
                       \"RatNeg full property set must be well-formed\");\n\
         \n\
         }}  // namespace rewrite::computes\n"
    );
    write_file(
        out_dir,
        format!("generated_theory_{ns}_compute_properties.cuh"),
        contents,
    );
}

fn write_generated_theory_plan_properties(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include \"rewrite/plan.cuh\"\n\
         #include \"syntax/{ns}/kinds.cuh\"\n\
         \n\
         namespace rewrite::plan {{\n\
         \n\
         template <>\n\
         struct has_unwrap_rule<syntax::{ns}::Recip> : std::true_type {{}};\n\
         \n\
         }}  // namespace rewrite::plan\n"
    );
    write_file(
        out_dir,
        format!("generated_theory_{ns}_plan_properties.cuh"),
        contents,
    );
}

fn write_generated_theory(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let theory_ty = basis_theory_ty(basis);
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include \"rewrite/encoding.cuh\"\n\
         #include \"rewrite/match.cuh\"\n\
         #include \"rewrite/signature.cuh\"\n\
         #include \"syntax/{ns}/arity.cuh\"\n\
         #include \"syntax/{ns}/kinds.cuh\"\n\
         #include \"theory/common/standard_rules.cuh\"\n\
         #include \"theory/{ns}/compute_properties.cuh\"\n\
         #include \"theory/{ns}/domains.cuh\"\n\
         #include \"theory/{ns}/plan_properties.cuh\"\n\
         #include \"theory/{ns}/seeds.cuh\"\n\
         \n\
         namespace theory::{ns} {{\n\
         \n\
         using syntax::{ns}::Add;\n\
         using syntax::{ns}::Exp;\n\
         using syntax::{ns}::Ln;\n\
         using syntax::{ns}::Mul;\n\
         using syntax::{ns}::Rat;\n\
         using syntax::{ns}::Recip;\n\
         using syntax::{ns}::Sub;\n\
         \n\
         struct {theory_ty} {{\n\
             using Sig = rewrite::Signature<Mul, Sub, Add, Ln, Exp, Recip>;\n\
         \n\
             using NegationEncoding = rewrite::encoding::Negation<\n\
                 rewrite::match::Shape<Sub,\n\
                                       rewrite::match::Exactly<CanonRatZero>,\n\
                                       rewrite::match::Var<0>>,\n\
                 Add>;\n\
         \n\
             using Mul   = syntax::{ns}::Mul;\n\
             using Sub   = syntax::{ns}::Sub;\n\
             using Add   = syntax::{ns}::Add;\n\
             using Ln    = syntax::{ns}::Ln;\n\
             using Exp   = syntax::{ns}::Exp;\n\
             using Recip = syntax::{ns}::Recip;\n\
             using Rat   = syntax::{ns}::Rat;\n\
         \n\
             using CanonUndef   = theory::{ns}::CanonUndef;\n\
             using CanonRatZero = theory::{ns}::CanonRatZero;\n\
             using CanonRatOne  = theory::{ns}::CanonRatOne;\n\
             using CanonNegInf  = theory::{ns}::CanonNegInf;\n\
             using CanonPosInf  = theory::{ns}::CanonPosInf;\n\
         \n\
             using HasUndef     = theory::{ns}::domain::HasUndef;\n\
             using FiniteDomain = theory::{ns}::domain::FiniteDomain;\n\
         \n\
             template <class Op>\n\
             struct ProgramFor : theory::common::StandardProgramFor<{theory_ty}, Op> {{}};\n\
         }};\n\
         \n\
         static_assert(theory::common::TheoryTraitsC<{theory_ty}>,\n\
                       \"{theory_ty} must satisfy theory::common::TheoryTraitsC.\");\n\
         \n\
         }}  // namespace theory::{ns}\n"
    );
    write_file(
        out_dir,
        format!("generated_theory_{ns}_theory.cuh"),
        contents,
    );
}

fn write_generated_theory_audits(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let pascal = basis_pascal(basis);
    let theory_ty = basis_theory_ty(basis);
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include \"backend/gpu/{ns}/handlers.cuh\"\n\
         #include \"backend/gpu/{ns}/rewrite_logic.cuh\"\n\
         #include \"backend/gpu/{ns}/traits.cuh\"\n\
         #include \"theory/{ns}/theory.cuh\"\n\
         #include \"theory/common/standard_audits.cuh\"\n\
         \n\
         namespace theory::{ns} {{\n\
         \n\
         static_assert(theory::common::audits::StandardAudit<\n\
                           theory::{ns}::{theory_ty},\n\
                           backend::gpu::{ns}::{pascal}Backend,\n\
                           backend::gpu::{ns}::{ns}_tag,\n\
                           backend::gpu::{ns}::kMaxSavedSlots>::value,\n\
                       \"{theory_ty} standard audit failed\");\n\
         \n\
         }}  // namespace theory::{ns}\n"
    );
    write_file(
        out_dir,
        format!("generated_theory_{ns}_audits.cuh"),
        contents,
    );
}

fn write_generated_backend_alg(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include <cstdint>\n\
         #include <tuple>\n\
         \n\
         #include \"rewrite/signature.cuh\"\n\
         #include \"syntax/core.cuh\"\n\
         #include \"syntax/{ns}/kinds.cuh\"\n\
         \n\
         namespace backend::gpu::{ns} {{\n\
         \n\
         using Algs = std::tuple<syntax::{ns}::Mul, syntax::{ns}::Sub, syntax::{ns}::Add,\n\
                                 syntax::{ns}::Ln,  syntax::{ns}::Exp, syntax::{ns}::Recip>;\n\
         \n\
         template <class Op>\n\
         inline constexpr uint8_t alg_index_v = index_of_v<Op, Algs>;\n\
         \n\
         template <class Op>\n\
         using alg_tag_for = Op;\n\
         \n\
         }}  // namespace backend::gpu::{ns}\n"
    );
    write_file(out_dir, format!("generated_backend_{ns}_alg.cuh"), contents);
}

fn write_generated_backend_pool(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let pascal = basis_pascal(basis);
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include <cstdint>\n\
         \n\
         #include \"rewrite_kernel_config.cuh\"\n\
         #include \"syntax/{ns}/expr.cuh\"\n\
         #include \"syntax/{ns}/kinds.cuh\"\n\
         #include \"theory/{ns}/seeds.cuh\"\n\
         #include \"backend/gpu/overflow.cuh\"\n\
         #include \"backend/gpu/pool_machine.cuh\"\n\
         \n\
         namespace backend::gpu::{ns} {{\n\
         \n\
         struct PoolPolicy {{\n\
             using Kinds = syntax::{ns}::Kinds;\n\
         \n\
             [[nodiscard]] __forceinline__ __device__\n\
             static syntax::{ns}::Expr undef_expr() {{ return theory::{ns}::EXPR_UNDEF; }}\n\
         \n\
             [[nodiscard]] __forceinline__ __host__ __device__\n\
             static constexpr bool commutative_needs_swap(uint8_t a_disc, uint8_t a_idx,\n\
                                                          uint8_t b_disc, uint8_t b_idx) {{\n\
                 return syntax::{ns}::commutative_needs_swap(a_disc, a_idx, b_disc, b_idx);\n\
             }}\n\
         }};\n\
         \n\
         using State = backend::gpu::FlatPool<PoolPolicy>;\n\
         \n\
         static_assert(sizeof(State) <= POOL_SIZE * sizeof(syntax::{ns}::Node) + 16,\n\
                       \"{pascal} State has grown beyond its soft cap; re-profile register pressure and occupancy\");\n\
         \n\
         __forceinline__ __device__ void init_state(State* s) {{\n\
             #pragma unroll\n\
             for (uint8_t i = 0; i < theory::{ns}::CANONICAL_COUNT; i++)\n\
                 s->pool[i] = theory::{ns}::CANONICAL_NODES[i];\n\
             s->pool_size       = theory::{ns}::CANONICAL_COUNT;\n\
             s->overflow        = false;\n\
             s->overflow_reason = backend::gpu::OverflowReason::None;\n\
         }}\n\
         \n\
         using backend::gpu::set_overflow;\n\
         using backend::gpu::unary_child;\n\
         using backend::gpu::binary_children;\n\
         using backend::gpu::pool_to_expr;\n\
         using backend::gpu::intern;\n\
         using backend::gpu::intern_unary;\n\
         using backend::gpu::intern_binary;\n\
         using backend::gpu::intern_for;\n\
         using ChildPair = backend::gpu::ChildPair;\n\
         \n\
         }}  // namespace backend::gpu::{ns}\n"
    );
    write_file(
        out_dir,
        format!("generated_backend_{ns}_pool.cuh"),
        contents,
    );
}

fn write_generated_backend_traits(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let pascal = basis_pascal(basis);
    let var_chain = (0..basis.max_vars())
        .map(|idx| {
            let prefix = if idx == 0 { "if" } else { "else if" };
            format!(
                "{prefix} constexpr (I == {idx}) {{\n\
                 \x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20\x20return theory::{ns}::EXPR_VAR{idx};\n\
                 \x20\x20\x20\x20\x20\x20\x20\x20}}"
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include <cstdint>\n\
         #include <tuple>\n\
         #include <utility>\n\
         \n\
         #include \"backend/gpu/{ns}/pool.cuh\"\n\
         #include \"syntax/{ns}/dispatch.cuh\"\n\
         #include \"syntax/{ns}/expr.cuh\"\n\
         #include \"syntax/{ns}/kinds.cuh\"\n\
         #include \"theory/{ns}/seeds.cuh\"\n\
         #include \"backend/gpu/basis_traits.cuh\"\n\
         #include \"backend/gpu/{ns}/alg.cuh\"\n\
         \n\
         namespace backend::gpu::{ns} {{\n\
         \n\
         struct {ns}_tag {{}};\n\
         \n\
         }}  // namespace backend::gpu::{ns}\n\
         \n\
         namespace backend::gpu {{\n\
         \n\
         template <>\n\
         struct BasisTraits<backend::gpu::{ns}::{ns}_tag> {{\n\
             using expr  = syntax::{ns}::Expr;\n\
             using node  = syntax::{ns}::Node;\n\
             using state = backend::gpu::{ns}::State;\n\
             using kinds = syntax::{ns}::Kinds;\n\
             using algs  = backend::gpu::{ns}::Algs;\n\
         \n\
             using rat_kind     = syntax::{ns}::Rat;\n\
             using undef_kind   = syntax::{ns}::Undef;\n\
             using neg_inf_kind = syntax::{ns}::NegInf;\n\
             using pos_inf_kind = syntax::{ns}::PosInf;\n\
         \n\
             static constexpr bool hash_kinds_contiguous = true;\n\
             static constexpr uint8_t hash_first_value_disc = syntax::{ns}::disc_v<syntax::{ns}::Var>;\n\
             static constexpr uint8_t hash_last_value_disc = syntax::{ns}::disc_v<syntax::{ns}::Rat>;\n\
             static constexpr uint8_t hash_first_unary_disc = syntax::{ns}::disc_v<syntax::{ns}::Exp>;\n\
             static constexpr uint8_t hash_last_unary_disc = syntax::{ns}::disc_v<syntax::{ns}::Recip>;\n\
             static constexpr uint8_t hash_first_commutative_disc = syntax::{ns}::disc_v<syntax::{ns}::Add>;\n\
             static_assert(hash_last_value_disc + 1 == hash_first_unary_disc,\n\
                           \"{pascal} hash fast path assumes value kinds precede unary kinds\");\n\
             static_assert(hash_last_unary_disc + 2 == hash_first_commutative_disc,\n\
                           \"{pascal} hash fast path assumes Sub lies between unary and commutative kinds\");\n\
         \n\
             static constexpr bool sort_commutative_before_hylo = true;\n\
             static constexpr uint8_t witness_leaf_vars = {max_vars};\n\
         \n\
             struct binary_child_pair {{ expr lhs; expr rhs; }};\n\
         \n\
             [[nodiscard]] __forceinline__ __device__ static expr undef_expr() {{ return theory::{ns}::EXPR_UNDEF; }}\n\
             [[nodiscard]] __forceinline__ __device__ static expr rat_zero_expr() {{ return theory::{ns}::EXPR_RAT_ZERO; }}\n\
             [[nodiscard]] __forceinline__ __device__ static expr rat_one_expr() {{ return theory::{ns}::EXPR_RAT_ONE; }}\n\
             [[nodiscard]] __forceinline__ __device__ static expr rat_expr(state* s, int8_t value) {{\n\
                 if (value == 0) return rat_zero_expr();\n\
                 if (value == 1) return rat_one_expr();\n\
                 return backend::gpu::{ns}::intern(s, syntax::{ns}::disc_v<syntax::{ns}::Rat>, value, 0);\n\
             }}\n\
             [[nodiscard]] __forceinline__ __device__ static expr neg_inf_expr() {{ return theory::{ns}::EXPR_NEGINF; }}\n\
             [[nodiscard]] __forceinline__ __device__ static expr pos_inf_expr() {{ return theory::{ns}::EXPR_POSINF; }}\n\
         \n\
             template <uint8_t I>\n\
             [[nodiscard]] __forceinline__ __device__\n\
             static expr var_expr() {{\n\
                 {var_chain} else {{\n\
                     static_assert(I < {max_vars}, \"{pascal} exposes fewer variables than requested\");\n\
                     return theory::{ns}::EXPR_UNDEF;\n\
                 }}\n\
             }}\n\
         \n\
             __forceinline__ __device__ static void init_state(state* s) {{ backend::gpu::{ns}::init_state(s); }}\n\
         \n\
             [[nodiscard]] __forceinline__ __device__\n\
             static expr witness_leaf_expr(uint8_t kind) {{\n\
                 return standard_witness_leaf_expr<backend::gpu::{ns}::{ns}_tag, witness_leaf_vars>(kind);\n\
             }}\n\
         \n\
             [[nodiscard]] __forceinline__ __host__ __device__\n\
             static constexpr bool commutative_needs_swap(uint8_t a_disc, uint8_t a_idx,\n\
                                                          uint8_t b_disc, uint8_t b_idx) {{\n\
                 return syntax::{ns}::commutative_needs_swap(a_disc, a_idx, b_disc, b_idx);\n\
             }}\n\
         \n\
             template <class Op, class... Args>\n\
             [[nodiscard]] __forceinline__ __device__\n\
             static expr intern_for(state* s, Args... args) {{\n\
                 return backend::gpu::{ns}::intern_for<Op>(s, args...);\n\
             }}\n\
         \n\
             template <class Op>\n\
             [[nodiscard]] __forceinline__ __device__\n\
             static expr unary_child_for(const state& s, expr a) {{\n\
                 return backend::gpu::{ns}::unary_child(s, a.template as<Op>());\n\
             }}\n\
         \n\
             template <class Op>\n\
             [[nodiscard]] __forceinline__ __device__\n\
             static binary_child_pair binary_children_for(const state& s, expr parent) {{\n\
                 auto cp = backend::gpu::{ns}::binary_children(s, parent.template as<Op>());\n\
                 return {{ backend::gpu::{ns}::pool_to_expr(s, cp.lhs),\n\
                           backend::gpu::{ns}::pool_to_expr(s, cp.rhs) }};\n\
             }}\n\
         \n\
             [[nodiscard]] __forceinline__ __device__\n\
             static int rat_value(state* s, expr e) {{ return s->pool[e.idx()].rat(); }}\n\
         \n\
             template <class K>\n\
             using id_of = syntax::{ns}::Id<K>;\n\
         \n\
             template <class Visitor>\n\
             [[nodiscard]] __forceinline__ __device__\n\
             static decltype(auto) visit_expr(expr e, Visitor&& v) {{\n\
                 return syntax::{ns}::visit_expr(e, std::forward<Visitor>(v));\n\
             }}\n\
         \n\
             [[nodiscard]] __forceinline__ __device__\n\
             static binary_child_pair decode_prebuilt_children(const state& s, expr parent) {{\n\
                 syntax::{ns}::Node n = s.pool[parent.idx()];\n\
                 return {{ backend::gpu::{ns}::pool_to_expr(s, n.c1()),\n\
                           backend::gpu::{ns}::pool_to_expr(s, n.c2()) }};\n\
             }}\n\
         \n\
             template <class Alg>\n\
             static constexpr uint8_t alg_index_v = backend::gpu::{ns}::alg_index_v<Alg>;\n\
         }};\n\
         \n\
         }}  // namespace backend::gpu\n",
        max_vars = basis.max_vars(),
    );
    write_file(
        out_dir,
        format!("generated_backend_{ns}_traits.cuh"),
        contents,
    );
}

fn write_generated_backend_handlers(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let pascal = basis_pascal(basis);
    let theory_ty = basis_theory_ty(basis);
    let runtime_ty = basis_runtime_ty(basis);
    let op_args = ["Mul", "Sub", "Add", "Ln", "Exp", "Recip"]
        .into_iter()
        .map(|op| format!("syntax::{ns}::{op}"))
        .collect::<Vec<_>>()
        .join(",\n          ");
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include \"theory/{ns}/seeds.cuh\"\n\
         #include \"theory/{ns}/theory.cuh\"\n\
         #include \"backend/gpu/backend_bundle.cuh\"\n\
         #include \"backend/gpu/{ns}/alg.cuh\"\n\
         #include \"backend/gpu/{ns}/supported_shapes.cuh\"\n\
         #include \"backend/gpu/{ns}/rewrite_logic.cuh\"\n\
         \n\
         namespace backend::gpu::{ns} {{\n\
         \n\
         struct {pascal}Backend\n\
             : backend::gpu::BackendBundle<\n\
                   {pascal}Backend,\n\
                   theory::{ns}::{theory_ty},\n\
                   {ns}_tag,\n\
                   backend::gpu::{ns}::State,\n\
                   Decision,\n\
                   SavedFrame,\n\
                   Frame,\n\
                   backend::gpu::{ns}::Algs,\n\
                   backend::gpu::{ns}::SupportedShapes,\n\
                   backend::gpu::{ns}::AllKonts,\n\
                   {op_args}> {{}};\n\
         \n\
         using KontDispatch     = backend::gpu::KontDispatch<{pascal}Backend>;\n\
         using AlgDispatchEntry = backend::gpu::AlgDispatch<{pascal}Backend>;\n\
         using {runtime_ty}     = backend::gpu::Runtime<{pascal}Backend, theory::{ns}::{theory_ty}>;\n\
         \n\
         }}  // namespace backend::gpu::{ns}\n"
    );
    write_file(
        out_dir,
        format!("generated_backend_{ns}_handlers.cuh"),
        contents,
    );
}

fn write_generated_backend_rewrite_logic(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include \"rewrite/plan.cuh\"\n\
         #include \"backend/gpu/decision.cuh\"\n\
         #include \"backend/gpu/{ns}/supported_shapes.cuh\"\n\
         #include \"backend/gpu/{ns}/traits.cuh\"\n\
         \n\
         namespace backend::gpu::{ns} {{\n\
         \n\
         inline constexpr size_t kMaxSavedSlots =\n\
             rewrite::max_saved_slots_v<SupportedShapes>;\n\
         \n\
         using SavedFrame = backend::gpu::SavedFrameN<{ns}_tag, kMaxSavedSlots>;\n\
         using Decision   = backend::gpu::DecisionT<{ns}_tag, SavedFrame>;\n\
         \n\
         struct Frame {{\n\
             uint8_t kont_index;\n\
             SavedFrame saved;\n\
         }};\n\
         \n\
         }}  // namespace backend::gpu::{ns}\n"
    );
    write_file(
        out_dir,
        format!("generated_backend_{ns}_rewrite_logic.cuh"),
        contents,
    );
}

fn write_generated_backend_supported_shapes(out_dir: &str, basis: KernelBasis) {
    let ns = basis_code_ident(basis);
    let theory_ty = basis_theory_ty(basis);
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include <tuple>\n\
         #include <type_traits>\n\
         \n\
         #include \"rewrite/action.cuh\"\n\
         #include \"rewrite/computes.cuh\"\n\
         #include \"rewrite/errors.cuh\"\n\
         #include \"rewrite/expr.cuh\"\n\
         #include \"rewrite/plan.cuh\"\n\
         #include \"rewrite/plan_derive.cuh\"\n\
         #include \"rewrite/shape.cuh\"\n\
         #include \"syntax/{ns}/kinds.cuh\"\n\
         #include \"theory/{ns}/seeds.cuh\"\n\
         #include \"theory/{ns}/theory.cuh\"\n\
         #include \"backend/gpu/konts.cuh\"\n\
         #include \"backend/gpu/{ns}/alg.cuh\"\n\
         \n\
         namespace backend::gpu::{ns} {{\n\
         \n\
         namespace pl  = rewrite::plan;\n\
         namespace exp = rewrite::expr;\n\
         \n\
         using RawAddLnLn =\n\
             exp::Build<syntax::{ns}::Ln,\n\
                 exp::Build<syntax::{ns}::Mul, exp::Ref<0>, exp::Ref<1>>>;\n\
         \n\
         using RawSubLnLn =\n\
             exp::Build<syntax::{ns}::Ln,\n\
                 exp::Build<syntax::{ns}::Mul,\n\
                     exp::Ref<0>,\n\
                     exp::Build<syntax::{ns}::Recip, exp::Ref<1>>>>;\n\
         \n\
         using RawRecipMul =\n\
             exp::Build<syntax::{ns}::Mul,\n\
                 exp::Build<syntax::{ns}::Recip, exp::Ref<0>>,\n\
                 exp::Build<syntax::{ns}::Recip, exp::Ref<1>>>;\n\
         \n\
         using RawSubZeroLn =\n\
             exp::Build<syntax::{ns}::Ln,\n\
                 exp::Build<syntax::{ns}::Recip, exp::Ref<0>>>;\n\
         \n\
         using RawSubSubZeroYC =\n\
             exp::Build<syntax::{ns}::Sub,\n\
                 exp::Canonical<theory::{ns}::CanonRatZero>,\n\
                 exp::Build<syntax::{ns}::Add, exp::Ref<0>, exp::Ref<1>>>;\n\
         \n\
         static_assert(std::is_same_v<\n\
             typename rewrite::plan::derive::build_to_plan<RawAddLnLn>::type,\n\
             pl::Seq<\n\
                 pl::Stage<syntax::{ns}::Mul,\n\
                           exp::Build<syntax::{ns}::Mul, pl::Slot<0>, pl::Slot<1>>,\n\
                           std::tuple<>,\n\
                           syntax::{ns}::Ln,\n\
                           pl::BuildArgs<pl::Result>>,\n\
                 pl::Tail<syntax::{ns}::Ln, pl::Result, std::tuple<>>>>,\n\
             \"rewrite::plan::derive::build_to_plan<RawAddLnLn> regressed\");\n\
         \n\
         static_assert(std::is_same_v<\n\
             typename rewrite::plan::derive::build_to_plan<RawSubLnLn>::type,\n\
             pl::Seq<\n\
                 pl::Stage<syntax::{ns}::Recip,\n\
                           pl::Slot<1>,\n\
                           std::tuple<pl::Slot<0>>,\n\
                           syntax::{ns}::Mul,\n\
                           pl::BuildArgs<pl::SavedRef<0>, pl::Result>>,\n\
                 pl::Stage<syntax::{ns}::Mul,\n\
                           pl::Result,\n\
                           std::tuple<>,\n\
                           syntax::{ns}::Ln,\n\
                           pl::BuildArgs<pl::Result>>,\n\
                 pl::Tail<syntax::{ns}::Ln, pl::Result, std::tuple<>>>>,\n\
             \"rewrite::plan::derive::build_to_plan<RawSubLnLn> regressed\");\n\
         \n\
         static_assert(std::is_same_v<\n\
             typename rewrite::plan::derive::build_to_plan<RawRecipMul>::type,\n\
             pl::Seq<\n\
                 pl::Stage<syntax::{ns}::Recip,\n\
                           pl::Slot<0>,\n\
                           std::tuple<pl::Slot<1>>,\n\
                           pl::Identity,\n\
                           pl::BuildArgs<pl::SavedRef<0>>,\n\
                           std::tuple<pl::Result>>,\n\
                 pl::Stage<syntax::{ns}::Recip,\n\
                           pl::Result,\n\
                           std::tuple<>,\n\
                           syntax::{ns}::Mul,\n\
                           pl::BuildArgs<pl::SavedRef<0>, pl::Result>>,\n\
                 pl::Tail<syntax::{ns}::Mul, pl::Result, std::tuple<>>>>,\n\
             \"rewrite::plan::derive::build_to_plan<RawRecipMul> regressed\");\n\
         \n\
         static_assert(std::is_same_v<\n\
             typename rewrite::plan::derive::build_to_plan<RawSubZeroLn>::type,\n\
             pl::Seq<\n\
                 pl::Stage<syntax::{ns}::Recip,\n\
                           pl::Slot<0>,\n\
                           std::tuple<>,\n\
                           syntax::{ns}::Ln,\n\
                           pl::BuildArgs<pl::Result>>,\n\
                 pl::Tail<syntax::{ns}::Ln, pl::Result, std::tuple<>>>>,\n\
             \"rewrite::plan::derive::build_to_plan<RawSubZeroLn> regressed\");\n\
         \n\
         static_assert(std::is_same_v<\n\
             typename rewrite::plan::derive::build_to_plan<RawSubSubZeroYC>::type,\n\
             pl::Seq<\n\
                 pl::Stage<syntax::{ns}::Add,\n\
                           exp::Build<syntax::{ns}::Add, pl::Slot<0>, pl::Slot<1>>,\n\
                           std::tuple<>,\n\
                           syntax::{ns}::Sub,\n\
                           pl::BuildArgs<exp::Canonical<theory::{ns}::CanonRatZero>,\n\
                                         pl::Result>>,\n\
                 pl::Tail<syntax::{ns}::Sub, pl::Result, std::tuple<>>>>,\n\
             \"rewrite::plan::derive::build_to_plan<RawSubSubZeroYC> regressed\");\n\
         \n\
         using SyntheticRightDeep =\n\
             exp::Build<syntax::{ns}::Mul,\n\
                 exp::Build<syntax::{ns}::Recip, exp::Ref<0>>,\n\
                 exp::Build<syntax::{ns}::Ln, exp::Build<syntax::{ns}::Exp, exp::Ref<1>>>>;\n\
         \n\
         static_assert(std::is_same_v<\n\
             typename rewrite::plan::derive::build_to_plan<SyntheticRightDeep>::type,\n\
             pl::Seq<\n\
                 pl::Stage<syntax::{ns}::Recip, pl::Slot<0>, std::tuple<pl::Slot<1>>,\n\
                           pl::Identity,\n\
                           pl::BuildArgs<pl::SavedRef<0>>,\n\
                           std::tuple<pl::Result>>,\n\
                 pl::Stage<syntax::{ns}::Exp, pl::Result, std::tuple<>,\n\
                           syntax::{ns}::Ln,\n\
                           pl::BuildArgs<pl::Result>,\n\
                           std::tuple<pl::SavedRef<0>>>,\n\
                 pl::Stage<syntax::{ns}::Ln, pl::Result, std::tuple<>,\n\
                           syntax::{ns}::Mul,\n\
                           pl::BuildArgs<pl::SavedRef<0>, pl::Result>>,\n\
                 pl::Tail<syntax::{ns}::Mul, pl::Result, std::tuple<>>>>,\n\
             \"rewrite::plan::derive::build_to_plan<SyntheticRightDeep> regressed\");\n\
         \n\
         using SyntheticLeftDeep =\n\
             exp::Build<syntax::{ns}::Mul,\n\
                 exp::Build<syntax::{ns}::Ln, exp::Build<syntax::{ns}::Exp, exp::Ref<0>>>,\n\
                 exp::Build<syntax::{ns}::Recip, exp::Ref<1>>>;\n\
         \n\
         static_assert(std::is_same_v<\n\
             typename rewrite::plan::derive::build_to_plan<SyntheticLeftDeep>::type,\n\
             pl::Seq<\n\
                 pl::Stage<syntax::{ns}::Exp, pl::Slot<0>, std::tuple<pl::Slot<1>>,\n\
                           syntax::{ns}::Ln,\n\
                           pl::BuildArgs<pl::Result>,\n\
                           std::tuple<pl::SavedRef<0>>>,\n\
                 pl::Stage<syntax::{ns}::Ln, pl::Result, std::tuple<>,\n\
                           pl::Identity,\n\
                           pl::BuildArgs<pl::SavedRef<0>>,\n\
                           std::tuple<pl::Result>>,\n\
                 pl::Stage<syntax::{ns}::Recip, pl::Result, std::tuple<>,\n\
                           syntax::{ns}::Mul,\n\
                           pl::BuildArgs<pl::SavedRef<0>, pl::Result>>,\n\
                 pl::Tail<syntax::{ns}::Mul, pl::Result, std::tuple<>>>>,\n\
             \"rewrite::plan::derive::build_to_plan<SyntheticLeftDeep> regressed\");\n\
         \n\
         using SyntheticBothDeep =\n\
             exp::Build<syntax::{ns}::Mul,\n\
                 exp::Build<syntax::{ns}::Ln, exp::Build<syntax::{ns}::Exp, exp::Ref<0>>>,\n\
                 exp::Build<syntax::{ns}::Ln, exp::Build<syntax::{ns}::Exp, exp::Ref<1>>>>;\n\
         \n\
         static_assert(std::is_same_v<\n\
             typename rewrite::plan::derive::build_to_plan<SyntheticBothDeep>::type,\n\
             rewrite::errors::UnsupportedPlanShape<SyntheticBothDeep>>,\n\
             \"both-sides-deep plan derivation should remain explicitly unsupported\");\n\
         \n\
         }}  // namespace backend::gpu::{ns}\n\
         \n\
         namespace rewrite {{\n\
         \n\
         template <> struct canonical_plan<backend::gpu::{ns}::RawAddLnLn> {{\n\
             using type = typename rewrite::plan::derive::build_to_plan<backend::gpu::{ns}::RawAddLnLn>::type;\n\
         }};\n\
         template <> struct canonical_plan<backend::gpu::{ns}::RawSubLnLn> {{\n\
             using type = typename rewrite::plan::derive::build_to_plan<backend::gpu::{ns}::RawSubLnLn>::type;\n\
         }};\n\
         template <> struct canonical_plan<backend::gpu::{ns}::RawRecipMul> {{\n\
             using type = typename rewrite::plan::derive::build_to_plan<backend::gpu::{ns}::RawRecipMul>::type;\n\
         }};\n\
         template <> struct canonical_plan<backend::gpu::{ns}::RawSubZeroLn> {{\n\
             using type = typename rewrite::plan::derive::build_to_plan<backend::gpu::{ns}::RawSubZeroLn>::type;\n\
         }};\n\
         template <> struct canonical_plan<backend::gpu::{ns}::RawSubSubZeroYC> {{\n\
             using type = typename rewrite::plan::derive::build_to_plan<backend::gpu::{ns}::RawSubSubZeroYC>::type;\n\
         }};\n\
         \n\
         }}  // namespace rewrite\n\
         \n\
         namespace backend::gpu::{ns} {{\n\
         \n\
         using SupportedShapes = rewrite::SupportedShapesFor_t<\n\
             theory::{ns}::{theory_ty}, theory::{ns}::{theory_ty}::Sig>;\n\
         \n\
         using AllKonts = typename backend::gpu::CollectKontsFromShapes<SupportedShapes>::type;\n\
         \n\
         template <class K>\n\
         inline constexpr uint8_t all_kont_index_v = backend::gpu::index_of_v<K, AllKonts>;\n\
         \n\
         static_assert(std::tuple_size_v<AllKonts> <= 256,\n\
                       \"AllKonts registry exceeds uint8_t index range; widen Decision::cont\");\n\
         \n\
         }}  // namespace backend::gpu::{ns}\n"
    );
    write_file(
        out_dir,
        format!("generated_backend_{ns}_supported_shapes.cuh"),
        contents,
    );
}

fn kernel_specializations()
-> impl Iterator<Item = (KernelWorkloadSpec, &'static str, usize, LeafPolicy, String)> {
    basis_kernel_specializations().map(
        |(workload, basis, target_vars, leaf_policy, kernel_const, _)| {
            (
                workload,
                basis.as_str(),
                target_vars,
                leaf_policy,
                kernel_const,
            )
        },
    )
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
    if path.starts_with("src/") {
        println!("cargo:rerun-if-changed={path}");
    }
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
    if path.starts_with("src/") {
        println!("cargo:rerun-if-changed={path}");
    }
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

fn rewrite_kernel_config_const_u32(name: &str) -> u32 {
    let src = std::fs::read_to_string("src/rewrite_kernel_config.cuh")
        .expect("src/rewrite_kernel_config.cuh not found");
    for line in src.lines() {
        if !line.contains("constexpr") || !line.contains(name) {
            continue;
        }
        let Some((_, rhs)) = line.split_once('=') else {
            panic!("constexpr {name} declaration is missing '='");
        };
        let value = rhs
            .split(';')
            .next()
            .unwrap_or(rhs)
            .trim()
            .trim_end_matches('u');
        return value
            .parse()
            .unwrap_or_else(|e| panic!("{name} is not a u32 literal: {e}"));
    }
    panic!("missing constexpr {name} in rewrite_kernel_config.cuh");
}

fn rewrite_kernel_max_leaves() -> u32 {
    rewrite_kernel_config_const_u32("MAX_LEAVES")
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
        .map(
            |(workload, base_name, target_vars, leaf_policy, kernel_const)| {
                format!(
                    "KernelSpecialization {{ workload: KernelWorkload::{}, base_name: {:?}, \
                 target_vars: {}, leaf_policy: {}, kernel_name: crate::kernels::{} }}",
                    workload.variant(),
                    base_name,
                    target_vars,
                    leaf_policy_rust_expr(leaf_policy),
                    kernel_const
                )
            },
        )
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
             pub(crate) leaf_policy: expr_dag::LeafPolicy,\n\
             pub(crate) kernel_name: &'static str,\n\
         }}\n\
         pub(crate) const KERNEL_SPECIALIZATIONS: &[KernelSpecialization] = &[{kernel_specializations}];\n"
    );
    std::fs::write(&path, contents)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
}

struct KernelEntrypointArtifact {
    module_name: String,
    kernel_name: String,
    ptx_path: String,
    cubin_path: String,
}

fn kernel_entrypoint_artifacts(
    out_dir: &str,
    scheme_a_enabled: bool,
) -> Vec<KernelEntrypointArtifact> {
    let mut artifacts = Vec::new();
    for (workload, basis, _target_vars, leaf_policy, _, entry_name) in
        basis_kernel_specializations()
    {
        let stem = kernel_image_stem(basis, workload, leaf_policy);
        artifacts.push(KernelEntrypointArtifact {
            module_name: kernel_module_name(basis, workload, leaf_policy),
            kernel_name: entry_name,
            ptx_path: std::path::Path::new(out_dir)
                .join(format!("{stem}.ptx"))
                .display()
                .to_string(),
            cubin_path: std::path::Path::new(out_dir)
                .join(format!("{stem}.cubin"))
                .display()
                .to_string(),
        });
    }
    for &basis in kernel_bases_to_build() {
        if let (Some(stem), Some(entry_name), Some(module_name)) = (
            frontier_kernel_image_stem(basis),
            frontier_entry_name(basis),
            frontier_module_name(basis),
        ) {
            artifacts.push(KernelEntrypointArtifact {
                module_name,
                kernel_name: entry_name,
                ptx_path: std::path::Path::new(out_dir)
                    .join(format!("{stem}.ptx"))
                    .display()
                    .to_string(),
                cubin_path: std::path::Path::new(out_dir)
                    .join(format!("{stem}.cubin"))
                    .display()
                    .to_string(),
            });
        }
        if scheme_a_enabled {
            if let (Some(stem), Some(entry_name), Some(module_name)) = (
                frontier_fp64_kernel_image_stem(basis),
                frontier_fp64_entry_name(basis),
                frontier_fp64_module_name(basis),
            ) {
                artifacts.push(KernelEntrypointArtifact {
                    module_name,
                    kernel_name: entry_name,
                    ptx_path: std::path::Path::new(out_dir)
                        .join(format!("{stem}.ptx"))
                        .display()
                        .to_string(),
                    cubin_path: std::path::Path::new(out_dir)
                        .join(format!("{stem}.cubin"))
                        .display()
                        .to_string(),
                });
            }
        }
    }
    for kernel_name in [
        "scatter_kernel_naive",
        "scatter_kernel_warp_aggregated",
        "scatter_kernel_count_only",
        "scatter_kernel_scatter_offsets",
    ] {
        artifacts.push(KernelEntrypointArtifact {
            module_name: "scatter".to_string(),
            kernel_name: kernel_name.to_string(),
            ptx_path: std::path::Path::new(out_dir)
                .join("kernel_scatter.ptx")
                .display()
                .to_string(),
            cubin_path: std::path::Path::new(out_dir)
                .join("kernel_scatter.cubin")
                .display()
                .to_string(),
        });
    }
    artifacts
}

fn write_generated_kernel_artifacts(out_dir: &str, scheme_a_enabled: bool) {
    let path = std::path::Path::new(out_dir).join("kernel_artifacts.rs");
    let entries = kernel_entrypoint_artifacts(out_dir, scheme_a_enabled)
        .into_iter()
        .map(|artifact| {
            format!(
                "KernelEntrypointArtifact {{ module_name: {:?}, kernel_name: {:?}, \
                 ptx_path: {:?}, cubin_path: {:?} }}",
                artifact.module_name, artifact.kernel_name, artifact.ptx_path, artifact.cubin_path,
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let contents = format!(
        "#[derive(Clone, Copy, Debug, Eq, PartialEq)]\n\
         pub struct KernelEntrypointArtifact {{\n\
             pub module_name: &'static str,\n\
             pub kernel_name: &'static str,\n\
             pub ptx_path: &'static str,\n\
             pub cubin_path: &'static str,\n\
         }}\n\
         pub const KERNEL_ENTRYPOINT_ARTIFACTS: &[KernelEntrypointArtifact] = &[{entries}];\n"
    );
    std::fs::write(&path, contents)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
}

fn write_generated_kernel_names(out_dir: &str) {
    let path = std::path::Path::new(out_dir).join("kernel_names.rs");
    let mut lines = vec![
        "// Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit."
            .to_string(),
    ];
    for (_, _, _, _, const_ident, entry_name) in basis_kernel_specializations() {
        lines.push(format!("pub const {const_ident}: &str = {entry_name:?};"));
    }
    for &basis in kernel_bases_to_build() {
        if let (Some(const_ident), Some(entry_name)) = (
            frontier_kernel_const_ident(basis),
            frontier_entry_name(basis),
        ) {
            lines.push(format!("pub const {const_ident}: &str = {entry_name:?};"));
        }
        if let (Some(const_ident), Some(entry_name)) = (
            frontier_fp64_kernel_const_ident(basis),
            frontier_fp64_entry_name(basis),
        ) {
            lines.push("#[cfg(feature = \"scheme-a\")]".to_string());
            lines.push(format!("pub const {const_ident}: &str = {entry_name:?};"));
        }
    }
    lines.extend([
        "pub const SCATTER_NAIVE: &str = \"scatter_kernel_naive\";".to_string(),
        "pub const SCATTER_WARP_AGGREGATED: &str = \"scatter_kernel_warp_aggregated\";".to_string(),
        "pub const SCATTER_COUNT_ONLY: &str = \"scatter_kernel_count_only\";".to_string(),
        "pub const SCATTER_SCATTER_OFFSETS: &str = \"scatter_kernel_scatter_offsets\";".to_string(),
    ]);
    std::fs::write(&path, format!("{}\n", lines.join("\n")))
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

fn write_generated_kernel_entrypoint_sources(out_dir: &str) {
    for &basis in kernel_bases_to_build() {
        for workload in [KernelWorkloadSpec::Search, KernelWorkloadSpec::Pilot] {
            for &leaf_policy in AOT_LEAF_POLICIES {
                write_generated_kernel_entrypoint_source(out_dir, basis, workload, leaf_policy);
            }
        }
        write_generated_frontier_entrypoint_source(out_dir, basis);
        write_generated_frontier_fp64_entrypoint_source(out_dir, basis);
    }
}

fn write_generated_kernel_entrypoint_source(
    out_dir: &str,
    basis: KernelBasis,
    workload: KernelWorkloadSpec,
    leaf_policy: LeafPolicy,
) {
    let ns = basis_code_ident(basis);
    let basis_ty = basis_search_ty(basis);
    let source_name = generated_entrypoint_src_name(basis, workload, leaf_policy);
    let policy = leaf_policy_cuda_expr(leaf_policy);
    let body = match workload {
        KernelWorkloadSpec::Search => basis
            .search_kernel_target_vars()
            .iter()
            .map(|&target_vars| {
                format!(
                    "GPU_SEARCH_DEFINE_SEARCH_KERNEL(\n\
                     \x20\x20\x20\x20{}, {}, {}, {})",
                    kernel_entry_name(basis, workload, target_vars, leaf_policy),
                    basis_ty,
                    target_vars,
                    policy,
                )
            })
            .collect::<Vec<_>>()
            .join("\n"),
        KernelWorkloadSpec::Pilot => basis
            .pilot_kernel_target_vars()
            .iter()
            .map(|&target_vars| {
                format!(
                    "GPU_SEARCH_DEFINE_PILOT_KERNEL(\n\
                     \x20\x20\x20\x20{}, {}, {}, {})",
                    kernel_entry_name(basis, workload, target_vars, leaf_policy),
                    basis_ty,
                    target_vars,
                    policy,
                )
            })
            .collect::<Vec<_>>()
            .join("\n"),
    };
    let impl_header = match workload {
        KernelWorkloadSpec::Search => "rewrite_search_kernel.cuh",
        KernelWorkloadSpec::Pilot => "kernel_pilot_fingerprint.cuh",
    };
    let contents = format!(
        "// Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include \"generated_search_basis_{ns}.cuh\"\n\
         #include \"kernel_entrypoint_macros.cuh\"\n\
         #include \"{impl_header}\"\n\
         \n\
         {body}\n"
    );
    write_file(out_dir, source_name, contents);
}

fn write_generated_frontier_entrypoint_source(out_dir: &str, basis: KernelBasis) {
    let Some(entry_name) = frontier_entry_name(basis) else {
        return;
    };
    let ns = basis_code_ident(basis);
    let basis_ty = basis_search_ty(basis);
    let source_name = generated_frontier_src_name(basis);
    let body = render_frontier_entrypoint(&entry_name, &basis_ty, basis.arity() as usize);
    let contents = format!(
        "// Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include \"generated_search_basis_{ns}.cuh\"\n\
         #include \"kernel_pilot_fingerprint.cuh\"\n\
         #include \"kernel_frontier.cuh\"\n\
         \n\
         {body}\n"
    );
    write_file(out_dir, source_name, contents);
}

fn write_generated_frontier_fp64_entrypoint_source(out_dir: &str, basis: KernelBasis) {
    let Some(entry_name) = frontier_fp64_entry_name(basis) else {
        return;
    };
    let ns = basis_code_ident(basis);
    let basis_ty = basis_search_ty(basis);
    let source_name = generated_frontier_fp64_src_name(basis);
    let body = render_frontier_fp64_entrypoint(&entry_name, &basis_ty, basis.arity() as usize);
    let contents = format!(
        "// Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include \"generated_search_basis_{ns}.cuh\"\n\
         #include \"kernel_pilot_fingerprint.cuh\"\n\
         #include \"kernel_frontier.cuh\"\n\
         \n\
         {body}\n"
    );
    write_file(out_dir, source_name, contents);
}

fn render_frontier_entrypoint(entry_name: &str, basis_ty: &str, arity: usize) -> String {
    let child_params = (0..arity)
        .map(|idx| {
            format!(
                "    const uint8_t* __restrict__ witnesses_{idx},\n\
                 \x20\x20\x20\x20uint32_t       witness_len_{idx},\n\
                 \x20\x20\x20\x20uint32_t       num_{idx}"
            )
        })
        .collect::<Vec<_>>()
        .join(",\n");
    let witnesses = (0..arity)
        .map(|idx| format!("witnesses_{idx}"))
        .collect::<Vec<_>>()
        .join(", ");
    let witness_lens = (0..arity)
        .map(|idx| format!("witness_len_{idx}"))
        .collect::<Vec<_>>()
        .join(", ");
    let counts = (0..arity)
        .map(|idx| format!("num_{idx}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "extern \"C\" __global__ void {entry_name}(\n\
{child_params},\n\
         \x20\x20\x20\x20uint64_t*      fingerprints_lo_out,\n\
         \x20\x20\x20\x20uint64_t*      fingerprints_hi_out,\n\
         \x20\x20\x20\x20uint8_t*       valid_out,\n\
         \x20\x20\x20\x20uint8_t*       form_class_out,\n\
         \x20\x20\x20\x20uint32_t*      overflow_count\n\
         ) {{\n\
         \x20\x20\x20\x20const uint8_t* const witnesses[{arity}] = {{ {witnesses} }};\n\
         \x20\x20\x20\x20const uint32_t witness_lens[{arity}] = {{ {witness_lens} }};\n\
         \x20\x20\x20\x20const uint32_t counts[{arity}] = {{ {counts} }};\n\
         \x20\x20\x20\x20frontier_join_kernel_impl<{basis_ty}>(\n\
         \x20\x20\x20\x20\x20\x20\x20\x20witnesses, witness_lens, counts,\n\
         \x20\x20\x20\x20\x20\x20\x20\x20fingerprints_lo_out, fingerprints_hi_out,\n\
         \x20\x20\x20\x20\x20\x20\x20\x20valid_out, form_class_out, overflow_count);\n\
         }}"
    )
}

fn render_frontier_fp64_entrypoint(entry_name: &str, basis_ty: &str, arity: usize) -> String {
    let child_params = (0..arity)
        .map(|idx| {
            format!(
                "    const uint8_t* __restrict__ witnesses_{idx},\n\
                 \x20\x20\x20\x20uint32_t       witness_len_{idx},\n\
                 \x20\x20\x20\x20uint32_t       num_{idx}"
            )
        })
        .collect::<Vec<_>>()
        .join(",\n");
    let witnesses = (0..arity)
        .map(|idx| format!("witnesses_{idx}"))
        .collect::<Vec<_>>()
        .join(", ");
    let witness_lens = (0..arity)
        .map(|idx| format!("witness_len_{idx}"))
        .collect::<Vec<_>>()
        .join(", ");
    let counts = (0..arity)
        .map(|idx| format!("num_{idx}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "extern \"C\" __global__ void {entry_name}(\n\
{child_params},\n\
         \x20\x20\x20\x20uint64_t*      fingerprints_out,\n\
         \x20\x20\x20\x20uint8_t*       valid_out,\n\
         \x20\x20\x20\x20uint8_t*       form_class_out,\n\
         \x20\x20\x20\x20uint32_t*      overflow_count\n\
         ) {{\n\
         \x20\x20\x20\x20const uint8_t* const witnesses[{arity}] = {{ {witnesses} }};\n\
         \x20\x20\x20\x20const uint32_t witness_lens[{arity}] = {{ {witness_lens} }};\n\
         \x20\x20\x20\x20const uint32_t counts[{arity}] = {{ {counts} }};\n\
         \x20\x20\x20\x20frontier_join_kernel_fp64_impl<{basis_ty}>(\n\
         \x20\x20\x20\x20\x20\x20\x20\x20witnesses, witness_lens, counts,\n\
         \x20\x20\x20\x20\x20\x20\x20\x20fingerprints_out, valid_out,\n\
         \x20\x20\x20\x20\x20\x20\x20\x20form_class_out, overflow_count);\n\
         }}"
    )
}

fn write_generated_egglog_emit_dispatch(out_dir: &str) {
    let includes = kernel_bases_to_build()
        .iter()
        .copied()
        .flat_map(|basis| {
            let ns = basis_code_ident(basis);
            [
                format!("#include \"theory/{ns}/theory.cuh\""),
                format!("#include \"backend/gpu/{ns}/alg.cuh\""),
                format!("#include \"backend/gpu/{ns}/supported_shapes.cuh\""),
            ]
        })
        .collect::<Vec<_>>()
        .join("\n");
    let routes = kernel_bases_to_build()
        .iter()
        .copied()
        .map(|basis| {
            let ns = basis_code_ident(basis);
            let theory_ty = basis_theory_ty(basis);
            format!(
                "    if (basis == {:?}) {{\n\
                 \x20\x20\x20\x20\x20\x20\x20\x20std::cout << render_rules<theory::{ns}::{theory_ty}>();\n\
                 \x20\x20\x20\x20\x20\x20\x20\x20return 0;\n\
                 \x20\x20\x20\x20}}",
                basis.as_str()
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let contents = format!(
        "#pragma once\n\
         \n\
         // Generated by build.rs from expr_dag::kernel_syntax::BasisSpec; do not edit.\n\
         \n\
         #include <iostream>\n\
         #include <string>\n\
         #include <string_view>\n\
         \n\
         #include \"rewrite/interpret_static.cuh\"\n\
         #include \"rewrite/renderers_egglog.cuh\"\n\
         \n\
         {includes}\n\
         \n\
         namespace gpu_search_generated {{\n\
         \n\
         template <class Theory>\n\
         std::string render_rules() {{\n\
         \x20\x20\x20\x20std::string out = rewrite::renderers::egglog_preamble<Theory>();\n\
         \x20\x20\x20\x20out += rewrite::render_theory<\n\
         \x20\x20\x20\x20\x20\x20\x20\x20rewrite::renderers::EgglogRuleRenderer,\n\
         \x20\x20\x20\x20\x20\x20\x20\x20Theory,\n\
         \x20\x20\x20\x20\x20\x20\x20\x20typename Theory::Sig>();\n\
         \x20\x20\x20\x20return out;\n\
         }}\n\
         \n\
         inline int emit_egglog_rules(std::string_view basis) {{\n\
         {routes}\n\
         \x20\x20\x20\x20std::cerr << \"unknown basis: \" << basis << \"\\n\";\n\
         \x20\x20\x20\x20return 2;\n\
         }}\n\
         \n\
         inline constexpr std::string_view expected_basis_names = {expected:?};\n\
         \n\
         }}  // namespace gpu_search_generated\n",
        expected = KernelBasis::EXPECTED,
    );
    write_file(
        out_dir,
        "generated_egglog_emit_dispatch.cuh".to_string(),
        contents,
    );
}

fn emit_expr_dag_rerun_inputs() {
    // These shared Rust modules drive generated CUDA target builders,
    // host target manifests, and AOT kernel specializations. Make the
    // dependency explicit so incremental gpu-search builds refresh
    // generated outputs when the shared catalog changes.
    println!("cargo:rerun-if-changed=../dag/src/target_catalog.rs");
    println!("cargo:rerun-if-changed=../dag/src/target_registry.rs");
    println!("cargo:rerun-if-changed=../dag/src/kernel_syntax.rs");
    println!("cargo:rerun-if-changed=../dag/src/basis_registry.rs");
    println!("cargo:rerun-if-env-changed=KERNEL_BASIS_REGISTRY_RS");
    println!("cargo:rerun-if-env-changed=KERNEL_TARGET_REGISTRY_RS");
}

#[derive(Clone)]
struct KernelBuildSpec {
    module_ident: String,
    module_name: String,
    src: String,
    ptx_name: String,
    cubin_name: String,
    env_suffix: String,
}

impl KernelBuildSpec {
    fn ptx_env_var(&self) -> String {
        format!("GPU_SEARCH_KERNEL_{}_PTX", self.env_suffix)
    }

    fn cubin_env_var(&self) -> String {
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
                ident = kernel.module_ident.as_str(),
                name = kernel.module_name.as_str(),
                suffix = kernel.env_suffix.as_str(),
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let rewrite_routes = kernel_bases_to_build()
        .iter()
        .copied()
        .flat_map(|basis| {
            [KernelWorkloadSpec::Search, KernelWorkloadSpec::Pilot]
                .into_iter()
                .flat_map(move |workload| {
                    AOT_LEAF_POLICIES.iter().copied().map(move |leaf_policy| {
                        (
                            workload,
                            basis,
                            leaf_policy,
                            module_ident_for(basis, workload, leaf_policy),
                        )
                    })
                })
        })
        .map(|(workload, basis, leaf_policy, module_ident)| {
            format!(
                "        (crate::launch_common::KernelWorkload::{}, {:?}, {}) => Some(&{}),",
                workload.variant(),
                basis.as_str(),
                leaf_policy_rust_expr(leaf_policy),
                module_ident.as_str()
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let frontier_routes = kernel_bases_to_build()
        .iter()
        .copied()
        .filter_map(|basis| {
            let module_ident = frontier_module_ident_for(basis)?;
            let kernel_const_ident = frontier_kernel_const_ident(basis)?;
            Some(format!(
                "        {:?} => Some((&{}, crate::kernels::{})),",
                basis.as_str(),
                module_ident,
                kernel_const_ident
            ))
        })
        .collect::<Vec<_>>()
        .join("\n");
    let frontier_fp64_routes = kernel_bases_to_build()
        .iter()
        .copied()
        .filter_map(|basis| {
            let module_ident = frontier_fp64_module_ident_for(basis)?;
            let kernel_const_ident = frontier_fp64_kernel_const_ident(basis)?;
            Some(format!(
                "        {:?} => Some((&{}, crate::kernels::{})),",
                basis.as_str(),
                module_ident,
                kernel_const_ident
            ))
        })
        .collect::<Vec<_>>()
        .join("\n");
    let contents = format!(
        "{modules}\n\
         pub(crate) fn rewrite_module_for_base(\n\
             workload: crate::launch_common::KernelWorkload,\n\
             base_name: &str,\n\
             leaf_policy: expr_dag::LeafPolicy,\n\
         ) -> Option<&'static KernelModuleSpec> {{\n\
             match (workload, base_name, leaf_policy) {{\n\
{rewrite_routes}\n\
                 _ => None,\n\
             }}\n\
         }}\n\
         pub(crate) fn frontier_module_for_base(\n\
             base_name: &str,\n\
         ) -> Option<(&'static KernelModuleSpec, &'static str)> {{\n\
             match base_name {{\n\
{frontier_routes}\n\
                 _ => None,\n\
             }}\n\
         }}\n\
         #[cfg(feature = \"scheme-a\")]\n\
         pub(crate) fn frontier_fp64_module_for_base(\n\
             base_name: &str,\n\
         ) -> Option<(&'static KernelModuleSpec, &'static str)> {{\n\
             match base_name {{\n\
{frontier_fp64_routes}\n\
                 _ => None,\n\
             }}\n\
         }}\n"
    );
    std::fs::write(&path, contents)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
}

fn module_ident_for(
    basis: KernelBasis,
    workload: KernelWorkloadSpec,
    leaf_policy: LeafPolicy,
) -> String {
    format!(
        "{}_{}_{}",
        basis_const_prefix(basis),
        workload_name(workload).to_ascii_uppercase(),
        leaf_policy_const_part(leaf_policy),
    )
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
    write_generated_basis_headers(&out_dir);
    write_generated_egglog_emit_dispatch(&out_dir);
    check_form_class_constants();
    for &basis in kernel_bases_to_build() {
        let generated_basis = format!(
            "{out_dir}/generated_search_basis_{}.cuh",
            basis_code_ident(basis)
        );
        check_search_basis_targets(&generated_basis, &basis_search_ty(basis));
        check_search_basis_metadata(&generated_basis, basis);
    }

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
    write_generated_kernel_names(&out_dir);
    write_generated_kernel_config(&out_dir, max_hits_value, max_leaves, &search_targets);
    write_generated_basis_kind_tables(&out_dir);
    write_generated_search_targets(&out_dir, &search_targets);
    write_generated_kernel_entrypoint_sources(&out_dir);
    println!("cargo:rustc-env=GPU_SEARCH_GENERATED_INCLUDE_DIR={out_dir}");
    println!("cargo:rerun-if-changed=src/rewrite_kernel_config.cuh");

    // Separate generated/handwritten kernel sources → separate PTX artifacts
    // plus exact-arch CUBIN images. PTX stays available for text
    // invariants and source inspection; runtime launchers load CUBIN
    // by default to avoid first-use driver JIT. Rewrite search/pilot/frontier
    // entrypoint TUs are generated from `KernelBasis::ALL` so a new basis
    // does not need a copied `kernel_*.cu` file.
    //
    // `kernel_scatter_ep.cu` (radix_partitioning.md §4) is a standalone
    // file for the three scatter strategies compared by experiment E2.
    // Kept separate from the frontier TU so it can compile without
    // dragging in the frontier kernel's template instantiations.
    let mut kernel_sources = rewrite_kernel_build_specs(&out_dir);
    kernel_sources.extend(frontier_kernel_build_specs(&out_dir));
    let scheme_a_enabled = std::env::var("CARGO_FEATURE_SCHEME_A").is_ok();
    if scheme_a_enabled {
        kernel_sources.extend(frontier_fp64_kernel_build_specs(&out_dir));
    }
    kernel_sources.extend([KernelBuildSpec {
        module_ident: "SCATTER".to_string(),
        module_name: "scatter".to_string(),
        src: "src/kernel_scatter_ep.cu".to_string(),
        ptx_name: "kernel_scatter.ptx".to_string(),
        cubin_name: "kernel_scatter.cubin".to_string(),
        env_suffix: "SCATTER".to_string(),
    }]);
    write_generated_kernel_modules(&out_dir, &kernel_sources);
    write_generated_kernel_artifacts(&out_dir, scheme_a_enabled);
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_SCHEME_A");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_GPU_BASES_FULL");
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
    // reach ~2 GB RAM during instantiation, so unbounded fan-out OOMs
    // hosts when the registry has many bases. Cap concurrency to
    // `GPU_SEARCH_NVCC_JOBS` (default: min(num_cpus, available_ram_gb / 2)).
    // `GPU_SEARCH_SERIAL_NVCC=1` forces serial as a safety hatch.
    println!("cargo:rerun-if-env-changed=GPU_SEARCH_SERIAL_NVCC");
    println!("cargo:rerun-if-env-changed=GPU_SEARCH_NVCC_JOBS");
    let ptxas = find_ptxas();
    let jobs = resolve_nvcc_jobs(kernel_sources.len());
    if jobs <= 1 {
        for kernel in &kernel_sources {
            let ptx_path = format!("{out_dir}/{}", kernel.ptx_name);
            let cubin_path = format!("{out_dir}/{}", kernel.cubin_name);
            compile_kernel(
                kernel.src.as_str(),
                &ptx_path,
                &cubin_path,
                &out_dir,
                &arch,
                &compiler,
                &ptxas,
                rule_tracing,
                &max_hits_flag,
            );
        }
    } else {
        let queue = std::sync::Mutex::new(kernel_sources.iter().cloned().collect::<Vec<_>>());
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(jobs);
            for _ in 0..jobs {
                let queue_ref = &queue;
                let arch_ref = &arch;
                let compiler_ref = &compiler;
                let ptxas_ref = &ptxas;
                let generated_include_dir_ref = out_dir.as_str();
                let max_hits_flag_ref = &max_hits_flag;
                handles.push(scope.spawn(move || {
                    loop {
                        let kernel = {
                            let mut q = queue_ref.lock().expect("nvcc queue poisoned");
                            match q.pop() {
                                Some(k) => k,
                                None => break,
                            }
                        };
                        let ptx_path = format!("{generated_include_dir_ref}/{}", kernel.ptx_name);
                        let cubin_path =
                            format!("{generated_include_dir_ref}/{}", kernel.cubin_name);
                        compile_kernel(
                            kernel.src.as_str(),
                            &ptx_path,
                            &cubin_path,
                            generated_include_dir_ref,
                            arch_ref,
                            compiler_ref,
                            ptxas_ref,
                            rule_tracing,
                            max_hits_flag_ref,
                        );
                    }
                }));
            }
            for h in handles {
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

/// Per-nvcc peak RSS, used to bound concurrency by available RAM.
/// Template instantiation routinely reaches ~2 GB; pad to 2.5 GB so
/// transient spikes (linker, ZFS ARC) don't OOM the host.
const NVCC_RSS_BUDGET_BYTES: u64 = 2_500_000_000;

fn resolve_nvcc_jobs(num_kernels: usize) -> usize {
    if std::env::var("GPU_SEARCH_SERIAL_NVCC").is_ok() {
        return 1;
    }
    if let Ok(raw) = std::env::var("GPU_SEARCH_NVCC_JOBS") {
        let parsed: usize = raw.trim().parse().unwrap_or_else(|_| {
            panic!("GPU_SEARCH_NVCC_JOBS must be a positive integer, got {raw:?}")
        });
        return parsed.max(1).min(num_kernels.max(1));
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let ram_cap = available_memory_bytes()
        .map(|bytes| (bytes / NVCC_RSS_BUDGET_BYTES).max(1) as usize)
        .unwrap_or(cpus);
    cpus.min(ram_cap).min(num_kernels.max(1)).max(1)
}

/// Best-effort MemAvailable parse from /proc/meminfo. Returns None on
/// non-Linux hosts or if the field is missing; callers fall back to a
/// CPU-only bound.
fn available_memory_bytes() -> Option<u64> {
    let contents = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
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
        cmd.arg(&max_hits_flag);
        cmd.arg("-I").arg("src");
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
        cmd.arg(&max_hits_flag);
        cmd.arg("-I").arg("src");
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
