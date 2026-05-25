//! Shared host-side launch helpers for rewrite-style GPU kernels.
//!
//! Search and pilot both enumerate all `arity`-ary tree shapes for a
//! given total node count `K`, then launch one thread per
//! shape/leaf-assignment pair. Keep the K/shape arithmetic here so
//! EML and TT do not drift between launchers.

mod kernel_config {
    include!(concat!(env!("OUT_DIR"), "/kernel_config.rs"));
}

pub(crate) use kernel_config::{
    KERNEL_SPECIALIZATIONS, KernelSpecialization, KernelWorkload, MAX_HITS, MAX_LEAVES,
    SEARCH_TARGET_NAMES, SEARCH_TARGETS, SearchTargetSpec,
};

use crate::module_image::{KernelModuleSpec, rewrite_module_for_base};
use expr_dag::LeafPolicy;
use expr_dag::kernel_syntax::KernelBasis;

pub(crate) struct KernelLaunchSpec {
    pub module_spec: &'static KernelModuleSpec,
    pub kernel_name: &'static str,
}

pub(crate) fn search_target_spec(name: &str) -> Option<(u32, &'static SearchTargetSpec)> {
    SEARCH_TARGETS
        .iter()
        .enumerate()
        .find(|(_, target)| target.name == name)
        .map(|(id, target)| (id as u32, target))
}

pub(crate) fn search_target_name_to_id(name: &str) -> Option<u32> {
    search_target_spec(name).map(|(id, _)| id)
}

pub(crate) fn search_target_expected_vars(name: &str) -> Option<usize> {
    search_target_spec(name).map(|(_, target)| target.target_vars)
}

pub(crate) fn kernel_specialization(
    workload: KernelWorkload,
    base_name: &str,
    target_vars: usize,
    leaf_policy: LeafPolicy,
) -> Option<&'static KernelSpecialization> {
    KERNEL_SPECIALIZATIONS.iter().find(|spec| {
        spec.workload == workload
            && spec.base_name == base_name
            && spec.target_vars == target_vars
            && spec.leaf_policy == leaf_policy
    })
}

pub(crate) fn supported_kernel_target_vars(
    workload: KernelWorkload,
    base_name: &str,
    leaf_policy: LeafPolicy,
) -> Vec<usize> {
    KERNEL_SPECIALIZATIONS
        .iter()
        .filter(|spec| {
            spec.workload == workload
                && spec.base_name == base_name
                && spec.leaf_policy == leaf_policy
        })
        .map(|spec| spec.target_vars)
        .collect()
}

pub(crate) fn kernel_for(
    workload: KernelWorkload,
    mode: &str,
    base_name: &str,
    target_vars: usize,
    leaf_policy: LeafPolicy,
) -> Result<KernelLaunchSpec, String> {
    if let Some(spec) = kernel_specialization(workload, base_name, target_vars, leaf_policy) {
        let module_spec =
            rewrite_module_for_base(workload, base_name, leaf_policy).ok_or_else(|| {
                format!("{mode} manifest names base '{base_name}', but no module image is mapped")
            })?;
        return Ok(KernelLaunchSpec {
            module_spec,
            kernel_name: spec.kernel_name,
        });
    }

    let supported_for_base: Vec<_> = supported_kernel_target_vars(workload, base_name, leaf_policy)
        .into_iter()
        .map(|vars| vars.to_string())
        .collect();
    if supported_for_base.is_empty() {
        return Err(format!(
            "{mode} has no {:?} leaf-policy kernel image for base '{base_name}'. \
             Supported GPU bases: {}.",
            leaf_policy,
            KernelBasis::EXPECTED,
        ));
    }

    Err(format!(
        "{mode} for base '{base_name}' with {:?} leaf policy supports target_vars={}; \
         got {target_vars}",
        leaf_policy,
        supported_for_base.join(", "),
    ))
}

pub(crate) fn k_to_internal_and_leaves(k: u32, arity: usize) -> Result<(usize, u32), String> {
    if arity < 2 {
        return Err(format!("base arity must be at least 2, got {arity}"));
    }
    if k < 1 {
        return Err(format!("K must be at least 1, got K={k}"));
    }
    let arity_u32 = arity as u32;
    let rest = k - 1;
    if rest % arity_u32 != 0 {
        return Err(format!(
            "K={k} is not a valid total node count for arity-{arity} trees; \
             valid K satisfy K = {arity}*n + 1."
        ));
    }
    let num_internal = (rest / arity_u32) as usize;
    let num_leaves = ((arity - 1) * num_internal + 1) as u32;
    Ok((num_internal, num_leaves))
}

pub(crate) fn ensure_num_leaves_supported(
    mode: &str,
    base_name: &str,
    k: u32,
    num_leaves: u32,
) -> Result<(), String> {
    if num_leaves > MAX_LEAVES {
        return Err(format!(
            "K={k} has {num_leaves} leaves for base '{base_name}', exceeding the {mode} \
             kernel's MAX_LEAVES={MAX_LEAVES}. Increase MAX_LEAVES in \
             rewrite_kernel_config.cuh and rebuild."
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_to_internal_and_leaves_handles_ternary_tt_sizes() {
        assert_eq!(k_to_internal_and_leaves(1, 3), Ok((0, 1)));
        assert_eq!(k_to_internal_and_leaves(4, 3), Ok((1, 3)));
        assert_eq!(k_to_internal_and_leaves(7, 3), Ok((2, 5)));
        assert!(k_to_internal_and_leaves(2, 3).is_err());
        assert!(k_to_internal_and_leaves(3, 3).is_err());
        assert!(k_to_internal_and_leaves(5, 3).is_err());
    }

    #[test]
    fn generated_search_target_views_stay_aligned() {
        assert_eq!(SEARCH_TARGET_NAMES.len(), SEARCH_TARGETS.len());
        for (idx, target) in SEARCH_TARGETS.iter().enumerate() {
            assert_eq!(SEARCH_TARGET_NAMES[idx], target.name);
            assert_eq!(
                search_target_spec(target.name),
                Some((idx as u32, target)),
                "structured target lookup drifted for {}",
                target.name
            );
            assert!(target.target_vars > 0, "{}", target.name);
            assert!(
                target.device_ty.starts_with("Target"),
                "unexpected device target type name {}",
                target.device_ty
            );
        }
    }

    #[test]
    fn generated_cuda_target_tuple_stays_aligned() {
        let path = std::path::Path::new(env!("GPU_SEARCH_GENERATED_INCLUDE_DIR"))
            .join("generated_search_targets.cuh");
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        let actual = src
            .lines()
            .filter_map(|line| {
                let ty = line
                    .trim()
                    .strip_suffix("<Basis>,")
                    .or_else(|| line.trim().strip_suffix("<Basis>>;"))?;
                Some(ty.to_string())
            })
            .collect::<Vec<_>>();
        let expected = kernel_config::SEARCH_TARGETS
            .iter()
            .map(|target| target.device_ty.to_string())
            .collect::<Vec<_>>();
        assert_eq!(
            actual, expected,
            "generated CUDA StandardTargets order must match the generated Rust manifest"
        );
    }

    #[test]
    fn generated_cuda_target_builders_cover_kernel_expr_ops() {
        let path = std::path::Path::new(env!("GPU_SEARCH_GENERATED_INCLUDE_DIR"))
            .join("generated_search_targets.cuh");
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
        for expected in [
            "return Basis::runtime::exp(s, var<Basis, 0>());",
            "return Basis::runtime::ln(s, var<Basis, 0>());",
            "return Basis::runtime::sub(s, zero<Basis>(), var<Basis, 0>());",
            "return Basis::runtime::recip(s, var<Basis, 0>());",
            "return Basis::runtime::sub(s, var<Basis, 0>(), var<Basis, 1>());",
            "return Basis::runtime::add(s, var<Basis, 0>(), var<Basis, 1>());",
            "return Basis::runtime::mul(s, var<Basis, 0>(), var<Basis, 1>());",
            "return Basis::runtime::mul(s, var<Basis, 0>(), Basis::runtime::recip(s, var<Basis, 1>()));",
            "return Basis::runtime::mul(s, var<Basis, 0>(), var<Basis, 0>());",
        ] {
            assert!(
                src.contains(expected),
                "generated target builder missing expression: {expected}"
            );
        }
    }

    #[test]
    fn generated_kernel_manifest_covers_expected_aot_shapes() {
        use expr_dag::LeafPolicy;
        use expr_dag::kernel_syntax::KernelBasis;
        use std::collections::BTreeSet;

        // The manifest only carries entries for bases whose kernel TUs were
        // compiled this build. Without `gpu-bases-full` that's just `eml`
        // (see `docs/research/build_speedup.md` Tier 2 #5); with the
        // feature it covers every entry in `KernelBasis::ALL`. Iterate the
        // active set rather than `KernelBasis::ALL` so the default fast
        // build does not fail this drift check.
        let active: BTreeSet<&str> = KERNEL_SPECIALIZATIONS
            .iter()
            .map(|spec| spec.base_name)
            .collect();
        for &basis in KernelBasis::ALL {
            if !active.contains(basis.as_str()) {
                continue;
            }
            for policy in [LeafPolicy::Minimal, LeafPolicy::FullExtendedReal] {
                assert_eq!(
                    supported_kernel_target_vars(KernelWorkload::Search, basis.as_str(), policy)
                        .as_slice(),
                    basis.search_kernel_target_vars(),
                    "{} {:?} search target-var manifest drifted",
                    basis.as_str(),
                    policy
                );
                assert_eq!(
                    supported_kernel_target_vars(KernelWorkload::Pilot, basis.as_str(), policy)
                        .as_slice(),
                    basis.pilot_kernel_target_vars(),
                    "{} {:?} pilot target-var manifest drifted",
                    basis.as_str(),
                    policy
                );
            }
        }
    }
}
