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
    SEARCH_TARGET_NAMES, SEARCH_TARGET_VARS,
};

pub(crate) fn search_target_name_to_id(name: &str) -> Option<u32> {
    SEARCH_TARGET_NAMES
        .iter()
        .position(|candidate| *candidate == name)
        .map(|id| id as u32)
}

pub(crate) fn search_target_expected_vars(name: &str) -> Option<usize> {
    SEARCH_TARGET_NAMES
        .iter()
        .position(|candidate| *candidate == name)
        .map(|id| SEARCH_TARGET_VARS[id])
}

pub(crate) fn kernel_specialization(
    workload: KernelWorkload,
    base_name: &str,
    target_vars: usize,
) -> Option<&'static KernelSpecialization> {
    KERNEL_SPECIALIZATIONS.iter().find(|spec| {
        spec.workload == workload && spec.base_name == base_name && spec.target_vars == target_vars
    })
}

pub(crate) fn supported_kernel_target_vars(
    workload: KernelWorkload,
    base_name: &str,
) -> Vec<usize> {
    KERNEL_SPECIALIZATIONS
        .iter()
        .filter(|spec| spec.workload == workload && spec.base_name == base_name)
        .map(|spec| spec.target_vars)
        .collect()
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
        let search_targets = kernel_config::SEARCH_TARGETS;
        assert_eq!(SEARCH_TARGET_NAMES.len(), search_targets.len());
        assert_eq!(SEARCH_TARGET_VARS.len(), search_targets.len());
        for (idx, target) in search_targets.iter().enumerate() {
            assert_eq!(SEARCH_TARGET_NAMES[idx], target.name);
            assert_eq!(SEARCH_TARGET_VARS[idx], target.target_vars);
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
            "generated CUDA StandardTargets order must match SEARCH_TARGETS"
        );
    }

    #[test]
    fn generated_kernel_manifest_covers_expected_aot_shapes() {
        assert!(kernel_specialization(KernelWorkload::Search, "eml", 1).is_some());
        assert!(kernel_specialization(KernelWorkload::Search, "eml", 2).is_some());
        assert!(kernel_specialization(KernelWorkload::Search, "tt", 1).is_some());
        assert!(kernel_specialization(KernelWorkload::Search, "tt", 2).is_some());
        assert!(kernel_specialization(KernelWorkload::Search, "tt", 3).is_none());
        assert!(kernel_specialization(KernelWorkload::Pilot, "tt", 3).is_some());
    }
}
