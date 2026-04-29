use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cudarc::driver::{CudaContext, CudaModule};
use cudarc::nvrtc::Ptx;

use crate::launch_common::KernelWorkload;

pub(crate) struct KernelModuleSpec {
    pub name: &'static str,
    pub cubin_env: &'static str,
    pub ptx_env: &'static str,
    pub embedded_cubin: &'static [u8],
}

include!(concat!(env!("OUT_DIR"), "/kernel_modules.rs"));

pub(crate) fn rewrite_module_for_base(
    workload: KernelWorkload,
    base_name: &str,
) -> Option<&'static KernelModuleSpec> {
    match (workload, base_name) {
        (KernelWorkload::Search, "eml") => Some(&SEARCH),
        (KernelWorkload::Search, "tt") => Some(&TT_SEARCH),
        (KernelWorkload::Pilot, "eml") => Some(&PILOT),
        (KernelWorkload::Pilot, "tt") => Some(&TT_PILOT),
        _ => None,
    }
}

static CUBIN_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

pub(crate) fn load_kernel_module(
    ctx: &Arc<CudaContext>,
    spec: &KernelModuleSpec,
) -> Result<Arc<CudaModule>, String> {
    if let Ok(path) = std::env::var(spec.cubin_env) {
        return ctx
            .load_module(Ptx::from_file(path))
            .map_err(|e| format!("{} CUBIN override load failed: {e}", spec.name));
    }

    if let Ok(path) = std::env::var(spec.ptx_env) {
        let src = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read {}={path}: {e}", spec.ptx_env))?;
        return ctx
            .load_module(Ptx::from_src(src))
            .map_err(|e| format!("{} PTX override load failed: {e}", spec.name));
    }

    let path = materialize_embedded_cubin(spec.name, spec.embedded_cubin)?;
    ctx.load_module(Ptx::from_file(path))
        .map_err(|e| format!("{} embedded CUBIN load failed: {e}", spec.name))
}

fn materialize_embedded_cubin(name: &str, bytes: &[u8]) -> Result<PathBuf, String> {
    let mut path = std::env::temp_dir();
    path.push(format!("gpu-search-{name}-{:016x}.cubin", fnv1a64(bytes)));

    if path.exists() {
        let metadata =
            std::fs::metadata(&path).map_err(|e| format!("metadata {}: {e}", path.display()))?;
        if metadata.len() == bytes.len() as u64 {
            return Ok(path);
        }
    }

    let nonce = CUBIN_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut tmp = path.clone();
    tmp.set_extension(format!("{}.{}.tmp", std::process::id(), nonce));
    std::fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &path)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))?;
    Ok(path)
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::launch_common::{KERNEL_SPECIALIZATIONS, KernelWorkload};

    #[test]
    fn generated_rewrite_manifest_bases_have_module_images() {
        for spec in KERNEL_SPECIALIZATIONS {
            let module = rewrite_module_for_base(spec.workload, spec.base_name)
                .unwrap_or_else(|| panic!("missing module for {spec:?}"));
            match spec.workload {
                KernelWorkload::Search => assert!(
                    module.name.contains("search"),
                    "search specialization routed to {}",
                    module.name
                ),
                KernelWorkload::Pilot => assert!(
                    module.name.contains("pilot"),
                    "pilot specialization routed to {}",
                    module.name
                ),
            }
        }
    }
}
