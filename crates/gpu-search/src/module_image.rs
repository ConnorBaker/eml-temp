use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cudarc::driver::{CudaContext, CudaModule};
use cudarc::nvrtc::Ptx;

pub(crate) struct KernelModuleSpec {
    pub name: &'static str,
    pub cubin_env: &'static str,
    pub ptx_env: &'static str,
    pub embedded_cubin: &'static [u8],
}

pub(crate) static SEARCH: KernelModuleSpec = KernelModuleSpec {
    name: "search",
    cubin_env: "KERNEL_CUBIN_SEARCH",
    ptx_env: "KERNEL_PTX_SEARCH",
    embedded_cubin: include_bytes!(env!("GPU_SEARCH_KERNEL_SEARCH_CUBIN")),
};

pub(crate) static TT_SEARCH: KernelModuleSpec = KernelModuleSpec {
    name: "tt-search",
    cubin_env: "KERNEL_CUBIN_TT_SEARCH",
    ptx_env: "KERNEL_PTX_TT_SEARCH",
    embedded_cubin: include_bytes!(env!("GPU_SEARCH_KERNEL_TT_SEARCH_CUBIN")),
};

pub(crate) static PILOT: KernelModuleSpec = KernelModuleSpec {
    name: "pilot",
    cubin_env: "KERNEL_CUBIN_PILOT",
    ptx_env: "KERNEL_PTX_PILOT",
    embedded_cubin: include_bytes!(env!("GPU_SEARCH_KERNEL_PILOT_CUBIN")),
};

pub(crate) static TT_PILOT: KernelModuleSpec = KernelModuleSpec {
    name: "tt-pilot",
    cubin_env: "KERNEL_CUBIN_TT_PILOT",
    ptx_env: "KERNEL_PTX_TT_PILOT",
    embedded_cubin: include_bytes!(env!("GPU_SEARCH_KERNEL_TT_PILOT_CUBIN")),
};

pub(crate) static FRONTIER: KernelModuleSpec = KernelModuleSpec {
    name: "frontier",
    cubin_env: "KERNEL_CUBIN_FRONTIER",
    ptx_env: "KERNEL_PTX_FRONTIER",
    embedded_cubin: include_bytes!(env!("GPU_SEARCH_KERNEL_FRONTIER_CUBIN")),
};

pub(crate) static TT_FRONTIER: KernelModuleSpec = KernelModuleSpec {
    name: "tt-frontier",
    cubin_env: "KERNEL_CUBIN_TT_FRONTIER",
    ptx_env: "KERNEL_PTX_TT_FRONTIER",
    embedded_cubin: include_bytes!(env!("GPU_SEARCH_KERNEL_TT_FRONTIER_CUBIN")),
};

pub(crate) static SCATTER: KernelModuleSpec = KernelModuleSpec {
    name: "scatter",
    cubin_env: "KERNEL_CUBIN_SCATTER",
    ptx_env: "KERNEL_PTX_SCATTER",
    embedded_cubin: include_bytes!(env!("GPU_SEARCH_KERNEL_SCATTER_CUBIN")),
};

#[cfg(feature = "scheme-a")]
pub(crate) static SCHEME_A: KernelModuleSpec = KernelModuleSpec {
    name: "scheme-a",
    cubin_env: "KERNEL_CUBIN_SCHEME_A",
    ptx_env: "KERNEL_PTX_SCHEME_A",
    embedded_cubin: include_bytes!(env!("GPU_SEARCH_KERNEL_SCHEME_A_CUBIN")),
};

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
