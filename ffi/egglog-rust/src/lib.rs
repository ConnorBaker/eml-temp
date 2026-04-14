use egglog::EGraph;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Once;

const EMPTY_C_STRING: &[u8] = b"\0";

/// Opaque context wrapping an egglog EGraph and string stash.
struct EgglogContext {
    egraph: EGraph,
    stash: Vec<CString>,
    last_error: Option<CString>,
}

impl EgglogContext {
    fn new(term_encoding: bool, proofs: bool, seminaive: bool) -> Self {
        let mut egraph = if proofs {
            EGraph::new_with_proofs()
        } else if term_encoding {
            EGraph::new_with_term_encoding()
        } else {
            EGraph::default()
        };
        egraph.seminaive = seminaive;
        Self {
            egraph,
            stash: Vec::new(),
            last_error: None,
        }
    }

    fn stash_string(&mut self, s: String) -> *const c_char {
        match CString::new(s) {
            Ok(cs) => {
                let ptr = cs.as_ptr();
                self.stash.push(cs);
                ptr
            }
            Err(_) => EMPTY_C_STRING.as_ptr() as *const c_char,
        }
    }

    fn set_error(&mut self, msg: String) {
        self.last_error = CString::new(msg).ok();
    }

    fn run_program(&mut self, program: &str) -> Result<String, String> {
        let commands = self
            .egraph
            .parse_program(None, program)
            .map_err(|e| format!("parse error: {e}"))?;

        let outputs = self
            .egraph
            .run_program(commands)
            .map_err(|e| format!("run error: {e}"))?;

        let mut result = String::new();
        for output in &outputs {
            if !result.is_empty() {
                result.push('\n');
            }
            result.push_str(&output.to_string());
        }
        Ok(result)
    }
}

unsafe fn ctx_mut(ptr: *mut c_void) -> Option<&'static mut EgglogContext> {
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { &mut *(ptr as *mut EgglogContext) })
    }
}

unsafe fn ptr_to_str(ptr: *const c_char) -> Option<&'static str> {
    if ptr.is_null() {
        None
    } else {
        unsafe { CStr::from_ptr(ptr) }.to_str().ok()
    }
}

// --- Thread pool initialization ---

static THREAD_POOL_INIT: Once = Once::new();

/// Set the global rayon thread pool size. Must be called before creating
/// any EgglogContext. Passing 0 uses all available cores.
#[unsafe(no_mangle)]
pub extern "C" fn eml_egglog_set_threads_raw(num_threads: u32) {
    THREAD_POOL_INIT.call_once(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads as usize)
            .build_global()
            .unwrap_or(());
    });
}

// --- Context lifecycle ---

/// Create a new egglog context with default settings (seminaive, no proofs).
#[unsafe(no_mangle)]
pub extern "C" fn eml_egglog_context_new_raw() -> *mut c_void {
    Box::into_raw(Box::new(EgglogContext::new(false, false, true))) as *mut c_void
}

/// Create a new egglog context with configuration flags.
/// term_encoding: use explicit UF tables (enables proof tracking)
/// proofs: enable proof generation (implies term_encoding)
/// seminaive: use seminaive evaluation (default true; false = naive)
#[unsafe(no_mangle)]
pub extern "C" fn eml_egglog_context_new_configured_raw(
    term_encoding: u32,
    proofs: u32,
    seminaive: u32,
) -> *mut c_void {
    Box::into_raw(Box::new(EgglogContext::new(
        term_encoding != 0,
        proofs != 0,
        seminaive != 0,
    ))) as *mut c_void
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn eml_egglog_context_free_raw(ctx: *mut c_void) {
    if !ctx.is_null() {
        unsafe { drop(Box::from_raw(ctx as *mut EgglogContext)) };
    }
}

// --- Program execution ---

#[unsafe(no_mangle)]
pub unsafe extern "C" fn eml_egglog_run_program_raw(
    ctx: *mut c_void,
    program: *const c_char,
) -> *const c_char {
    let Some(ctx) = (unsafe { ctx_mut(ctx) }) else {
        return std::ptr::null();
    };
    let Some(program) = (unsafe { ptr_to_str(program) }) else {
        ctx.set_error("invalid UTF-8 in program string".into());
        return std::ptr::null();
    };
    match ctx.run_program(program) {
        Ok(output) => ctx.stash_string(output),
        Err(msg) => {
            ctx.set_error(msg);
            std::ptr::null()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn eml_egglog_extract_raw(
    ctx: *mut c_void,
    expr: *const c_char,
    variants: u32,
) -> *const c_char {
    let Some(ctx) = (unsafe { ctx_mut(ctx) }) else {
        return std::ptr::null();
    };
    let Some(expr) = (unsafe { ptr_to_str(expr) }) else {
        ctx.set_error("invalid UTF-8 in expr string".into());
        return std::ptr::null();
    };

    let extract_cmd = if variants <= 1 {
        format!("(extract {expr})")
    } else {
        format!("(extract {expr} {variants})")
    };

    match ctx.run_program(&extract_cmd) {
        Ok(output) => ctx.stash_string(output),
        Err(msg) => {
            ctx.set_error(msg);
            std::ptr::null()
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn eml_egglog_last_error_raw(ctx: *const c_void) -> *const c_char {
    if ctx.is_null() {
        return std::ptr::null();
    }
    let ctx = unsafe { &*(ctx as *const EgglogContext) };
    match &ctx.last_error {
        Some(cs) => cs.as_ptr(),
        None => std::ptr::null(),
    }
}

/// Get the number of tuples (rows across all functions) in the e-graph.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eml_egglog_num_tuples_raw(ctx: *const c_void) -> u64 {
    if ctx.is_null() {
        return 0;
    }
    let ctx = unsafe { &*(ctx as *const EgglogContext) };
    ctx.egraph.num_tuples() as u64
}
