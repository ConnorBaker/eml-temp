/*
 * EML optimizer — egglog Lean ABI shim.
 */

#include "handle.h"
#include "egglog_shim.h"

static lean_obj_res egglog_io_error(const char *msg) {
    return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

lean_obj_res eml_egglog_set_threads(uint32_t num_threads, lean_obj_arg w) {
    (void)w;
    eml_egglog_set_threads_raw(num_threads);
    return lean_io_result_mk_ok(lean_box(0));
}

lean_obj_res eml_egglog_context_new(lean_obj_arg w) {
    (void)w;
    EgglogContext *ctx = eml_egglog_context_new_raw();
    if (!ctx) {
        return egglog_io_error("eml_egglog_context_new failed");
    }
    return lean_io_result_mk_ok(wrap_handle(ctx));
}

lean_obj_res eml_egglog_context_new_configured(
    uint32_t term_encoding, uint32_t proofs, uint32_t seminaive, lean_obj_arg w) {
    (void)w;
    EgglogContext *ctx = eml_egglog_context_new_configured_raw(
        term_encoding, proofs, seminaive);
    if (!ctx) {
        return egglog_io_error("eml_egglog_context_new_configured failed");
    }
    return lean_io_result_mk_ok(wrap_handle(ctx));
}

lean_obj_res eml_egglog_context_free(b_lean_obj_arg ctx_handle, lean_obj_arg w) {
    (void)w;
    EgglogContext *ctx = (EgglogContext *)unwrap_handle(ctx_handle);
    eml_egglog_context_free_raw(ctx);
    return lean_io_result_mk_ok(lean_box(0));
}

lean_obj_res eml_egglog_run_program(b_lean_obj_arg ctx_handle,
                                     b_lean_obj_arg program,
                                     lean_obj_arg w) {
    (void)w;
    EgglogContext *ctx = (EgglogContext *)unwrap_handle(ctx_handle);
    const char *result =
        eml_egglog_run_program_raw(ctx, lean_string_cstr(program));
    if (!result) {
        const char *err = eml_egglog_last_error_raw(ctx);
        return egglog_io_error(err ? err : "eml_egglog_run_program failed");
    }
    return lean_io_result_mk_ok(lean_mk_string(result));
}

lean_obj_res eml_egglog_extract(b_lean_obj_arg ctx_handle,
                                 b_lean_obj_arg expr,
                                 uint32_t variants,
                                 lean_obj_arg w) {
    (void)w;
    EgglogContext *ctx = (EgglogContext *)unwrap_handle(ctx_handle);
    const char *result =
        eml_egglog_extract_raw(ctx, lean_string_cstr(expr), variants);
    if (!result) {
        const char *err = eml_egglog_last_error_raw(ctx);
        return egglog_io_error(err ? err : "eml_egglog_extract failed");
    }
    return lean_io_result_mk_ok(lean_mk_string(result));
}

lean_obj_res eml_egglog_num_tuples(b_lean_obj_arg ctx_handle, lean_obj_arg w) {
    (void)w;
    EgglogContext *ctx = (EgglogContext *)unwrap_handle(ctx_handle);
    uint64_t n = eml_egglog_num_tuples_raw(ctx);
    return lean_io_result_mk_ok(lean_box(n));
}
