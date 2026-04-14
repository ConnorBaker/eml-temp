/*
 * EML optimizer — egglog raw FFI declarations.
 *
 * The Rust static library exposes raw C ABI entry points with `_raw`
 * suffixes. `ffi/egglog_shim.c` wraps those into Lean's IO ABI.
 */

#ifndef EML_EGGLOG_SHIM_H
#define EML_EGGLOG_SHIM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EgglogContext EgglogContext;

/* Create a new egglog context with a fresh e-graph. */
EgglogContext *eml_egglog_context_new_raw(void);

/* Free an egglog context. */
void eml_egglog_context_free_raw(EgglogContext *ctx);

/* Run an egglog program string. Returns output string (owned by ctx),
 * or NULL on error. */
const char *eml_egglog_run_program_raw(EgglogContext *ctx, const char *program);

/* Extract the best term for a given expression.
 * `expr` is an egglog expression string.
 * Returns the extracted s-expression (owned by ctx), or NULL on error. */
const char *eml_egglog_extract_raw(EgglogContext *ctx,
                                    const char *expr,
                                    uint32_t variants);

/* Get the last error message, or NULL if no error. */
const char *eml_egglog_last_error_raw(const EgglogContext *ctx);

#ifdef __cplusplus
}
#endif

#endif /* EML_EGGLOG_SHIM_H */
