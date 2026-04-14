/*
 * EML optimizer — egglog raw FFI declarations.
 */

#ifndef EML_EGGLOG_SHIM_H
#define EML_EGGLOG_SHIM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EgglogContext EgglogContext;

/* Set the global thread pool size. Call before creating any context.
 * 0 = use all available cores. */
void eml_egglog_set_threads_raw(uint32_t num_threads);

/* Create a new context with default settings. */
EgglogContext *eml_egglog_context_new_raw(void);

/* Create a new context with configuration.
 * term_encoding: 1 = use explicit UF (enables proof tracking)
 * proofs: 1 = enable proof generation (implies term_encoding)
 * seminaive: 1 = seminaive evaluation (default), 0 = naive */
EgglogContext *eml_egglog_context_new_configured_raw(
    uint32_t term_encoding, uint32_t proofs, uint32_t seminaive);

void eml_egglog_context_free_raw(EgglogContext *ctx);

const char *eml_egglog_run_program_raw(EgglogContext *ctx, const char *program);

const char *eml_egglog_extract_raw(EgglogContext *ctx,
                                    const char *expr,
                                    uint32_t variants);

const char *eml_egglog_last_error_raw(const EgglogContext *ctx);

/* Get the number of tuples (rows) in the e-graph. */
uint64_t eml_egglog_num_tuples_raw(const EgglogContext *ctx);

#ifdef __cplusplus
}
#endif

#endif /* EML_EGGLOG_SHIM_H */
