/*
 * EML optimizer — shared FFI handle infrastructure
 *
 * Provides external-class singletons and wrap/unwrap helpers for
 * Lean's @[extern] ABI.
 */

#ifndef EML_HANDLE_H
#define EML_HANDLE_H

#include <lean/lean.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

lean_external_class *eml__get_handle_class(void);

static inline void *unwrap_handle(b_lean_obj_arg obj) {
    return lean_get_external_data(obj);
}

static inline lean_obj_res wrap_handle(void *p) {
    return lean_alloc_external(eml__get_handle_class(), p);
}

#ifdef __cplusplus
}
#endif

#endif /* EML_HANDLE_H */
