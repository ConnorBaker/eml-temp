/*
 * EML optimizer — handle infrastructure singleton definitions
 */

#include "handle.h"

static void handle_finalizer(void *ptr) { (void)ptr; }

static lean_external_class *g_handle_class = NULL;

lean_external_class *eml__get_handle_class(void) {
    if (!g_handle_class)
        g_handle_class = lean_register_external_class(handle_finalizer, NULL);
    return g_handle_class;
}
