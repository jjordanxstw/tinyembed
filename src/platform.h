/*
 * Portability layer: the only place that calls POSIX or Win32 APIs.
 * Internal to the library; not part of the public API.
 */
#ifndef TINYEMBED_PLATFORM_H
#define TINYEMBED_PLATFORM_H

#include <stddef.h>

#include "tinyembed/tinyembed.h"

/* A read-only memory mapping of a whole file. */
typedef struct te_mapped_file {
    const void *data; /* page-aligned start of the mapping, or NULL if size is 0 */
    size_t size;      /* file size in bytes */
} te_mapped_file;

/*
 * Maps the regular file at `path` (UTF-8) into memory, read-only. An empty
 * file succeeds with data == NULL and size == 0. Returns TE_ERR_IO if the
 * file cannot be opened, is not a regular file or cannot be mapped, and
 * TE_ERR_UNSUPPORTED if it is too large for the address space. On failure
 * `*out` is zeroed.
 */
te_status te_map_file(const char *path, te_mapped_file *out);

/* Releases a mapping made by te_map_file and zeroes `*file`. Accepts an empty mapping. */
void te_unmap_file(te_mapped_file *file);

#endif /* TINYEMBED_PLATFORM_H */
