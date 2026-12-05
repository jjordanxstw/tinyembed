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

/*
 * Threads, mutexes and condition variables for the thread pool. Each object
 * is allocated by its create or start function, which returns NULL on
 * failure, and released by the matching free or join function.
 */
typedef struct te_mutex te_mutex;
typedef struct te_cond te_cond;
typedef struct te_thread te_thread;

te_mutex *te_mutex_create(void);
void te_mutex_free(te_mutex *mutex);
void te_mutex_lock(te_mutex *mutex);
void te_mutex_unlock(te_mutex *mutex);

te_cond *te_cond_create(void);
void te_cond_free(te_cond *cond);
/* Atomically unlocks `mutex` and waits; `mutex` is locked again on return. */
void te_cond_wait(te_cond *cond, te_mutex *mutex);
void te_cond_broadcast(te_cond *cond);

/* Starts a thread that runs fn(arg). */
te_thread *te_thread_start(void (*fn)(void *arg), void *arg);
/* Waits until the thread has finished, then releases it. */
void te_thread_join(te_thread *thread);

/* Number of logical CPUs available to the process; at least 1. */
size_t te_cpu_count(void);

#endif /* TINYEMBED_PLATFORM_H */
