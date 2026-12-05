/*
 * A fixed set of worker threads that run one parallel loop at a time.
 * Internal to the library; see docs/performance.md.
 */
#ifndef TINYEMBED_THREAD_POOL_H
#define TINYEMBED_THREAD_POOL_H

#include <stddef.h>

#include "tinyembed/tinyembed.h"

typedef struct te_thread_pool te_thread_pool;

/*
 * The body of a parallel loop: processes items [begin, end). `thread` is
 * the index of the calling thread, below te_thread_pool_size, so that each
 * thread can use its own scratch memory.
 */
typedef void (*te_task_fn)(void *arg, size_t begin, size_t end, size_t thread);

/*
 * Creates a pool of `n_threads` threads in all (at least 2): the thread that
 * calls te_thread_pool_run and n_threads - 1 workers. Returns
 * TE_ERR_OUT_OF_MEMORY or TE_ERR_THREAD on failure.
 */
te_status te_thread_pool_create(size_t n_threads, te_thread_pool **out_pool);

/* Stops and joins the workers, then releases the pool. Accepts NULL. */
void te_thread_pool_free(te_thread_pool *pool);

/*
 * Runs fn over items [0, n_items), split into one contiguous range per
 * thread, and returns when every range is done. The calling thread takes
 * the first range. Items are split the same way on every call, so a loop
 * whose items do not depend on each other gives the same result for any
 * number of threads.
 */
void te_thread_pool_run(te_thread_pool *pool, te_task_fn fn, void *arg, size_t n_items);

#endif /* TINYEMBED_THREAD_POOL_H */
