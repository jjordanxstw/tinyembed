#include "thread_pool.h"

#include <stdlib.h>

#include "platform.h"

struct te_thread_pool {
    size_t n_threads; /* the caller and the workers */
    te_thread **workers;
    size_t n_started;
    te_mutex *mutex;
    te_cond *start; /* signalled when a loop begins or the pool stops */
    te_cond *done;  /* signalled when the last worker finishes its range */

    /* The current loop, protected by `mutex`. */
    te_task_fn fn;
    void *arg;
    size_t n_items;
    unsigned long generation; /* incremented for each loop */
    size_t pending;           /* workers that have not finished the current loop */
    int stop;
};

typedef struct worker_arg {
    te_thread_pool *pool;
    size_t index; /* 1 .. n_threads - 1 */
} worker_arg;

/* Runs thread `index`'s share of items [0, n). */
static void run_range(te_task_fn fn, void *arg, size_t n, size_t index, size_t n_threads) {
    size_t begin = n / n_threads * index + (index < n % n_threads ? index : n % n_threads);
    size_t end = begin + n / n_threads + (index < n % n_threads ? 1 : 0);
    if (begin < end) {
        fn(arg, begin, end, index);
    }
}

static void worker_main(void *p) {
    worker_arg *w = p;
    te_thread_pool *pool = w->pool;
    unsigned long seen = 0;
    te_mutex_lock(pool->mutex);
    for (;;) {
        while (!pool->stop && pool->generation == seen) {
            te_cond_wait(pool->start, pool->mutex);
        }
        if (pool->stop) {
            break;
        }
        seen = pool->generation;
        te_task_fn fn = pool->fn;
        void *arg = pool->arg;
        size_t n_items = pool->n_items;
        te_mutex_unlock(pool->mutex);

        run_range(fn, arg, n_items, w->index, pool->n_threads);

        te_mutex_lock(pool->mutex);
        if (--pool->pending == 0) {
            te_cond_broadcast(pool->done);
        }
    }
    te_mutex_unlock(pool->mutex);
    free(w);
}

te_status te_thread_pool_create(size_t n_threads, te_thread_pool **out_pool) {
    *out_pool = NULL;
    te_thread_pool *pool = calloc(1, sizeof *pool);
    if (pool == NULL) {
        return TE_ERR_OUT_OF_MEMORY;
    }
    pool->n_threads = n_threads;
    pool->workers = calloc(n_threads - 1, sizeof *pool->workers);
    pool->mutex = te_mutex_create();
    pool->start = te_cond_create();
    pool->done = te_cond_create();
    if (pool->workers == NULL || pool->mutex == NULL || pool->start == NULL || pool->done == NULL) {
        te_thread_pool_free(pool);
        return TE_ERR_OUT_OF_MEMORY;
    }
    for (size_t i = 1; i < n_threads; i++) {
        worker_arg *w = malloc(sizeof *w);
        if (w == NULL) {
            te_thread_pool_free(pool);
            return TE_ERR_OUT_OF_MEMORY;
        }
        w->pool = pool;
        w->index = i;
        pool->workers[pool->n_started] = te_thread_start(worker_main, w);
        if (pool->workers[pool->n_started] == NULL) {
            free(w);
            te_thread_pool_free(pool);
            return TE_ERR_THREAD;
        }
        pool->n_started++;
    }
    *out_pool = pool;
    return TE_OK;
}

void te_thread_pool_free(te_thread_pool *pool) {
    if (pool == NULL) {
        return;
    }
    if (pool->n_started > 0) {
        te_mutex_lock(pool->mutex);
        pool->stop = 1;
        te_cond_broadcast(pool->start);
        te_mutex_unlock(pool->mutex);
        for (size_t i = 0; i < pool->n_started; i++) {
            te_thread_join(pool->workers[i]);
        }
    }
    te_cond_free(pool->done);
    te_cond_free(pool->start);
    te_mutex_free(pool->mutex);
    free(pool->workers);
    free(pool);
}

void te_thread_pool_run(te_thread_pool *pool, te_task_fn fn, void *arg, size_t n_items) {
    te_mutex_lock(pool->mutex);
    pool->fn = fn;
    pool->arg = arg;
    pool->n_items = n_items;
    pool->pending = pool->n_threads - 1;
    pool->generation++;
    te_cond_broadcast(pool->start);
    te_mutex_unlock(pool->mutex);

    run_range(fn, arg, n_items, 0, pool->n_threads);

    te_mutex_lock(pool->mutex);
    while (pool->pending > 0) {
        te_cond_wait(pool->done, pool->mutex);
    }
    te_mutex_unlock(pool->mutex);
}
