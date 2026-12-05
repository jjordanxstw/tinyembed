/* POSIX implementation of the portability layer. */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#ifdef __APPLE__
#define _DARWIN_C_SOURCE /* for _SC_NPROCESSORS_ONLN */
#endif

#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "platform.h"

te_status te_map_file(const char *path, te_mapped_file *out) {
    if (out == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    out->data = NULL;
    out->size = 0;
    if (path == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return TE_ERR_IO;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        return TE_ERR_IO;
    }

    /* Round-trip through size_t to detect files larger than the address space. */
    size_t size = (size_t)st.st_size;
    if ((off_t)size != st.st_size) {
        close(fd);
        return TE_ERR_UNSUPPORTED;
    }
    if (size == 0) {
        close(fd);
        return TE_OK;
    }

    void *data = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    /* The mapping stays valid after the descriptor is closed. */
    close(fd);
    if (data == MAP_FAILED) {
        return TE_ERR_IO;
    }

    out->data = data;
    out->size = size;
    return TE_OK;
}

void te_unmap_file(te_mapped_file *file) {
    if (file == NULL) {
        return;
    }
    if (file->data != NULL) {
        /* munmap takes a non-const pointer; the mapping stays read-only. */
        munmap((void *)file->data, file->size);
    }
    file->data = NULL;
    file->size = 0;
}

struct te_mutex {
    pthread_mutex_t mutex;
};

te_mutex *te_mutex_create(void) {
    te_mutex *m = malloc(sizeof *m);
    if (m != NULL && pthread_mutex_init(&m->mutex, NULL) != 0) {
        free(m);
        m = NULL;
    }
    return m;
}

void te_mutex_free(te_mutex *mutex) {
    if (mutex != NULL) {
        pthread_mutex_destroy(&mutex->mutex);
        free(mutex);
    }
}

void te_mutex_lock(te_mutex *mutex) {
    pthread_mutex_lock(&mutex->mutex);
}

void te_mutex_unlock(te_mutex *mutex) {
    pthread_mutex_unlock(&mutex->mutex);
}

struct te_cond {
    pthread_cond_t cond;
};

te_cond *te_cond_create(void) {
    te_cond *c = malloc(sizeof *c);
    if (c != NULL && pthread_cond_init(&c->cond, NULL) != 0) {
        free(c);
        c = NULL;
    }
    return c;
}

void te_cond_free(te_cond *cond) {
    if (cond != NULL) {
        pthread_cond_destroy(&cond->cond);
        free(cond);
    }
}

void te_cond_wait(te_cond *cond, te_mutex *mutex) {
    pthread_cond_wait(&cond->cond, &mutex->mutex);
}

void te_cond_broadcast(te_cond *cond) {
    pthread_cond_broadcast(&cond->cond);
}

struct te_thread {
    pthread_t id;
    void (*fn)(void *arg);
    void *arg;
};

static void *thread_main(void *thread) {
    te_thread *t = thread;
    t->fn(t->arg);
    return NULL;
}

te_thread *te_thread_start(void (*fn)(void *arg), void *arg) {
    te_thread *t = malloc(sizeof *t);
    if (t == NULL) {
        return NULL;
    }
    t->fn = fn;
    t->arg = arg;
    if (pthread_create(&t->id, NULL, thread_main, t) != 0) {
        free(t);
        return NULL;
    }
    return t;
}

void te_thread_join(te_thread *thread) {
    pthread_join(thread->id, NULL);
    free(thread);
}

size_t te_cpu_count(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (size_t)n : 1;
}
