/* Win32 implementation of the portability layer. */
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <process.h>
#include <stdlib.h>

#include "platform.h"

/* Converts a UTF-8 path to a newly allocated UTF-16 string, or returns NULL. */
static wchar_t *utf8_to_wide(const char *text) {
    int count = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, NULL, 0);
    if (count <= 0) {
        return NULL;
    }
    wchar_t *wide = malloc((size_t)count * sizeof *wide);
    if (wide == NULL) {
        return NULL;
    }
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text, -1, wide, count) != count) {
        free(wide);
        return NULL;
    }
    return wide;
}

te_status te_map_file(const char *path, te_mapped_file *out) {
    if (out == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    out->data = NULL;
    out->size = 0;
    if (path == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }

    wchar_t *wide_path = utf8_to_wide(path);
    if (wide_path == NULL) {
        return TE_ERR_IO;
    }
    /* Directories fail here: opening them needs FILE_FLAG_BACKUP_SEMANTICS. */
    HANDLE file = CreateFileW(wide_path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, NULL);
    free(wide_path);
    if (file == INVALID_HANDLE_VALUE) {
        return TE_ERR_IO;
    }

    LARGE_INTEGER file_size;
    if (!GetFileSizeEx(file, &file_size) || file_size.QuadPart < 0 ||
        GetFileType(file) != FILE_TYPE_DISK) {
        CloseHandle(file);
        return TE_ERR_IO;
    }

    /* Round-trip through size_t to detect files larger than the address space. */
    size_t size = (size_t)file_size.QuadPart;
    if ((LONGLONG)size != file_size.QuadPart) {
        CloseHandle(file);
        return TE_ERR_UNSUPPORTED;
    }
    if (size == 0) {
        /* Windows cannot map an empty file. */
        CloseHandle(file);
        return TE_OK;
    }

    HANDLE mapping = CreateFileMappingW(file, NULL, PAGE_READONLY, 0, 0, NULL);
    CloseHandle(file);
    if (mapping == NULL) {
        return TE_ERR_IO;
    }
    const void *data = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    /* The view keeps the mapping and the file open until it is unmapped. */
    CloseHandle(mapping);
    if (data == NULL) {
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
        UnmapViewOfFile(file->data);
    }
    file->data = NULL;
    file->size = 0;
}

struct te_mutex {
    SRWLOCK lock;
};

te_mutex *te_mutex_create(void) {
    te_mutex *m = malloc(sizeof *m);
    if (m != NULL) {
        InitializeSRWLock(&m->lock);
    }
    return m;
}

void te_mutex_free(te_mutex *mutex) {
    free(mutex); /* an SRW lock needs no cleanup */
}

void te_mutex_lock(te_mutex *mutex) {
    AcquireSRWLockExclusive(&mutex->lock);
}

void te_mutex_unlock(te_mutex *mutex) {
    ReleaseSRWLockExclusive(&mutex->lock);
}

struct te_cond {
    CONDITION_VARIABLE cond;
};

te_cond *te_cond_create(void) {
    te_cond *c = malloc(sizeof *c);
    if (c != NULL) {
        InitializeConditionVariable(&c->cond);
    }
    return c;
}

void te_cond_free(te_cond *cond) {
    free(cond);
}

void te_cond_wait(te_cond *cond, te_mutex *mutex) {
    SleepConditionVariableSRW(&cond->cond, &mutex->lock, INFINITE, 0);
}

void te_cond_broadcast(te_cond *cond) {
    WakeAllConditionVariable(&cond->cond);
}

struct te_thread {
    HANDLE handle;
    void (*fn)(void *arg);
    void *arg;
};

static unsigned __stdcall thread_main(void *thread) {
    te_thread *t = thread;
    t->fn(t->arg);
    return 0;
}

te_thread *te_thread_start(void (*fn)(void *arg), void *arg) {
    te_thread *t = malloc(sizeof *t);
    if (t == NULL) {
        return NULL;
    }
    t->fn = fn;
    t->arg = arg;
    /* _beginthreadex, not CreateThread, so that the C runtime is set up for the thread. */
    uintptr_t handle = _beginthreadex(NULL, 0, thread_main, t, 0, NULL);
    if (handle == 0) {
        free(t);
        return NULL;
    }
    t->handle = (HANDLE)handle;
    return t;
}

void te_thread_join(te_thread *thread) {
    WaitForSingleObject(thread->handle, INFINITE);
    CloseHandle(thread->handle);
    free(thread);
}

size_t te_cpu_count(void) {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return info.dwNumberOfProcessors > 0 ? (size_t)info.dwNumberOfProcessors : 1;
}
