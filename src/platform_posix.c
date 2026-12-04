/* POSIX implementation of the portability layer. */
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64

#include <fcntl.h>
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
