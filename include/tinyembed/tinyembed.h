/*
 * tinyembed: dependency-free text embedding inference in C.
 *
 * The API is in early development and may change before version 1.0. See
 * docs/architecture.md for the design.
 */
#ifndef TINYEMBED_TINYEMBED_H
#define TINYEMBED_TINYEMBED_H

#include "tinyembed/export.h"
#include "tinyembed/version.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Result of every fallible function. TE_OK is zero, so `if (status)` tests
 * for an error. The numeric values are part of the API and never change.
 */
typedef enum te_status {
    TE_OK = 0,
    /* A required pointer was NULL or an argument was outside its range. */
    TE_ERR_INVALID_ARGUMENT = 1,
    /* A memory allocation failed. */
    TE_ERR_OUT_OF_MEMORY = 2,
    /* The file could not be opened, read or memory-mapped. */
    TE_ERR_IO = 3,
    /* The data does not start with the expected magic bytes. */
    TE_ERR_BAD_MAGIC = 4,
    /* The file format version is not supported by this library. */
    TE_ERR_UNSUPPORTED_VERSION = 5,
    /* The data is shorter than its header says it should be. */
    TE_ERR_TRUNCATED = 6,
    /* A header field is invalid. */
    TE_ERR_BAD_HEADER = 7,
    /* An offset or size points outside the data. */
    TE_ERR_OUT_OF_BOUNDS = 8,
    /* An offset does not have the required alignment. */
    TE_ERR_MISALIGNED = 9,
    /* Two regions of the data overlap. */
    TE_ERR_OVERLAP = 10,
    /* A tensor table entry is malformed. */
    TE_ERR_BAD_TENSOR = 11,
    /* The model's settings, tensors or vocabulary are inconsistent. */
    TE_ERR_BAD_MODEL = 12,
    /* The data is well formed but uses a feature this build does not support. */
    TE_ERR_UNSUPPORTED = 13,
    /* A lookup found nothing. */
    TE_ERR_NOT_FOUND = 14
} te_status;

/* Returns the library version as "MAJOR.MINOR.PATCH". The string is static. */
TINYEMBED_EXPORT const char *te_version(void);

/*
 * Returns a short, static, human-readable description of `status`, such as
 * "file is truncated". Unknown values return "unknown status".
 */
TINYEMBED_EXPORT const char *te_status_string(te_status status);

#ifdef __cplusplus
}
#endif

#endif /* TINYEMBED_TINYEMBED_H */
