/*
 * tinyembed: dependency-free text embedding inference in C.
 *
 * The API is in early development. Only version information is available
 * today; see docs/architecture.md for the planned interface.
 */
#ifndef TINYEMBED_TINYEMBED_H
#define TINYEMBED_TINYEMBED_H

#include "tinyembed/export.h"
#include "tinyembed/version.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Returns the library version as "MAJOR.MINOR.PATCH". The string is static. */
TINYEMBED_EXPORT const char *te_version(void);

#ifdef __cplusplus
}
#endif

#endif /* TINYEMBED_TINYEMBED_H */
