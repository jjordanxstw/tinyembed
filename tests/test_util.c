#include "test_util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int te_test_failures = 0;

void te_check(int ok, const char *expr, const char *file, int line) {
    if (!ok) {
        fprintf(stderr, "%s:%d: check failed: %s\n", file, line, expr);
        te_test_failures++;
    }
}

void te_check_int(long got, long want, const char *expr, const char *file, int line) {
    if (got != want) {
        fprintf(stderr, "%s:%d: check failed: %s is %ld, expected %ld\n", file, line, expr, got,
                want);
        te_test_failures++;
    }
}

void te_check_near(double got, double want, double tol, const char *expr, const char *file,
                   int line) {
    /* Written so that a NaN fails the check. */
    if (!(fabs(got - want) <= tol)) {
        fprintf(stderr, "%s:%d: check failed: %s is %.9g, expected %.9g (tolerance %g)\n", file,
                line, expr, got, want, tol);
        te_test_failures++;
    }
}

char *te_read_file(const char *path) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    char *data = NULL;
    size_t size = 0;
    char chunk[4096];
    size_t n;
    while ((n = fread(chunk, 1, sizeof chunk, file)) > 0) {
        char *grown = realloc(data, size + n + 1);
        if (grown == NULL) {
            free(data);
            fclose(file);
            return NULL;
        }
        data = grown;
        memcpy(data + size, chunk, n);
        size += n;
    }
    int failed = ferror(file);
    fclose(file);
    if (failed || data == NULL) {
        free(data);
        return NULL;
    }
    data[size] = '\0';
    return data;
}
