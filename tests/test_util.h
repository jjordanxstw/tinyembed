/*
 * Minimal assertion helpers, so the test suite needs no third-party framework.
 */
#ifndef TINYEMBED_TEST_UTIL_H
#define TINYEMBED_TEST_UTIL_H

#include <stdio.h>

static int te_test_failures = 0;

static void te_check(int ok, const char *expr, const char *file, int line) {
    if (!ok) {
        fprintf(stderr, "%s:%d: check failed: %s\n", file, line, expr);
        te_test_failures++;
    }
}

/* Records a failure, with file and line, when `cond` is false. */
#define CHECK(cond) te_check((cond) ? 1 : 0, #cond, __FILE__, __LINE__)

/* Process exit code for a test executable: 0 if every check passed. */
#define TEST_EXIT_CODE() (te_test_failures == 0 ? 0 : 1)

#endif /* TINYEMBED_TEST_UTIL_H */
