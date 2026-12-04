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

static inline void te_check_int(long got, long want, const char *expr, const char *file, int line) {
    if (got != want) {
        fprintf(stderr, "%s:%d: check failed: %s is %ld, expected %ld\n", file, line, expr, got,
                want);
        te_test_failures++;
    }
}

/* Records a failure, with file and line, when `cond` is false. */
#define CHECK(cond) te_check((cond) ? 1 : 0, #cond, __FILE__, __LINE__)

/* Records an unconditional failure with a message. */
#define FAIL(message) te_check(0, message, __FILE__, __LINE__)

/* Records a failure when the integer (or enum) `expr` differs from `want`, showing both. */
#define CHECK_EQ_INT(expr, want) te_check_int((long)(expr), (long)(want), #expr, __FILE__, __LINE__)

/* Process exit code for a test executable: 0 if every check passed. */
#define TEST_EXIT_CODE() (te_test_failures == 0 ? 0 : 1)

#endif /* TINYEMBED_TEST_UTIL_H */
