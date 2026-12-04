/*
 * Minimal assertion helpers, so the test suite needs no third-party framework.
 */
#ifndef TINYEMBED_TEST_UTIL_H
#define TINYEMBED_TEST_UTIL_H

/* Number of failed checks so far. */
extern int te_test_failures;

/* Records a failure of `expr` at `file`:`line` unless `ok` is non-zero. */
void te_check(int ok, const char *expr, const char *file, int line);

/* Records a failure unless `got` equals `want`, printing both values. */
void te_check_int(long got, long want, const char *expr, const char *file, int line);

/* Records a failure unless |got - want| <= tol, printing both values. */
void te_check_near(double got, double want, double tol, const char *expr, const char *file,
                   int line);

/*
 * Reads a whole file into a new NUL-terminated buffer, to release with free.
 * Returns NULL if the file cannot be read or is empty.
 */
char *te_read_file(const char *path);

/* Records a failure, with file and line, when `cond` is false. */
#define CHECK(cond) te_check((cond) ? 1 : 0, #cond, __FILE__, __LINE__)

/* Records a failure when the integer (or enum) `expr` differs from `want`, showing both. */
#define CHECK_EQ_INT(expr, want) te_check_int((long)(expr), (long)(want), #expr, __FILE__, __LINE__)

/* Records a failure when the number `expr` is not within `tol` of `want`, showing both. */
#define CHECK_NEAR(expr, want, tol)                                                                \
    te_check_near((double)(expr), (double)(want), (double)(tol), #expr, __FILE__, __LINE__)

/* Records an unconditional failure with a message. */
#define FAIL(message) te_check(0, message, __FILE__, __LINE__)

/* Process exit code for a test executable: 0 if every check passed. */
#define TEST_EXIT_CODE() (te_test_failures == 0 ? 0 : 1)

#endif /* TINYEMBED_TEST_UTIL_H */
