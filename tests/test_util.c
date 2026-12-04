#include "test_util.h"

#include <math.h>
#include <stdio.h>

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
