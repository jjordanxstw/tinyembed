/*
 * Checks the forward-pass kernels on small inputs whose results were worked
 * out by hand (or, for erf and exp, from tables to ten digits).
 */
#include <stddef.h>

#include "kernels.h"
#include "test_util.h"

#define TOL 1e-6

/* Checks that `got` and `want` (n values each) agree within `tol`. */
static void check_values(const float *got, const double *want, size_t n, double tol) {
    for (size_t i = 0; i < n; i++) {
        CHECK_NEAR(got[i], want[i], tol);
    }
}

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

static void test_dot(void) {
    const float a[] = {1.0f, 2.0f, 3.0f};
    const float b[] = {4.0f, -5.0f, 6.0f};
    CHECK_NEAR(te_dot(a, b, 3), 12.0, 0.0);
    CHECK_NEAR(te_dot(a, b, 1), 4.0, 0.0);
    CHECK_NEAR(te_dot(a, b, 0), 0.0, 0.0);
}

static void test_linear(void) {
    /* x is 2 x 3; w is 2 x 3 (two outputs, three inputs), as in nn.Linear(3, 2). */
    const float x[] = {1.0f, 2.0f, 3.0f, -1.0f, 0.0f, 2.0f};
    const float w[] = {1.0f, 0.0f, -1.0f, 0.5f, 0.5f, 0.5f};
    const float bias[] = {0.25f, -1.0f};
    float y[4];

    te_linear(y, x, w, bias, 2, 3, 2);
    const double with_bias[] = {-1.75, 2.0, -2.75, -0.5};
    check_values(y, with_bias, COUNT(with_bias), 0.0);

    te_linear(y, x, w, NULL, 2, 3, 2);
    const double without_bias[] = {-2.0, 3.0, -3.0, 0.5};
    check_values(y, without_bias, COUNT(without_bias), 0.0);

    /* Only outputs [1, 2): the others are left alone. */
    float part[4] = {9.0f, 9.0f, 9.0f, 9.0f};
    te_linear_columns(part, x, w, bias, 2, 3, 2, 1, 2);
    const double columns[] = {9.0, 2.0, 9.0, -0.5};
    check_values(part, columns, COUNT(columns), 0.0);

    /* More outputs than inputs: one row of 2 values times a 3 x 2 matrix. */
    const float x2[] = {1.0f, 2.0f};
    const float w2[] = {1.0f, 1.0f, 2.0f, 0.0f, 0.0f, -3.0f};
    float y2[3];
    te_linear(y2, x2, w2, NULL, 1, 2, 3);
    const double wide[] = {3.0, 2.0, -6.0};
    check_values(y2, wide, COUNT(wide), 0.0);
}

static void test_axpy_and_add(void) {
    float y[] = {1.0f, 2.0f, 3.0f};
    const float x[] = {1.0f, -1.0f, 0.5f};
    te_axpy(y, 2.0f, x, 3);
    const double axpy[] = {3.0, 0.0, 4.0};
    check_values(y, axpy, COUNT(axpy), 0.0);

    te_add(y, x, 2);
    const double added[] = {4.0, -1.0, 4.0};
    check_values(y, added, COUNT(added), 0.0);
}

static void test_layer_norm(void) {
    /*
     * Row 1 has mean 2.5 and variance 1.25, so it normalizes to +-1.3416407865
     * and +-0.4472135955 before gamma and beta. Row 2 is constant: only beta remains.
     */
    float x[] = {1.0f, 2.0f, 3.0f, 4.0f, 10.0f, 10.0f, 10.0f, 10.0f};
    const float gamma[] = {2.0f, 1.0f, 1.0f, 0.5f};
    const float beta[] = {0.0f, 1.0f, -1.0f, 0.0f};
    te_layer_norm(x, gamma, beta, 2, 4, 1e-12f);
    const double want[] = {-2.6832815730, 0.5527864045, -0.5527864045, 0.6708203932, /* row 1 */
                           0.0,           1.0,          -1.0,          0.0};
    check_values(x, want, COUNT(want), TOL);

    /* eps is added to the variance: (x - 1) / sqrt(1 + 1). */
    float y[] = {0.0f, 2.0f};
    const float ones[] = {1.0f, 1.0f};
    const float zeros[] = {0.0f, 0.0f};
    te_layer_norm(y, ones, zeros, 1, 2, 1.0f);
    const double with_eps[] = {-0.7071067812, 0.7071067812};
    check_values(y, with_eps, COUNT(with_eps), TOL);
}

static void test_gelu(void) {
    /* x * Phi(x), with Phi(1) = 0.8413447461, Phi(2) = 0.9772498681, Phi(-3) = 0.0013498980. */
    float x[] = {0.0f, 1.0f, -1.0f, 2.0f, -3.0f, 10.0f, -10.0f};
    te_gelu(x, COUNT(x));
    const double want[] = {0.0,  0.8413447461, -0.1586552539, 1.9544997361, -0.0040496941,
                           10.0, 0.0};
    check_values(x, want, COUNT(want), TOL);
}

static void test_softmax(void) {
    /* exp(-2), exp(-1) and 1, divided by their sum 1.5032147244. */
    float x[] = {1.0f, 2.0f, 3.0f};
    te_softmax(x, COUNT(x));
    const double want[] = {0.0900305732, 0.2447284711, 0.6652409558};
    check_values(x, want, COUNT(want), TOL);

    /* Large inputs do not overflow: only their difference matters. */
    float big[] = {1000.0f, 1001.0f};
    te_softmax(big, COUNT(big));
    const double big_want[] = {0.2689414214, 0.7310585786};
    check_values(big, big_want, COUNT(big_want), TOL);

    float equal[] = {-1000.0f, -1000.0f, -1000.0f};
    te_softmax(equal, COUNT(equal));
    const double equal_want[] = {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0};
    check_values(equal, equal_want, COUNT(equal_want), TOL);

    /* exp(-200) underflows to exactly 0 in single precision. */
    float far[] = {0.0f, -200.0f};
    te_softmax(far, COUNT(far));
    const double far_want[] = {1.0, 0.0};
    check_values(far, far_want, COUNT(far_want), 0.0);

    float one[] = {5.0f};
    te_softmax(one, 1);
    CHECK_NEAR(one[0], 1.0, 0.0);
}

static void test_l2_normalize(void) {
    float x[] = {3.0f, -4.0f};
    te_l2_normalize(x, COUNT(x));
    const double want[] = {0.6, -0.8};
    check_values(x, want, COUNT(want), TOL);

    float zero[] = {0.0f, 0.0f, 0.0f};
    te_l2_normalize(zero, COUNT(zero));
    const double zero_want[] = {0.0, 0.0, 0.0};
    check_values(zero, zero_want, COUNT(zero_want), 0.0);

    /* Norms below 1e-12 are replaced by 1e-12, as in torch.nn.functional.normalize. */
    float tiny[] = {1e-20f, 0.0f};
    te_l2_normalize(tiny, COUNT(tiny));
    CHECK_NEAR(tiny[0], 1e-8, 1e-14);
    CHECK_NEAR(tiny[1], 0.0, 0.0);
}

int main(void) {
    test_dot();
    test_linear();
    test_axpy_and_add();
    test_layer_norm();
    test_gelu();
    test_softmax();
    test_l2_normalize();
    return TEST_EXIT_CODE();
}
