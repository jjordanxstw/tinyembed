/*
 * Checks the forward-pass kernels on small inputs whose results were worked
 * out by hand (or, for erf and exp, from tables to ten digits).
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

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

/* te_exp against exp in double precision, over the whole range it supports. */
static void test_exp(void) {
    double worst = 0.0;
    for (int i = -87 * 4096; i <= 88 * 4096; i++) {
        const float x = (float)i / 4096.0f;
        const double want = exp((double)x);
        const double error = fabs((double)te_exp(x) - want) / want;
        worst = error > worst ? error : worst;
    }
    printf("te_exp: largest relative error %.2e\n", worst);
    CHECK(worst < 3e-7);
    CHECK(te_exp(0.0f) == 1.0f);
    CHECK(te_exp(-100.0f) == 0.0f);
    CHECK(te_exp(-1000.0f) == 0.0f);
}

/*
 * GELU against x * erfc(-x / sqrt(2)) / 2 in double precision. For x > 0
 * and x < -4 the error is checked relative to |x|, a few units in its last
 * place. For -4 <= x < 0 it is checked relative to the result, which there
 * keeps most of its digits; further down the result is below 1e-4 |x| and
 * the rounding of the argument of exp limits its relative accuracy.
 */
static void test_gelu_accuracy(void) {
    double worst_of_x = 0.0;
    double worst_relative = 0.0;
    for (int i = -12 * 4096; i <= 12 * 4096; i++) {
        float x = (float)i / 4096.0f;
        const double want = (double)x * 0.5 * erfc(-(double)x / sqrt(2.0));
        float got = x;
        te_gelu(&got, 1);
        const double error = fabs((double)got - want);
        if (x < 0.0f && x >= -4.0f) {
            worst_relative =
                error / fabs(want) > worst_relative ? error / fabs(want) : worst_relative;
        } else if (x != 0.0f) {
            worst_of_x = error / fabs(x) > worst_of_x ? error / fabs(x) : worst_of_x;
        }
    }
    printf("te_gelu: largest error %.2e of |x|, %.2e relative for -4 <= x < 0\n", worst_of_x,
           worst_relative);
    CHECK(worst_of_x < 3e-7);
    CHECK(worst_relative < 2e-6);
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

/* ---- SIMD kernels ---------------------------------------------------------- */

static uint32_t rng_state = 88172645u;

/* xorshift32, scaled to [-1, 1). */
static float uniform(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (float)((double)rng_state / 2147483648.0 - 1.0);
}

#define MAX_N 70
#define MAX_OUT 11
#define ROWS 3

/*
 * Compares a SIMD kernel set with the scalar reference on every length up to
 * MAX_N, which covers full blocks and every leftover. Single-precision sums
 * in a different order agree to a few units in the last place of the sum of
 * absolute products.
 */
static void check_kernel_set(const te_kernels *k) {
    static float a[MAX_N], b[MAX_N];
    static float x[ROWS * MAX_N], w[MAX_OUT * MAX_N], bias[MAX_OUT];
    for (size_t n = 0; n <= MAX_N; n++) {
        double magnitude = 0.0;
        for (size_t i = 0; i < n; i++) {
            a[i] = uniform();
            b[i] = uniform();
            magnitude += fabs((double)a[i] * b[i]);
        }
        CHECK_NEAR(k->dot(a, b, n), te_dot(a, b, n), 1e-6 * (magnitude + 1.0));

        float y_scalar[MAX_N], y_simd[MAX_N];
        for (size_t i = 0; i < n; i++) {
            y_scalar[i] = y_simd[i] = uniform();
        }
        te_axpy(y_scalar, 0.75f, a, n);
        k->axpy(y_simd, 0.75f, a, n);
        for (size_t i = 0; i < n; i++) {
            CHECK_NEAR(y_simd[i], y_scalar[i], 1e-6);
        }
    }

    /* GELU and softmax: bit for bit the scalar results, for every length and leftover. */
    static const float edges[] = {0.0f,   -0.0f,  1e-30f, -1e-30f, 3.5f,        -3.5f,     12.0f,
                                  -12.0f, 30.0f,  -30.0f, 100.0f,  -100.0f,     1e30f,     -1e30f,
                                  88.0f,  -87.0f, 88.5f,  -87.5f,  88.3762589f, -87.33654f};
    for (size_t n = 1; n <= MAX_N; n++) {
        float g_scalar[MAX_N], g_simd[MAX_N], s_scalar[MAX_N], s_simd[MAX_N];
        for (size_t i = 0; i < n; i++) {
            const size_t edge = (n * 7 + i) % (2 * COUNT(edges));
            g_scalar[i] = g_simd[i] = edge < COUNT(edges) ? edges[edge] : 12.0f * uniform();
            /* Scores spread far enough apart that some exponentials underflow. */
            s_scalar[i] = s_simd[i] = (n % 3 == 0 ? 120.0f : 8.0f) * uniform();
        }
        te_gelu(g_scalar, n);
        k->gelu(g_simd, n);
        CHECK(memcmp(g_scalar, g_simd, n * sizeof g_simd[0]) == 0);
        te_softmax(s_scalar, n);
        k->softmax(s_simd, n);
        CHECK(memcmp(s_scalar, s_simd, n * sizeof s_simd[0]) == 0);
    }

    /* te_linear_with: each output equals k->dot exactly, however the outputs are split. */
    const size_t in_dims[] = {1, 7, 8, 16, 24, 37, MAX_N};
    for (size_t t = 0; t < sizeof in_dims / sizeof in_dims[0]; t++) {
        const size_t in = in_dims[t];
        for (size_t i = 0; i < ROWS * in; i++) {
            x[i] = uniform();
        }
        for (size_t i = 0; i < MAX_OUT * in; i++) {
            w[i] = uniform();
        }
        for (size_t o = 0; o < MAX_OUT; o++) {
            bias[o] = uniform();
        }
        float whole[ROWS * MAX_OUT], parts[ROWS * MAX_OUT], scalar[ROWS * MAX_OUT];
        te_linear_with(k, whole, x, w, bias, ROWS, in, MAX_OUT, 0, MAX_OUT);
        te_linear_with(k, parts, x, w, bias, ROWS, in, MAX_OUT, 0, 3);
        te_linear_with(k, parts, x, w, bias, ROWS, in, MAX_OUT, 3, 9);
        te_linear_with(k, parts, x, w, bias, ROWS, in, MAX_OUT, 9, MAX_OUT);
        te_linear(scalar, x, w, bias, ROWS, in, MAX_OUT);
        CHECK(memcmp(whole, parts, sizeof whole) == 0);
        for (size_t r = 0; r < ROWS; r++) {
            for (size_t o = 0; o < MAX_OUT; o++) {
                float want = k->dot(x + r * in, w + o * in, in) + bias[o];
                CHECK(whole[r * MAX_OUT + o] == want);
                CHECK_NEAR(whole[r * MAX_OUT + o], scalar[r * MAX_OUT + o], 1e-5);
            }
        }
    }
}

/* te_quantize_q8: scales, rounding of halves away from zero, zero groups. */
static void test_quantize_q8(void) {
    const float x[] = {1.0f, -2.0f, 0.5f, 2.0f, 127.0f, 2.5f, -2.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int8_t q[12];
    float scales[3];
    te_quantize_q8(q, scales, x, 1, 12, 4);
    /* Group 0: max 2, so x * 63.5. */
    CHECK(scales[0] == 2.0f / 127.0f);
    CHECK(q[0] == 64 && q[1] == -127 && q[2] == 32 && q[3] == 127);
    /* Group 1: max 127, so halves round away from zero. */
    CHECK(scales[1] == 1.0f);
    CHECK(q[4] == 127 && q[5] == 3 && q[6] == -3 && q[7] == 0);
    /* Group 2: zeros. */
    CHECK(scales[2] == 0.0f);
    CHECK(q[8] == 0 && q[11] == 0);

    /* Random rows: every value is within half a step of q * scale. */
    enum { N = 256, GROUP = 64 };
    static float row[2 * N];
    static int8_t qr[2 * N];
    float sr[2 * N / GROUP];
    for (size_t i = 0; i < 2 * N; i++) {
        row[i] = 3.0f * uniform();
    }
    te_quantize_q8(qr, sr, row, 2, N, GROUP);
    for (size_t i = 0; i < 2 * N; i++) {
        const float scale = sr[i / GROUP];
        CHECK(qr[i] >= -127 && qr[i] <= 127);
        CHECK_NEAR(row[i], (float)qr[i] * scale, 0.5 * scale * (1.0 + 1e-5));
    }
}

/* Random int8 weights in [-128, 127], including -128, and positive scales. */
static void fill_q8(int8_t *w, float *scales, size_t n, size_t n_scales) {
    for (size_t i = 0; i < n; i++) {
        w[i] = (int8_t)(i % 37 == 0 ? -128 : (int)(uniform() * 127.5f));
    }
    for (size_t i = 0; i < n_scales; i++) {
        scales[i] = 0.01f * (uniform() + 1.5f);
    }
}

/*
 * Int8 matrix multiply: splits do not change outputs, every kernel set gives
 * the scalar results bit for bit, and they match a double-precision sum.
 */
static void check_q8(const te_kernels *k) {
    enum { IN = 192, OUT = 7 };
    static float x[ROWS * IN], sx[ROWS * IN], sw[OUT * IN], bias[OUT];
    static int8_t qx[ROWS * IN], w[OUT * IN];
    for (size_t i = 0; i < ROWS * IN; i++) {
        x[i] = uniform();
    }
    for (size_t o = 0; o < OUT; o++) {
        bias[o] = uniform();
    }
    const size_t group_sizes[] = {16, 32, 48, 64, 192};
    for (size_t gi = 0; gi < sizeof group_sizes / sizeof group_sizes[0]; gi++) {
        const size_t group = group_sizes[gi], n_groups = IN / group;
        te_quantize_q8(qx, sx, x, ROWS, IN, group);
        fill_q8(w, sw, OUT * IN, OUT * n_groups);
        float whole[ROWS * OUT], parts[ROWS * OUT], scalar[ROWS * OUT];
        te_linear_q8_with(k, whole, qx, sx, w, sw, group, bias, ROWS, IN, OUT, 0, OUT);
        te_linear_q8_with(k, parts, qx, sx, w, sw, group, bias, ROWS, IN, OUT, 0, 2);
        te_linear_q8_with(k, parts, qx, sx, w, sw, group, bias, ROWS, IN, OUT, 2, 3);
        te_linear_q8_with(k, parts, qx, sx, w, sw, group, bias, ROWS, IN, OUT, 3, OUT);
        te_linear_q8_with(&te_kernels_scalar, scalar, qx, sx, w, sw, group, bias, ROWS, IN, OUT, 0,
                          OUT);
        CHECK(memcmp(whole, parts, sizeof whole) == 0);
        CHECK(memcmp(whole, scalar, sizeof whole) == 0);
        for (size_t r = 0; r < ROWS; r++) {
            for (size_t o = 0; o < OUT; o++) {
                double want = bias[o];
                for (size_t g = 0; g < n_groups; g++) {
                    long isum = 0;
                    for (size_t i = g * group; i < (g + 1) * group; i++) {
                        isum += (long)qx[r * IN + i] * w[o * IN + i];
                    }
                    want += (double)isum * sx[r * n_groups + g] * sw[o * n_groups + g];
                }
                CHECK_NEAR(whole[r * OUT + o], want, 1e-5 * (1.0 + fabs(want)));
            }
        }
    }

    /* By hand, groups of 2: (1*2 + 2*-3) * (0.5*1) + (-1*4 + 3*10) * (0.25*2) + 1 = 12. */
    const int8_t qx2[] = {1, 2, -1, 3};
    const float sx2[] = {0.5f, 0.25f};
    const int8_t w2[] = {2, -3, 4, 10};
    const float sw2[] = {1.0f, 2.0f};
    const float b2[] = {1.0f};
    float y2 = 0.0f;
    te_linear_q8_with(k, &y2, qx2, sx2, w2, sw2, 2, b2, 1, 4, 1, 0, 1);
    CHECK(y2 == 12.0f);
}

/*
 * A row long enough that te_output_block gives the minimum block of 4
 * outputs, so the matrix multiply crosses block boundaries inside and between
 * the ranges it is given, and each output must still equal the dot product.
 */
static void check_blocks(const te_kernels *k) {
    enum { IN = 40000, OUT = 11 };
    static float x[2 * IN], w[OUT * IN], y[2 * OUT], parts[2 * OUT];
    CHECK(te_output_block(IN, sizeof(float)) == 4);
    for (size_t i = 0; i < 2 * IN; i++) {
        x[i] = uniform();
    }
    for (size_t i = 0; i < OUT * IN; i++) {
        w[i] = uniform();
    }
    te_linear_with(k, y, x, w, NULL, 2, IN, OUT, 0, OUT);
    te_linear_with(k, parts, x, w, NULL, 2, IN, OUT, 0, 5);
    te_linear_with(k, parts, x, w, NULL, 2, IN, OUT, 5, OUT);
    CHECK(memcmp(y, parts, sizeof y) == 0);
    for (size_t r = 0; r < 2; r++) {
        for (size_t o = 0; o < OUT; o++) {
            CHECK(y[r * OUT + o] == k->dot(x + r * IN, w + o * IN, IN));
        }
    }
}

/*
 * Int8 rows long enough that a block holds only 28 outputs: the multiply
 * crosses block boundaries inside the ranges it is given, ends on a partial
 * tile, and still gives the scalar results.
 */
static void check_q8_blocks(const te_kernels *k) {
    enum { IN = 4096, OUT = 75, GROUP = 64 };
    static float x[2 * IN], sx[2 * IN / GROUP], sw[OUT * IN / GROUP];
    static int8_t qx[2 * IN], w[OUT * IN];
    static float y[2 * OUT], parts[2 * OUT], scalar[2 * OUT];
    CHECK(te_output_block(IN, sizeof(int8_t)) == 28);
    for (size_t i = 0; i < 2 * IN; i++) {
        x[i] = uniform();
    }
    te_quantize_q8(qx, sx, x, 2, IN, GROUP);
    fill_q8(w, sw, OUT * IN, OUT * (IN / GROUP));
    te_linear_q8_with(k, y, qx, sx, w, sw, GROUP, NULL, 2, IN, OUT, 0, OUT);
    te_linear_q8_with(k, parts, qx, sx, w, sw, GROUP, NULL, 2, IN, OUT, 0, 37);
    te_linear_q8_with(k, parts, qx, sx, w, sw, GROUP, NULL, 2, IN, OUT, 37, OUT);
    te_linear_q8_with(&te_kernels_scalar, scalar, qx, sx, w, sw, GROUP, NULL, 2, IN, OUT, 0, OUT);
    CHECK(memcmp(y, parts, sizeof y) == 0);
    CHECK(memcmp(y, scalar, sizeof y) == 0);
}

static void test_simd(void) {
    int tested = 0;
#if defined(TE_KERNELS_AVX2)
    if (te_cpu_has_avx2()) {
        check_kernel_set(&te_kernels_avx2);
        tested = 1;
    }
#endif
#if defined(TE_KERNELS_NEON)
    check_kernel_set(&te_kernels_neon);
    tested = 1;
#endif
    check_kernel_set(&te_kernels_scalar);
    check_q8(&te_kernels_scalar);
    check_blocks(&te_kernels_scalar);
    check_blocks(te_kernels_select());
    check_q8_blocks(&te_kernels_scalar);
    check_q8_blocks(te_kernels_select());
#if defined(TE_KERNELS_AVX2)
    if (te_cpu_has_avx2()) {
        check_q8(&te_kernels_avx2);
        check_q8_blocks(&te_kernels_avx2);
    }
#endif
#if defined(TE_KERNELS_AVXVNNI)
    if (te_cpu_has_avxvnni()) {
        check_kernel_set(&te_kernels_avxvnni);
        check_q8(&te_kernels_avxvnni);
        check_q8_blocks(&te_kernels_avxvnni);
    }
#endif
#if defined(TE_KERNELS_NEON)
    check_q8(&te_kernels_neon);
    check_q8_blocks(&te_kernels_neon);
#endif
    printf("SIMD kernels %s; selected: %s\n", tested ? "tested" : "not available",
           te_kernels_select()->name);
}

int main(int argc, char **argv) {
    /* With --expect-scalar (and TINYEMBED_SIMD=0), only the selection is checked. */
    if (argc == 2 && strcmp(argv[1], "--expect-scalar") == 0) {
        CHECK(strcmp(te_kernels_select()->name, "scalar") == 0);
        return TEST_EXIT_CODE();
    }
    test_simd();
    test_quantize_q8();
    test_dot();
    test_linear();
    test_axpy_and_add();
    test_layer_norm();
    test_gelu();
    test_exp();
    test_gelu_accuracy();
    test_softmax();
    test_l2_normalize();
    return TEST_EXIT_CODE();
}
