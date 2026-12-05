/*
 * NEON versions of the hot kernels, for ARM64, where NEON is always present.
 *
 * Every dot product, whether alone or in a block of four outputs, is summed
 * the same way: two 4-wide FMA accumulators over alternate blocks of 4
 * values, a leftover block of 4 into the first, their horizontal sum, then
 * the remaining values one at a time with a scalar FMA.
 */
#include "kernels.h"

#if defined(TE_KERNELS_NEON)

#include <arm_neon.h>
#include <math.h>

static float dot_neon(const float *a, const float *b, size_t n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    if (i + 4 <= n) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        i += 4;
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; i++) {
        sum = fmaf(a[i], b[i], sum);
    }
    return sum;
}

/* Four dot products of one row x with rows w[0..3], each summed as dot_neon sums it. */
static void dot4_neon(const float *x, const float *const w[4], size_t n, float out[4]) {
    float32x4_t acc0[4], acc1[4];
    for (int j = 0; j < 4; j++) {
        acc0[j] = vdupq_n_f32(0.0f);
        acc1[j] = vdupq_n_f32(0.0f);
    }
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t x0 = vld1q_f32(x + i);
        const float32x4_t x1 = vld1q_f32(x + i + 4);
        for (int j = 0; j < 4; j++) {
            acc0[j] = vfmaq_f32(acc0[j], x0, vld1q_f32(w[j] + i));
            acc1[j] = vfmaq_f32(acc1[j], x1, vld1q_f32(w[j] + i + 4));
        }
    }
    if (i + 4 <= n) {
        const float32x4_t x0 = vld1q_f32(x + i);
        for (int j = 0; j < 4; j++) {
            acc0[j] = vfmaq_f32(acc0[j], x0, vld1q_f32(w[j] + i));
        }
        i += 4;
    }
    for (int j = 0; j < 4; j++) {
        float sum = vaddvq_f32(vaddq_f32(acc0[j], acc1[j]));
        for (size_t k = i; k < n; k++) {
            sum = fmaf(x[k], w[j][k], sum);
        }
        out[j] = sum;
    }
}

static void linear_columns_neon(float *y, const float *x, const float *w, const float *bias,
                                size_t rows, size_t in_dim, size_t out_dim, size_t o_begin,
                                size_t o_end) {
    for (size_t r = 0; r < rows; r++) {
        const float *x_row = x + r * in_dim;
        float *y_row = y + r * out_dim;
        size_t o = o_begin;
        for (; o + 4 <= o_end; o += 4) {
            const float *const w4[4] = {w + o * in_dim, w + (o + 1) * in_dim, w + (o + 2) * in_dim,
                                        w + (o + 3) * in_dim};
            float sums[4];
            dot4_neon(x_row, w4, in_dim, sums);
            for (int j = 0; j < 4; j++) {
                y_row[o + (size_t)j] = bias != NULL ? sums[j] + bias[o + (size_t)j] : sums[j];
            }
        }
        for (; o < o_end; o++) {
            float sum = dot_neon(x_row, w + o * in_dim, in_dim);
            y_row[o] = bias != NULL ? sum + bias[o] : sum;
        }
    }
}

static void axpy_neon(float *y, float a, const float *x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(y + i, vfmaq_n_f32(vld1q_f32(y + i), vld1q_f32(x + i), a));
    }
    for (; i < n; i++) {
        y[i] = fmaf(a, x[i], y[i]);
    }
}

const te_kernels te_kernels_neon = {"neon", dot_neon, linear_columns_neon, axpy_neon};

#else
/* ISO C does not allow an empty file. */
typedef int te_no_neon_kernels;
#endif
