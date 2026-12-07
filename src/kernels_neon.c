/*
 * NEON versions of the hot kernels, for ARM64, where NEON is always present.
 *
 * Every float dot product, whether alone or in a tile of the matrix
 * multiply, is summed the same way: one 4-wide FMA accumulator over the
 * blocks of 4 values in order, its horizontal sum, then the remaining values
 * one at a time with a scalar FMA. The matrix multiply computes tiles of two
 * rows by four outputs over blocks of outputs whose weights stay in cache.
 *
 * The int8 matrix multiply sums the byte products of each group exactly in
 * 32-bit lanes (vmull_s8 and vpadalq_s16), then scales the sums one
 * operation at a time in the order of te_dot_q8, so its results are bit for
 * bit those of the other kernel sets.
 */
#include "kernels.h"

#if defined(TE_KERNELS_NEON)

#include <arm_neon.h>
#include <math.h>

/* Finishes a dot product: the accumulator's sum, then the values after the last full block. */
static inline float finish(float32x4_t acc, const float *a, const float *b, size_t i, size_t n) {
    float sum = vaddvq_f32(acc);
    for (; i < n; i++) {
        sum = fmaf(a[i], b[i], sum);
    }
    return sum;
}

static float dot_neon(const float *a, const float *b, size_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    return finish(acc, a, b, i, n);
}

/* Dot products of rows x0 and x1 with four weight rows starting at w, `n` apart. */
static void tile_2x4(const float *x0, const float *x1, const float *w, size_t n, float out[2][4]) {
    float32x4_t a0[4], a1[4];
    for (int j = 0; j < 4; j++) {
        a0[j] = vdupq_n_f32(0.0f);
        a1[j] = vdupq_n_f32(0.0f);
    }
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x0v = vld1q_f32(x0 + i);
        const float32x4_t x1v = vld1q_f32(x1 + i);
        for (int j = 0; j < 4; j++) {
            const float32x4_t wv = vld1q_f32(w + (size_t)j * n + i);
            a0[j] = vfmaq_f32(a0[j], x0v, wv);
            a1[j] = vfmaq_f32(a1[j], x1v, wv);
        }
    }
    for (int j = 0; j < 4; j++) {
        out[0][j] = finish(a0[j], x0, w + (size_t)j * n, i, n);
        out[1][j] = finish(a1[j], x1, w + (size_t)j * n, i, n);
    }
}

/* Dot products of row x with eight weight rows starting at w. */
static void tile_1x8(const float *x, const float *w, size_t n, float out[8]) {
    float32x4_t acc[8];
    for (int j = 0; j < 8; j++) {
        acc[j] = vdupq_n_f32(0.0f);
    }
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t xv = vld1q_f32(x + i);
        for (int j = 0; j < 8; j++) {
            acc[j] = vfmaq_f32(acc[j], xv, vld1q_f32(w + (size_t)j * n + i));
        }
    }
    for (int j = 0; j < 8; j++) {
        out[j] = finish(acc[j], x, w + (size_t)j * n, i, n);
    }
}

static inline float add_bias(float sum, const float *bias, size_t o) {
    return bias != NULL ? sum + bias[o] : sum;
}

static void linear_block_neon(float *y, size_t y_stride, const float *x, const float *w,
                              const float *bias, size_t rows, size_t in_dim, size_t n_out) {
    size_t r = 0;
    for (; r + 2 <= rows; r += 2) {
        const float *x0 = x + r * in_dim;
        const float *x1 = x0 + in_dim;
        float *y0 = y + r * y_stride;
        float *y1 = y0 + y_stride;
        size_t o = 0;
        for (; o + 4 <= n_out; o += 4) {
            float sums[2][4];
            tile_2x4(x0, x1, w + o * in_dim, in_dim, sums);
            for (size_t j = 0; j < 4; j++) {
                y0[o + j] = add_bias(sums[0][j], bias, o + j);
                y1[o + j] = add_bias(sums[1][j], bias, o + j);
            }
        }
        for (; o < n_out; o++) {
            y0[o] = add_bias(dot_neon(x0, w + o * in_dim, in_dim), bias, o);
            y1[o] = add_bias(dot_neon(x1, w + o * in_dim, in_dim), bias, o);
        }
    }
    for (; r < rows; r++) {
        const float *x0 = x + r * in_dim;
        float *y0 = y + r * y_stride;
        size_t o = 0;
        for (; o + 8 <= n_out; o += 8) {
            float sums[8];
            tile_1x8(x0, w + o * in_dim, in_dim, sums);
            for (size_t j = 0; j < 8; j++) {
                y0[o + j] = add_bias(sums[j], bias, o + j);
            }
        }
        for (; o < n_out; o++) {
            y0[o] = add_bias(dot_neon(x0, w + o * in_dim, in_dim), bias, o);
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

/* Exact sum of the products of `n` int8 pairs, n a multiple of 16. */
static inline int32_t dot_s8(const int8_t *a, const int8_t *b, size_t n) {
    int32x4_t acc = vdupq_n_s32(0);
    for (size_t i = 0; i < n; i += 16) {
        const int8x16_t va = vld1q_s8(a + i);
        const int8x16_t vb = vld1q_s8(b + i);
        /* |a| <= 127 and |b| <= 128, so each product fits in 16 bits. */
        acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(va), vget_low_s8(vb)));
        acc = vpadalq_s16(acc, vmull_high_s8(va, vb));
    }
    return vaddvq_s32(acc);
}

static void linear_q8_block_neon(float *y, size_t y_stride, const int8_t *qx, const float *sx,
                                 const int8_t *w, const float *sw, const float *bias, size_t rows,
                                 size_t in_dim, size_t n_out, size_t group_size) {
    const size_t n_groups = in_dim / group_size;
    for (size_t r = 0; r < rows; r++) {
        const int8_t *x = qx + r * in_dim;
        const float *xs = sx + r * n_groups;
        for (size_t j = 0; j < n_out; j++) {
            const int8_t *wj = w + j * in_dim;
            const float *ws = sw + j * n_groups;
            float sum = 0.0f;
            if (group_size % 16 != 0) {
                sum = te_dot_q8(x, xs, wj, ws, in_dim, group_size);
            } else {
                for (size_t g = 0; g < n_groups; g++) {
                    const int32_t isum =
                        dot_s8(x + g * group_size, wj + g * group_size, group_size);
                    const float scale = xs[g] * ws[g];
                    const float term = (float)isum * scale;
                    sum = sum + term;
                }
            }
            y[r * y_stride + j] = bias != NULL ? sum + bias[j] : sum;
        }
    }
}

/* GELU and softmax use the scalar code, which compilers vectorize poorly on ARM64 too. */
const te_kernels te_kernels_neon = {"neon",  dot_neon,   linear_block_neon,   axpy_neon,
                                    te_gelu, te_softmax, linear_q8_block_neon};

#else
/* ISO C does not allow an empty file. */
typedef int te_no_neon_kernels;
#endif
