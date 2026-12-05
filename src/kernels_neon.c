/*
 * NEON versions of the hot kernels, for ARM64, where NEON is always present.
 *
 * Every float dot product, whether alone or in a tile of the matrix
 * multiply, is summed the same way: one 4-wide FMA accumulator over the
 * blocks of 4 values in order, its horizontal sum, then the remaining values
 * one at a time with a scalar FMA. The matrix multiply computes tiles of two
 * rows by four outputs over blocks of outputs whose weights stay in cache.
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

static void linear_columns_neon(float *y, const float *x, const float *w, const float *bias,
                                size_t rows, size_t in_dim, size_t out_dim, size_t o_begin,
                                size_t o_end) {
    const size_t block = te_output_block(in_dim, sizeof(float));
    for (size_t ob = o_begin; ob < o_end; ob += block) {
        const size_t oe = o_end - ob > block ? ob + block : o_end;
        size_t r = 0;
        for (; r + 2 <= rows; r += 2) {
            const float *x0 = x + r * in_dim;
            const float *x1 = x0 + in_dim;
            float *y0 = y + r * out_dim;
            float *y1 = y0 + out_dim;
            size_t o = ob;
            for (; o + 4 <= oe; o += 4) {
                float sums[2][4];
                tile_2x4(x0, x1, w + o * in_dim, in_dim, sums);
                for (size_t j = 0; j < 4; j++) {
                    y0[o + j] = add_bias(sums[0][j], bias, o + j);
                    y1[o + j] = add_bias(sums[1][j], bias, o + j);
                }
            }
            for (; o < oe; o++) {
                y0[o] = add_bias(dot_neon(x0, w + o * in_dim, in_dim), bias, o);
                y1[o] = add_bias(dot_neon(x1, w + o * in_dim, in_dim), bias, o);
            }
        }
        for (; r < rows; r++) {
            const float *x0 = x + r * in_dim;
            float *y0 = y + r * out_dim;
            size_t o = ob;
            for (; o + 8 <= oe; o += 8) {
                float sums[8];
                tile_1x8(x0, w + o * in_dim, in_dim, sums);
                for (size_t j = 0; j < 8; j++) {
                    y0[o + j] = add_bias(sums[j], bias, o + j);
                }
            }
            for (; o < oe; o++) {
                y0[o] = add_bias(dot_neon(x0, w + o * in_dim, in_dim), bias, o);
            }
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

/*
 * Int8 dot products of one row x with `count` (1 to 4) weight rows. Each
 * output is summed the same way whatever `count` is: per group, two 4-wide
 * FMA accumulators over the group's blocks of 8, added and scaled into a
 * running 4-wide total with one more FMA; the horizontal sum comes last.
 */
static void dot_q8_neon(const float *x, const int8_t *const w[4], const float *const s[4],
                        int count, size_t group_size, size_t n_groups, float out[4]) {
    float32x4_t total[4];
    for (int j = 0; j < 4; j++) {
        total[j] = vdupq_n_f32(0.0f);
    }
    for (size_t g = 0; g < n_groups; g++) {
        float32x4_t lo[4], hi[4];
        for (int j = 0; j < 4; j++) {
            lo[j] = vdupq_n_f32(0.0f);
            hi[j] = vdupq_n_f32(0.0f);
        }
        for (size_t i = g * group_size; i < (g + 1) * group_size; i += 8) {
            const float32x4_t x0 = vld1q_f32(x + i);
            const float32x4_t x1 = vld1q_f32(x + i + 4);
            for (int j = 0; j < count; j++) {
                const int16x8_t q = vmovl_s8(vld1_s8(w[j] + i));
                lo[j] = vfmaq_f32(lo[j], x0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q))));
                hi[j] = vfmaq_f32(hi[j], x1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q))));
            }
        }
        for (int j = 0; j < count; j++) {
            total[j] = vfmaq_n_f32(total[j], vaddq_f32(lo[j], hi[j]), s[j][g]);
        }
    }
    for (int j = 0; j < count; j++) {
        out[j] = vaddvq_f32(total[j]);
    }
}

static void linear_q8_columns_neon(float *y, const float *x, const int8_t *w, const float *scales,
                                   size_t group_size, const float *bias, size_t rows, size_t in_dim,
                                   size_t out_dim, size_t o_begin, size_t o_end) {
    if (group_size % 8 != 0) {
        te_linear_q8_columns(y, x, w, scales, group_size, bias, rows, in_dim, out_dim, o_begin,
                             o_end);
        return;
    }
    const size_t n_groups = in_dim / group_size;
    const size_t block = te_output_block(in_dim, sizeof(int8_t));
    for (size_t ob = o_begin; ob < o_end; ob += block) {
        const size_t oe = o_end - ob > block ? ob + block : o_end;
        for (size_t r = 0; r < rows; r++) {
            const float *x_row = x + r * in_dim;
            float *y_row = y + r * out_dim;
            for (size_t o = ob; o < oe; o += 4) {
                const int count = oe - o >= 4 ? 4 : (int)(oe - o);
                const int8_t *w4[4];
                const float *s4[4];
                for (int j = 0; j < 4; j++) {
                    size_t row = o + (size_t)(j < count ? j : 0);
                    w4[j] = w + row * in_dim;
                    s4[j] = scales + row * n_groups;
                }
                float sums[4];
                dot_q8_neon(x_row, w4, s4, count, group_size, n_groups, sums);
                for (int j = 0; j < count; j++) {
                    y_row[o + (size_t)j] = add_bias(sums[j], bias, o + (size_t)j);
                }
            }
        }
    }
}

const te_kernels te_kernels_neon = {"neon", dot_neon, linear_columns_neon, axpy_neon,
                                    linear_q8_columns_neon};

#else
/* ISO C does not allow an empty file. */
typedef int te_no_neon_kernels;
#endif
