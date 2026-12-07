/*
 * The int8 matrix multiply for x86-64: helpers shared by the AVX2 and the
 * AVX-VNNI kernel sets and, when the including file defines
 * Q8_ACC(acc, absw, x, w), a matrix multiply built on it. Q8_ACC adds to the
 * eight int32 lanes of `acc` the products x[i] * w[i] of 32 int8 pairs,
 * given absw = |w| (as unsigned bytes) and x in [-127, 127]: it multiplies
 * |w| by x with the sign of w, so a weight of -128 works too, and the
 * integer sums are exact.
 *
 * Tiles of two rows by four outputs: the weights of four outputs stay in
 * the first-level cache while every row passes through them. For each group
 * of values the four integer sums of a row are reduced together, converted
 * to floats and scaled four outputs at a time, with one operation per step
 * in the order of te_dot_q8, so every output is bit for bit the scalar one.
 * Leftover outputs go through te_dot_q8.
 */
#ifndef TINYEMBED_KERNELS_Q8_X86_H
#define TINYEMBED_KERNELS_Q8_X86_H

#include <immintrin.h>

#include "kernels.h"

/* Most groups per row the tiles handle; wider rows use te_dot_q8. */
#define Q8_MAX_GROUPS 64

/* The four lanes' totals of four vectors of int32 sums: {sum(a), sum(b), sum(c), sum(d)}. */
static inline __m128i q8_sum4(__m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256i ab = _mm256_hadd_epi32(a, b);
    const __m256i cd = _mm256_hadd_epi32(c, d);
    const __m256i abcd = _mm256_hadd_epi32(ab, cd);
    return _mm_add_epi32(_mm256_castsi256_si128(abcd), _mm256_extracti128_si256(abcd, 1));
}

/* acc[j] = acc[j] + (float)isum[j] * (sx * sw[j]), one operation at a time. */
static inline __m128 q8_scale_add(__m128 acc, __m128i isum, float sx, __m128 sw) {
    const __m128 scale = _mm_mul_ps(_mm_set1_ps(sx), sw);
    const __m128 term = _mm_mul_ps(_mm_cvtepi32_ps(isum), scale);
    return _mm_add_ps(acc, term);
}

static inline void q8_store(float *y, __m128 acc, const float *bias) {
    _mm_storeu_ps(y, bias != NULL ? _mm_add_ps(acc, _mm_loadu_ps(bias)) : acc);
}

/* The scales of four weight rows, `n_groups` apart, by group: sw4[g][j] = s[j * n_groups + g]. */
static inline void q8_scales4(__m128 *sw4, const float *s, size_t n_groups) {
    for (size_t g = 0; g < n_groups; g++) {
        sw4[g] = _mm_set_ps(s[3 * n_groups + g], s[2 * n_groups + g], s[n_groups + g], s[g]);
    }
}

/* The outputs a tiled matrix multiply leaves over, through te_dot_q8. */
static inline void q8_leftover(float *y, size_t y_stride, const int8_t *qx, const float *sx,
                               const int8_t *w, const float *sw, const float *bias, size_t rows,
                               size_t in_dim, size_t j, size_t n_out, size_t group_size) {
    const size_t n_groups = in_dim / group_size;
    for (; j < n_out; j++) {
        for (size_t r = 0; r < rows; r++) {
            const float sum = te_dot_q8(qx + r * in_dim, sx + r * n_groups, w + j * in_dim,
                                        sw + j * n_groups, in_dim, group_size);
            y[r * y_stride + j] = bias != NULL ? sum + bias[j] : sum;
        }
    }
}

#if defined(Q8_ACC)

/*
 * Outputs j..j+3 for rows x0 and, if x1 is not NULL, x1. `w` points at the
 * four weight rows, `sw4` holds their scales per group.
 */
static inline void q8_tile(float *y0, float *y1, const int8_t *x0, const int8_t *x1,
                           const float *sx0, const float *sx1, const int8_t *w, const __m128 *sw4,
                           const float *bias, size_t in_dim, size_t group_size) {
    const size_t n_groups = in_dim / group_size;
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    for (size_t g = 0; g < n_groups; g++) {
        __m256i s0[4], s1[4];
        for (size_t j = 0; j < 4; j++) {
            s0[j] = _mm256_setzero_si256();
            s1[j] = _mm256_setzero_si256();
        }
        for (size_t i = g * group_size; i < (g + 1) * group_size; i += 32) {
            const __m256i xv0 = _mm256_loadu_si256((const __m256i *)(x0 + i));
            const __m256i xv1 = x1 != NULL ? _mm256_loadu_si256((const __m256i *)(x1 + i)) : xv0;
            for (size_t j = 0; j < 4; j++) {
                const __m256i wv = _mm256_loadu_si256((const __m256i *)(w + j * in_dim + i));
                const __m256i absw = _mm256_abs_epi8(wv);
                Q8_ACC(s0[j], absw, xv0, wv);
                if (x1 != NULL) {
                    Q8_ACC(s1[j], absw, xv1, wv);
                }
            }
        }
        acc0 = q8_scale_add(acc0, q8_sum4(s0[0], s0[1], s0[2], s0[3]), sx0[g], sw4[g]);
        if (x1 != NULL) {
            acc1 = q8_scale_add(acc1, q8_sum4(s1[0], s1[1], s1[2], s1[3]), sx1[g], sw4[g]);
        }
    }
    q8_store(y0, acc0, bias);
    if (x1 != NULL) {
        q8_store(y1, acc1, bias);
    }
}

static void q8_linear_block(float *y, size_t y_stride, const int8_t *qx, const float *sx,
                            const int8_t *w, const float *sw, const float *bias, size_t rows,
                            size_t in_dim, size_t n_out, size_t group_size) {
    const size_t n_groups = in_dim / group_size;
    size_t j = 0;
    if (group_size % 32 == 0 && n_groups <= Q8_MAX_GROUPS) {
        __m128 sw4[Q8_MAX_GROUPS];
        for (; j + 4 <= n_out; j += 4) {
            q8_scales4(sw4, sw + j * n_groups, n_groups);
            const float *b = bias != NULL ? bias + j : NULL;
            size_t r = 0;
            for (; r + 2 <= rows; r += 2) {
                q8_tile(y + r * y_stride + j, y + (r + 1) * y_stride + j, qx + r * in_dim,
                        qx + (r + 1) * in_dim, sx + r * n_groups, sx + (r + 1) * n_groups,
                        w + j * in_dim, sw4, b, in_dim, group_size);
            }
            if (r < rows) {
                q8_tile(y + r * y_stride + j, NULL, qx + r * in_dim, NULL, sx + r * n_groups, NULL,
                        w + j * in_dim, sw4, b, in_dim, group_size);
            }
        }
    }
    q8_leftover(y, y_stride, qx, sx, w, sw, bias, rows, in_dim, j, n_out, group_size);
}

#endif /* Q8_ACC */

#endif /* TINYEMBED_KERNELS_Q8_X86_H */
