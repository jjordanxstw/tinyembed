/*
 * AVX2 and FMA versions of the hot kernels, for x86-64. This file is compiled
 * with AVX2 enabled (-mavx2 -mfma, or /arch:AVX2), and its functions are only
 * called after te_cpu_has_avx2() has confirmed that the CPU supports them.
 *
 * Every float dot product, whether alone or in a tile of the matrix
 * multiply, is summed the same way: one 8-wide FMA accumulator over the
 * blocks of 8 values in order, its horizontal sum, then the remaining values
 * one at a time with a scalar FMA. The matrix multiply computes tiles of two
 * rows by four outputs, eight independent accumulators that keep both FMA
 * units busy, over blocks of outputs whose weights stay in cache while every
 * row passes through them.
 */
#include "kernels.h"

#if defined(TE_KERNELS_AVX2)

#include <immintrin.h>

static inline float hsum(__m256 v) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    __m128 odd = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, odd);
    sum = _mm_add_ss(sum, _mm_movehl_ps(odd, sum));
    return _mm_cvtss_f32(sum);
}

static inline float fma_scalar(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

/* Finishes a dot product: the accumulator's sum, then the values after the last full block. */
static inline float finish(__m256 acc, const float *a, const float *b, size_t i, size_t n) {
    float sum = hsum(acc);
    for (; i < n; i++) {
        sum = fma_scalar(a[i], b[i], sum);
    }
    return sum;
}

static float dot_avx2(const float *a, const float *b, size_t n) {
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    return finish(acc, a, b, i, n);
}

/* Dot products of rows x0 and x1 with weight rows w[0..3]: out[r][j] = x_r . w_j. */
static void tile_2x4(const float *x0, const float *x1, const float *w0, const float *w1,
                     const float *w2, const float *w3, size_t n, float out[2][4]) {
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
    __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
    __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x0v = _mm256_loadu_ps(x0 + i);
        const __m256 x1v = _mm256_loadu_ps(x1 + i);
        __m256 wv = _mm256_loadu_ps(w0 + i);
        a00 = _mm256_fmadd_ps(x0v, wv, a00);
        a10 = _mm256_fmadd_ps(x1v, wv, a10);
        wv = _mm256_loadu_ps(w1 + i);
        a01 = _mm256_fmadd_ps(x0v, wv, a01);
        a11 = _mm256_fmadd_ps(x1v, wv, a11);
        wv = _mm256_loadu_ps(w2 + i);
        a02 = _mm256_fmadd_ps(x0v, wv, a02);
        a12 = _mm256_fmadd_ps(x1v, wv, a12);
        wv = _mm256_loadu_ps(w3 + i);
        a03 = _mm256_fmadd_ps(x0v, wv, a03);
        a13 = _mm256_fmadd_ps(x1v, wv, a13);
    }
    out[0][0] = finish(a00, x0, w0, i, n);
    out[0][1] = finish(a01, x0, w1, i, n);
    out[0][2] = finish(a02, x0, w2, i, n);
    out[0][3] = finish(a03, x0, w3, i, n);
    out[1][0] = finish(a10, x1, w0, i, n);
    out[1][1] = finish(a11, x1, w1, i, n);
    out[1][2] = finish(a12, x1, w2, i, n);
    out[1][3] = finish(a13, x1, w3, i, n);
}

/* Dot products of row x with eight weight rows starting at w: one row alone still fills the FMAs.
 */
static void tile_1x8(const float *x, const float *w, size_t n, float out[8]) {
    __m256 acc[8];
    for (int j = 0; j < 8; j++) {
        acc[j] = _mm256_setzero_ps();
    }
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 xv = _mm256_loadu_ps(x + i);
        for (int j = 0; j < 8; j++) {
            acc[j] = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w + (size_t)j * n + i), acc[j]);
        }
    }
    for (int j = 0; j < 8; j++) {
        out[j] = finish(acc[j], x, w + (size_t)j * n, i, n);
    }
}

static inline float add_bias(float sum, const float *bias, size_t o) {
    return bias != NULL ? sum + bias[o] : sum;
}

static void linear_columns_avx2(float *y, const float *x, const float *w, const float *bias,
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
                const float *w0 = w + o * in_dim;
                float sums[2][4];
                tile_2x4(x0, x1, w0, w0 + in_dim, w0 + 2 * in_dim, w0 + 3 * in_dim, in_dim, sums);
                for (size_t j = 0; j < 4; j++) {
                    y0[o + j] = add_bias(sums[0][j], bias, o + j);
                    y1[o + j] = add_bias(sums[1][j], bias, o + j);
                }
            }
            for (; o < oe; o++) {
                y0[o] = add_bias(dot_avx2(x0, w + o * in_dim, in_dim), bias, o);
                y1[o] = add_bias(dot_avx2(x1, w + o * in_dim, in_dim), bias, o);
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
                y0[o] = add_bias(dot_avx2(x0, w + o * in_dim, in_dim), bias, o);
            }
        }
    }
}

static void axpy_avx2(float *y, float a, const float *x, size_t n) {
    const __m256 av = _mm256_set1_ps(a);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i,
                         _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; i++) {
        y[i] = fma_scalar(a, x[i], y[i]);
    }
}

/* Converts 8 int8 values to floats. */
static inline __m256 load_q8(const int8_t *p) {
    return _mm256_cvtepi32_ps(
        _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(const void *)p)));
}

/*
 * Int8 dot products of one row x with `count` (1 to 4) weight rows. Each
 * output is summed the same way whatever `count` is: per group, one 8-wide
 * FMA accumulator over the group's blocks of 8, scaled into a running 8-wide
 * total with one more FMA; the horizontal sum of the total comes last.
 */
static void dot_q8_avx2(const float *x, const int8_t *const w[4], const float *const s[4],
                        int count, size_t group_size, size_t n_groups, float out[4]) {
    __m256 total[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                       _mm256_setzero_ps()};
    for (size_t g = 0; g < n_groups; g++) {
        __m256 part[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(),
                          _mm256_setzero_ps()};
        for (size_t i = g * group_size; i < (g + 1) * group_size; i += 8) {
            const __m256 xv = _mm256_loadu_ps(x + i);
            for (int j = 0; j < count; j++) {
                part[j] = _mm256_fmadd_ps(xv, load_q8(w[j] + i), part[j]);
            }
        }
        for (int j = 0; j < count; j++) {
            total[j] = _mm256_fmadd_ps(part[j], _mm256_set1_ps(s[j][g]), total[j]);
        }
    }
    for (int j = 0; j < count; j++) {
        out[j] = hsum(total[j]);
    }
}

static void linear_q8_columns_avx2(float *y, const float *x, const int8_t *w, const float *scales,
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
                dot_q8_avx2(x_row, w4, s4, count, group_size, n_groups, sums);
                for (int j = 0; j < count; j++) {
                    y_row[o + (size_t)j] = add_bias(sums[j], bias, o + (size_t)j);
                }
            }
        }
    }
}

const te_kernels te_kernels_avx2 = {"avx2", dot_avx2, linear_columns_avx2, axpy_avx2,
                                    linear_q8_columns_avx2};

#else
/* ISO C does not allow an empty file. */
typedef int te_no_avx2_kernels;
#endif
