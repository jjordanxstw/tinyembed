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

static void linear_block_avx2(float *y, size_t y_stride, const float *x, const float *w,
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
            const float *w0 = w + o * in_dim;
            tile_2x4(x0, x1, w0, w0 + in_dim, w0 + 2 * in_dim, w0 + 3 * in_dim, in_dim, sums);
            for (size_t j = 0; j < 4; j++) {
                y0[o + j] = add_bias(sums[0][j], bias, o + j);
                y1[o + j] = add_bias(sums[1][j], bias, o + j);
            }
        }
        for (; o < n_out; o++) {
            y0[o] = add_bias(dot_avx2(x0, w + o * in_dim, in_dim), bias, o);
            y1[o] = add_bias(dot_avx2(x1, w + o * in_dim, in_dim), bias, o);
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
            y0[o] = add_bias(dot_avx2(x0, w + o * in_dim, in_dim), bias, o);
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

const te_kernels te_kernels_avx2 = {"avx2", dot_avx2, linear_block_avx2, axpy_avx2};

#else
/* ISO C does not allow an empty file. */
typedef int te_no_avx2_kernels;
#endif
