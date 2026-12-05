/*
 * AVX2 and FMA versions of the hot kernels, for x86-64. This file is compiled
 * with AVX2 enabled (-mavx2 -mfma, or /arch:AVX2), and its functions are only
 * called after te_cpu_has_avx2() has confirmed that the CPU supports them.
 *
 * Every dot product, whether alone or in a block of four outputs, is summed
 * the same way: two 8-wide FMA accumulators over alternate blocks of 8
 * values, a leftover block of 8 into the first, their horizontal sum, then
 * the remaining values one at a time with a scalar FMA.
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

static float dot_avx2(const float *a, const float *b, size_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    if (i + 8 <= n) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        i += 8;
    }
    float sum = hsum(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) {
        sum = fma_scalar(a[i], b[i], sum);
    }
    return sum;
}

/* Four dot products of one row x with rows w[0..3], each summed as dot_avx2 sums it. */
static void dot4_avx2(const float *x, const float *const w[4], size_t n, float out[4]) {
    __m256 acc0[4], acc1[4];
    for (int j = 0; j < 4; j++) {
        acc0[j] = _mm256_setzero_ps();
        acc1[j] = _mm256_setzero_ps();
    }
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        const __m256 x1 = _mm256_loadu_ps(x + i + 8);
        for (int j = 0; j < 4; j++) {
            acc0[j] = _mm256_fmadd_ps(x0, _mm256_loadu_ps(w[j] + i), acc0[j]);
            acc1[j] = _mm256_fmadd_ps(x1, _mm256_loadu_ps(w[j] + i + 8), acc1[j]);
        }
    }
    if (i + 8 <= n) {
        const __m256 x0 = _mm256_loadu_ps(x + i);
        for (int j = 0; j < 4; j++) {
            acc0[j] = _mm256_fmadd_ps(x0, _mm256_loadu_ps(w[j] + i), acc0[j]);
        }
        i += 8;
    }
    for (int j = 0; j < 4; j++) {
        float sum = hsum(_mm256_add_ps(acc0[j], acc1[j]));
        for (size_t k = i; k < n; k++) {
            sum = fma_scalar(x[k], w[j][k], sum);
        }
        out[j] = sum;
    }
}

static void linear_columns_avx2(float *y, const float *x, const float *w, const float *bias,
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
            dot4_avx2(x_row, w4, in_dim, sums);
            for (int j = 0; j < 4; j++) {
                y_row[o + (size_t)j] = bias != NULL ? sums[j] + bias[o + (size_t)j] : sums[j];
            }
        }
        for (; o < o_end; o++) {
            float sum = dot_avx2(x_row, w + o * in_dim, in_dim);
            y_row[o] = bias != NULL ? sum + bias[o] : sum;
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
    for (size_t r = 0; r < rows; r++) {
        const float *x_row = x + r * in_dim;
        float *y_row = y + r * out_dim;
        for (size_t o = o_begin; o < o_end; o += 4) {
            const int count = o_end - o >= 4 ? 4 : (int)(o_end - o);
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
                size_t out = o + (size_t)j;
                y_row[out] = bias != NULL ? sums[j] + bias[out] : sums[j];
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
