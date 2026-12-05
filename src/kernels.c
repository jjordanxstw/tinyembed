/* getenv, which MSVC deprecates in favour of _dupenv_s. */
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "kernels.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(TE_KERNELS_AVX2)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

/* 1 / sqrt(2), for GELU. */
#define TE_SQRT1_2 0.70710678118654752440f

/* Smallest norm te_l2_normalize divides by, the default eps of torch.nn.functional.normalize. */
#define TE_NORMALIZE_EPS 1e-12

float te_dot(const float *a, const float *b, size_t n) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

size_t te_output_block(size_t in_dim, size_t element_size) {
    size_t block = (size_t)128 * 1024 / (in_dim * element_size + 1) / 4 * 4;
    return block < 4 ? 4 : block;
}

void te_linear_columns(float *y, const float *x, const float *w, const float *bias, size_t rows,
                       size_t in_dim, size_t out_dim, size_t o_begin, size_t o_end) {
    const size_t block = te_output_block(in_dim, sizeof(float));
    for (size_t ob = o_begin; ob < o_end; ob += block) {
        const size_t oe = o_end - ob > block ? ob + block : o_end;
        for (size_t r = 0; r < rows; r++) {
            const float *x_row = x + r * in_dim;
            float *y_row = y + r * out_dim;
            for (size_t o = ob; o < oe; o++) {
                float sum = te_dot(x_row, w + o * in_dim, in_dim);
                y_row[o] = bias != NULL ? sum + bias[o] : sum;
            }
        }
    }
}

void te_linear(float *y, const float *x, const float *w, const float *bias, size_t rows,
               size_t in_dim, size_t out_dim) {
    te_linear_columns(y, x, w, bias, rows, in_dim, out_dim, 0, out_dim);
}

void te_linear_q8_columns(float *y, const float *x, const int8_t *w, const float *scales,
                          size_t group_size, const float *bias, size_t rows, size_t in_dim,
                          size_t out_dim, size_t o_begin, size_t o_end) {
    const size_t n_groups = in_dim / group_size;
    const size_t block = te_output_block(in_dim, sizeof(int8_t));
    for (size_t ob = o_begin; ob < o_end; ob += block) {
        const size_t oe = o_end - ob > block ? ob + block : o_end;
        for (size_t r = 0; r < rows; r++) {
            const float *x_row = x + r * in_dim;
            float *y_row = y + r * out_dim;
            for (size_t o = ob; o < oe; o++) {
                const int8_t *w_row = w + o * in_dim;
                const float *s_row = scales + o * n_groups;
                float sum = 0.0f;
                for (size_t g = 0; g < n_groups; g++) {
                    float part = 0.0f;
                    for (size_t i = g * group_size; i < (g + 1) * group_size; i++) {
                        part += x_row[i] * (float)w_row[i];
                    }
                    sum += part * s_row[g];
                }
                y_row[o] = bias != NULL ? sum + bias[o] : sum;
            }
        }
    }
}

void te_axpy(float *y, float a, const float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        y[i] += a * x[i];
    }
}

void te_add(float *y, const float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        y[i] += x[i];
    }
}

void te_layer_norm(float *x, const float *gamma, const float *beta, size_t rows, size_t dim,
                   float eps) {
    for (size_t r = 0; r < rows; r++) {
        float *row = x + r * dim;
        double sum = 0.0;
        for (size_t i = 0; i < dim; i++) {
            sum += row[i];
        }
        const double mean = sum / (double)dim;
        double squares = 0.0;
        for (size_t i = 0; i < dim; i++) {
            const double centered = row[i] - mean;
            squares += centered * centered;
        }
        const double inv_std = 1.0 / sqrt(squares / (double)dim + eps);
        for (size_t i = 0; i < dim; i++) {
            row[i] = (float)((row[i] - mean) * inv_std) * gamma[i] + beta[i];
        }
    }
}

void te_gelu(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * TE_SQRT1_2));
    }
}

void te_softmax(float *x, size_t n) {
    float max = x[0];
    for (size_t i = 1; i < n; i++) {
        if (x[i] > max) {
            max = x[i];
        }
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - max);
        sum += x[i];
    }
    /* The largest term is exp(0) = 1, so sum >= 1. */
    const float inv_sum = (float)(1.0 / sum);
    for (size_t i = 0; i < n; i++) {
        x[i] *= inv_sum;
    }
}

void te_l2_normalize(float *x, size_t n) {
    double squares = 0.0;
    for (size_t i = 0; i < n; i++) {
        squares += (double)x[i] * x[i];
    }
    double norm = sqrt(squares);
    if (norm < TE_NORMALIZE_EPS) {
        norm = TE_NORMALIZE_EPS;
    }
    for (size_t i = 0; i < n; i++) {
        x[i] = (float)(x[i] / norm);
    }
}

const te_kernels te_kernels_scalar = {"scalar", te_dot, te_linear_columns, te_axpy,
                                      te_linear_q8_columns};

#if defined(TE_KERNELS_AVX2)
int te_cpu_has_avx2(void) {
    unsigned int leaf1_ecx;
    unsigned int leaf7_ebx;
    unsigned long long xcr0;
#if defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) {
        return 0;
    }
    __cpuid(r, 1);
    leaf1_ecx = (unsigned int)r[2];
    __cpuidex(r, 7, 0);
    leaf7_ebx = (unsigned int)r[1];
#else
    unsigned int a, b, c, d;
    if (__get_cpuid_max(0, NULL) < 7) {
        return 0;
    }
    __cpuid(1, a, b, c, d);
    leaf1_ecx = c;
    __cpuid_count(7, 0, a, b, c, d);
    leaf7_ebx = b;
#endif
    const unsigned int fma = 1u << 12, osxsave = 1u << 27, avx = 1u << 28, avx2 = 1u << 5;
    if ((leaf1_ecx & (fma | osxsave | avx)) != (fma | osxsave | avx) || !(leaf7_ebx & avx2)) {
        return 0;
    }
    /* The operating system must save the AVX registers (XCR0 bits 1 and 2). */
#if defined(_MSC_VER)
    xcr0 = _xgetbv(0);
#else
    unsigned int lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    xcr0 = (unsigned long long)hi << 32 | lo;
#endif
    return (xcr0 & 6) == 6;
}
#endif

const te_kernels *te_kernels_select(void) {
    const te_kernels *best = &te_kernels_scalar;
#if defined(TE_KERNELS_AVX2)
    if (te_cpu_has_avx2()) {
        best = &te_kernels_avx2;
    }
#elif defined(TE_KERNELS_NEON)
    best = &te_kernels_neon;
#endif
    const char *setting = getenv("TINYEMBED_SIMD");
    return setting != NULL && strcmp(setting, "0") == 0 ? &te_kernels_scalar : best;
}
