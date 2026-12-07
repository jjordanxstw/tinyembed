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

float te_exp(float x) {
    if (x < -87.33654f) {
        return 0.0f; /* below the smallest normal float */
    }
    if (x > 88.3762589f) {
        x = 88.3762589f; /* exp(x) times 2^-127 must stay normal */
    }
    /* x = n ln(2) + r, with ln(2) split in two parts so that r is exact. */
    const int n = (int)(x * 1.44269504088896341f + (x >= 0.0f ? 0.5f : -0.5f));
    const float nf = (float)n;
    float r = x - nf * 0.693359375f;
    r = r - nf * -2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * (r * r) + r + 1.0f;
    /* Multiply by 2^n, built from its exponent bits. */
    const uint32_t bits = (uint32_t)(n + 127) << 23;
    float scale;
    memcpy(&scale, &bits, sizeof scale);
    return p * scale;
}

/* erfc(z) for z >= 0 (Numerical Recipes, section 6.2: relative error below 1.2e-7). */
static float erfc_nonnegative(float z) {
    const float t = 1.0f / (1.0f + 0.5f * z);
    float p = 0.17087277f;
    p = p * t - 0.82215223f;
    p = p * t + 1.48851587f;
    p = p * t - 1.13520398f;
    p = p * t + 0.27886807f;
    p = p * t - 0.18628806f;
    p = p * t + 0.09678418f;
    p = p * t + 0.37409196f;
    p = p * t + 1.00002368f;
    p = p * t - 1.26551223f;
    return t * te_exp(p - z * z);
}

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

/* The scalar linear_block: every output is te_dot plus the bias. */
static void linear_block_scalar(float *y, size_t y_stride, const float *x, const float *w,
                                const float *bias, size_t rows, size_t in_dim, size_t n_out) {
    for (size_t r = 0; r < rows; r++) {
        for (size_t j = 0; j < n_out; j++) {
            float sum = te_dot(x + r * in_dim, w + j * in_dim, in_dim);
            y[r * y_stride + j] = bias != NULL ? sum + bias[j] : sum;
        }
    }
}

void te_linear_with(const te_kernels *k, float *y, const float *x, const float *w,
                    const float *bias, size_t rows, size_t in_dim, size_t out_dim, size_t o_begin,
                    size_t o_end) {
    const size_t block = te_output_block(in_dim, sizeof(float));
    for (size_t ob = o_begin; ob < o_end; ob += block) {
        const size_t n = o_end - ob < block ? o_end - ob : block;
        k->linear_block(y + ob, out_dim, x, w + ob * in_dim, bias != NULL ? bias + ob : NULL, rows,
                        in_dim, n);
    }
}

void te_linear_columns(float *y, const float *x, const float *w, const float *bias, size_t rows,
                       size_t in_dim, size_t out_dim, size_t o_begin, size_t o_end) {
    te_linear_with(&te_kernels_scalar, y, x, w, bias, rows, in_dim, out_dim, o_begin, o_end);
}

void te_linear(float *y, const float *x, const float *w, const float *bias, size_t rows,
               size_t in_dim, size_t out_dim) {
    te_linear_columns(y, x, w, bias, rows, in_dim, out_dim, 0, out_dim);
}

void te_quantize_q8(int8_t *q, float *scales, const float *x, size_t rows, size_t n,
                    size_t group_size) {
    const size_t n_groups = n / group_size;
    for (size_t r = 0; r < rows; r++) {
        for (size_t g = 0; g < n_groups; g++) {
            const float *v = x + r * n + g * group_size;
            int8_t *out = q + r * n + g * group_size;
            float max = 0.0f;
            for (size_t i = 0; i < group_size; i++) {
                const float a = fabsf(v[i]);
                max = a > max ? a : max;
            }
            scales[r * n_groups + g] = max / 127.0f;
            const float inv = max > 0.0f ? 127.0f / max : 0.0f;
            /*
             * Halves away from zero: add 0.5 with the sign of s, then truncate.
             * Without branches, compilers vectorize the loop.
             */
            for (size_t i = 0; i < group_size; i++) {
                const float s = v[i] * inv;
                int value = (int)(s + copysignf(0.5f, s));
                value = value > 127 ? 127 : value;
                value = value < -127 ? -127 : value;
                out[i] = (int8_t)value;
            }
        }
    }
}

float te_dot_q8(const int8_t *qx, const float *sx, const int8_t *w, const float *sw, size_t in_dim,
                size_t group_size) {
    const size_t n_groups = in_dim / group_size;
    float sum = 0.0f;
    for (size_t g = 0; g < n_groups; g++) {
        int32_t isum = 0;
        for (size_t i = g * group_size; i < (g + 1) * group_size; i++) {
            isum += (int32_t)qx[i] * w[i];
        }
        /* One operation per statement, so that no compiler fuses them. */
        const float scale = sx[g] * sw[g];
        const float term = (float)isum * scale;
        sum = sum + term;
    }
    return sum;
}

/* The scalar linear_q8_block: every output is te_dot_q8 plus the bias. */
static void linear_q8_block_scalar(float *y, size_t y_stride, const int8_t *qx, const float *sx,
                                   const int8_t *w, const float *sw, const float *bias, size_t rows,
                                   size_t in_dim, size_t n_out, size_t group_size) {
    const size_t n_groups = in_dim / group_size;
    for (size_t r = 0; r < rows; r++) {
        for (size_t j = 0; j < n_out; j++) {
            const float sum = te_dot_q8(qx + r * in_dim, sx + r * n_groups, w + j * in_dim,
                                        sw + j * n_groups, in_dim, group_size);
            y[r * y_stride + j] = bias != NULL ? sum + bias[j] : sum;
        }
    }
}

void te_linear_q8_with(const te_kernels *k, float *y, const int8_t *qx, const float *sx,
                       const int8_t *w, const float *sw, size_t group_size, const float *bias,
                       size_t rows, size_t in_dim, size_t out_dim, size_t o_begin, size_t o_end) {
    const size_t block = te_output_block(in_dim, sizeof(int8_t));
    const size_t n_groups = in_dim / group_size;
    for (size_t ob = o_begin; ob < o_end; ob += block) {
        const size_t n = o_end - ob < block ? o_end - ob : block;
        k->linear_q8_block(y + ob, out_dim, qx, sx, w + ob * in_dim, sw + ob * n_groups,
                           bias != NULL ? bias + ob : NULL, rows, in_dim, n, group_size);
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
        const float tail = 0.5f * erfc_nonnegative(fabsf(x[i]) * TE_SQRT1_2);
        x[i] *= x[i] < 0.0f ? tail : 1.0f - tail;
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
        x[i] = te_exp(x[i] - max);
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

const te_kernels te_kernels_scalar = {"scalar", te_dot,     linear_block_scalar,   te_axpy,
                                      te_gelu,  te_softmax, linear_q8_block_scalar};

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

#if defined(TE_KERNELS_AVXVNNI)
int te_cpu_has_avxvnni(void) {
    if (!te_cpu_has_avx2()) {
        return 0;
    }
    /* CPUID leaf 7, subleaf 1: EAX bit 4 is AVX-VNNI. */
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, 7, 0);
    if (r[0] < 1) {
        return 0;
    }
    __cpuidex(r, 7, 1);
    const unsigned int leaf7_1_eax = (unsigned int)r[0];
#else
    unsigned int a, b, c, d;
    __cpuid_count(7, 0, a, b, c, d);
    if (a < 1) {
        return 0;
    }
    __cpuid_count(7, 1, a, b, c, d);
    const unsigned int leaf7_1_eax = a;
#endif
    return (leaf7_1_eax & (1u << 4)) != 0;
}
#endif

const te_kernels *te_kernels_select(void) {
    const te_kernels *best = &te_kernels_scalar;
#if defined(TE_KERNELS_AVX2)
    if (te_cpu_has_avx2()) {
        best = &te_kernels_avx2;
    }
#if defined(TE_KERNELS_AVXVNNI)
    if (te_cpu_has_avxvnni()) {
        best = &te_kernels_avxvnni;
    }
#endif
#elif defined(TE_KERNELS_NEON)
    best = &te_kernels_neon;
#endif
    const char *setting = getenv("TINYEMBED_SIMD");
    return setting != NULL && strcmp(setting, "0") == 0 ? &te_kernels_scalar : best;
}
