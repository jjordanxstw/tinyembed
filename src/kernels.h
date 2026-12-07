/*
 * Numerical kernels of the forward pass, on row-major float arrays. None of
 * them allocates. The functions declared here are plain scalar C and are the
 * reference; the hot ones also have SIMD versions, reached through
 * te_kernels (docs/performance.md). The math is described in
 * docs/forward-pass.md. Internal to the library.
 */
#ifndef TINYEMBED_KERNELS_H
#define TINYEMBED_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* 1 / sqrt(2), for GELU. */
#define TE_SQRT1_2 0.70710678118654752440f

/* Dot product of two vectors of `n` floats, summed in order in single precision. */
float te_dot(const float *a, const float *b, size_t n);

/*
 * Matrix multiply with transposed weights, the layout of PyTorch's nn.Linear:
 *   y[r][o] = bias[o] + sum over i of x[r][i] * w[o][i]
 * for every row r < rows and output o < out_dim. `x` is rows x in_dim, `w`
 * is out_dim x in_dim and `y` is rows x out_dim. `bias` may be NULL. `y` must
 * not overlap `x` or `w`.
 */
void te_linear(float *y, const float *x, const float *w, const float *bias, size_t rows,
               size_t in_dim, size_t out_dim);

/*
 * Computes only outputs o_begin <= o < o_end of te_linear, for every row.
 * The values are the same as te_linear's, so threads can split the outputs.
 */
void te_linear_columns(float *y, const float *x, const float *w, const float *bias, size_t rows,
                       size_t in_dim, size_t out_dim, size_t o_begin, size_t o_end);

/*
 * Number of outputs a matrix multiply computes at a time, a multiple of 4:
 * enough weight rows of `in_dim` elements of `element_size` bytes to fill
 * about 128 KiB, so that they stay in cache while every input row passes
 * through them instead of being read again for each row.
 */
size_t te_output_block(size_t in_dim, size_t element_size);

/* Adds `a` times `x` to `y`: y[i] += a * x[i] for i < n. */
void te_axpy(float *y, float a, const float *x, size_t n);

/* Adds `x` to `y`: y[i] += x[i] for i < n. */
void te_add(float *y, const float *x, size_t n);

/*
 * Layer normalization of each row of `x` (rows x dim), in place:
 *   x = (x - mean) / sqrt(variance + eps) * gamma + beta
 * with the mean and the biased variance of the row, computed in double
 * precision. `dim` must not be 0.
 */
void te_layer_norm(float *x, const float *gamma, const float *beta, size_t rows, size_t dim,
                   float eps);

/*
 * exp(x) in single precision, for x <= 88: range reduction to |r| <= ln(2)/2
 * and a degree-6 polynomial (the Cephes expf coefficients), accurate to about
 * 2e-7 relative. Inputs below -87.3 give 0. It does not call the C library,
 * whose expf is up to 15 times slower on some platforms.
 */
float te_exp(float x);

/*
 * GELU in place, x * Phi(x) with Phi the standard normal distribution
 * function, for n values. Phi is computed from erfc with the Chebyshev
 * approximation of Numerical Recipes (relative error below 1.2e-7) and
 * te_exp: as 0.5 * erfc(|x| / sqrt(2)) for x < 0, and one minus that for
 * x >= 0. The error is below 3e-7 |x|, and below 2e-6 of the result for
 * -4 <= x < 0, where the result is small but not negligible.
 */
void te_gelu(float *x, size_t n);

/*
 * Softmax in place over `n` values (n > 0): exp(x[i] - max) divided by the
 * sum of those terms, so large inputs cannot overflow. exp is te_exp; the sum
 * is computed in double precision.
 */
void te_softmax(float *x, size_t n);

/*
 * Divides `x` by its L2 norm, or by 1e-12 if the norm is smaller, as
 * torch.nn.functional.normalize does; a zero vector stays zero.
 */
void te_l2_normalize(float *x, size_t n);

/*
 * The kernels that have SIMD versions. Within one set, every output of
 * linear_block is computed exactly as `dot` computes it (plus the bias), so
 * results do not depend on how the outputs are split between calls, blocks
 * or threads. `gelu` and `softmax` give exactly the results of te_gelu and
 * te_softmax in every set: the SIMD versions perform the same operations in
 * the same order, lane by lane.
 */
typedef struct te_kernels {
    const char *name; /* "scalar", "avx2" or "neon" */
    float (*dot)(const float *a, const float *b, size_t n);
    /*
     * Multiplies the rows of x by a block of weight rows:
     *   y[r * y_stride + j] = bias[j] + dot(x[r], w[j])
     * for r < rows and j < n_out, where w is n_out x in_dim and bias may be NULL.
     */
    void (*linear_block)(float *y, size_t y_stride, const float *x, const float *w,
                         const float *bias, size_t rows, size_t in_dim, size_t n_out);
    void (*axpy)(float *y, float a, const float *x, size_t n);
    void (*gelu)(float *x, size_t n);
    void (*softmax)(float *x, size_t n);
} te_kernels;

/*
 * Computes outputs o_begin <= o < o_end of te_linear with kernel set `k`,
 * one te_output_block of outputs at a time.
 */
void te_linear_with(const te_kernels *k, float *y, const float *x, const float *w,
                    const float *bias, size_t rows, size_t in_dim, size_t out_dim, size_t o_begin,
                    size_t o_end);

/* Floats of scratch memory that te_linear_q8_with needs for rows of `in_dim` values. */
size_t te_q8_scratch_floats(size_t in_dim);

/*
 * te_linear_with for int8 weights, where w[o][i] stands for
 * w[o][i] * scales[o][i / group_size]; `scales` is out_dim x
 * (in_dim / group_size) and group_size divides in_dim. Each block of weight
 * rows is converted to floats in `scratch` (te_q8_scratch_floats floats),
 * computing each product in single precision, and multiplied as float
 * weights, so every input row reuses the conversion.
 */
void te_linear_q8_with(const te_kernels *k, float *y, const float *x, const int8_t *w,
                       const float *scales, size_t group_size, const float *bias, size_t rows,
                       size_t in_dim, size_t out_dim, size_t o_begin, size_t o_end, float *scratch);

/* The scalar functions above, as a kernel set. */
extern const te_kernels te_kernels_scalar;

#if defined(TE_HAVE_AVX2) && (defined(__x86_64__) || defined(_M_X64))
#define TE_KERNELS_AVX2 1
/* AVX2 and FMA versions (src/kernels_avx2.c); only for CPUs where te_cpu_has_avx2() is true. */
extern const te_kernels te_kernels_avx2;
/* Whether the CPU and the operating system support AVX2 and FMA. */
int te_cpu_has_avx2(void);
#endif

#if defined(TE_HAVE_NEON) && (defined(__aarch64__) || defined(_M_ARM64))
#define TE_KERNELS_NEON 1
/* NEON versions (src/kernels_neon.c); every ARM64 CPU has NEON. */
extern const te_kernels te_kernels_neon;
#endif

/*
 * Returns the fastest kernel set this build and CPU support, or the scalar
 * set if the environment variable TINYEMBED_SIMD is "0".
 */
const te_kernels *te_kernels_select(void);

#endif /* TINYEMBED_KERNELS_H */
