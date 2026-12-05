#include "kernels.h"

#include <math.h>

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

void te_linear_columns(float *y, const float *x, const float *w, const float *bias, size_t rows,
                       size_t in_dim, size_t out_dim, size_t o_begin, size_t o_end) {
    for (size_t r = 0; r < rows; r++) {
        const float *x_row = x + r * in_dim;
        float *y_row = y + r * out_dim;
        for (size_t o = o_begin; o < o_end; o++) {
            float sum = te_dot(x_row, w + o * in_dim, in_dim);
            y_row[o] = bias != NULL ? sum + bias[o] : sum;
        }
    }
}

void te_linear(float *y, const float *x, const float *w, const float *bias, size_t rows,
               size_t in_dim, size_t out_dim) {
    te_linear_columns(y, x, w, bias, rows, in_dim, out_dim, 0, out_dim);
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
