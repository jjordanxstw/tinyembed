/*
 * The int8 matrix multiply with AVX-VNNI, for x86-64 CPUs that have it
 * (Intel since Alder Lake, AMD since Zen 5). This file is compiled with
 * AVX2, FMA and AVX-VNNI enabled, and its function is only called after
 * te_cpu_has_avxvnni() has confirmed that the CPU supports them.
 *
 * vpdpbusd multiplies four unsigned-by-signed byte pairs and adds them to a
 * 32-bit lane in one instruction, without the 16-bit saturation of maddubs.
 * So the activations go in as unsigned bytes, x + 128 (one xor per 32 bytes
 * of a row), and the extra 128 * sum(w) of each group, computed once per
 * tile of four weight rows, is subtracted from the integer sums. The sums
 * are then exactly those of the other kernel sets, and so are the results.
 * Tiles of two rows by four outputs, as in kernels_q8_x86.h.
 */
#include "kernels.h"

#if defined(TE_KERNELS_AVXVNNI)

#include "kernels_q8_x86.h"

static inline void tile(float *y0, float *y1, const int8_t *x0, const int8_t *x1, const float *sx0,
                        const float *sx1, const int8_t *w, const __m128 *sw4,
                        const __m128i *offset4, const float *bias, size_t in_dim,
                        size_t group_size) {
    const size_t n_groups = in_dim / group_size;
    const __m256i flip = _mm256_set1_epi8((char)0x80);
    __m128 acc0 = _mm_setzero_ps(), acc1 = _mm_setzero_ps();
    for (size_t g = 0; g < n_groups; g++) {
        __m256i s0[4], s1[4];
        for (size_t j = 0; j < 4; j++) {
            s0[j] = _mm256_setzero_si256();
            s1[j] = _mm256_setzero_si256();
        }
        for (size_t i = g * group_size; i < (g + 1) * group_size; i += 32) {
            /* x + 128 as an unsigned byte. */
            const __m256i xv0 =
                _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(x0 + i)), flip);
            const __m256i xv1 =
                x1 != NULL ? _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(x1 + i)), flip)
                           : xv0;
            for (size_t j = 0; j < 4; j++) {
                const __m256i wv = _mm256_loadu_si256((const __m256i *)(w + j * in_dim + i));
                s0[j] = _mm256_dpbusd_avx_epi32(s0[j], xv0, wv);
                if (x1 != NULL) {
                    s1[j] = _mm256_dpbusd_avx_epi32(s1[j], xv1, wv);
                }
            }
        }
        const __m128i isum0 = _mm_sub_epi32(q8_sum4(s0[0], s0[1], s0[2], s0[3]), offset4[g]);
        acc0 = q8_scale_add(acc0, isum0, sx0[g], sw4[g]);
        if (x1 != NULL) {
            const __m128i isum1 = _mm_sub_epi32(q8_sum4(s1[0], s1[1], s1[2], s1[3]), offset4[g]);
            acc1 = q8_scale_add(acc1, isum1, sx1[g], sw4[g]);
        }
    }
    q8_store(y0, acc0, bias);
    if (x1 != NULL) {
        q8_store(y1, acc1, bias);
    }
}

/* offset4[g][j] = 128 * sum of w[j] over group g, for four weight rows `in_dim` apart. */
static void offsets4(__m128i *offset4, const int8_t *w, size_t in_dim, size_t group_size) {
    const __m256i v128 = _mm256_set1_epi8((char)0x80);
    for (size_t g = 0; g < in_dim / group_size; g++) {
        __m256i c[4];
        for (size_t j = 0; j < 4; j++) {
            c[j] = _mm256_setzero_si256();
            for (size_t i = g * group_size; i < (g + 1) * group_size; i += 32) {
                const __m256i wv = _mm256_loadu_si256((const __m256i *)(w + j * in_dim + i));
                c[j] = _mm256_dpbusd_avx_epi32(c[j], v128, wv);
            }
        }
        offset4[g] = q8_sum4(c[0], c[1], c[2], c[3]);
    }
}

void te_linear_q8_block_avxvnni(float *y, size_t y_stride, const int8_t *qx, const float *sx,
                                const int8_t *w, const float *sw, const float *bias, size_t rows,
                                size_t in_dim, size_t n_out, size_t group_size) {
    const size_t n_groups = in_dim / group_size;
    size_t j = 0;
    if (group_size % 32 == 0 && n_groups <= Q8_MAX_GROUPS) {
        __m128 sw4[Q8_MAX_GROUPS];
        __m128i offset4[Q8_MAX_GROUPS];
        for (; j + 4 <= n_out; j += 4) {
            q8_scales4(sw4, sw + j * n_groups, n_groups);
            offsets4(offset4, w + j * in_dim, in_dim, group_size);
            const float *b = bias != NULL ? bias + j : NULL;
            size_t r = 0;
            for (; r + 2 <= rows; r += 2) {
                tile(y + r * y_stride + j, y + (r + 1) * y_stride + j, qx + r * in_dim,
                     qx + (r + 1) * in_dim, sx + r * n_groups, sx + (r + 1) * n_groups,
                     w + j * in_dim, sw4, offset4, b, in_dim, group_size);
            }
            if (r < rows) {
                tile(y + r * y_stride + j, NULL, qx + r * in_dim, NULL, sx + r * n_groups, NULL,
                     w + j * in_dim, sw4, offset4, b, in_dim, group_size);
            }
        }
    }
    q8_leftover(y, y_stride, qx, sx, w, sw, bias, rows, in_dim, j, n_out, group_size);
}

#else
/* ISO C does not allow an empty file. */
typedef int te_no_avxvnni_kernels;
#endif
