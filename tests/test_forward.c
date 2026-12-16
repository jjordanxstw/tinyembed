/*
 * Runs the forward pass on the fixture model, with small pseudo-random
 * weights in f32 and in int8, and compares it with a plain double-precision
 * implementation of the same equations (docs/forward-pass.md) written here
 * independently: full attention matrices, no packing, no kernels. For int8
 * matrices the reference quantizes their input rows too, by the rule of
 * te_quantize_q8 (ADR 0014). Also checks
 * batching, truncation, the position offset and argument errors.
 *
 * The fixture vocabulary is
 *   0 <s>  1 <pad>  2 </s>  3 <unk>  4 _hello  5 _world  6 _  7 h  8 e  9 l  10 o  11 <mask>
 * and its embedding matrix has FX_VOCAB_SIZE (16) rows.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "fixture.h"
#include "test_util.h"
#include "tinyembed/tinyembed.h"

#define H FX_HIDDEN_SIZE
#define INTER FX_INTERMEDIATE_SIZE
#define HEAD_SIZE (FX_HIDDEN_SIZE / FX_N_HEADS)
#define MAX_TOKENS FX_MAX_POSITIONS
#define N_HIDDEN_STATES (FX_N_LAYERS + 1)

/* Single precision against double precision, on values of order 1. */
#define TOL 1e-5

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

/* ---- Pseudo-random weights ------------------------------------------------------ */

/* A pseudo-random value in [-1, 1) for each (tensor, element), from an integer hash. */
static float hash_uniform(size_t index, size_t element) {
    uint32_t x = (uint32_t)(index * 2654435761u) ^ (uint32_t)(element * 2246822519u) ^ 0x9e3779b9u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (float)((double)x / 2147483648.0 - 1.0);
}

/*
 * Weights for the fixture: layer norm weights 1 +- 0.25, everything else
 * +- 0.5, so that attention and GELU work in their curved range instead of
 * saturating.
 */
static float random_weight(size_t index, size_t element) {
    float u = hash_uniform(index, element);
    return strstr(fixture_tensor_name(index), "LayerNorm.weight") != NULL ? 1.0f + 0.25f * u
                                                                          : 0.5f * u;
}

/* ---- Reference implementation ------------------------------------------------ */

/*
 * Returns the values of a weight as floats. An int8 weight is multiplied by
 * its "<name>.scale" tensor into one of a ring of buffers, which is enough for
 * the few weights the reference uses at a time.
 */
static const float *tensor(const te_model *model, const char *name) {
    static float buffers[32][FX_VOCAB_SIZE * FX_INTERMEDIATE_SIZE];
    static size_t next;
    const te_tensor *t = NULL;
    if (te_model_find_tensor(model, name, &t) != TE_OK) {
        FAIL(name);
        return NULL;
    }
    if (t->dtype == TE_DTYPE_F32) {
        return t->data;
    }
    char scale_name[96];
    const te_tensor *scales = NULL;
    snprintf(scale_name, sizeof scale_name, "%s.scale", name);
    if (t->dtype != TE_DTYPE_I8 || te_model_find_tensor(model, scale_name, &scales) != TE_OK ||
        (size_t)t->shape[0] * t->shape[1] > FX_VOCAB_SIZE * FX_INTERMEDIATE_SIZE) {
        FAIL(name);
        return NULL;
    }
    const size_t cols = t->shape[1];
    const size_t n_groups = scales->shape[1];
    const signed char *q = t->data;
    const float *s = scales->data;
    float *out = buffers[next++ % 32];
    for (size_t r = 0; r < t->shape[0]; r++) {
        for (size_t c = 0; c < cols; c++) {
            out[r * cols + c] = (float)q[r * cols + c] * s[r * n_groups + c / (cols / n_groups)];
        }
    }
    return out;
}

static const float *layer_tensor(const te_model *model, unsigned layer, const char *suffix) {
    char name[96];
    snprintf(name, sizeof name, "encoder.layer.%u.%s", layer, suffix);
    return tensor(model, name);
}

static void ref_layer_norm(double *x, size_t n, const float *gamma, const float *beta, double eps) {
    for (size_t t = 0; t < n; t++) {
        double *row = x + t * H;
        double mean = 0.0;
        for (size_t d = 0; d < H; d++) {
            mean += row[d] / H;
        }
        double variance = 0.0;
        for (size_t d = 0; d < H; d++) {
            variance += (row[d] - mean) * (row[d] - mean) / H;
        }
        for (size_t d = 0; d < H; d++) {
            row[d] = (row[d] - mean) / sqrt(variance + eps) * gamma[d] + beta[d];
        }
    }
}

/* y = x W^T + b, where W is out x in. */
static void ref_linear(double *y, const double *x, const float *w, const float *b, size_t n,
                       size_t in, size_t out) {
    for (size_t t = 0; t < n; t++) {
        for (size_t o = 0; o < out; o++) {
            double sum = b[o];
            for (size_t i = 0; i < in; i++) {
                sum += x[t * in + i] * w[o * in + i];
            }
            y[t * out + o] = sum;
        }
    }
}

/*
 * Group size of an int8 matrix of layer `layer`, from the shapes of its
 * values and scales, or 0 if it is f32.
 */
static size_t q8_group(const te_model *model, unsigned layer, const char *suffix) {
    char name[96];
    const te_tensor *t = NULL;
    const te_tensor *scales = NULL;
    snprintf(name, sizeof name, "encoder.layer.%u.%s", layer, suffix);
    if (te_model_find_tensor(model, name, &t) != TE_OK || t->dtype != TE_DTYPE_I8) {
        return 0;
    }
    snprintf(name, sizeof name, "encoder.layer.%u.%s.scale", layer, suffix);
    if (te_model_find_tensor(model, name, &scales) != TE_OK) {
        FAIL(name);
        return 0;
    }
    return (size_t)t->shape[1] / scales->shape[1];
}

/*
 * The dense layer "<prefix>.weight" and "<prefix>.bias" of layer `l`. If its
 * weight is int8, every input row is first replaced by its quantized values,
 * q * scale, rounded as te_quantize_q8 does in single precision.
 */
static void ref_dense(const te_model *model, double *y, const double *x, unsigned l,
                      const char *prefix, size_t n, size_t in, size_t out) {
    static double xq[MAX_TOKENS * INTER];
    char weight[64], bias[64];
    snprintf(weight, sizeof weight, "%s.weight", prefix);
    snprintf(bias, sizeof bias, "%s.bias", prefix);
    const size_t group = q8_group(model, l, weight);
    if (group > 0) {
        for (size_t t = 0; t < n; t++) {
            for (size_t g = 0; g < in / group; g++) {
                const double *v = x + t * in + g * group;
                float max = 0.0f;
                for (size_t i = 0; i < group; i++) {
                    max = fmaxf(max, fabsf((float)v[i]));
                }
                const float scale = max / 127.0f;
                const float inv = max > 0.0f ? 127.0f / max : 0.0f;
                for (size_t i = 0; i < group; i++) {
                    const float s = (float)v[i] * inv;
                    const int q = (int)(s + copysignf(0.5f, s));
                    xq[t * in + g * group + i] = (double)q * scale;
                }
            }
        }
        x = xq;
    }
    ref_linear(y, x, layer_tensor(model, l, weight), layer_tensor(model, l, bias), n, in, out);
}

/*
 * The encoder on one sequence, in double precision. Writes the hidden state
 * after the embeddings and after each block to `states` (N_HIDDEN_STATES x n x H).
 */
static void ref_forward(const te_model *model, const int32_t *ids, size_t n, double *states) {
    const te_model_config *c = te_model_get_config(model);
    const double eps = c->layer_norm_eps;
    static double x[MAX_TOKENS * H], q[MAX_TOKENS * H], k[MAX_TOKENS * H], v[MAX_TOKENS * H];
    static double att[MAX_TOKENS * H], res[MAX_TOKENS * H], mid[MAX_TOKENS * INTER];
    static double p[MAX_TOKENS][MAX_TOKENS];

    const float *word = tensor(model, "embeddings.word_embeddings.weight");
    const float *position = tensor(model, "embeddings.position_embeddings.weight");
    const float *type = tensor(model, "embeddings.token_type_embeddings.weight");
    for (size_t t = 0; t < n; t++) {
        for (size_t d = 0; d < H; d++) {
            x[t * H + d] = (double)word[(size_t)ids[t] * H + d] + type[d] +
                           position[(c->position_offset + t) * H + d];
        }
    }
    ref_layer_norm(x, n, tensor(model, "embeddings.LayerNorm.weight"),
                   tensor(model, "embeddings.LayerNorm.bias"), eps);
    memcpy(states, x, n * H * sizeof *x);

    for (unsigned l = 0; l < FX_N_LAYERS; l++) {
        ref_dense(model, q, x, l, "attention.self.query", n, H, H);
        ref_dense(model, k, x, l, "attention.self.key", n, H, H);
        ref_dense(model, v, x, l, "attention.self.value", n, H, H);
        for (size_t head = 0; head < FX_N_HEADS; head++) {
            const size_t col = head * HEAD_SIZE;
            for (size_t i = 0; i < n; i++) {
                double max = -INFINITY;
                for (size_t j = 0; j < n; j++) {
                    double s = 0.0;
                    for (size_t d = 0; d < HEAD_SIZE; d++) {
                        s += q[i * H + col + d] * k[j * H + col + d];
                    }
                    p[i][j] = s / sqrt((double)HEAD_SIZE);
                    max = fmax(max, p[i][j]);
                }
                double sum = 0.0;
                for (size_t j = 0; j < n; j++) {
                    p[i][j] = exp(p[i][j] - max);
                    sum += p[i][j];
                }
                for (size_t d = 0; d < HEAD_SIZE; d++) {
                    double out = 0.0;
                    for (size_t j = 0; j < n; j++) {
                        out += p[i][j] / sum * v[j * H + col + d];
                    }
                    att[i * H + col + d] = out;
                }
            }
        }
        ref_dense(model, res, att, l, "attention.output.dense", n, H, H);
        for (size_t i = 0; i < n * H; i++) {
            res[i] += x[i];
        }
        ref_layer_norm(res, n, layer_tensor(model, l, "attention.output.LayerNorm.weight"),
                       layer_tensor(model, l, "attention.output.LayerNorm.bias"), eps);

        ref_dense(model, mid, res, l, "intermediate.dense", n, H, INTER);
        for (size_t i = 0; i < n * INTER; i++) {
            mid[i] = mid[i] * 0.5 * (1.0 + erf(mid[i] / sqrt(2.0)));
        }
        ref_dense(model, x, mid, l, "output.dense", n, INTER, H);
        for (size_t i = 0; i < n * H; i++) {
            x[i] += res[i];
        }
        ref_layer_norm(x, n, layer_tensor(model, l, "output.LayerNorm.weight"),
                       layer_tensor(model, l, "output.LayerNorm.bias"), eps);
        memcpy(states + (l + 1) * n * H, x, n * H * sizeof *x);
    }
}

/* Mean of the final token vectors, divided by its L2 norm. */
static void ref_embedding(const te_model *model, const int32_t *ids, size_t n, double *out) {
    static double states[N_HIDDEN_STATES * MAX_TOKENS * H];
    ref_forward(model, ids, n, states);
    const double *last = states + FX_N_LAYERS * n * H;
    double norm = 0.0;
    for (size_t d = 0; d < H; d++) {
        out[d] = 0.0;
        for (size_t t = 0; t < n; t++) {
            out[d] += last[t * H + d] / (double)n;
        }
        norm += out[d] * out[d];
    }
    for (size_t d = 0; d < H; d++) {
        out[d] /= sqrt(norm);
    }
}

/* ---- Tests ------------------------------------------------------------------- */

static fixture image;
static te_model *model;
static te_context *ctx;

static void check_hidden_states(te_context *c, const te_model *m, const int32_t *ids, size_t n) {
    static float got[N_HIDDEN_STATES * MAX_TOKENS * H];
    static double want[N_HIDDEN_STATES * MAX_TOKENS * H];
    CHECK_EQ_INT(te_hidden_states(c, ids, n, got, N_HIDDEN_STATES * n * H), TE_OK);
    ref_forward(m, ids, n, want);
    for (size_t i = 0; i < N_HIDDEN_STATES * n * H; i++) {
        CHECK_NEAR(got[i], want[i], TOL);
    }
}

static void check_embedding(const float *got, const int32_t *ids, size_t n) {
    double want[H];
    ref_embedding(model, ids, n, want);
    for (size_t d = 0; d < H; d++) {
        CHECK_NEAR(got[d], want[d], TOL);
    }
}

static void test_hidden_states(void) {
    const int32_t hello_world[] = {0, 4, 5, 2};
    check_hidden_states(ctx, model, hello_world, COUNT(hello_world));
    /* Any row of the embedding matrix can be used, even past the tokenizer's vocabulary. */
    const int32_t letters[] = {0, 7, 8, 9, 9, 10, 15, 3, 1, 11, 6, 2};
    check_hidden_states(ctx, model, letters, COUNT(letters));
    const int32_t one[] = {5};
    check_hidden_states(ctx, model, one, 1);
}

static void test_embed(void) {
    float got[H];
    CHECK_EQ_INT(te_embed(ctx, "hello world", 11, got, H), TE_OK);
    const int32_t hello_world[] = {0, 4, 5, 2};
    check_embedding(got, hello_world, COUNT(hello_world));
    double norm = 0.0;
    for (size_t d = 0; d < H; d++) {
        norm += (double)got[d] * got[d];
    }
    CHECK_NEAR(norm, 1.0, 1e-6);

    CHECK_EQ_INT(te_embed(ctx, NULL, 0, got, H), TE_OK);
    const int32_t empty[] = {0, 2};
    check_embedding(got, empty, COUNT(empty));

    /* A larger buffer is fine; only hidden_size values are written. */
    float wide[H + 1];
    wide[H] = 42.0f;
    CHECK_EQ_INT(te_embed(ctx, "hello", 5, wide, H + 1), TE_OK);
    CHECK(wide[H] == 42.0f);
}

/* Batches give exactly what te_embed gives, however the texts are packed into passes. */
static void check_batch_equals_single(te_context *c) {
    static const char *const texts[] = {
        "hello world", "", "hole", "hello hello hello hello hello", "world", "hello"};
    size_t sizes[COUNT(texts)];
    for (size_t i = 0; i < COUNT(texts); i++) {
        sizes[i] = strlen(texts[i]);
    }
    float batch[COUNT(texts) * H];
    CHECK_EQ_INT(te_embed_batch(c, texts, sizes, COUNT(texts), batch, COUNT(batch)), TE_OK);
    for (size_t i = 0; i < COUNT(texts); i++) {
        float single[H];
        CHECK_EQ_INT(te_embed(c, texts[i], sizes[i], single, H), TE_OK);
        CHECK(memcmp(single, batch + i * H, sizeof single) == 0);
    }
}

static void test_batch(void) {
    /* All texts fit in one pass of 12 tokens... */
    check_batch_equals_single(ctx);
    /* ...or need several passes of at most 6. */
    te_context *small = NULL;
    CHECK_EQ_INT(te_context_create(model, 6, &small), TE_OK);
    if (small != NULL) {
        check_batch_equals_single(small);
    }
    te_context_free(small);

    float unused = 0.0f;
    CHECK_EQ_INT(te_embed_batch(ctx, NULL, NULL, 0, NULL, 0), TE_OK);
    CHECK_EQ_INT(te_embed_batch(ctx, NULL, NULL, 0, &unused, 1), TE_OK);
}

static void test_truncation(void) {
    /* 15 words give 17 tokens; the context keeps 11 and then </s>. */
    const char *text = "hello hello hello hello hello hello hello hello hello hello hello hello "
                       "hello hello hello";
    float got[H];
    CHECK_EQ_INT(te_embed(ctx, text, strlen(text), got, H), TE_OK);
    const int32_t truncated[] = {0, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 2};
    check_embedding(got, truncated, COUNT(truncated));

    /* A context of 4 tokens turns "hello world hello" into <s> hello world </s>. */
    te_context *small = NULL;
    CHECK_EQ_INT(te_context_create(model, 4, &small), TE_OK);
    CHECK_EQ_INT(te_context_max_tokens(small), 4);
    float short_got[H];
    float full[H];
    CHECK_EQ_INT(te_embed(small, "hello world hello", 17, short_got, H), TE_OK);
    CHECK_EQ_INT(te_embed(ctx, "hello world", 11, full, H), TE_OK);
    CHECK(memcmp(short_got, full, sizeof full) == 0);
    te_context_free(small);
}

/* Positions start at position_offset (2 for RoBERTa-style models), which also lowers the limit. */
static void test_position_offset(void) {
    fixture shifted;
    if (fixture_copy(&shifted, &image, image.size) != 0) {
        FAIL("out of memory");
        return;
    }
    fx_put_u32(shifted.data + FX_HDR_POSITION_OFFSET, 2);
    te_model *m = NULL;
    te_context *c = NULL;
    CHECK_EQ_INT(te_model_load_from_memory(shifted.data, shifted.size, &m), TE_OK);
    CHECK_EQ_INT(te_context_create(m, MAX_TOKENS - 1, &c), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_context_create(m, 0, &c), TE_OK);
    CHECK_EQ_INT(te_context_max_tokens(c), MAX_TOKENS - 2);
    if (c != NULL) {
        const int32_t ids[] = {0, 4, 5, 2};
        check_hidden_states(c, m, ids, COUNT(ids));

        float shifted_embedding[H];
        float plain_embedding[H];
        CHECK_EQ_INT(te_embed(c, "hello world", 11, shifted_embedding, H), TE_OK);
        CHECK_EQ_INT(te_embed(ctx, "hello world", 11, plain_embedding, H), TE_OK);
        CHECK(memcmp(shifted_embedding, plain_embedding, sizeof plain_embedding) != 0);
    }
    te_context_free(c);
    te_model_free(m);
    fixture_free(&shifted);
}

/* Runs a batch and every hidden state with `n_threads`, into `batch` and `states`. */
static void run_with_threads(te_context *c, size_t n_threads, float *batch, float *states) {
    static const char *const texts[] = {"hello world", "", "hole", "hello hello hello", "world"};
    size_t sizes[COUNT(texts)];
    for (size_t i = 0; i < COUNT(texts); i++) {
        sizes[i] = strlen(texts[i]);
    }
    const int32_t ids[] = {0, 7, 8, 9, 9, 10, 15, 3, 1, 11, 6, 2};
    CHECK_EQ_INT(te_context_set_threads(c, n_threads), TE_OK);
    CHECK_EQ_INT(te_context_threads(c), n_threads);
    CHECK_EQ_INT(te_embed_batch(c, texts, sizes, COUNT(texts), batch, COUNT(texts) * H), TE_OK);
    CHECK_EQ_INT(te_hidden_states(c, ids, COUNT(ids), states, N_HIDDEN_STATES * COUNT(ids) * H),
                 TE_OK);
}

/* Any number of threads gives the same results, bit for bit. */
static void test_threads(void) {
    enum { BATCH = 5 * H, STATES = N_HIDDEN_STATES * 12 * H };
    static float batch_one[BATCH], batch_many[BATCH], states_one[STATES], states_many[STATES];
    te_context *c = NULL;
    CHECK_EQ_INT(te_context_create(model, 0, &c), TE_OK);
    if (c == NULL) {
        return;
    }
    CHECK_EQ_INT(te_context_threads(c), 1);
    run_with_threads(c, 1, batch_one, states_one);
    /* 2 threads; 3 and 7, which do not divide the work evenly; 64, more than there are items. */
    const size_t counts[] = {2, 3, 7, 64};
    for (size_t i = 0; i < COUNT(counts); i++) {
        run_with_threads(c, counts[i], batch_many, states_many);
        CHECK(memcmp(batch_one, batch_many, sizeof batch_one) == 0);
        CHECK(memcmp(states_one, states_many, sizeof states_one) == 0);
    }

    /* 0 means one thread per CPU; the same count again keeps the threads. */
    CHECK_EQ_INT(te_context_set_threads(c, 0), TE_OK);
    CHECK(te_context_threads(c) >= 1 && te_context_threads(c) <= TE_MAX_THREADS);
    CHECK_EQ_INT(te_context_set_threads(c, te_context_threads(c)), TE_OK);
    CHECK_EQ_INT(te_context_set_threads(c, TE_MAX_THREADS + 1), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_context_set_threads(NULL, 1), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_context_threads(NULL), 0);

    /* A context freed while its threads wait for work stops them. */
    CHECK_EQ_INT(te_context_set_threads(c, 3), TE_OK);
    te_context_free(c);
}

/*
 * Int8 weights, with groups of 4 and 8: the forward pass matches the
 * reference, which quantizes the input rows of int8 matrices as the library
 * does, stays close to the f32 model, and does not depend on the thread
 * count. The SIMD int8 kernels need groups of 16 or 32 and are checked
 * against the scalar one in test_kernels.
 */
static void test_quantized(void) {
    const uint32_t group_sizes[] = {4, 8};
    for (size_t g = 0; g < COUNT(group_sizes); g++) {
        fixture image_q8;
        fixture_options options = {random_weight, group_sizes[g]};
        te_model *m = NULL;
        te_context *c = NULL;
        if (fixture_build_with(&image_q8, &options) != 0) {
            FAIL("out of memory");
            return;
        }
        CHECK_EQ_INT(te_model_load_from_memory(image_q8.data, image_q8.size, &m), TE_OK);
        CHECK_EQ_INT(te_context_create(m, 0, &c), TE_OK);
        if (c != NULL) {
            const te_tensor *t = NULL;
            CHECK_EQ_INT(te_model_find_tensor(m, "encoder.layer.1.output.dense.weight", &t), TE_OK);
            CHECK(t != NULL && t->dtype == TE_DTYPE_I8);

            const int32_t ids[] = {0, 7, 8, 9, 9, 10, 15, 3, 1, 11, 6, 2};
            check_hidden_states(c, m, ids, COUNT(ids));

            float q8[H];
            float f32[H];
            CHECK_EQ_INT(te_embed(c, "hello world", 11, q8, H), TE_OK);
            CHECK_EQ_INT(te_embed(ctx, "hello world", 11, f32, H), TE_OK);
            double cosine = 0.0;
            for (size_t d = 0; d < H; d++) {
                cosine += (double)q8[d] * f32[d];
            }
            printf("int8, groups of %lu: cosine similarity with f32 %.6f\n",
                   (unsigned long)group_sizes[g], cosine);
            CHECK(cosine > 0.99);

            enum { BATCH = 5 * H, STATES = N_HIDDEN_STATES * 12 * H };
            static float batch_one[BATCH], batch_many[BATCH], states_one[STATES],
                states_many[STATES];
            run_with_threads(c, 1, batch_one, states_one);
            run_with_threads(c, 3, batch_many, states_many);
            CHECK(memcmp(batch_one, batch_many, sizeof batch_one) == 0);
            CHECK(memcmp(states_one, states_many, sizeof states_one) == 0);
        }
        te_context_free(c);
        te_model_free(m);
        fixture_free(&image_q8);
    }
}

static void test_context_arguments(void) {
    te_context *c = (te_context *)&image; /* a sentinel that must be overwritten */
    CHECK_EQ_INT(te_context_create(NULL, 0, &c), TE_ERR_INVALID_ARGUMENT);
    CHECK(c == NULL);
    CHECK_EQ_INT(te_context_create(model, 0, NULL), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_context_create(model, 1, &c), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_context_create(model, MAX_TOKENS + 1, &c), TE_ERR_INVALID_ARGUMENT);
    CHECK(c == NULL);
    CHECK_EQ_INT(te_context_create(model, 2, &c), TE_OK);
    CHECK_EQ_INT(te_context_max_tokens(c), 2);
    te_context_free(c);

    CHECK_EQ_INT(te_context_max_tokens(ctx), MAX_TOKENS);
    CHECK_EQ_INT(te_context_max_tokens(NULL), 0);
    const char *kernels = te_context_kernels(ctx);
    CHECK(strcmp(kernels, "scalar") == 0 || strcmp(kernels, "avx2") == 0 ||
          strcmp(kernels, "avxvnni") == 0 || strcmp(kernels, "neon") == 0);
    CHECK(strcmp(te_context_kernels(NULL), "") == 0);
    te_context_free(NULL);
}

static void test_embed_arguments(void) {
    float out[2 * H];
    const char *texts[] = {"hello", NULL};
    size_t sizes[] = {5, 0};

    CHECK_EQ_INT(te_embed(NULL, "hello", 5, out, H), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_embed(ctx, "hello", 5, NULL, H), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_embed(ctx, "hello", 5, out, H - 1), TE_ERR_BUFFER_TOO_SMALL);
    CHECK_EQ_INT(te_embed(ctx, NULL, 1, out, H), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_embed(ctx, "\xff", 1, out, H), TE_ERR_INVALID_ARGUMENT);

    CHECK_EQ_INT(te_embed_batch(ctx, texts, sizes, 2, out, 2 * H), TE_OK);
    CHECK_EQ_INT(te_embed_batch(ctx, texts, sizes, 2, out, 2 * H - 1), TE_ERR_BUFFER_TOO_SMALL);
    CHECK_EQ_INT(te_embed_batch(ctx, NULL, sizes, 2, out, 2 * H), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_embed_batch(ctx, texts, NULL, 2, out, 2 * H), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_embed_batch(NULL, texts, sizes, 2, out, 2 * H), TE_ERR_INVALID_ARGUMENT);
    sizes[1] = 3; /* NULL text with a size */
    CHECK_EQ_INT(te_embed_batch(ctx, texts, sizes, 2, out, 2 * H), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_embed_batch(ctx, texts, sizes, (size_t)-1 / 4, out, 2 * H),
                 TE_ERR_INVALID_ARGUMENT);
}

static void test_hidden_states_arguments(void) {
    static float out[N_HIDDEN_STATES * MAX_TOKENS * H];
    const size_t size = COUNT(out);
    const int32_t ids[] = {0, 4, 2};
    const int32_t too_big[] = {0, FX_VOCAB_SIZE, 2};
    const int32_t negative[] = {0, -1, 2};
    int32_t too_many[MAX_TOKENS + 1] = {0};

    CHECK_EQ_INT(te_hidden_states(NULL, ids, 3, out, size), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_hidden_states(ctx, NULL, 3, out, size), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_hidden_states(ctx, ids, 3, NULL, size), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_hidden_states(ctx, ids, 0, out, size), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_hidden_states(ctx, too_big, 3, out, size), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_hidden_states(ctx, negative, 3, out, size), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_hidden_states(ctx, too_many, MAX_TOKENS + 1, out, size),
                 TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_hidden_states(ctx, too_many, MAX_TOKENS, out, size), TE_OK);
    CHECK_EQ_INT(te_hidden_states(ctx, ids, 3, out, N_HIDDEN_STATES * 3 * H - 1),
                 TE_ERR_BUFFER_TOO_SMALL);
    CHECK_EQ_INT(te_hidden_states(ctx, ids, 3, out, N_HIDDEN_STATES * 3 * H), TE_OK);
}

int main(void) {
    fixture_options options = {random_weight, 0};
    if (fixture_build_with(&image, &options) != 0) {
        FAIL("out of memory");
        return TEST_EXIT_CODE();
    }
    CHECK_EQ_INT(te_model_load_from_memory(image.data, image.size, &model), TE_OK);
    CHECK_EQ_INT(te_context_create(model, 0, &ctx), TE_OK);
    if (model != NULL && ctx != NULL) {
        test_hidden_states();
        test_embed();
        test_batch();
        test_truncation();
        test_position_offset();
        test_context_arguments();
        test_embed_arguments();
        test_hidden_states_arguments();
        test_threads();
        test_quantized();
    }
    te_context_free(ctx);
    te_model_free(model);
    fixture_free(&image);
    return TEST_EXIT_CODE();
}
