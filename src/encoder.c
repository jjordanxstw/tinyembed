/*
 * The forward pass of a BERT encoder in fp32: embeddings, self-attention and
 * feed-forward blocks, mean pooling and L2 normalization. The math, shapes
 * and memory layout are described in docs/forward-pass.md.
 *
 * Everything the forward pass writes lives in one block of memory per
 * context, divided at creation time; running the model does not allocate.
 * Several sequences can share a pass: their tokens are packed one after
 * another, and attention only looks at tokens of the same sequence.
 *
 * With more than one thread, each step is a parallel loop over items that do
 * not depend on each other (output columns, attention rows, token rows), so
 * the results do not depend on the number of threads.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels.h"
#include "platform.h"
#include "thread_pool.h"
#include "tinyembed/tinyembed.h"

/* Alignment of every buffer in a context, a cache line and the widest SIMD register. */
#define ARENA_ALIGNMENT 64u

/* Tensors of one encoder block, in the order of layer_tensor_names. */
enum {
    QUERY_WEIGHT,
    QUERY_BIAS,
    KEY_WEIGHT,
    KEY_BIAS,
    VALUE_WEIGHT,
    VALUE_BIAS,
    ATTENTION_OUTPUT_WEIGHT,
    ATTENTION_OUTPUT_BIAS,
    ATTENTION_NORM_WEIGHT,
    ATTENTION_NORM_BIAS,
    INTERMEDIATE_WEIGHT,
    INTERMEDIATE_BIAS,
    OUTPUT_WEIGHT,
    OUTPUT_BIAS,
    OUTPUT_NORM_WEIGHT,
    OUTPUT_NORM_BIAS,
    N_LAYER_TENSORS
};

/* Names of the tensors after "encoder.layer.N.", as in the Hugging Face BertLayer. */
static const char *const layer_tensor_names[N_LAYER_TENSORS] = {
    "attention.self.query.weight",
    "attention.self.query.bias",
    "attention.self.key.weight",
    "attention.self.key.bias",
    "attention.self.value.weight",
    "attention.self.value.bias",
    "attention.output.dense.weight",
    "attention.output.dense.bias",
    "attention.output.LayerNorm.weight",
    "attention.output.LayerNorm.bias",
    "intermediate.dense.weight",
    "intermediate.dense.bias",
    "output.dense.weight",
    "output.dense.bias",
    "output.LayerNorm.weight",
    "output.LayerNorm.bias",
};

/*
 * A weight tensor: f32, or, for matrices of a version 2 file, int8 where
 * q8[r][c] stands for q8[r][c] * scales[r][c / group_size].
 */
typedef struct weight {
    const float *f32; /* NULL when quantized */
    const int8_t *q8;
    const float *scales;
    size_t group_size;
} weight;

typedef struct layer_weights {
    weight w[N_LAYER_TENSORS];
} layer_weights;

struct te_context {
    const te_model *model;
    const te_model_config *config;
    size_t max_tokens;

    weight word_embeddings;             /* vocab_size x hidden, f32 or int8 */
    const float *position_embeddings;   /* max_positions x hidden */
    const float *token_type_embeddings; /* type_vocab_size x hidden; only row 0 is used */
    const float *embedding_norm_weight, *embedding_norm_bias;
    layer_weights *layers; /* n_layers */

    /* Activations, each max_tokens rows of the given width. */
    float *hidden;       /* hidden: the input and output of each block */
    float *query;        /* hidden */
    float *key;          /* hidden */
    float *value;        /* hidden */
    float *attention;    /* hidden: attention output of all heads, before the output projection */
    float *residual;     /* hidden: output of the attention sub-block */
    float *intermediate; /* intermediate_size */

    int32_t *ids;       /* max_tokens: token IDs of the sequences in a pass, back to back */
    size_t *lengths;    /* max_tokens: length of each sequence in a pass */
    size_t *row_start;  /* max_tokens: first row of the sequence that holds each row */
    size_t *row_length; /* max_tokens: length of the sequence that holds each row */
    int32_t *text_ids;  /* max_tokens: IDs of one text while it is tokenized */

    void *memory; /* the allocation that holds the arena */

    const te_kernels *kernels; /* scalar or SIMD, chosen for the CPU */
    size_t n_threads;
    te_thread_pool *pool; /* NULL with one thread */
    float *scores;        /* n_threads x max_tokens: attention weights of one query per thread */
    /* The input rows of an int8 matrix multiply, quantized (te_quantize_q8); NULL without int8. */
    int8_t *q8_rows;  /* max_tokens x widest input row */
    float *q8_scales; /* max_tokens x most groups in an input row */
};

/* ---- Arena ------------------------------------------------------------------ */

/*
 * Divides one block of memory into aligned buffers. With base == NULL it only
 * adds up the size, so the same code measures the block and then divides it.
 */
typedef struct arena {
    unsigned char *base;
    size_t used;
    int overflow;
} arena;

static void *arena_take(arena *a, size_t count, size_t element_size) {
    size_t start = (a->used + ARENA_ALIGNMENT - 1) / ARENA_ALIGNMENT * ARENA_ALIGNMENT;
    if (start < a->used || (element_size != 0 && count > (SIZE_MAX - start) / element_size)) {
        a->overflow = 1;
        return NULL;
    }
    a->used = start + count * element_size;
    return a->base != NULL ? a->base + start : NULL;
}

/* Multiplies two sizes, setting the arena's overflow flag if the product does not fit. */
static size_t arena_mul(arena *a, size_t x, size_t y) {
    if (y != 0 && x > SIZE_MAX / y) {
        a->overflow = 1;
        return 0;
    }
    return x * y;
}

/* Lays out every buffer of the context in `a`. */
static void layout(te_context *ctx, arena *a) {
    const size_t t = ctx->max_tokens;
    const size_t hidden = arena_mul(a, t, ctx->config->hidden_size);
    const size_t intermediate = arena_mul(a, t, ctx->config->intermediate_size);

    ctx->layers = arena_take(a, ctx->config->n_layers, sizeof *ctx->layers);
    ctx->hidden = arena_take(a, hidden, sizeof(float));
    ctx->query = arena_take(a, hidden, sizeof(float));
    ctx->key = arena_take(a, hidden, sizeof(float));
    ctx->value = arena_take(a, hidden, sizeof(float));
    ctx->attention = arena_take(a, hidden, sizeof(float));
    ctx->residual = arena_take(a, hidden, sizeof(float));
    ctx->intermediate = arena_take(a, intermediate, sizeof(float));
    ctx->ids = arena_take(a, t, sizeof(int32_t));
    ctx->lengths = arena_take(a, t, sizeof(size_t));
    ctx->row_start = arena_take(a, t, sizeof(size_t));
    ctx->row_length = arena_take(a, t, sizeof(size_t));
    ctx->text_ids = arena_take(a, t, sizeof(int32_t));
}

/* ---- Weights ---------------------------------------------------------------- */

/*
 * Finds a weight, f32 or int8 with its "<name>.scale" tensor. The loader has
 * already checked shapes, dtypes and scales; this only resolves pointers.
 */
static te_status find_weight(const te_model *model, const char *name, weight *out) {
    const te_tensor *t = NULL;
    memset(out, 0, sizeof *out);
    if (te_model_find_tensor(model, name, &t) != TE_OK) {
        return TE_ERR_BAD_MODEL;
    }
    if (t->dtype == TE_DTYPE_F32) {
        out->f32 = t->data;
        return TE_OK;
    }
    char scale_name[96];
    const te_tensor *scales = NULL;
    snprintf(scale_name, sizeof scale_name, "%s.scale", name);
    if (t->dtype != TE_DTYPE_I8 || t->n_dims != 2 ||
        te_model_find_tensor(model, scale_name, &scales) != TE_OK || scales->n_dims != 2) {
        return TE_ERR_BAD_MODEL;
    }
    out->q8 = t->data;
    out->scales = scales->data;
    out->group_size = t->shape[1] / scales->shape[1];
    return TE_OK;
}

/* Finds an f32 vector or matrix that is never quantized. */
static const float *f32_weight(const te_model *model, const char *name) {
    weight w;
    return find_weight(model, name, &w) == TE_OK ? w.f32 : NULL;
}

static te_status find_weights(te_context *ctx) {
    const te_model *m = ctx->model;
    if (find_weight(m, "embeddings.word_embeddings.weight", &ctx->word_embeddings) != TE_OK) {
        return TE_ERR_BAD_MODEL;
    }
    ctx->position_embeddings = f32_weight(m, "embeddings.position_embeddings.weight");
    ctx->token_type_embeddings = f32_weight(m, "embeddings.token_type_embeddings.weight");
    ctx->embedding_norm_weight = f32_weight(m, "embeddings.LayerNorm.weight");
    ctx->embedding_norm_bias = f32_weight(m, "embeddings.LayerNorm.bias");
    if (ctx->position_embeddings == NULL || ctx->token_type_embeddings == NULL ||
        ctx->embedding_norm_weight == NULL || ctx->embedding_norm_bias == NULL) {
        return TE_ERR_BAD_MODEL;
    }

    for (uint32_t i = 0; i < ctx->config->n_layers; i++) {
        for (size_t j = 0; j < N_LAYER_TENSORS; j++) {
            char name[96];
            snprintf(name, sizeof name, "encoder.layer.%lu.%s", (unsigned long)i,
                     layer_tensor_names[j]);
            if (find_weight(m, name, &ctx->layers[i].w[j]) != TE_OK) {
                return TE_ERR_BAD_MODEL;
            }
        }
    }
    return TE_OK;
}

/* ---- Context ---------------------------------------------------------------- */

te_status te_context_create(const te_model *model, size_t max_tokens, te_context **out_ctx) {
    if (out_ctx == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    *out_ctx = NULL;
    if (model == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    const te_model_config *config = te_model_get_config(model);
    const size_t limit = (size_t)config->max_positions - config->position_offset;
    if (max_tokens == 0) {
        max_tokens = limit;
    }
    if (max_tokens < 2 || max_tokens > limit) {
        return TE_ERR_INVALID_ARGUMENT;
    }

    te_context *ctx = calloc(1, sizeof *ctx);
    if (ctx == NULL) {
        return TE_ERR_OUT_OF_MEMORY;
    }
    ctx->model = model;
    ctx->config = config;
    ctx->max_tokens = max_tokens;
    ctx->kernels = te_kernels_select();

    arena a = {NULL, 0, 0};
    layout(ctx, &a);
    if (a.overflow || a.used > SIZE_MAX - ARENA_ALIGNMENT) {
        te_context_free(ctx);
        return TE_ERR_OUT_OF_MEMORY;
    }
    ctx->memory = malloc(a.used + ARENA_ALIGNMENT);
    if (ctx->memory == NULL) {
        te_context_free(ctx);
        return TE_ERR_OUT_OF_MEMORY;
    }
    uintptr_t misalignment = (uintptr_t)ctx->memory % ARENA_ALIGNMENT;
    a.base = (unsigned char *)ctx->memory + (misalignment ? ARENA_ALIGNMENT - misalignment : 0);
    a.used = 0;
    layout(ctx, &a);

    te_status status = find_weights(ctx);
    if (status == TE_OK) {
        /* Room for the quantized input rows of the widest int8 matrix, if there is one. */
        size_t widest = 0, most_groups = 0;
        for (size_t j = 0; j < N_LAYER_TENSORS; j++) {
            const weight *w = &ctx->layers[0].w[j];
            if (w->q8 != NULL) {
                size_t in_dim =
                    j == OUTPUT_WEIGHT ? config->intermediate_size : config->hidden_size;
                widest = in_dim > widest ? in_dim : widest;
                most_groups =
                    in_dim / w->group_size > most_groups ? in_dim / w->group_size : most_groups;
            }
        }
        if (widest > 0) {
            ctx->q8_rows = malloc(ctx->max_tokens * widest);
            ctx->q8_scales = malloc(ctx->max_tokens * most_groups * sizeof *ctx->q8_scales);
            if (ctx->q8_rows == NULL || ctx->q8_scales == NULL) {
                status = TE_ERR_OUT_OF_MEMORY;
            }
        }
    }
    if (status == TE_OK) {
        status = te_context_set_threads(ctx, 1);
    }
    if (status != TE_OK) {
        te_context_free(ctx);
        return status;
    }
    *out_ctx = ctx;
    return TE_OK;
}

void te_context_free(te_context *ctx) {
    if (ctx == NULL) {
        return;
    }
    te_thread_pool_free(ctx->pool);
    free(ctx->scores);
    free(ctx->q8_rows);
    free(ctx->q8_scales);
    free(ctx->memory);
    free(ctx);
}

size_t te_context_max_tokens(const te_context *ctx) {
    return ctx != NULL ? ctx->max_tokens : 0;
}

/* Replaces the pool and the per-thread score rows for `n_threads` threads. */
static te_status start_threads(te_context *ctx, size_t n_threads) {
    te_thread_pool_free(ctx->pool);
    free(ctx->scores);
    ctx->pool = NULL;
    ctx->n_threads = 1;
    ctx->scores = calloc(n_threads * ctx->max_tokens, sizeof *ctx->scores);
    if (ctx->scores == NULL) {
        return TE_ERR_OUT_OF_MEMORY;
    }
    if (n_threads > 1) {
        te_status status = te_thread_pool_create(n_threads, &ctx->pool);
        if (status != TE_OK) {
            return status;
        }
    }
    ctx->n_threads = n_threads;
    return TE_OK;
}

te_status te_context_set_threads(te_context *ctx, size_t n_threads) {
    if (ctx == NULL || n_threads > TE_MAX_THREADS) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    if (n_threads == 0) {
        n_threads = te_cpu_count();
        if (n_threads > TE_MAX_THREADS) {
            n_threads = TE_MAX_THREADS;
        }
    }
    if (n_threads == ctx->n_threads && ctx->scores != NULL) {
        return TE_OK;
    }
    te_status status = start_threads(ctx, n_threads);
    if (status != TE_OK && start_threads(ctx, 1) != TE_OK) {
        return TE_ERR_OUT_OF_MEMORY;
    }
    return status;
}

size_t te_context_threads(const te_context *ctx) {
    return ctx != NULL ? ctx->n_threads : 0;
}

const char *te_context_kernels(const te_context *ctx) {
    return ctx != NULL ? ctx->kernels->name : "";
}

/* ---- Parallel loops ---------------------------------------------------------- */

/* Runs fn over items [0, n_items) on the context's threads. */
static void parallel(te_context *ctx, te_task_fn fn, void *arg, size_t n_items) {
    if (ctx->pool != NULL) {
        te_thread_pool_run(ctx->pool, fn, arg, n_items);
    } else {
        fn(arg, 0, n_items, 0);
    }
}

typedef struct linear_job {
    te_context *ctx;
    const te_kernels *kernels;
    float *y;
    const float *x;
    const weight *w;
    const float *bias;
    size_t rows, in_dim, out_dim;
} linear_job;

static void linear_task(void *arg, size_t begin, size_t end, size_t thread) {
    (void)thread;
    const linear_job *j = arg;
    if (j->w->q8 != NULL) {
        te_linear_q8_with(j->kernels, j->y, j->ctx->q8_rows, j->ctx->q8_scales, j->w->q8,
                          j->w->scales, j->w->group_size, j->bias, j->rows, j->in_dim, j->out_dim,
                          begin, end);
    } else {
        te_linear_with(j->kernels, j->y, j->x, j->w->f32, j->bias, j->rows, j->in_dim, j->out_dim,
                       begin, end);
    }
}

/* Quantizes rows [begin, end) of an int8 matrix multiply's input. */
static void quantize_task(void *arg, size_t begin, size_t end, size_t thread) {
    (void)thread;
    const linear_job *j = arg;
    const size_t n_groups = j->in_dim / j->w->group_size;
    te_quantize_q8(j->ctx->q8_rows + begin * j->in_dim, j->ctx->q8_scales + begin * n_groups,
                   j->x + begin * j->in_dim, end - begin, j->in_dim, j->w->group_size);
}

/*
 * y = x W^T + bias, with the output columns split across threads. For int8
 * weights, the rows of x are first quantized to int8 (split by rows), and
 * the matrix multiply works on integers.
 */
static void linear(te_context *ctx, float *y, const float *x, const weight *w, const float *bias,
                   size_t rows, size_t in_dim, size_t out_dim) {
    linear_job job = {ctx, ctx->kernels, y, x, w, bias, rows, in_dim, out_dim};
    if (w->q8 != NULL) {
        parallel(ctx, quantize_task, &job, rows);
    }
    parallel(ctx, linear_task, &job, out_dim);
}

typedef struct norm_job {
    float *x;
    const float *residual, *gamma, *beta;
    size_t dim;
    float eps;
} norm_job;

static void add_norm_task(void *arg, size_t begin, size_t end, size_t thread) {
    const norm_job *j = arg;
    (void)thread;
    te_add(j->x + begin * j->dim, j->residual + begin * j->dim, (end - begin) * j->dim);
    te_layer_norm(j->x + begin * j->dim, j->gamma, j->beta, end - begin, j->dim, j->eps);
}

/* x = LayerNorm(x + residual), row by row, with the rows split across threads. */
static void add_norm(te_context *ctx, float *x, const float *residual, const float *gamma,
                     const float *beta, size_t rows) {
    norm_job job = {
        x, residual, gamma, beta, ctx->config->hidden_size, ctx->config->layer_norm_eps};
    parallel(ctx, add_norm_task, &job, rows);
}

typedef struct gelu_job {
    const te_kernels *kernels;
    float *x;
    size_t dim;
} gelu_job;

static void gelu_task(void *arg, size_t begin, size_t end, size_t thread) {
    const gelu_job *j = arg;
    (void)thread;
    j->kernels->gelu(j->x + begin * j->dim, (end - begin) * j->dim);
}

/* ---- Forward pass ----------------------------------------------------------- */

/*
 * Embedding layer: word + token type 0 + position, then layer norm. Positions
 * restart at position_offset for each sequence.
 */
static void embed(te_context *ctx, const int32_t *ids, const size_t *lengths, size_t n_seqs,
                  size_t n_tokens) {
    const size_t h = ctx->config->hidden_size;
    const float *token_type = ctx->token_type_embeddings;
    size_t t = 0;
    for (size_t s = 0; s < n_seqs; s++) {
        for (size_t i = 0; i < lengths[s]; i++, t++) {
            const weight *words = &ctx->word_embeddings;
            const float *position =
                ctx->position_embeddings + (ctx->config->position_offset + i) * h;
            float *out = ctx->hidden + t * h;
            if (words->q8 != NULL) {
                const int8_t *q = words->q8 + (size_t)ids[t] * h;
                const float *scales = words->scales + (size_t)ids[t] * (h / words->group_size);
                for (size_t d = 0; d < h; d++) {
                    out[d] = (float)q[d] * scales[d / words->group_size];
                }
            } else {
                memcpy(out, words->f32 + (size_t)ids[t] * h, h * sizeof *out);
            }
            for (size_t d = 0; d < h; d++) {
                /* The order of Hugging Face's BertEmbeddings: (word + token type) + position. */
                out[d] = (out[d] + token_type[d]) + position[d];
            }
        }
    }
    te_layer_norm(ctx->hidden, ctx->embedding_norm_weight, ctx->embedding_norm_bias, n_tokens, h,
                  ctx->config->layer_norm_eps);
}

/*
 * Multi-head self-attention over ctx->query, key and value, into
 * ctx->attention, for items head * n_tokens + row. Each row attends to the
 * rows of its own sequence only: this is the attention mask of a padded
 * batch without the padding.
 */
typedef struct attention_job {
    te_context *ctx;
    size_t n_tokens;
} attention_job;

static void attention_task(void *arg, size_t begin, size_t end, size_t thread) {
    const attention_job *job = arg;
    te_context *ctx = job->ctx;
    const size_t h = ctx->config->hidden_size;
    const size_t head_size = h / ctx->config->n_heads;
    const float scale = (float)(1.0 / sqrt((double)head_size));
    float *scores = ctx->scores + thread * ctx->max_tokens;
    const te_kernels *k = ctx->kernels;

    for (size_t item = begin; item < end; item++) {
        const size_t column = item / job->n_tokens * head_size;
        const size_t i = item % job->n_tokens;
        const size_t start = ctx->row_start[i];
        const size_t n = ctx->row_length[i];
        const float *q = ctx->query + i * h + column;
        for (size_t j = 0; j < n; j++) {
            scores[j] = k->dot(q, ctx->key + (start + j) * h + column, head_size) * scale;
        }
        k->softmax(scores, n);
        float *out = ctx->attention + i * h + column;
        memset(out, 0, head_size * sizeof *out);
        for (size_t j = 0; j < n; j++) {
            k->axpy(out, scores[j], ctx->value + (start + j) * h + column, head_size);
        }
    }
}

static void attend(te_context *ctx, size_t n_tokens) {
    attention_job job = {ctx, n_tokens};
    parallel(ctx, attention_task, &job, ctx->config->n_heads * n_tokens);
}

/* One post-layer-norm encoder block, from ctx->hidden back into ctx->hidden. */
static void encoder_block(te_context *ctx, const layer_weights *layer, size_t n_tokens) {
    const size_t h = ctx->config->hidden_size;
    const size_t inter = ctx->config->intermediate_size;
    const weight *w = layer->w;

    linear(ctx, ctx->query, ctx->hidden, &w[QUERY_WEIGHT], w[QUERY_BIAS].f32, n_tokens, h, h);
    linear(ctx, ctx->key, ctx->hidden, &w[KEY_WEIGHT], w[KEY_BIAS].f32, n_tokens, h, h);
    linear(ctx, ctx->value, ctx->hidden, &w[VALUE_WEIGHT], w[VALUE_BIAS].f32, n_tokens, h, h);
    attend(ctx, n_tokens);

    /* residual = LayerNorm(attention Wo^T + bo + hidden) */
    linear(ctx, ctx->residual, ctx->attention, &w[ATTENTION_OUTPUT_WEIGHT],
           w[ATTENTION_OUTPUT_BIAS].f32, n_tokens, h, h);
    add_norm(ctx, ctx->residual, ctx->hidden, w[ATTENTION_NORM_WEIGHT].f32,
             w[ATTENTION_NORM_BIAS].f32, n_tokens);

    /* hidden = LayerNorm(GELU(residual W1^T + b1) W2^T + b2 + residual) */
    linear(ctx, ctx->intermediate, ctx->residual, &w[INTERMEDIATE_WEIGHT], w[INTERMEDIATE_BIAS].f32,
           n_tokens, h, inter);
    gelu_job gelu = {ctx->kernels, ctx->intermediate, inter};
    parallel(ctx, gelu_task, &gelu, n_tokens);
    linear(ctx, ctx->hidden, ctx->intermediate, &w[OUTPUT_WEIGHT], w[OUTPUT_BIAS].f32, n_tokens,
           inter, h);
    add_norm(ctx, ctx->hidden, ctx->residual, w[OUTPUT_NORM_WEIGHT].f32, w[OUTPUT_NORM_BIAS].f32,
             n_tokens);
}

/*
 * Runs the encoder on `n_seqs` sequences whose IDs are packed back to back
 * in `ids` (n_tokens in all, at most max_tokens, each sequence at most the
 * model's limit). The final token vectors are left in ctx->hidden. If
 * `layers` is not NULL it receives the hidden states after the embeddings
 * and after each block, n_tokens * hidden_size floats each.
 */
static void forward(te_context *ctx, const int32_t *ids, const size_t *lengths, size_t n_seqs,
                    size_t n_tokens, float *layers) {
    const size_t layer_size = n_tokens * ctx->config->hidden_size;
    size_t row = 0;
    for (size_t s = 0; s < n_seqs; s++) {
        for (size_t i = 0; i < lengths[s]; i++) {
            ctx->row_start[row + i] = row;
            ctx->row_length[row + i] = lengths[s];
        }
        row += lengths[s];
    }
    embed(ctx, ids, lengths, n_seqs, n_tokens);
    if (layers != NULL) {
        memcpy(layers, ctx->hidden, layer_size * sizeof *layers);
    }
    for (uint32_t i = 0; i < ctx->config->n_layers; i++) {
        encoder_block(ctx, &ctx->layers[i], n_tokens);
        if (layers != NULL) {
            memcpy(layers + (i + 1) * layer_size, ctx->hidden, layer_size * sizeof *layers);
        }
    }
}

/* Mean of each sequence's final token vectors, divided by its L2 norm. */
static void pool(const te_context *ctx, const size_t *lengths, size_t n_seqs, float *out) {
    const size_t h = ctx->config->hidden_size;
    size_t start = 0;
    for (size_t s = 0; s < n_seqs; s++) {
        float *embedding = out + s * h;
        for (size_t d = 0; d < h; d++) {
            double sum = 0.0;
            for (size_t i = 0; i < lengths[s]; i++) {
                sum += ctx->hidden[(start + i) * h + d];
            }
            embedding[d] = (float)(sum / (double)lengths[s]);
        }
        te_l2_normalize(embedding, h);
        start += lengths[s];
    }
}

/* ---- Public entry points ---------------------------------------------------- */

/*
 * Tokenizes a text into ctx->text_ids, keeping the first max_tokens - 1 IDs
 * and the end-of-sequence token when it is too long, as Hugging Face's
 * truncation does.
 */
static te_status tokenize_truncated(te_context *ctx, const char *text, size_t text_size,
                                    size_t *n_ids) {
    te_status status =
        te_tokenize(ctx->model, text, text_size, ctx->text_ids, ctx->max_tokens, n_ids);
    if (status == TE_ERR_BUFFER_TOO_SMALL) {
        ctx->text_ids[ctx->max_tokens - 1] = (int32_t)ctx->config->eos_id;
        *n_ids = ctx->max_tokens;
        status = TE_OK;
    }
    return status;
}

te_status te_embed(te_context *ctx, const char *text, size_t text_size, float *embedding,
                   size_t embedding_size) {
    return te_embed_batch(ctx, &text, &text_size, 1, embedding, embedding_size);
}

te_status te_embed_batch(te_context *ctx, const char *const *texts, const size_t *text_sizes,
                         size_t n_texts, float *embeddings, size_t embeddings_size) {
    if (ctx == NULL || (n_texts > 0 && (texts == NULL || text_sizes == NULL))) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    const size_t h = ctx->config->hidden_size;
    if (n_texts > SIZE_MAX / h) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    if (embeddings_size < n_texts * h) {
        return TE_ERR_BUFFER_TOO_SMALL;
    }
    if (embeddings == NULL && n_texts > 0) {
        return TE_ERR_INVALID_ARGUMENT;
    }

    size_t first = 0;    /* first text of the pass being filled */
    size_t n_seqs = 0;   /* texts in that pass */
    size_t n_tokens = 0; /* tokens in that pass */
    for (size_t i = 0; i < n_texts; i++) {
        if (texts[i] == NULL && text_sizes[i] > 0) {
            return TE_ERR_INVALID_ARGUMENT;
        }
        size_t n_ids = 0;
        te_status status = tokenize_truncated(ctx, texts[i], text_sizes[i], &n_ids);
        if (status != TE_OK) {
            return status;
        }
        if (n_tokens + n_ids > ctx->max_tokens) {
            forward(ctx, ctx->ids, ctx->lengths, n_seqs, n_tokens, NULL);
            pool(ctx, ctx->lengths, n_seqs, embeddings + first * h);
            first = i;
            n_seqs = 0;
            n_tokens = 0;
        }
        memcpy(ctx->ids + n_tokens, ctx->text_ids, n_ids * sizeof *ctx->ids);
        ctx->lengths[n_seqs++] = n_ids;
        n_tokens += n_ids;
    }
    if (n_seqs > 0) {
        forward(ctx, ctx->ids, ctx->lengths, n_seqs, n_tokens, NULL);
        pool(ctx, ctx->lengths, n_seqs, embeddings + first * h);
    }
    return TE_OK;
}

te_status te_hidden_states(te_context *ctx, const int32_t *ids, size_t n_ids, float *hidden_states,
                           size_t hidden_states_size) {
    if (ctx == NULL || ids == NULL || hidden_states == NULL || n_ids == 0 ||
        n_ids > ctx->max_tokens) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < n_ids; i++) {
        if (ids[i] < 0 || (uint32_t)ids[i] >= ctx->config->vocab_size) {
            return TE_ERR_INVALID_ARGUMENT;
        }
    }
    /* n_ids * hidden_size fits: the context holds that many floats. */
    const size_t layer_size = n_ids * ctx->config->hidden_size;
    const size_t n_layers = (size_t)ctx->config->n_layers + 1;
    if (layer_size > SIZE_MAX / n_layers) {
        return TE_ERR_BUFFER_TOO_SMALL;
    }
    if (hidden_states_size < n_layers * layer_size) {
        return TE_ERR_BUFFER_TOO_SMALL;
    }
    const size_t length = n_ids;
    forward(ctx, ids, &length, 1, n_ids, hidden_states);
    return TE_OK;
}
