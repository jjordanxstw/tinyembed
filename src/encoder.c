/*
 * The forward pass of a BERT encoder in fp32: embeddings, self-attention and
 * feed-forward blocks, mean pooling and L2 normalization. The math, shapes
 * and memory layout are described in docs/forward-pass.md.
 *
 * Everything the forward pass writes lives in one block of memory per
 * context, divided at creation time; running the model does not allocate.
 * Several sequences can share a pass: their tokens are packed one after
 * another, and attention only looks at tokens of the same sequence.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels.h"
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

typedef struct layer_weights {
    const float *w[N_LAYER_TENSORS];
} layer_weights;

struct te_context {
    const te_model *model;
    const te_model_config *config;
    size_t max_tokens;

    const float *word_embeddings;       /* vocab_size x hidden */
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
    float *scores;       /* max_tokens: attention weights of one query */

    int32_t *ids;      /* max_tokens: token IDs of the sequences in a pass, back to back */
    size_t *lengths;   /* max_tokens: length of each sequence in a pass */
    int32_t *text_ids; /* max_tokens: IDs of one text while it is tokenized */

    void *memory; /* the allocation that holds the arena */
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
    ctx->scores = arena_take(a, t, sizeof(float));
    ctx->ids = arena_take(a, t, sizeof(int32_t));
    ctx->lengths = arena_take(a, t, sizeof(size_t));
    ctx->text_ids = arena_take(a, t, sizeof(int32_t));
}

/* ---- Weights ---------------------------------------------------------------- */

/* Finds an f32 tensor; the loader has already checked its shape. */
static const float *weight(const te_model *model, const char *name) {
    const te_tensor *t = NULL;
    if (te_model_find_tensor(model, name, &t) != TE_OK || t->dtype != TE_DTYPE_F32) {
        return NULL;
    }
    return t->data;
}

static te_status find_weights(te_context *ctx) {
    const te_model *m = ctx->model;
    ctx->word_embeddings = weight(m, "embeddings.word_embeddings.weight");
    ctx->position_embeddings = weight(m, "embeddings.position_embeddings.weight");
    ctx->token_type_embeddings = weight(m, "embeddings.token_type_embeddings.weight");
    ctx->embedding_norm_weight = weight(m, "embeddings.LayerNorm.weight");
    ctx->embedding_norm_bias = weight(m, "embeddings.LayerNorm.bias");
    if (ctx->word_embeddings == NULL || ctx->position_embeddings == NULL ||
        ctx->token_type_embeddings == NULL || ctx->embedding_norm_weight == NULL ||
        ctx->embedding_norm_bias == NULL) {
        return TE_ERR_BAD_MODEL;
    }

    for (uint32_t i = 0; i < ctx->config->n_layers; i++) {
        for (size_t j = 0; j < N_LAYER_TENSORS; j++) {
            char name[96];
            snprintf(name, sizeof name, "encoder.layer.%lu.%s", (unsigned long)i,
                     layer_tensor_names[j]);
            ctx->layers[i].w[j] = weight(m, name);
            if (ctx->layers[i].w[j] == NULL) {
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
    free(ctx->memory);
    free(ctx);
}

size_t te_context_max_tokens(const te_context *ctx) {
    return ctx != NULL ? ctx->max_tokens : 0;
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
            const float *word = ctx->word_embeddings + (size_t)ids[t] * h;
            const float *position =
                ctx->position_embeddings + (ctx->config->position_offset + i) * h;
            float *out = ctx->hidden + t * h;
            for (size_t d = 0; d < h; d++) {
                /* The order of Hugging Face's BertEmbeddings: (word + token type) + position. */
                out[d] = (word[d] + token_type[d]) + position[d];
            }
        }
    }
    te_layer_norm(ctx->hidden, ctx->embedding_norm_weight, ctx->embedding_norm_bias, n_tokens, h,
                  ctx->config->layer_norm_eps);
}

/*
 * Multi-head self-attention over ctx->query, key and value, into
 * ctx->attention. Each token attends to the tokens of its own sequence only:
 * this is the attention mask of a padded batch without the padding.
 */
static void attend(te_context *ctx, const size_t *lengths, size_t n_seqs) {
    const size_t h = ctx->config->hidden_size;
    const size_t head_size = h / ctx->config->n_heads;
    const float scale = (float)(1.0 / sqrt((double)head_size));
    float *scores = ctx->scores;

    size_t start = 0;
    for (size_t s = 0; s < n_seqs; s++) {
        const size_t n = lengths[s];
        for (size_t head = 0; head < ctx->config->n_heads; head++) {
            const size_t column = head * head_size;
            for (size_t i = 0; i < n; i++) {
                const float *q = ctx->query + (start + i) * h + column;
                for (size_t j = 0; j < n; j++) {
                    scores[j] = te_dot(q, ctx->key + (start + j) * h + column, head_size) * scale;
                }
                te_softmax(scores, n);
                float *out = ctx->attention + (start + i) * h + column;
                memset(out, 0, head_size * sizeof *out);
                for (size_t j = 0; j < n; j++) {
                    te_axpy(out, scores[j], ctx->value + (start + j) * h + column, head_size);
                }
            }
        }
        start += n;
    }
}

/* One post-layer-norm encoder block, from ctx->hidden back into ctx->hidden. */
static void encoder_block(te_context *ctx, const layer_weights *layer, const size_t *lengths,
                          size_t n_seqs, size_t n_tokens) {
    const size_t h = ctx->config->hidden_size;
    const size_t inter = ctx->config->intermediate_size;
    const float eps = ctx->config->layer_norm_eps;
    const float *const *w = layer->w;

    te_linear(ctx->query, ctx->hidden, w[QUERY_WEIGHT], w[QUERY_BIAS], n_tokens, h, h);
    te_linear(ctx->key, ctx->hidden, w[KEY_WEIGHT], w[KEY_BIAS], n_tokens, h, h);
    te_linear(ctx->value, ctx->hidden, w[VALUE_WEIGHT], w[VALUE_BIAS], n_tokens, h, h);
    attend(ctx, lengths, n_seqs);

    /* residual = LayerNorm(attention Wo^T + bo + hidden) */
    te_linear(ctx->residual, ctx->attention, w[ATTENTION_OUTPUT_WEIGHT], w[ATTENTION_OUTPUT_BIAS],
              n_tokens, h, h);
    te_add(ctx->residual, ctx->hidden, n_tokens * h);
    te_layer_norm(ctx->residual, w[ATTENTION_NORM_WEIGHT], w[ATTENTION_NORM_BIAS], n_tokens, h,
                  eps);

    /* hidden = LayerNorm(GELU(residual W1^T + b1) W2^T + b2 + residual) */
    te_linear(ctx->intermediate, ctx->residual, w[INTERMEDIATE_WEIGHT], w[INTERMEDIATE_BIAS],
              n_tokens, h, inter);
    te_gelu(ctx->intermediate, n_tokens * inter);
    te_linear(ctx->hidden, ctx->intermediate, w[OUTPUT_WEIGHT], w[OUTPUT_BIAS], n_tokens, inter, h);
    te_add(ctx->hidden, ctx->residual, n_tokens * h);
    te_layer_norm(ctx->hidden, w[OUTPUT_NORM_WEIGHT], w[OUTPUT_NORM_BIAS], n_tokens, h, eps);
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
    embed(ctx, ids, lengths, n_seqs, n_tokens);
    if (layers != NULL) {
        memcpy(layers, ctx->hidden, layer_size * sizeof *layers);
    }
    for (uint32_t i = 0; i < ctx->config->n_layers; i++) {
        encoder_block(ctx, &ctx->layers[i], lengths, n_seqs, n_tokens);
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
