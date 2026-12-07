/*
 * tinyembed: dependency-free text embedding inference in C.
 *
 * Every function declared with TINYEMBED_EXPORT, every type and every
 * constant here is public API. docs/abi.md says which changes each kind of
 * release may make; before version 1.0 a minor release may break the API.
 * docs/architecture.md describes the design.
 */
#ifndef TINYEMBED_TINYEMBED_H
#define TINYEMBED_TINYEMBED_H

#include <stddef.h>
#include <stdint.h>

#include "tinyembed/export.h"
#include "tinyembed/version.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Result of every fallible function. TE_OK is zero, so `if (status)` tests
 * for an error. The numeric values are part of the API and never change.
 */
typedef enum te_status {
    TE_OK = 0,
    /* A required pointer was NULL or an argument was outside its range. */
    TE_ERR_INVALID_ARGUMENT = 1,
    /* A memory allocation failed. */
    TE_ERR_OUT_OF_MEMORY = 2,
    /* The file could not be opened, read or memory-mapped. */
    TE_ERR_IO = 3,
    /* The data does not start with the expected magic bytes. */
    TE_ERR_BAD_MAGIC = 4,
    /* The file format version is not supported by this library. */
    TE_ERR_UNSUPPORTED_VERSION = 5,
    /* The data is shorter than its header says it should be. */
    TE_ERR_TRUNCATED = 6,
    /* A header field is invalid. */
    TE_ERR_BAD_HEADER = 7,
    /* An offset or size points outside the data. */
    TE_ERR_OUT_OF_BOUNDS = 8,
    /* An offset does not have the required alignment. */
    TE_ERR_MISALIGNED = 9,
    /* Two regions of the data overlap. */
    TE_ERR_OVERLAP = 10,
    /* A tensor table entry is malformed. */
    TE_ERR_BAD_TENSOR = 11,
    /* The model's settings, tensors or vocabulary are inconsistent. */
    TE_ERR_BAD_MODEL = 12,
    /* The data is well formed but uses a feature this build does not support. */
    TE_ERR_UNSUPPORTED = 13,
    /* A lookup found nothing. */
    TE_ERR_NOT_FOUND = 14,
    /* The output buffer is too small; the required size is reported. */
    TE_ERR_BUFFER_TOO_SMALL = 15,
    /* A thread could not be started. */
    TE_ERR_THREAD = 16
} te_status;

/* Element type of a tensor. The numeric values match the .temb file format. */
typedef enum te_dtype {
    TE_DTYPE_F32 = 0, /* IEEE 754 binary32 */
    TE_DTYPE_F16 = 1, /* IEEE 754 binary16 */
    TE_DTYPE_I32 = 2, /* two's complement 32-bit integer */
    TE_DTYPE_I8 = 3,  /* two's complement 8-bit integer */
    TE_DTYPE_U8 = 4   /* unsigned 8-bit integer, also used for raw bytes */
} te_dtype;

/* Maximum number of dimensions of a tensor. */
#define TE_MAX_DIMS 4

/* Model architecture. */
typedef enum te_arch {
    /* BERT-style encoder: post-layer-norm blocks, learned absolute positions. */
    TE_ARCH_BERT = 1
} te_arch;

/* Activation function of the feed-forward blocks. */
typedef enum te_activation {
    TE_ACTIVATION_GELU = 1 /* exact GELU, x * Phi(x), using erf */
} te_activation;

/* How token vectors are combined into one embedding. */
typedef enum te_pooling {
    TE_POOLING_MEAN = 1 /* mean over the tokens of the sequence */
} te_pooling;

/* Tokenizer algorithm. */
typedef enum te_tokenizer_type { TE_TOKENIZER_SENTENCEPIECE_UNIGRAM = 1 } te_tokenizer_type;

/* Bits of te_model_config.tokenizer_flags (SentencePiece normalizer settings). */
#define TE_TOKENIZER_ADD_DUMMY_PREFIX 0x1u         /* prepend a space to the input */
#define TE_TOKENIZER_REMOVE_EXTRA_WHITESPACES 0x2u /* trim and collapse whitespace */
#define TE_TOKENIZER_ESCAPE_WHITESPACES 0x4u       /* write spaces as U+2581 */

/*
 * Hyperparameters of a loaded model, read from the file header. The loader
 * checks that they are consistent with each other and with the tensors.
 */
typedef struct te_model_config {
    te_arch arch;
    uint32_t n_layers;          /* number of encoder blocks */
    uint32_t hidden_size;       /* width of the token vectors */
    uint32_t n_heads;           /* attention heads; divides hidden_size */
    uint32_t intermediate_size; /* width of the feed-forward layer */
    uint32_t vocab_size;        /* rows of the word embedding matrix */
    uint32_t max_positions;     /* rows of the position embedding matrix */
    uint32_t type_vocab_size;   /* rows of the token type embedding matrix */
    uint32_t position_offset;   /* position ID of the first token */
    float layer_norm_eps;       /* epsilon added to the variance in layer norm */
    te_activation activation;
    te_pooling pooling;

    te_tokenizer_type tokenizer_type;
    uint32_t n_tokens;        /* tokenizer vocabulary size; at most vocab_size */
    uint32_t bos_id;          /* token added at the start of a sequence */
    uint32_t eos_id;          /* token added at the end of a sequence */
    uint32_t pad_id;          /* padding token */
    uint32_t unk_id;          /* token for text not in the vocabulary */
    uint32_t tokenizer_flags; /* TE_TOKENIZER_* bits */
} te_model_config;

/*
 * A named tensor in a loaded model. Tensors are owned by the model and stay
 * valid until te_model_free.
 */
typedef struct te_tensor {
    const char *name;            /* NUL-terminated ASCII name */
    te_dtype dtype;              /* element type */
    uint32_t n_dims;             /* 1 to TE_MAX_DIMS */
    uint32_t shape[TE_MAX_DIMS]; /* outermost dimension first; unused entries are 1 */
    const void *data;            /* little-endian, row-major, 64-byte aligned */
    size_t size;                 /* size of the data in bytes */
} te_tensor;

/* A loaded model: immutable weights and vocabulary, safe to share between threads. */
typedef struct te_model te_model;

/* Returns the library version as "MAJOR.MINOR.PATCH". The string is static. */
TINYEMBED_EXPORT const char *te_version(void);

/*
 * Returns the library version as TINYEMBED_MAKE_VERSION(MAJOR, MINOR, PATCH).
 * A program can compare it with TINYEMBED_VERSION_NUMBER, the version of the
 * headers it was compiled with, to detect a shared library it cannot use
 * (docs/abi.md).
 */
TINYEMBED_EXPORT uint32_t te_version_number(void);

/*
 * Returns a short, static, human-readable description of `status`, such as
 * "file is truncated". Unknown values return "unknown status".
 */
TINYEMBED_EXPORT const char *te_status_string(te_status status);

/* Returns the name of `dtype`, such as "f32", or "unknown". The string is static. */
TINYEMBED_EXPORT const char *te_dtype_name(te_dtype dtype);

/* Returns the size of one element of `dtype` in bytes, or 0 for unknown values. */
TINYEMBED_EXPORT size_t te_dtype_size(te_dtype dtype);

/*
 * Loads the .temb model file at `path` (UTF-8). The file is memory-mapped,
 * not copied, and every offset, size, alignment and count in it is checked
 * before use. On success `*out_model` receives a model to release with
 * te_model_free; on failure it is set to NULL and a TE_ERR_* code describes
 * the problem. The file must not be modified while the model is loaded.
 */
TINYEMBED_EXPORT te_status te_model_load(const char *path, te_model **out_model);

/*
 * Loads a model from a .temb image that is already in memory, with the same
 * checks as te_model_load. `data` must be 64-byte aligned and must stay valid
 * and unchanged until te_model_free; the model does not copy or free it.
 */
TINYEMBED_EXPORT te_status te_model_load_from_memory(const void *data, size_t size,
                                                     te_model **out_model);

/* Releases a model and its memory map. Accepts NULL. */
TINYEMBED_EXPORT void te_model_free(te_model *model);

/* Returns the model's hyperparameters, valid until te_model_free, or NULL if `model` is NULL. */
TINYEMBED_EXPORT const te_model_config *te_model_get_config(const te_model *model);

/* Returns the number of tensors in the model, or 0 if `model` is NULL. */
TINYEMBED_EXPORT size_t te_model_tensor_count(const te_model *model);

/*
 * Gets the tensor at `index` in file order. Returns TE_ERR_INVALID_ARGUMENT
 * if an argument is NULL or `index` is not below te_model_tensor_count.
 */
TINYEMBED_EXPORT te_status te_model_tensor_at(const te_model *model, size_t index,
                                              const te_tensor **out_tensor);

/*
 * Finds a tensor by its exact name. Returns TE_ERR_NOT_FOUND, with
 * `*out_tensor` set to NULL, if the model has no tensor of that name.
 */
TINYEMBED_EXPORT te_status te_model_find_tensor(const te_model *model, const char *name,
                                                const te_tensor **out_tensor);

/*
 * Splits UTF-8 text into token IDs, the same IDs the model's Hugging Face
 * tokenizer gives (see docs/tokenizer.md): the beginning-of-sequence token,
 * the pieces of the text, then the end-of-sequence token. Special tokens
 * written in the text, such as "<mask>", become their IDs. The text needs no
 * NUL terminator; `text` may be NULL if `text_size` is 0.
 *
 * Up to `max_ids` IDs are written to `ids` and `*n_ids` receives the full
 * count. If that is more than `max_ids`, the call returns
 * TE_ERR_BUFFER_TOO_SMALL, so a caller can pass max_ids = 0 to ask for the
 * size. Invalid UTF-8 gives TE_ERR_INVALID_ARGUMENT. Nothing is truncated to
 * the model's maximum sequence length. Safe to call from several threads on
 * one model.
 */
TINYEMBED_EXPORT te_status te_tokenize(const te_model *model, const char *text, size_t text_size,
                                       int32_t *ids, size_t max_ids, size_t *n_ids);

/*
 * Gets the text of token `id` as UTF-8, not NUL-terminated, valid until
 * te_model_free. Word starts are written as U+2581. Returns
 * TE_ERR_INVALID_ARGUMENT if `id` is not below n_tokens.
 */
TINYEMBED_EXPORT te_status te_token_piece(const te_model *model, int32_t id, const char **piece,
                                          size_t *piece_size);

/*
 * Working memory for running a model: the activations of up to max_tokens
 * tokens, allocated once by te_context_create, so that the forward pass
 * itself never allocates. A context is used by one thread at a time; to
 * embed text on several threads, give each its own context. The model must
 * outlive its contexts.
 */
typedef struct te_context te_context;

/*
 * Creates a context that runs `model` on sequences of up to `max_tokens`
 * tokens, special tokens included. 0 means the model's limit,
 * max_positions - position_offset (512 for multilingual-e5-small); a smaller
 * value uses less memory and truncates text earlier. Returns
 * TE_ERR_INVALID_ARGUMENT if max_tokens is 1 or above the model's limit. The
 * memory used grows linearly with max_tokens: about 15 KiB per token for
 * multilingual-e5-small. On success `*out_ctx` receives a context to release
 * with te_context_free; on failure it is set to NULL.
 */
TINYEMBED_EXPORT te_status te_context_create(const te_model *model, size_t max_tokens,
                                             te_context **out_ctx);

/* Releases a context. Accepts NULL. */
TINYEMBED_EXPORT void te_context_free(te_context *ctx);

/* Returns the longest sequence, in tokens, that `ctx` runs, or 0 if `ctx` is NULL. */
TINYEMBED_EXPORT size_t te_context_max_tokens(const te_context *ctx);

/* Largest thread count te_context_set_threads accepts. */
#define TE_MAX_THREADS 256

/*
 * Sets how many threads run the forward pass of `ctx`, the calling thread
 * included: 1 runs everything on the caller, 0 means one thread per logical
 * CPU. A new context uses 1 thread. The other threads are started here and
 * wait between calls; they stop when the setting changes or the context is
 * freed. Every thread count gives the same results, bit for bit.
 *
 * Returns TE_ERR_INVALID_ARGUMENT if `ctx` is NULL or n_threads is above
 * TE_MAX_THREADS, and TE_ERR_OUT_OF_MEMORY or TE_ERR_THREAD if the threads
 * cannot be created; the context then runs on 1 thread.
 */
TINYEMBED_EXPORT te_status te_context_set_threads(te_context *ctx, size_t n_threads);

/* Returns the number of threads that run the forward pass of `ctx`, or 0 if `ctx` is NULL. */
TINYEMBED_EXPORT size_t te_context_threads(const te_context *ctx);

/*
 * Returns the name of the matrix kernels that `ctx` uses, chosen for the CPU
 * when the context was created: "avxvnni" (x86-64 with AVX2, FMA and
 * AVX-VNNI), "avx2" (x86-64 with AVX2 and FMA), "neon" (ARM64) or
 * "scalar". Setting the environment variable TINYEMBED_SIMD to 0 before
 * creating a context forces "scalar". SIMD kernels sum in a different
 * order, so their results differ from the scalar ones by rounding (see
 * docs/performance.md). Returns "" if `ctx` is NULL. The string is static.
 */
TINYEMBED_EXPORT const char *te_context_kernels(const te_context *ctx);

/*
 * Computes the embedding of UTF-8 `text` (see docs/forward-pass.md):
 * tokenizes it like te_tokenize, keeps at most te_context_max_tokens IDs
 * (the first ones, with the end-of-sequence token last, as Hugging Face
 * truncation does), runs the encoder, averages the final token vectors and
 * divides the average by its L2 norm. The text needs no NUL terminator;
 * `text` may be NULL if `text_size` is 0.
 *
 * Writes hidden_size floats (te_model_get_config) to `embedding`, whose
 * capacity in floats is `embedding_size`; a smaller capacity gives
 * TE_ERR_BUFFER_TOO_SMALL. Invalid UTF-8 gives TE_ERR_INVALID_ARGUMENT.
 * Tokenization allocates memory; the forward pass does not.
 */
TINYEMBED_EXPORT te_status te_embed(te_context *ctx, const char *text, size_t text_size,
                                    float *embedding, size_t embedding_size);

/*
 * Computes the embeddings of `n_texts` texts, the same values that te_embed
 * gives for each one. Text i has `text_sizes[i]` bytes at `texts[i]`, and
 * its embedding is written at embeddings + i * hidden_size, so
 * `embeddings_size` must be at least n_texts * hidden_size floats.
 *
 * Texts are packed one after another into passes of up to max_tokens tokens,
 * and each text attends only to its own tokens, so short texts share one
 * pass without any padding. If a text fails (for example, invalid UTF-8) the
 * call returns its error and the contents of `embeddings` are unspecified.
 */
TINYEMBED_EXPORT te_status te_embed_batch(te_context *ctx, const char *const *texts,
                                          const size_t *text_sizes, size_t n_texts,
                                          float *embeddings, size_t embeddings_size);

/*
 * Runs the encoder on `n_ids` token IDs and writes the hidden states of every
 * layer, like Hugging Face's output_hidden_states: n_layers + 1 blocks of
 * n_ids * hidden_size floats, first the output of the embedding layer, then
 * the output of each encoder block. The last block holds the final token
 * vectors, before pooling. This is mainly for checking the forward pass
 * against a reference implementation.
 *
 * The IDs are used as given: nothing is added or truncated. `n_ids` must be
 * between 1 and te_context_max_tokens and every ID below vocab_size, or the
 * call returns TE_ERR_INVALID_ARGUMENT. `hidden_states_size` is the capacity
 * of `hidden_states` in floats; a smaller one than needed gives
 * TE_ERR_BUFFER_TOO_SMALL.
 */
TINYEMBED_EXPORT te_status te_hidden_states(te_context *ctx, const int32_t *ids, size_t n_ids,
                                            float *hidden_states, size_t hidden_states_size);

#ifdef __cplusplus
}
#endif

#endif /* TINYEMBED_TINYEMBED_H */
