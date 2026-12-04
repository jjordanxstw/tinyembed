/*
 * tinyembed: dependency-free text embedding inference in C.
 *
 * The API is in early development and may change before version 1.0. See
 * docs/architecture.md for the design.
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
    TE_ERR_BUFFER_TOO_SMALL = 15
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

#ifdef __cplusplus
}
#endif

#endif /* TINYEMBED_TINYEMBED_H */
