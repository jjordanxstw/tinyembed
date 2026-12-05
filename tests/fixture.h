/*
 * Builds tiny but complete .temb model images in memory, for tests that must
 * not depend on downloaded weights. The layout constants below are written
 * from docs/weight-format.md, independently of the loader, so the tests also
 * check that the loader follows the specification.
 */
#ifndef TINYEMBED_TEST_FIXTURE_H
#define TINYEMBED_TEST_FIXTURE_H

#include <stddef.h>
#include <stdint.h>

/* Format layout, version 1. */
#define FX_HEADER_SIZE 128u
#define FX_ENTRY_SIZE 104u
#define FX_NAME_SIZE 64u
#define FX_ALIGNMENT 64u

/* Header field offsets. */
#define FX_HDR_MAGIC 0u
#define FX_HDR_VERSION 4u
#define FX_HDR_FILE_SIZE 8u
#define FX_HDR_TABLE_OFFSET 16u
#define FX_HDR_TENSOR_COUNT 24u
#define FX_HDR_ARCH 28u
#define FX_HDR_N_LAYERS 32u
#define FX_HDR_HIDDEN_SIZE 36u
#define FX_HDR_N_HEADS 40u
#define FX_HDR_INTERMEDIATE_SIZE 44u
#define FX_HDR_VOCAB_SIZE 48u
#define FX_HDR_MAX_POSITIONS 52u
#define FX_HDR_TYPE_VOCAB_SIZE 56u
#define FX_HDR_POSITION_OFFSET 60u
#define FX_HDR_LAYER_NORM_EPS 64u
#define FX_HDR_ACTIVATION 68u
#define FX_HDR_POOLING 72u
#define FX_HDR_TOKENIZER_TYPE 76u
#define FX_HDR_N_TOKENS 80u
#define FX_HDR_BOS_ID 84u
#define FX_HDR_EOS_ID 88u
#define FX_HDR_PAD_ID 92u
#define FX_HDR_UNK_ID 96u
#define FX_HDR_TOKENIZER_FLAGS 100u

/* Tensor table entry field offsets. */
#define FX_ENT_NAME 0u
#define FX_ENT_OFFSET 64u
#define FX_ENT_SIZE 72u
#define FX_ENT_DTYPE 80u
#define FX_ENT_N_DIMS 84u
#define FX_ENT_SHAPE 88u

/* Hyperparameters of the fixture model. */
#define FX_N_LAYERS 2u
#define FX_HIDDEN_SIZE 8u
#define FX_N_HEADS 2u
#define FX_INTERMEDIATE_SIZE 16u
#define FX_VOCAB_SIZE 16u
#define FX_MAX_POSITIONS 12u
#define FX_TYPE_VOCAB_SIZE 2u
#define FX_N_TOKENS 12u
#define FX_BOS_ID 0u
#define FX_PAD_ID 1u
#define FX_EOS_ID 2u
#define FX_UNK_ID 3u
#define FX_TOKENIZER_FLAGS 7u

/* A model image in a 64-byte aligned buffer. */
typedef struct fixture {
    unsigned char *data; /* 64-byte aligned */
    size_t size;         /* bytes of image data */
    void *block;         /* the allocation that holds `data` */
    size_t block_size;
} fixture;

/* Builds the valid fixture model. Returns 0 on success, -1 if out of memory. */
int fixture_build(fixture *f);

/* How fixture_build_with fills the weights. */
typedef struct fixture_options {
    /*
     * Value of element `element` of f32 weight number `index` in the
     * unquantized tensor order (see fixture_tensor_name); NULL means
     * fixture_f32_value.
     */
    float (*value)(size_t index, size_t element);
    /*
     * 0 stores every weight as f32 (format version 1). Otherwise the word
     * embeddings and the encoder matrices are int8, each followed by an f32
     * "<name>.scale" tensor with one scale per `group_size` columns, as the
     * exporter writes them (format version 2). Must divide FX_HIDDEN_SIZE and
     * be at most 64.
     */
    uint32_t group_size;
} fixture_options;

/* Builds the fixture model with the given weights; NULL options give fixture_build's. */
int fixture_build_with(fixture *f, const fixture_options *options);

/*
 * Quantizes `n` values to int8 with one scale, max(|v|) / 127, rounding to
 * the nearest integer (ties to even), as tools/export_model.py does.
 */
float fixture_quantize(const float *values, size_t n, signed char *out);

/*
 * Copies the first `size` bytes of `src` (at most src->size) into a new
 * buffer of exactly that size. When built with AddressSanitizer, reads past
 * the end of the copy are reported. Returns 0 on success.
 */
int fixture_copy(fixture *dst, const fixture *src, size_t size);

/* Releases the buffer of a fixture. Accepts a zeroed fixture. */
void fixture_free(fixture *f);

/* Number of tensors in the fixture model. */
size_t fixture_tensor_count(void);

/* Name of tensor `index` in file order, or NULL if out of range. */
const char *fixture_tensor_name(size_t index);

/* Index of the tensor table entry named `name`, or -1. */
long fixture_find_entry(const fixture *f, const char *name);

/* Offset of tensor table entry `index` within the image. */
size_t fixture_entry_offset(const fixture *f, size_t index);

/* Value the fixture stores at element `element` of f32 tensor `index`. */
float fixture_f32_value(size_t index, size_t element);

/* The fixture's tokenizer.charsmap: a small SentencePiece normalization map. */
const unsigned char *fixture_charsmap(size_t *size);

/* Pieces of the fixture vocabulary, in token ID order (UTF-8). */
extern const char *const fixture_pieces[FX_N_TOKENS];

/* Little-endian accessors. */
uint32_t fx_get_u32(const unsigned char *p);
uint64_t fx_get_u64(const unsigned char *p);
void fx_put_u32(unsigned char *p, uint32_t value);
void fx_put_u64(unsigned char *p, uint64_t value);
void fx_put_f32(unsigned char *p, float value);

/* Writes `size` bytes to the file at `path` (UTF-8). Returns 0 on success. */
int fixture_write_file(const unsigned char *data, size_t size, const char *path);

/* Removes the file at `path` (UTF-8). Returns 0 on success. */
int fixture_remove_file(const char *path);

#endif /* TINYEMBED_TEST_FIXTURE_H */
