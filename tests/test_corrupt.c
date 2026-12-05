/*
 * Corrupts the fixture model one field at a time and checks that the loader
 * rejects it with the right status, without reading outside the image.
 */
#include <stdint.h>
#include <string.h>

#include "fixture.h"
#include "test_util.h"
#include "tinyembed/tinyembed.h"

static fixture valid;

/* Loads a copy of `f` truncated to `size` bytes and returns the status. */
static te_status load_prefix(const fixture *f, size_t size) {
    fixture copy;
    if (fixture_copy(&copy, f, size) != 0) {
        FAIL("out of memory");
        return TE_ERR_OUT_OF_MEMORY;
    }
    te_model *model = NULL;
    te_status status = te_model_load_from_memory(copy.data, copy.size, &model);
    CHECK(status == TE_OK ? model != NULL : model == NULL);
    if (model != NULL) {
        /* Touch every tensor, so the sanitizers check the reported bounds. */
        unsigned sum = 0;
        for (size_t i = 0; i < te_model_tensor_count(model); i++) {
            const te_tensor *t = NULL;
            if (te_model_tensor_at(model, i, &t) == TE_OK) {
                const unsigned char *bytes = t->data;
                sum +=
                    (unsigned)bytes[0] + (unsigned)bytes[t->size - 1] + (unsigned)strlen(t->name);
            }
        }
        CHECK(sum > 0);
    }
    te_model_free(model);
    fixture_free(&copy);
    return status;
}

/* A working copy of the valid fixture, for patching. */
static int copy_valid(fixture *f) {
    if (fixture_copy(f, &valid, valid.size) != 0) {
        FAIL("out of memory");
        return -1;
    }
    return 0;
}

static te_status with_u32(size_t offset, uint32_t value) {
    fixture f;
    if (copy_valid(&f) != 0) {
        return TE_ERR_OUT_OF_MEMORY;
    }
    fx_put_u32(f.data + offset, value);
    te_status status = load_prefix(&f, f.size);
    fixture_free(&f);
    return status;
}

static te_status with_u64(size_t offset, uint64_t value) {
    fixture f;
    if (copy_valid(&f) != 0) {
        return TE_ERR_OUT_OF_MEMORY;
    }
    fx_put_u64(f.data + offset, value);
    te_status status = load_prefix(&f, f.size);
    fixture_free(&f);
    return status;
}

static te_status with_f32(size_t offset, float value) {
    fixture f;
    if (copy_valid(&f) != 0) {
        return TE_ERR_OUT_OF_MEMORY;
    }
    fx_put_f32(f.data + offset, value);
    te_status status = load_prefix(&f, f.size);
    fixture_free(&f);
    return status;
}

static te_status with_bytes(size_t offset, const void *bytes, size_t count) {
    fixture f;
    if (copy_valid(&f) != 0) {
        return TE_ERR_OUT_OF_MEMORY;
    }
    memcpy(f.data + offset, bytes, count);
    te_status status = load_prefix(&f, f.size);
    fixture_free(&f);
    return status;
}

/* Offset of `field` in the tensor table entry of tensor `name`. */
static size_t entry(const char *name, size_t field) {
    long index = fixture_find_entry(&valid, name);
    CHECK(index >= 0);
    return fixture_entry_offset(&valid, index >= 0 ? (size_t)index : 0) + field;
}

/* Offset of the data of tensor `name` in the image. */
static size_t data_of(const char *name) {
    return (size_t)fx_get_u64(valid.data + entry(name, FX_ENT_OFFSET));
}

#define WORD "embeddings.word_embeddings.weight"
#define POSITION "embeddings.position_embeddings.weight"
#define LN_BIAS "embeddings.LayerNorm.bias"

static void test_magic_and_version(void) {
    CHECK_EQ_INT(with_bytes(FX_HDR_MAGIC, "TEMX", 4), TE_ERR_BAD_MAGIC);
    CHECK_EQ_INT(with_bytes(FX_HDR_MAGIC, "temb", 4), TE_ERR_BAD_MAGIC);
    CHECK_EQ_INT(with_bytes(FX_HDR_MAGIC, "GGUF", 4), TE_ERR_BAD_MAGIC);
    CHECK_EQ_INT(with_u32(FX_HDR_VERSION, 0), TE_ERR_UNSUPPORTED_VERSION);
    CHECK_EQ_INT(with_u32(FX_HDR_VERSION, 3), TE_ERR_UNSUPPORTED_VERSION);
    CHECK_EQ_INT(with_u32(FX_HDR_VERSION, UINT32_MAX), TE_ERR_UNSUPPORTED_VERSION);
}

static void test_truncated(void) {
    /* Too short for a header. */
    CHECK_EQ_INT(load_prefix(&valid, 0), TE_ERR_TRUNCATED);
    CHECK_EQ_INT(load_prefix(&valid, 3), TE_ERR_TRUNCATED);
    CHECK_EQ_INT(load_prefix(&valid, 4), TE_ERR_TRUNCATED);
    CHECK_EQ_INT(load_prefix(&valid, FX_HEADER_SIZE - 1), TE_ERR_TRUNCATED);

    /* Shorter than the size in the header. */
    CHECK_EQ_INT(load_prefix(&valid, FX_HEADER_SIZE), TE_ERR_TRUNCATED);
    CHECK_EQ_INT(load_prefix(&valid, FX_HEADER_SIZE + FX_ENTRY_SIZE / 2), TE_ERR_TRUNCATED);
    CHECK_EQ_INT(load_prefix(&valid, data_of(WORD)), TE_ERR_TRUNCATED);
    CHECK_EQ_INT(load_prefix(&valid, valid.size - 1), TE_ERR_TRUNCATED);
    CHECK_EQ_INT(with_u64(FX_HDR_FILE_SIZE, valid.size + 1), TE_ERR_TRUNCATED);
    CHECK_EQ_INT(with_u64(FX_HDR_FILE_SIZE, UINT64_MAX), TE_ERR_TRUNCATED);

    /* A short buffer that is not a model reports the bad magic first. */
    fixture f;
    if (copy_valid(&f) == 0) {
        memcpy(f.data, "XXXX", 4);
        CHECK_EQ_INT(load_prefix(&f, 4), TE_ERR_BAD_MAGIC);
        CHECK_EQ_INT(load_prefix(&f, 3), TE_ERR_TRUNCATED);
        fixture_free(&f);
    }

    /* Every possible truncation fails cleanly. */
    for (size_t size = 0; size < valid.size; size++) {
        if (load_prefix(&valid, size) == TE_OK) {
            FAIL("truncated image loaded");
        }
    }
}

static void test_header_fields(void) {
    /* Data after the declared end of file. */
    CHECK_EQ_INT(with_u64(FX_HDR_FILE_SIZE, valid.size - 1), TE_ERR_BAD_HEADER);
    CHECK_EQ_INT(with_u64(FX_HDR_FILE_SIZE, 0), TE_ERR_BAD_HEADER);

    /* The tensor table must follow the header and fit in the file. */
    CHECK_EQ_INT(with_u64(FX_HDR_TABLE_OFFSET, 0), TE_ERR_BAD_HEADER);
    CHECK_EQ_INT(with_u64(FX_HDR_TABLE_OFFSET, FX_HEADER_SIZE - 1), TE_ERR_BAD_HEADER);
    CHECK_EQ_INT(with_u64(FX_HDR_TABLE_OFFSET, valid.size), TE_ERR_OUT_OF_BOUNDS);
    CHECK_EQ_INT(with_u64(FX_HDR_TABLE_OFFSET, valid.size - FX_ENTRY_SIZE + 1),
                 TE_ERR_OUT_OF_BOUNDS);
    CHECK_EQ_INT(with_u64(FX_HDR_TABLE_OFFSET, UINT64_MAX), TE_ERR_OUT_OF_BOUNDS);
    CHECK_EQ_INT(with_u32(FX_HDR_TENSOR_COUNT, 0), TE_ERR_BAD_HEADER);
    CHECK_EQ_INT(with_u32(FX_HDR_TENSOR_COUNT, UINT32_MAX), TE_ERR_OUT_OF_BOUNDS);
    CHECK_EQ_INT(with_u32(FX_HDR_TENSOR_COUNT, (uint32_t)(valid.size / FX_ENTRY_SIZE)),
                 TE_ERR_OUT_OF_BOUNDS);

    /* Dropping the last entry (tokenizer.types) removes a required tensor. */
    CHECK_EQ_INT(with_u32(FX_HDR_TENSOR_COUNT, (uint32_t)fixture_tensor_count() - 1),
                 TE_ERR_BAD_MODEL);
}

static void test_unsupported_features(void) {
    CHECK_EQ_INT(with_u32(FX_HDR_ARCH, 0), TE_ERR_UNSUPPORTED);
    CHECK_EQ_INT(with_u32(FX_HDR_ARCH, 2), TE_ERR_UNSUPPORTED);
    CHECK_EQ_INT(with_u32(FX_HDR_ACTIVATION, 0), TE_ERR_UNSUPPORTED);
    CHECK_EQ_INT(with_u32(FX_HDR_ACTIVATION, 2), TE_ERR_UNSUPPORTED);
    CHECK_EQ_INT(with_u32(FX_HDR_POOLING, 2), TE_ERR_UNSUPPORTED);
    CHECK_EQ_INT(with_u32(FX_HDR_TOKENIZER_TYPE, 2), TE_ERR_UNSUPPORTED);
    CHECK_EQ_INT(with_u32(FX_HDR_TOKENIZER_FLAGS, 8), TE_ERR_UNSUPPORTED);
    CHECK_EQ_INT(with_u32(FX_HDR_TOKENIZER_FLAGS, 0x80000007u), TE_ERR_UNSUPPORTED);
    CHECK_EQ_INT(with_u32(FX_HDR_TOKENIZER_FLAGS, 0), TE_OK);
}

static void test_hyperparameters(void) {
    CHECK_EQ_INT(with_u32(FX_HDR_N_LAYERS, 0), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_N_LAYERS, FX_N_LAYERS + 1), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_N_LAYERS, UINT32_MAX), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_HIDDEN_SIZE, 0), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_HIDDEN_SIZE, FX_HIDDEN_SIZE * 2), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_N_HEADS, 0), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_N_HEADS, 3), TE_ERR_BAD_MODEL); /* does not divide 8 */
    CHECK_EQ_INT(with_u32(FX_HDR_N_HEADS, 4), TE_OK);
    CHECK_EQ_INT(with_u32(FX_HDR_INTERMEDIATE_SIZE, 0), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_INTERMEDIATE_SIZE, FX_INTERMEDIATE_SIZE + 1), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_VOCAB_SIZE, 0), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_VOCAB_SIZE, FX_VOCAB_SIZE + 1), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_VOCAB_SIZE, FX_N_TOKENS - 1), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_MAX_POSITIONS, 0), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_MAX_POSITIONS, FX_MAX_POSITIONS - 1), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_TYPE_VOCAB_SIZE, 0), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_TYPE_VOCAB_SIZE, 1), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_POSITION_OFFSET, FX_MAX_POSITIONS), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_POSITION_OFFSET, 2), TE_OK);

    /* layer_norm_eps must be a positive, finite number. */
    CHECK_EQ_INT(with_f32(FX_HDR_LAYER_NORM_EPS, 0.0f), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_f32(FX_HDR_LAYER_NORM_EPS, -1e-12f), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_LAYER_NORM_EPS, 0x7fc00000u), TE_ERR_BAD_MODEL); /* NaN */
    CHECK_EQ_INT(with_u32(FX_HDR_LAYER_NORM_EPS, 0x7f800000u), TE_ERR_BAD_MODEL); /* +inf */
    CHECK_EQ_INT(with_f32(FX_HDR_LAYER_NORM_EPS, 1e-5f), TE_OK);
}

static void test_tokenizer_settings(void) {
    CHECK_EQ_INT(with_u32(FX_HDR_N_TOKENS, 0), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_N_TOKENS, FX_N_TOKENS + 1), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_N_TOKENS, FX_VOCAB_SIZE + 1), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_N_TOKENS, UINT32_MAX), TE_ERR_BAD_MODEL);

    /* Special token IDs must be in range and point at pieces of the right type. */
    CHECK_EQ_INT(with_u32(FX_HDR_BOS_ID, FX_N_TOKENS), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_EOS_ID, UINT32_MAX), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_PAD_ID, FX_N_TOKENS), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_UNK_ID, FX_N_TOKENS), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_UNK_ID, 4), TE_ERR_BAD_MODEL);         /* a normal piece */
    CHECK_EQ_INT(with_u32(FX_HDR_BOS_ID, FX_UNK_ID), TE_ERR_BAD_MODEL); /* the unknown piece */
    CHECK_EQ_INT(with_u32(FX_HDR_EOS_ID, 5), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(FX_HDR_PAD_ID, 11), TE_OK); /* <mask> is a control piece too */
}

static void test_tensor_names(void) {
    const size_t name = entry(LN_BIAS, FX_ENT_NAME);
    char text[FX_NAME_SIZE];

    memset(text, 'a', sizeof text); /* no terminating NUL */
    CHECK_EQ_INT(with_bytes(name, text, sizeof text), TE_ERR_BAD_TENSOR);
    memset(text, 0, sizeof text); /* empty */
    CHECK_EQ_INT(with_bytes(name, text, sizeof text), TE_ERR_BAD_TENSOR);
    CHECK_EQ_INT(with_bytes(name, "embeddings/LayerNorm", 20), TE_ERR_BAD_TENSOR);
    CHECK_EQ_INT(with_bytes(name, "embeddings LayerNorm", 20), TE_ERR_BAD_TENSOR);
    CHECK_EQ_INT(with_bytes(name, "embeddings\xffLayerNorm", 20), TE_ERR_BAD_TENSOR);
    /* Bytes after the terminating NUL must be zero. */
    CHECK_EQ_INT(with_bytes(name + FX_NAME_SIZE - 1, "x", 1), TE_ERR_BAD_TENSOR);

    /* Names are unique. */
    memset(text, 0, sizeof text);
    memcpy(text, POSITION, strlen(POSITION));
    CHECK_EQ_INT(with_bytes(name, text, sizeof text), TE_ERR_BAD_TENSOR);

    /* A renamed tensor is extra; the one it replaced is then missing. */
    memset(text, 0, sizeof text);
    memcpy(text, "embeddings.LayerNorm.bias2", 26);
    CHECK_EQ_INT(with_bytes(name, text, sizeof text), TE_ERR_BAD_MODEL);
}

static void test_tensor_types_and_shapes(void) {
    CHECK_EQ_INT(with_u32(entry(WORD, FX_ENT_DTYPE), 5), TE_ERR_BAD_TENSOR);
    CHECK_EQ_INT(with_u32(entry(WORD, FX_ENT_DTYPE), UINT32_MAX), TE_ERR_BAD_TENSOR);
    /* Same element size, so the entry is well formed, but the weights must be f32. */
    CHECK_EQ_INT(with_u32(entry(WORD, FX_ENT_DTYPE), TE_DTYPE_I32), TE_ERR_BAD_MODEL);
    /* A different element size no longer matches the stored byte size. */
    CHECK_EQ_INT(with_u32(entry(WORD, FX_ENT_DTYPE), TE_DTYPE_F16), TE_ERR_BAD_TENSOR);

    CHECK_EQ_INT(with_u32(entry(WORD, FX_ENT_N_DIMS), 0), TE_ERR_BAD_TENSOR);
    CHECK_EQ_INT(with_u32(entry(WORD, FX_ENT_N_DIMS), TE_MAX_DIMS + 1), TE_ERR_BAD_TENSOR);
    /* One dimension declared, but the second shape entry is not 1. */
    CHECK_EQ_INT(with_u32(entry(WORD, FX_ENT_N_DIMS), 1), TE_ERR_BAD_TENSOR);
    /* Unused dimensions must be 1. */
    CHECK_EQ_INT(with_u32(entry(WORD, FX_ENT_SHAPE + 8), 0), TE_ERR_BAD_TENSOR);
    CHECK_EQ_INT(with_u32(entry(WORD, FX_ENT_SHAPE + 12), 2), TE_ERR_BAD_TENSOR);
    /* Three dimensions with the same element count are well formed but the wrong shape. */
    CHECK_EQ_INT(with_u32(entry(WORD, FX_ENT_N_DIMS), 3), TE_ERR_BAD_MODEL);

    CHECK_EQ_INT(with_u32(entry(WORD, FX_ENT_SHAPE), 0), TE_ERR_BAD_TENSOR);
    CHECK_EQ_INT(with_u32(entry(WORD, FX_ENT_SHAPE), FX_VOCAB_SIZE + 1), TE_ERR_BAD_TENSOR);
    CHECK_EQ_INT(with_u64(entry(WORD, FX_ENT_SIZE), FX_VOCAB_SIZE * FX_HIDDEN_SIZE * 4 + 4),
                 TE_ERR_BAD_TENSOR);
    CHECK_EQ_INT(with_u64(entry(WORD, FX_ENT_SIZE), 0), TE_ERR_BAD_TENSOR);

    /* An element count that overflows 64 bits. */
    fixture f;
    if (copy_valid(&f) == 0) {
        size_t e = entry(WORD, 0);
        fx_put_u32(f.data + e + FX_ENT_N_DIMS, 4);
        for (size_t d = 0; d < 4; d++) {
            fx_put_u32(f.data + e + FX_ENT_SHAPE + 4 * d, UINT32_MAX);
        }
        CHECK_EQ_INT(load_prefix(&f, f.size), TE_ERR_BAD_TENSOR);
        fixture_free(&f);
    }

    /* Swapped dimensions keep the size but not the shape the encoder needs. */
    if (copy_valid(&f) == 0) {
        size_t e = entry(WORD, 0);
        fx_put_u32(f.data + e + FX_ENT_SHAPE, FX_HIDDEN_SIZE);
        fx_put_u32(f.data + e + FX_ENT_SHAPE + 4, FX_VOCAB_SIZE);
        CHECK_EQ_INT(load_prefix(&f, f.size), TE_ERR_BAD_MODEL);
        fixture_free(&f);
    }
}

static void test_tensor_offsets(void) {
    const size_t word = entry(WORD, FX_ENT_OFFSET);
    const uint64_t word_offset = data_of(WORD);

    /* Misaligned, but still inside the file. */
    CHECK_EQ_INT(with_u64(word, word_offset + 4), TE_ERR_MISALIGNED);
    CHECK_EQ_INT(with_u64(word, word_offset + 32), TE_ERR_MISALIGNED);
    CHECK_EQ_INT(with_u64(word, word_offset - 1), TE_ERR_MISALIGNED);

    /* Out of bounds, including offsets that would overflow when the size is added. */
    CHECK_EQ_INT(with_u64(word, valid.size), TE_ERR_OUT_OF_BOUNDS);
    CHECK_EQ_INT(with_u64(word, valid.size / FX_ALIGNMENT * FX_ALIGNMENT), TE_ERR_OUT_OF_BOUNDS);
    CHECK_EQ_INT(with_u64(word, UINT64_MAX - FX_ALIGNMENT + 1), TE_ERR_OUT_OF_BOUNDS);
    CHECK_EQ_INT(with_u64(word, (uint64_t)1 << 63), TE_ERR_OUT_OF_BOUNDS);
    CHECK_EQ_INT(with_u64(entry(WORD, FX_ENT_SIZE), UINT64_MAX), TE_ERR_BAD_TENSOR);

    /* Tensor data may not overlap the header, the tensor table or other tensors. */
    CHECK_EQ_INT(with_u64(word, 0), TE_ERR_OVERLAP);
    CHECK_EQ_INT(with_u64(word, FX_HEADER_SIZE), TE_ERR_OVERLAP);
    CHECK_EQ_INT(with_u64(entry(POSITION, FX_ENT_OFFSET), word_offset), TE_ERR_OVERLAP);
    CHECK_EQ_INT(with_u64(entry(POSITION, FX_ENT_OFFSET), word_offset + FX_ALIGNMENT),
                 TE_ERR_OVERLAP);
    CHECK_EQ_INT(with_u64(entry(LN_BIAS, FX_ENT_OFFSET), word_offset), TE_ERR_OVERLAP);
    /* Moved onto the last tensor, the word embedding would run past the end of the file. */
    CHECK_EQ_INT(with_u64(word, data_of("tokenizer.types")), TE_ERR_OUT_OF_BOUNDS);
}

/* Patches element `index` of a 32-bit tokenizer array. */
static te_status with_array_u32(const char *tensor, size_t index, uint32_t value) {
    return with_u32(data_of(tensor) + 4 * index, value);
}

static void test_tokenizer_data(void) {
    const char *offsets = "tokenizer.piece_offsets";
    CHECK_EQ_INT(with_array_u32(offsets, 0, 1), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_array_u32(offsets, 2, 3), TE_ERR_BAD_MODEL); /* empty piece */
    CHECK_EQ_INT(with_array_u32(offsets, 2, 1), TE_ERR_BAD_MODEL); /* decreasing */
    CHECK_EQ_INT(with_array_u32(offsets, 5, 1000), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_array_u32(offsets, 5, UINT32_MAX), TE_ERR_BAD_MODEL); /* negative */
    uint32_t pieces_size =
        (uint32_t)fx_get_u64(valid.data + entry("tokenizer.pieces", FX_ENT_SIZE));
    CHECK_EQ_INT(with_array_u32(offsets, FX_N_TOKENS, pieces_size - 1), TE_ERR_BAD_MODEL);

    const size_t types = data_of("tokenizer.types");
    CHECK_EQ_INT(with_bytes(types + 5, "\x00", 1), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_bytes(types + 5, "\x07", 1), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_bytes(types + 5, "\x06", 1), TE_OK);

    const size_t scores = data_of("tokenizer.scores");
    CHECK_EQ_INT(with_u32(scores + 4 * 4, 0x7fc00000u), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(scores + 4 * 4, 0xff800000u), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_f32(scores + 4 * 4, -1e30f), TE_OK);

    /* The optional normalization map must still be a byte vector if present. */
    CHECK_EQ_INT(with_u32(entry("tokenizer.charsmap", FX_ENT_DTYPE), TE_DTYPE_I8),
                 TE_ERR_BAD_MODEL);
}

/* The normalization map's header and string table are checked when the model loads. */
static void test_normalization_map(void) {
    const size_t charsmap = data_of("tokenizer.charsmap");
    const uint32_t size =
        (uint32_t)fx_get_u64(valid.data + entry("tokenizer.charsmap", FX_ENT_SIZE));
    const uint32_t largest = (size - 4) & ~3u;                       /* largest trie that fits */
    CHECK_EQ_INT(with_u32(charsmap, 0), TE_ERR_BAD_MODEL);           /* no trie */
    CHECK_EQ_INT(with_u32(charsmap, 6), TE_ERR_BAD_MODEL);           /* not whole units */
    CHECK_EQ_INT(with_u32(charsmap, largest + 4), TE_ERR_BAD_MODEL); /* past the end */
    CHECK_EQ_INT(with_u32(charsmap, UINT32_MAX - 3), TE_ERR_BAD_MODEL);
    CHECK_EQ_INT(with_u32(charsmap, largest), TE_OK); /* fewer strings, still NUL-ended */
    /* The last replacement string must end with a NUL. */
    CHECK_EQ_INT(with_bytes(charsmap + size - 1, "x", 1), TE_ERR_BAD_MODEL);

    /* A map shorter than its own header. */
    fixture f;
    if (copy_valid(&f) == 0) {
        size_t e = entry("tokenizer.charsmap", 0);
        fx_put_u32(f.data + e + FX_ENT_SHAPE, 3);
        fx_put_u64(f.data + e + FX_ENT_SIZE, 3);
        CHECK_EQ_INT(load_prefix(&f, f.size), TE_ERR_BAD_MODEL);
        fixture_free(&f);
    }
}

/* Any single corrupted byte must give a clean result: no crash and no overread. */
static void test_every_byte(void) {
    fixture f;
    if (copy_valid(&f) != 0) {
        return;
    }
    size_t loaded = 0;
    for (size_t i = 0; i < f.size; i++) {
        unsigned char saved = f.data[i];
        static const unsigned char masks[] = {0x01, 0x80, 0xff};
        for (size_t m = 0; m < sizeof masks; m++) {
            f.data[i] = (unsigned char)(saved ^ masks[m]);
            if (load_prefix(&f, f.size) == TE_OK) {
                loaded++;
            }
        }
        f.data[i] = saved;
    }
    /* Flips inside weight data are not detectable, so some loads succeed. */
    CHECK(loaded > 0);
    fixture_free(&f);
}

int main(void) {
    if (fixture_build(&valid) != 0) {
        return 1;
    }
    CHECK_EQ_INT(load_prefix(&valid, valid.size), TE_OK);
    test_magic_and_version();
    test_truncated();
    test_header_fields();
    test_unsupported_features();
    test_hyperparameters();
    test_tokenizer_settings();
    test_tensor_names();
    test_tensor_types_and_shapes();
    test_tensor_offsets();
    test_tokenizer_data();
    test_normalization_map();
    test_every_byte();
    fixture_free(&valid);
    return TEST_EXIT_CODE();
}
