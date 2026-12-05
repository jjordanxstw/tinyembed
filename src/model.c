/*
 * Loader for .temb model files. The format is specified in
 * docs/weight-format.md; every offset, size, alignment and count is checked
 * here before anything else reads the data.
 */
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform.h"
#include "tinyembed/tinyembed.h"
#include "tokenizer.h"

_Static_assert(CHAR_BIT == 8, "tinyembed needs 8-bit bytes");
_Static_assert(sizeof(float) == 4, "tinyembed needs 32-bit IEEE 754 floats");

/* Format constants. Version 2 adds int8 matrix weights; everything else is as in version 1. */
#define TEMB_MIN_VERSION 1u
#define TEMB_MAX_VERSION 2u
#define TEMB_QUANTIZED_VERSION 2u
#define TEMB_HEADER_SIZE 128u
#define TEMB_ENTRY_SIZE 104u
#define TEMB_NAME_SIZE 64u
#define TEMB_ALIGNMENT 64u

/* Byte offsets of the header fields. */
enum {
    HDR_MAGIC = 0,
    HDR_VERSION = 4,
    HDR_FILE_SIZE = 8,
    HDR_TABLE_OFFSET = 16,
    HDR_TENSOR_COUNT = 24,
    HDR_ARCH = 28,
    HDR_N_LAYERS = 32,
    HDR_HIDDEN_SIZE = 36,
    HDR_N_HEADS = 40,
    HDR_INTERMEDIATE_SIZE = 44,
    HDR_VOCAB_SIZE = 48,
    HDR_MAX_POSITIONS = 52,
    HDR_TYPE_VOCAB_SIZE = 56,
    HDR_POSITION_OFFSET = 60,
    HDR_LAYER_NORM_EPS = 64,
    HDR_ACTIVATION = 68,
    HDR_POOLING = 72,
    HDR_TOKENIZER_TYPE = 76,
    HDR_N_TOKENS = 80,
    HDR_BOS_ID = 84,
    HDR_EOS_ID = 88,
    HDR_PAD_ID = 92,
    HDR_UNK_ID = 96,
    HDR_TOKENIZER_FLAGS = 100
};

/* Byte offsets of the fields of a tensor table entry. */
enum {
    ENT_NAME = 0,
    ENT_OFFSET = 64,
    ENT_SIZE = 72,
    ENT_DTYPE = 80,
    ENT_N_DIMS = 84,
    ENT_SHAPE = 88
};

/* SentencePiece piece types, as stored in tokenizer.types. */
enum { PIECE_NORMAL = 1, PIECE_UNKNOWN = 2, PIECE_CONTROL = 3, PIECE_BYTE = 6 };

#define KNOWN_TOKENIZER_FLAGS                                                                      \
    (TE_TOKENIZER_ADD_DUMMY_PREFIX | TE_TOKENIZER_REMOVE_EXTRA_WHITESPACES |                       \
     TE_TOKENIZER_ESCAPE_WHITESPACES)

struct te_model {
    te_model_config config;
    uint32_t version;          /* format version of the file */
    te_tensor *tensors;        /* in file order */
    const te_tensor **by_name; /* sorted by name, for lookups */
    size_t n_tensors;
    te_mapped_file map; /* empty when loaded from memory */
    te_tokenizer tokenizer;
};

static uint32_t read_u32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint64_t read_u64(const unsigned char *p) {
    return (uint64_t)read_u32(p) | (uint64_t)read_u32(p + 4) << 32;
}

static float read_f32(const unsigned char *p) {
    uint32_t bits = read_u32(p);
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static int host_is_little_endian(void) {
    const uint32_t probe = 1;
    unsigned char first;
    memcpy(&first, &probe, 1);
    return first == 1;
}

static int is_name_char(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
           c == '_' || c == '-';
}

/* Reads the header fields that describe the model and checks them. */
static te_status parse_config(const unsigned char *h, te_model_config *c) {
    uint32_t arch = read_u32(h + HDR_ARCH);
    uint32_t activation = read_u32(h + HDR_ACTIVATION);
    uint32_t pooling = read_u32(h + HDR_POOLING);
    uint32_t tokenizer_type = read_u32(h + HDR_TOKENIZER_TYPE);
    uint32_t flags = read_u32(h + HDR_TOKENIZER_FLAGS);
    if (arch != TE_ARCH_BERT || activation != TE_ACTIVATION_GELU || pooling != TE_POOLING_MEAN ||
        tokenizer_type != TE_TOKENIZER_SENTENCEPIECE_UNIGRAM || (flags & ~KNOWN_TOKENIZER_FLAGS)) {
        return TE_ERR_UNSUPPORTED;
    }
    c->arch = TE_ARCH_BERT;
    c->activation = TE_ACTIVATION_GELU;
    c->pooling = TE_POOLING_MEAN;
    c->tokenizer_type = TE_TOKENIZER_SENTENCEPIECE_UNIGRAM;
    c->tokenizer_flags = flags;

    c->n_layers = read_u32(h + HDR_N_LAYERS);
    c->hidden_size = read_u32(h + HDR_HIDDEN_SIZE);
    c->n_heads = read_u32(h + HDR_N_HEADS);
    c->intermediate_size = read_u32(h + HDR_INTERMEDIATE_SIZE);
    c->vocab_size = read_u32(h + HDR_VOCAB_SIZE);
    c->max_positions = read_u32(h + HDR_MAX_POSITIONS);
    c->type_vocab_size = read_u32(h + HDR_TYPE_VOCAB_SIZE);
    c->position_offset = read_u32(h + HDR_POSITION_OFFSET);
    c->layer_norm_eps = read_f32(h + HDR_LAYER_NORM_EPS);
    c->n_tokens = read_u32(h + HDR_N_TOKENS);
    c->bos_id = read_u32(h + HDR_BOS_ID);
    c->eos_id = read_u32(h + HDR_EOS_ID);
    c->pad_id = read_u32(h + HDR_PAD_ID);
    c->unk_id = read_u32(h + HDR_UNK_ID);

    if (c->n_layers == 0 || c->hidden_size == 0 || c->n_heads == 0 ||
        c->hidden_size % c->n_heads != 0 || c->intermediate_size == 0 || c->vocab_size == 0 ||
        c->max_positions == 0 || c->type_vocab_size == 0 ||
        c->position_offset >= c->max_positions) {
        return TE_ERR_BAD_MODEL;
    }
    if (!isfinite(c->layer_norm_eps) || c->layer_norm_eps <= 0.0f) {
        return TE_ERR_BAD_MODEL;
    }
    /* n_tokens + 1 offsets must fit in a 32-bit dimension. */
    if (c->n_tokens == 0 || c->n_tokens == UINT32_MAX || c->n_tokens > c->vocab_size ||
        c->bos_id >= c->n_tokens || c->eos_id >= c->n_tokens || c->pad_id >= c->n_tokens ||
        c->unk_id >= c->n_tokens) {
        return TE_ERR_BAD_MODEL;
    }
    return TE_OK;
}

/*
 * Parses one tensor table entry. `data_start` is the end of the tensor table:
 * tensor data must not begin before it.
 */
static te_status parse_entry(const unsigned char *base, size_t size, const unsigned char *entry,
                             uint64_t data_start, te_tensor *t) {
    size_t name_len = 0;
    while (name_len < TEMB_NAME_SIZE && entry[ENT_NAME + name_len] != 0) {
        if (!is_name_char(entry[ENT_NAME + name_len])) {
            return TE_ERR_BAD_TENSOR;
        }
        name_len++;
    }
    if (name_len == 0 || name_len == TEMB_NAME_SIZE) {
        return TE_ERR_BAD_TENSOR;
    }
    for (size_t i = name_len; i < TEMB_NAME_SIZE; i++) {
        if (entry[ENT_NAME + i] != 0) {
            return TE_ERR_BAD_TENSOR;
        }
    }

    uint32_t dtype = read_u32(entry + ENT_DTYPE);
    uint32_t n_dims = read_u32(entry + ENT_N_DIMS);
    size_t element_size = dtype <= TE_DTYPE_U8 ? te_dtype_size((te_dtype)dtype) : 0;
    if (element_size == 0 || n_dims == 0 || n_dims > TE_MAX_DIMS) {
        return TE_ERR_BAD_TENSOR;
    }

    uint64_t count = 1;
    for (uint32_t d = 0; d < TE_MAX_DIMS; d++) {
        uint32_t dim = read_u32(entry + ENT_SHAPE + 4 * d);
        if (d < n_dims) {
            if (dim == 0 || count > UINT64_MAX / dim) {
                return TE_ERR_BAD_TENSOR;
            }
            count *= dim;
        } else if (dim != 1) {
            return TE_ERR_BAD_TENSOR;
        }
        t->shape[d] = dim;
    }

    uint64_t offset = read_u64(entry + ENT_OFFSET);
    uint64_t n_bytes = read_u64(entry + ENT_SIZE);
    if (count > UINT64_MAX / element_size || count * element_size != n_bytes) {
        return TE_ERR_BAD_TENSOR;
    }
    if (offset > size || n_bytes > size - offset) {
        return TE_ERR_OUT_OF_BOUNDS;
    }
    if (offset % TEMB_ALIGNMENT != 0) {
        return TE_ERR_MISALIGNED;
    }
    if (offset < data_start) {
        return TE_ERR_OVERLAP; /* inside the header or the tensor table */
    }

    t->name = (const char *)entry + ENT_NAME;
    t->dtype = (te_dtype)dtype;
    t->n_dims = n_dims;
    t->data = base + offset;
    t->size = (size_t)n_bytes;
    return TE_OK;
}

static int compare_by_name(const void *a, const void *b) {
    const te_tensor *ta = *(const te_tensor *const *)a;
    const te_tensor *tb = *(const te_tensor *const *)b;
    return strcmp(ta->name, tb->name);
}

static int compare_by_offset(const void *a, const void *b) {
    const unsigned char *pa = (*(const te_tensor *const *)a)->data;
    const unsigned char *pb = (*(const te_tensor *const *)b)->data;
    return pa < pb ? -1 : pa > pb ? 1 : 0;
}

/* Rejects tensors whose data overlap. Leaves model->by_name sorted by offset. */
static te_status check_overlaps(te_model *model) {
    qsort(model->by_name, model->n_tensors, sizeof *model->by_name, compare_by_offset);
    for (size_t i = 1; i < model->n_tensors; i++) {
        const te_tensor *prev = model->by_name[i - 1];
        const unsigned char *prev_end = (const unsigned char *)prev->data + prev->size;
        if ((const unsigned char *)model->by_name[i]->data < prev_end) {
            return TE_ERR_OVERLAP;
        }
    }
    return TE_OK;
}

/* Sorts model->by_name by name and rejects duplicate names. */
static te_status index_names(te_model *model) {
    qsort(model->by_name, model->n_tensors, sizeof *model->by_name, compare_by_name);
    for (size_t i = 1; i < model->n_tensors; i++) {
        if (strcmp(model->by_name[i - 1]->name, model->by_name[i]->name) == 0) {
            return TE_ERR_BAD_TENSOR;
        }
    }
    return TE_OK;
}

static const te_tensor *find_tensor(const te_model *model, const char *name) {
    size_t lo = 0;
    size_t hi = model->n_tensors;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int cmp = strcmp(name, model->by_name[mid]->name);
        if (cmp == 0) {
            return model->by_name[mid];
        }
        if (cmp < 0) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return NULL;
}

/*
 * Checks that the tensor `name` exists with the given type and shape. A
 * dimension of 0 in `rows`/`cols` means the tensor has fewer dimensions:
 * cols == 0 is a vector of `rows` elements, rows == 0 a vector of any length.
 */
static te_status require_tensor(const te_model *model, const char *name, te_dtype dtype,
                                uint32_t rows, uint32_t cols, const te_tensor **out) {
    const te_tensor *t = find_tensor(model, name);
    if (t == NULL || t->dtype != dtype) {
        return TE_ERR_BAD_MODEL;
    }
    if (cols == 0) {
        if (t->n_dims != 1 || (rows != 0 && t->shape[0] != rows)) {
            return TE_ERR_BAD_MODEL;
        }
    } else if (t->n_dims != 2 || t->shape[0] != rows || t->shape[1] != cols) {
        return TE_ERR_BAD_MODEL;
    }
    if (out != NULL) {
        *out = t;
    }
    return TE_OK;
}

/*
 * Checks a matrix weight that may be quantized: either f32 rows x cols, or,
 * from version 2 on, i8 rows x cols with an f32 tensor "<name>.scale" of
 * rows x n_groups, where n_groups divides cols and every scale is finite and
 * not negative.
 */
static te_status require_matrix(const te_model *model, const char *name, uint32_t rows,
                                uint32_t cols) {
    const te_tensor *t = find_tensor(model, name);
    if (t == NULL || t->dtype != TE_DTYPE_I8) {
        return require_tensor(model, name, TE_DTYPE_F32, rows, cols, NULL);
    }
    if (model->version < TEMB_QUANTIZED_VERSION) {
        return TE_ERR_BAD_MODEL;
    }
    te_status status = require_tensor(model, name, TE_DTYPE_I8, rows, cols, NULL);
    if (status != TE_OK) {
        return status;
    }
    char scale_name[TEMB_NAME_SIZE + 8];
    snprintf(scale_name, sizeof scale_name, "%s.scale", name);
    const te_tensor *scales = find_tensor(model, scale_name);
    if (scales == NULL || scales->dtype != TE_DTYPE_F32 || scales->n_dims != 2 ||
        scales->shape[0] != rows || cols % scales->shape[1] != 0) {
        return TE_ERR_BAD_MODEL;
    }
    const unsigned char *bytes = scales->data;
    for (size_t i = 0; i < scales->size / 4; i++) {
        float scale = read_f32(bytes + 4 * i);
        if (!isfinite(scale) || scale < 0.0f) {
            return TE_ERR_BAD_MODEL;
        }
    }
    return TE_OK;
}

/* Checks that every weight a BERT encoder needs is present with the right shape. */
static te_status check_encoder_tensors(const te_model *model) {
    const te_model_config *c = &model->config;
    const uint32_t hidden = c->hidden_size;
    const uint32_t inter = c->intermediate_size;
    te_status status;

    if ((status = require_matrix(model, "embeddings.word_embeddings.weight", c->vocab_size,
                                 hidden)) != TE_OK ||
        (status = require_tensor(model, "embeddings.position_embeddings.weight", TE_DTYPE_F32,
                                 c->max_positions, hidden, NULL)) != TE_OK ||
        (status = require_tensor(model, "embeddings.token_type_embeddings.weight", TE_DTYPE_F32,
                                 c->type_vocab_size, hidden, NULL)) != TE_OK ||
        (status = require_tensor(model, "embeddings.LayerNorm.weight", TE_DTYPE_F32, hidden, 0,
                                 NULL)) != TE_OK ||
        (status = require_tensor(model, "embeddings.LayerNorm.bias", TE_DTYPE_F32, hidden, 0,
                                 NULL)) != TE_OK) {
        return status;
    }

    static const struct {
        const char *suffix;
        int rows_are_inter; /* rows = intermediate_size instead of hidden_size */
        int cols;           /* 0: vector, 1: hidden_size columns, 2: intermediate_size */
    } layer_tensors[] = {
        {"attention.self.query.weight", 0, 1},
        {"attention.self.query.bias", 0, 0},
        {"attention.self.key.weight", 0, 1},
        {"attention.self.key.bias", 0, 0},
        {"attention.self.value.weight", 0, 1},
        {"attention.self.value.bias", 0, 0},
        {"attention.output.dense.weight", 0, 1},
        {"attention.output.dense.bias", 0, 0},
        {"attention.output.LayerNorm.weight", 0, 0},
        {"attention.output.LayerNorm.bias", 0, 0},
        {"intermediate.dense.weight", 1, 1},
        {"intermediate.dense.bias", 1, 0},
        {"output.dense.weight", 0, 2},
        {"output.dense.bias", 0, 0},
        {"output.LayerNorm.weight", 0, 0},
        {"output.LayerNorm.bias", 0, 0},
    };

    for (uint32_t layer = 0; layer < c->n_layers; layer++) {
        for (size_t i = 0; i < sizeof layer_tensors / sizeof layer_tensors[0]; i++) {
            char name[96];
            snprintf(name, sizeof name, "encoder.layer.%lu.%s", (unsigned long)layer,
                     layer_tensors[i].suffix);
            uint32_t rows = layer_tensors[i].rows_are_inter ? inter : hidden;
            uint32_t cols = layer_tensors[i].cols == 0   ? 0
                            : layer_tensors[i].cols == 1 ? hidden
                                                         : inter;
            status = cols == 0 ? require_tensor(model, name, TE_DTYPE_F32, rows, 0, NULL)
                               : require_matrix(model, name, rows, cols);
            if (status != TE_OK) {
                return status;
            }
        }
    }
    return TE_OK;
}

/*
 * Checks the tokenizer vocabulary (piece boundaries, piece types and scores)
 * and builds the tokenizer from it.
 */
static te_status init_tokenizer(te_model *model) {
    const te_model_config *c = &model->config;
    const te_tensor *pieces;
    const te_tensor *offsets;
    const te_tensor *scores;
    const te_tensor *types;
    te_status status;

    if ((status = require_tensor(model, "tokenizer.pieces", TE_DTYPE_U8, 0, 0, &pieces)) != TE_OK ||
        (status = require_tensor(model, "tokenizer.piece_offsets", TE_DTYPE_I32, c->n_tokens + 1, 0,
                                 &offsets)) != TE_OK ||
        (status = require_tensor(model, "tokenizer.scores", TE_DTYPE_F32, c->n_tokens, 0,
                                 &scores)) != TE_OK ||
        (status = require_tensor(model, "tokenizer.types", TE_DTYPE_U8, c->n_tokens, 0, &types)) !=
            TE_OK) {
        return status;
    }
    /* The normalization map is optional; if present it must be a byte vector. */
    if (find_tensor(model, "tokenizer.charsmap") != NULL &&
        (status = require_tensor(model, "tokenizer.charsmap", TE_DTYPE_U8, 0, 0, NULL)) != TE_OK) {
        return status;
    }

    /* Each piece is a non-empty slice of tokenizer.pieces; offsets increase strictly. */
    const unsigned char *offset_bytes = offsets->data;
    if (read_u32(offset_bytes) != 0) {
        return TE_ERR_BAD_MODEL;
    }
    uint32_t prev = 0;
    for (uint32_t i = 1; i <= c->n_tokens; i++) {
        uint32_t next = read_u32(offset_bytes + 4 * (size_t)i);
        if (next <= prev || next > pieces->size) {
            return TE_ERR_BAD_MODEL;
        }
        prev = next;
    }
    if (prev != pieces->size) {
        return TE_ERR_BAD_MODEL;
    }

    const unsigned char *type_bytes = types->data;
    const unsigned char *score_bytes = scores->data;
    for (uint32_t i = 0; i < c->n_tokens; i++) {
        unsigned type = type_bytes[i];
        if (type < PIECE_NORMAL || type > PIECE_BYTE ||
            !isfinite(read_f32(score_bytes + 4 * (size_t)i))) {
            return TE_ERR_BAD_MODEL;
        }
    }
    if (type_bytes[c->unk_id] != PIECE_UNKNOWN || type_bytes[c->bos_id] != PIECE_CONTROL ||
        type_bytes[c->eos_id] != PIECE_CONTROL || type_bytes[c->pad_id] != PIECE_CONTROL) {
        return TE_ERR_BAD_MODEL;
    }
    return te_tokenizer_init(&model->tokenizer, c, pieces, offsets, scores, types,
                             find_tensor(model, "tokenizer.charsmap"));
}

/* Parses and validates a whole .temb image into `model`. */
static te_status parse_model(te_model *model, const unsigned char *data, size_t size) {
    if (size < 4) {
        return TE_ERR_TRUNCATED;
    }
    if (memcmp(data + HDR_MAGIC, "TEMB", 4) != 0) {
        return TE_ERR_BAD_MAGIC;
    }
    if (size < TEMB_HEADER_SIZE) {
        return TE_ERR_TRUNCATED;
    }
    model->version = read_u32(data + HDR_VERSION);
    if (model->version < TEMB_MIN_VERSION || model->version > TEMB_MAX_VERSION) {
        return TE_ERR_UNSUPPORTED_VERSION;
    }

    uint64_t file_size = read_u64(data + HDR_FILE_SIZE);
    if (file_size > size) {
        return TE_ERR_TRUNCATED;
    }
    if (file_size < size) {
        return TE_ERR_BAD_HEADER;
    }

    uint64_t table_offset = read_u64(data + HDR_TABLE_OFFSET);
    uint32_t tensor_count = read_u32(data + HDR_TENSOR_COUNT);
    if (table_offset < TEMB_HEADER_SIZE || tensor_count == 0) {
        return TE_ERR_BAD_HEADER;
    }
    uint64_t table_size = (uint64_t)tensor_count * TEMB_ENTRY_SIZE;
    if (table_offset > size || table_size > size - table_offset) {
        return TE_ERR_OUT_OF_BOUNDS;
    }

    te_status status = parse_config(data, &model->config);
    if (status != TE_OK) {
        return status;
    }

    model->n_tensors = tensor_count;
    model->tensors = calloc(model->n_tensors, sizeof *model->tensors);
    model->by_name = calloc(model->n_tensors, sizeof *model->by_name);
    if (model->tensors == NULL || model->by_name == NULL) {
        return TE_ERR_OUT_OF_MEMORY;
    }

    const unsigned char *table = data + (size_t)table_offset;
    for (size_t i = 0; i < model->n_tensors; i++) {
        status = parse_entry(data, size, table + i * TEMB_ENTRY_SIZE, table_offset + table_size,
                             &model->tensors[i]);
        if (status != TE_OK) {
            return status;
        }
        model->by_name[i] = &model->tensors[i];
    }

    if ((status = check_overlaps(model)) != TE_OK || (status = index_names(model)) != TE_OK ||
        (status = check_encoder_tensors(model)) != TE_OK ||
        (status = init_tokenizer(model)) != TE_OK) {
        return status;
    }
    return TE_OK;
}

/* Validates the image and creates a model that refers to it. */
static te_status create_model(const unsigned char *data, size_t size, te_model **out_model) {
    if (!host_is_little_endian()) {
        return TE_ERR_UNSUPPORTED;
    }
    te_model *model = calloc(1, sizeof *model);
    if (model == NULL) {
        return TE_ERR_OUT_OF_MEMORY;
    }
    te_status status = parse_model(model, data, size);
    if (status != TE_OK) {
        te_model_free(model);
        return status;
    }
    *out_model = model;
    return TE_OK;
}

te_status te_model_load(const char *path, te_model **out_model) {
    if (out_model == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    *out_model = NULL;
    if (path == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }

    te_mapped_file map;
    te_status status = te_map_file(path, &map);
    if (status != TE_OK) {
        return status;
    }
    status = create_model(map.data, map.size, out_model);
    if (status != TE_OK) {
        te_unmap_file(&map);
        return status;
    }
    (*out_model)->map = map;
    return TE_OK;
}

te_status te_model_load_from_memory(const void *data, size_t size, te_model **out_model) {
    if (out_model == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    *out_model = NULL;
    if (data == NULL || (uintptr_t)data % TEMB_ALIGNMENT != 0) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    return create_model(data, size, out_model);
}

void te_model_free(te_model *model) {
    if (model == NULL) {
        return;
    }
    te_tokenizer_free(&model->tokenizer);
    free(model->tensors);
    free(model->by_name);
    te_unmap_file(&model->map);
    free(model);
}

const te_model_config *te_model_get_config(const te_model *model) {
    return model != NULL ? &model->config : NULL;
}

size_t te_model_tensor_count(const te_model *model) {
    return model != NULL ? model->n_tensors : 0;
}

te_status te_model_tensor_at(const te_model *model, size_t index, const te_tensor **out_tensor) {
    if (out_tensor == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    *out_tensor = NULL;
    if (model == NULL || index >= model->n_tensors) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    *out_tensor = &model->tensors[index];
    return TE_OK;
}

te_status te_model_find_tensor(const te_model *model, const char *name,
                               const te_tensor **out_tensor) {
    if (out_tensor == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    *out_tensor = NULL;
    if (model == NULL || name == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    *out_tensor = find_tensor(model, name);
    return *out_tensor != NULL ? TE_OK : TE_ERR_NOT_FOUND;
}

te_status te_tokenize(const te_model *model, const char *text, size_t text_size, int32_t *ids,
                      size_t max_ids, size_t *n_ids) {
    if (n_ids == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    *n_ids = 0;
    if (model == NULL || (text == NULL && text_size > 0) || (ids == NULL && max_ids > 0)) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    if (text == NULL) {
        text = ""; /* no pointer arithmetic on NULL, even with a zero offset */
    }
    return te_tokenizer_encode(&model->tokenizer, (const unsigned char *)text, text_size, ids,
                               max_ids, n_ids);
}

te_status te_token_piece(const te_model *model, int32_t id, const char **piece,
                         size_t *piece_size) {
    if (piece == NULL || piece_size == NULL) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    *piece = NULL;
    *piece_size = 0;
    if (model == NULL || id < 0 || (uint32_t)id >= model->config.n_tokens) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    const te_tokenizer *tok = &model->tokenizer;
    *piece = (const char *)tok->pieces + tok->offsets[id];
    *piece_size = tok->offsets[id + 1] - tok->offsets[id];
    return TE_OK;
}
