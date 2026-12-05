#include "fixture.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

/* With AddressSanitizer, poison the slack after an image so overreads are caught. */
#if defined(__SANITIZE_ADDRESS__)
#define FX_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define FX_ASAN 1
#endif
#endif

#ifdef FX_ASAN
#include <sanitizer/asan_interface.h>
#define FX_POISON(p, n) ASAN_POISON_MEMORY_REGION((p), (n))
#define FX_UNPOISON(p, n) ASAN_UNPOISON_MEMORY_REGION((p), (n))
#else
#define FX_POISON(p, n) ((void)(p), (void)(n))
#define FX_UNPOISON(p, n) ((void)(p), (void)(n))
#endif

enum { DTYPE_F32 = 0, DTYPE_I32 = 2, DTYPE_I8 = 3, DTYPE_U8 = 4 };

/* What a tensor holds: plain data, the int8 values of a weight, or that weight's scales. */
enum { SPEC_PLAIN, SPEC_Q8, SPEC_SCALE };
enum { PIECE_NORMAL = 1, PIECE_UNKNOWN = 2, PIECE_CONTROL = 3 };

#define FX_MAX_TENSORS 64

typedef struct tensor_spec {
    char name[FX_NAME_SIZE];
    uint32_t dtype;
    uint32_t n_dims;
    uint32_t shape[2];
    size_t source; /* index in the unquantized order, for the weight values */
    int kind;      /* SPEC_* */
    uint32_t cols; /* columns of the quantized weight (SPEC_Q8 and SPEC_SCALE) */
} tensor_spec;

const char *const fixture_pieces[FX_N_TOKENS] = {
    "<s>", "<pad>", "</s>", "<unk>", "\xe2\x96\x81hello", "\xe2\x96\x81world", "\xe2\x96\x81", "h",
    "e",   "l",     "o",    "<mask>"};

static const unsigned char piece_types[FX_N_TOKENS] = {
    PIECE_CONTROL, PIECE_CONTROL, PIECE_CONTROL, PIECE_UNKNOWN, PIECE_NORMAL, PIECE_NORMAL,
    PIECE_NORMAL,  PIECE_NORMAL,  PIECE_NORMAL,  PIECE_NORMAL,  PIECE_NORMAL, PIECE_CONTROL};

/*
 * The fixture's normalization map, in key order. fixture_charsmap() encodes it
 * as a darts-clone double-array trie with the same algorithm as
 * tools/charsmap.py, so the Python tests can check that both agree.
 */
static const struct {
    const char *key;
    const char *value;
} charsmap_entries[] = {
    {"o\xcc\x88", "o"},    /* o followed by U+0308 COMBINING DIAERESIS */
    {"\xc2\xa0", " "},     /* U+00A0 NO-BREAK SPACE */
    {"\xe2\x80\x8b", ""},  /* U+200B ZERO WIDTH SPACE */
    {"\xef\xbd\x85", "e"}, /* U+FF45 FULLWIDTH LATIN SMALL LETTER E */
    {"\xef\xbd\x88", "h"}, /* U+FF48 FULLWIDTH LATIN SMALL LETTER H */
};

#define CHARSMAP_MAX_UNITS 1024
#define CHARSMAP_MAX_NODES 32

typedef struct trie_node {
    int child[256]; /* node index, or -1 */
    long value;     /* offset of the replacement, or -1 */
} trie_node;

typedef struct charsmap_builder {
    trie_node nodes[CHARSMAP_MAX_NODES];
    int n_nodes;
    uint32_t units[CHARSMAP_MAX_UNITS];
    unsigned char used[CHARSMAP_MAX_UNITS];
    size_t n_units;
} charsmap_builder;

static int new_node(charsmap_builder *b) {
    trie_node *node = &b->nodes[b->n_nodes];
    for (int i = 0; i < 256; i++) {
        node->child[i] = -1;
    }
    node->value = -1;
    return b->n_nodes++;
}

/* Places the children of `node`, whose unit is at `position`, as tools/charsmap.py does. */
static void place(charsmap_builder *b, int node, size_t position) {
    const trie_node *n = &b->nodes[node];
    size_t base = 1;
    for (;;) {
        int free_slots = 1;
        for (size_t label = 0; label < 256 && free_slots; label++) {
            int present = label == 0 ? n->value >= 0 : n->child[label] >= 0;
            if (present && b->used[base ^ label]) {
                free_slots = 0;
            }
        }
        if (free_slots) {
            break;
        }
        base++;
    }
    b->units[position] |= (uint32_t)(position ^ base) << 10 | (uint32_t)(n->value >= 0) << 8;
    for (size_t label = 0; label < 256; label++) {
        int present = label == 0 ? n->value >= 0 : n->child[label] >= 0;
        if (!present) {
            continue;
        }
        size_t child = base ^ label;
        b->used[child] = 1;
        if (child + 1 > b->n_units) {
            b->n_units = child + 1;
        }
        b->units[child] = label == 0 ? 0x80000000u | (uint32_t)n->value : (uint32_t)label;
    }
    for (size_t label = 1; label < 256; label++) {
        if (n->child[label] >= 0) {
            place(b, n->child[label], base ^ label);
        }
    }
}

const unsigned char *fixture_charsmap(size_t *size) {
    static unsigned char data[4 + 4 * CHARSMAP_MAX_UNITS + 64];
    static size_t data_size = 0;
    if (data_size == 0) {
        static charsmap_builder b;
        unsigned char normalized[64];
        size_t normalized_size = 0;
        memset(&b, 0, sizeof b);
        new_node(&b);
        for (size_t i = 0; i < sizeof charsmap_entries / sizeof charsmap_entries[0]; i++) {
            int node = 0;
            for (const char *p = charsmap_entries[i].key; *p != '\0'; p++) {
                unsigned char c = (unsigned char)*p;
                if (b.nodes[node].child[c] < 0) {
                    int created = new_node(&b);
                    b.nodes[node].child[c] = created;
                }
                node = b.nodes[node].child[c];
            }
            b.nodes[node].value = (long)normalized_size;
            size_t len = strlen(charsmap_entries[i].value) + 1;
            memcpy(normalized + normalized_size, charsmap_entries[i].value, len);
            normalized_size += len;
        }
        b.used[0] = 1;
        b.n_units = 1;
        place(&b, 0, 0);

        fx_put_u32(data, (uint32_t)(4 * b.n_units));
        for (size_t i = 0; i < b.n_units; i++) {
            fx_put_u32(data + 4 + 4 * i, b.units[i]);
        }
        memcpy(data + 4 + 4 * b.n_units, normalized, normalized_size);
        data_size = 4 + 4 * b.n_units + normalized_size;
    }
    *size = data_size;
    return data;
}

static size_t add(tensor_spec *specs, size_t n, const char *name, uint32_t dtype, uint32_t rows,
                  uint32_t cols) {
    tensor_spec *s = &specs[n];
    memset(s, 0, sizeof *s);
    snprintf(s->name, sizeof s->name, "%s", name);
    s->dtype = dtype;
    s->n_dims = cols == 0 ? 1u : 2u;
    s->shape[0] = rows;
    s->shape[1] = cols;
    s->source = n;
    s->kind = SPEC_PLAIN;
    return n + 1;
}

/* Whether the exporter would quantize this tensor: the word embeddings and encoder matrices. */
static int is_quantizable(const tensor_spec *s) {
    return s->n_dims == 2 && s->dtype == DTYPE_F32 &&
           (strcmp(s->name, "embeddings.word_embeddings.weight") == 0 ||
            strncmp(s->name, "encoder.layer.", 14) == 0);
}

/* Replaces each quantizable tensor by its int8 values and its scales. Returns the count. */
static size_t quantize_specs(const tensor_spec *in, size_t n, tensor_spec *out,
                             uint32_t group_size) {
    size_t count = 0;
    for (size_t i = 0; i < n; i++) {
        out[count] = in[i];
        if (!is_quantizable(&in[i])) {
            count++;
            continue;
        }
        out[count].dtype = DTYPE_I8;
        out[count].kind = SPEC_Q8;
        out[count].cols = in[i].shape[1];
        count++;
        out[count] = out[count - 1];
        snprintf(out[count].name, sizeof out[count].name, "%.*s.scale", (int)(FX_NAME_SIZE - 8),
                 in[i].name);
        out[count].dtype = DTYPE_F32;
        out[count].kind = SPEC_SCALE;
        out[count].shape[1] = in[i].shape[1] / group_size;
        count++;
    }
    return count;
}

float fixture_quantize(const float *values, size_t n, signed char *out) {
    float max = 0.0f;
    for (size_t i = 0; i < n; i++) {
        max = fabsf(values[i]) > max ? fabsf(values[i]) : max;
    }
    float scale = max / 127.0f;
    for (size_t i = 0; i < n; i++) {
        float q = scale > 0.0f ? nearbyintf(values[i] / scale) : 0.0f;
        out[i] = (signed char)(q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
    }
    return scale;
}

static uint32_t pieces_size(void) {
    size_t total = 0;
    for (size_t i = 0; i < FX_N_TOKENS; i++) {
        total += strlen(fixture_pieces[i]);
    }
    return (uint32_t)total;
}

/* Lists the fixture's tensors in file order. Returns the count. */
static size_t list_tensors(tensor_spec *specs) {
    const uint32_t h = FX_HIDDEN_SIZE;
    const uint32_t inter = FX_INTERMEDIATE_SIZE;
    size_t n = 0;
    n = add(specs, n, "embeddings.word_embeddings.weight", DTYPE_F32, FX_VOCAB_SIZE, h);
    n = add(specs, n, "embeddings.position_embeddings.weight", DTYPE_F32, FX_MAX_POSITIONS, h);
    n = add(specs, n, "embeddings.token_type_embeddings.weight", DTYPE_F32, FX_TYPE_VOCAB_SIZE, h);
    n = add(specs, n, "embeddings.LayerNorm.weight", DTYPE_F32, h, 0);
    n = add(specs, n, "embeddings.LayerNorm.bias", DTYPE_F32, h, 0);

    static const struct {
        const char *suffix;
        int rows_inter;
        int cols; /* 0: vector, 1: hidden, 2: intermediate */
    } layer[] = {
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
    for (unsigned l = 0; l < FX_N_LAYERS; l++) {
        for (size_t i = 0; i < sizeof layer / sizeof layer[0]; i++) {
            char name[FX_NAME_SIZE];
            snprintf(name, sizeof name, "encoder.layer.%u.%s", l, layer[i].suffix);
            uint32_t rows = layer[i].rows_inter ? inter : h;
            uint32_t cols = layer[i].cols == 0 ? 0 : layer[i].cols == 1 ? h : inter;
            n = add(specs, n, name, DTYPE_F32, rows, cols);
        }
    }

    /* tokenizer.types comes last, so dropping the last entry removes a required tensor. */
    size_t charsmap_size;
    fixture_charsmap(&charsmap_size);
    n = add(specs, n, "tokenizer.charsmap", DTYPE_U8, (uint32_t)charsmap_size, 0);
    n = add(specs, n, "tokenizer.pieces", DTYPE_U8, pieces_size(), 0);
    n = add(specs, n, "tokenizer.piece_offsets", DTYPE_I32, FX_N_TOKENS + 1, 0);
    n = add(specs, n, "tokenizer.scores", DTYPE_F32, FX_N_TOKENS, 0);
    n = add(specs, n, "tokenizer.types", DTYPE_U8, FX_N_TOKENS, 0);
    return n;
}

static size_t spec_bytes(const tensor_spec *s) {
    size_t count = s->shape[0];
    if (s->n_dims == 2) {
        count *= s->shape[1];
    }
    return count * (s->dtype == DTYPE_U8 || s->dtype == DTYPE_I8 ? 1u : 4u);
}

static size_t align_up(size_t value) {
    return (value + FX_ALIGNMENT - 1) / FX_ALIGNMENT * FX_ALIGNMENT;
}

uint32_t fx_get_u32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

uint64_t fx_get_u64(const unsigned char *p) {
    return (uint64_t)fx_get_u32(p) | (uint64_t)fx_get_u32(p + 4) << 32;
}

void fx_put_u32(unsigned char *p, uint32_t value) {
    for (int i = 0; i < 4; i++) {
        p[i] = (unsigned char)(value >> (8 * i));
    }
}

void fx_put_u64(unsigned char *p, uint64_t value) {
    fx_put_u32(p, (uint32_t)value);
    fx_put_u32(p + 4, (uint32_t)(value >> 32));
}

void fx_put_f32(unsigned char *p, float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    fx_put_u32(p, bits);
}

float fixture_f32_value(size_t index, size_t element) {
    return (float)index + (float)(element % 256) / 256.0f;
}

static int alloc_image(fixture *f, size_t size) {
    memset(f, 0, sizeof *f);
    size_t block_size = size + FX_ALIGNMENT;
    unsigned char *block = calloc(1, block_size);
    if (block == NULL) {
        return -1;
    }
    size_t shift = (size_t)((FX_ALIGNMENT - (uintptr_t)block % FX_ALIGNMENT) % FX_ALIGNMENT);
    f->block = block;
    f->block_size = block_size;
    f->data = block + shift;
    f->size = size;
    FX_POISON(f->data + size, block_size - shift - size);
    return 0;
}

void fixture_free(fixture *f) {
    if (f->block != NULL) {
        FX_UNPOISON(f->block, f->block_size);
        free(f->block);
    }
    memset(f, 0, sizeof *f);
}

int fixture_copy(fixture *dst, const fixture *src, size_t size) {
    if (size > src->size) {
        size = src->size;
    }
    if (alloc_image(dst, size) != 0) {
        return -1;
    }
    if (size > 0) {
        memcpy(dst->data, src->data, size);
    }
    return 0;
}

/* Writes the int8 values or the scales of a quantized weight, group by group. */
static void write_quantized(unsigned char *out, const tensor_spec *s,
                            float (*value)(size_t, size_t), uint32_t group_size) {
    float group[64];
    signed char q[64];
    for (uint32_t r = 0; r < s->shape[0]; r++) {
        for (uint32_t g = 0; g < s->cols / group_size; g++) {
            size_t first = (size_t)r * s->cols + (size_t)g * group_size;
            for (uint32_t k = 0; k < group_size; k++) {
                group[k] = value(s->source, first + k);
            }
            float scale = fixture_quantize(group, group_size, q);
            if (s->kind == SPEC_Q8) {
                memcpy(out + first, q, group_size);
            } else {
                fx_put_f32(out + 4 * ((size_t)r * (s->cols / group_size) + g), scale);
            }
        }
    }
}

static void write_data(unsigned char *out, const tensor_spec *s, float (*value)(size_t, size_t),
                       uint32_t group_size) {
    if (strcmp(s->name, "tokenizer.charsmap") == 0) {
        size_t size;
        const unsigned char *charsmap = fixture_charsmap(&size);
        memcpy(out, charsmap, size);
    } else if (strcmp(s->name, "tokenizer.pieces") == 0) {
        size_t pos = 0;
        for (size_t i = 0; i < FX_N_TOKENS; i++) {
            size_t len = strlen(fixture_pieces[i]);
            memcpy(out + pos, fixture_pieces[i], len);
            pos += len;
        }
    } else if (strcmp(s->name, "tokenizer.piece_offsets") == 0) {
        uint32_t pos = 0;
        fx_put_u32(out, 0);
        for (size_t i = 0; i < FX_N_TOKENS; i++) {
            pos += (uint32_t)strlen(fixture_pieces[i]);
            fx_put_u32(out + 4 * (i + 1), pos);
        }
    } else if (strcmp(s->name, "tokenizer.scores") == 0) {
        for (size_t i = 0; i < FX_N_TOKENS; i++) {
            fx_put_f32(out + 4 * i, piece_types[i] == PIECE_NORMAL ? -(float)i : 0.0f);
        }
    } else if (strcmp(s->name, "tokenizer.types") == 0) {
        memcpy(out, piece_types, FX_N_TOKENS);
    } else if (s->kind != SPEC_PLAIN) {
        write_quantized(out, s, value, group_size);
    } else {
        size_t count = spec_bytes(s) / 4;
        for (size_t i = 0; i < count; i++) {
            fx_put_f32(out + 4 * i, value(s->source, i));
        }
    }
}

int fixture_build(fixture *f) {
    return fixture_build_with(f, NULL);
}

int fixture_build_with(fixture *f, const fixture_options *options) {
    tensor_spec plain[FX_MAX_TENSORS];
    tensor_spec specs[FX_MAX_TENSORS];
    size_t offsets[FX_MAX_TENSORS];
    float (*value)(size_t, size_t) =
        options != NULL && options->value != NULL ? options->value : fixture_f32_value;
    uint32_t group_size = options != NULL ? options->group_size : 0;
    size_t n = list_tensors(plain);
    if (group_size != 0) {
        n = quantize_specs(plain, n, specs, group_size);
    } else {
        memcpy(specs, plain, n * sizeof *specs);
    }

    size_t pos = align_up(FX_HEADER_SIZE + n * FX_ENTRY_SIZE);
    size_t end = pos;
    for (size_t i = 0; i < n; i++) {
        offsets[i] = pos;
        end = pos + spec_bytes(&specs[i]);
        pos = align_up(end);
    }
    if (alloc_image(f, end) != 0) {
        return -1;
    }

    unsigned char *h = f->data;
    memcpy(h + FX_HDR_MAGIC, "TEMB", 4);
    fx_put_u32(h + FX_HDR_VERSION, group_size != 0 ? 2 : 1);
    fx_put_u64(h + FX_HDR_FILE_SIZE, end);
    fx_put_u64(h + FX_HDR_TABLE_OFFSET, FX_HEADER_SIZE);
    fx_put_u32(h + FX_HDR_TENSOR_COUNT, (uint32_t)n);
    fx_put_u32(h + FX_HDR_ARCH, 1);
    fx_put_u32(h + FX_HDR_N_LAYERS, FX_N_LAYERS);
    fx_put_u32(h + FX_HDR_HIDDEN_SIZE, FX_HIDDEN_SIZE);
    fx_put_u32(h + FX_HDR_N_HEADS, FX_N_HEADS);
    fx_put_u32(h + FX_HDR_INTERMEDIATE_SIZE, FX_INTERMEDIATE_SIZE);
    fx_put_u32(h + FX_HDR_VOCAB_SIZE, FX_VOCAB_SIZE);
    fx_put_u32(h + FX_HDR_MAX_POSITIONS, FX_MAX_POSITIONS);
    fx_put_u32(h + FX_HDR_TYPE_VOCAB_SIZE, FX_TYPE_VOCAB_SIZE);
    fx_put_u32(h + FX_HDR_POSITION_OFFSET, 0);
    fx_put_f32(h + FX_HDR_LAYER_NORM_EPS, 1e-12f);
    fx_put_u32(h + FX_HDR_ACTIVATION, 1);
    fx_put_u32(h + FX_HDR_POOLING, 1);
    fx_put_u32(h + FX_HDR_TOKENIZER_TYPE, 1);
    fx_put_u32(h + FX_HDR_N_TOKENS, FX_N_TOKENS);
    fx_put_u32(h + FX_HDR_BOS_ID, FX_BOS_ID);
    fx_put_u32(h + FX_HDR_EOS_ID, FX_EOS_ID);
    fx_put_u32(h + FX_HDR_PAD_ID, FX_PAD_ID);
    fx_put_u32(h + FX_HDR_UNK_ID, FX_UNK_ID);
    fx_put_u32(h + FX_HDR_TOKENIZER_FLAGS, FX_TOKENIZER_FLAGS);

    for (size_t i = 0; i < n; i++) {
        unsigned char *e = f->data + FX_HEADER_SIZE + i * FX_ENTRY_SIZE;
        memcpy(e + FX_ENT_NAME, specs[i].name, FX_NAME_SIZE);
        fx_put_u64(e + FX_ENT_OFFSET, offsets[i]);
        fx_put_u64(e + FX_ENT_SIZE, spec_bytes(&specs[i]));
        fx_put_u32(e + FX_ENT_DTYPE, specs[i].dtype);
        fx_put_u32(e + FX_ENT_N_DIMS, specs[i].n_dims);
        fx_put_u32(e + FX_ENT_SHAPE, specs[i].shape[0]);
        fx_put_u32(e + FX_ENT_SHAPE + 4, specs[i].n_dims == 2 ? specs[i].shape[1] : 1);
        fx_put_u32(e + FX_ENT_SHAPE + 8, 1);
        fx_put_u32(e + FX_ENT_SHAPE + 12, 1);
        write_data(f->data + offsets[i], &specs[i], value, group_size);
    }
    return 0;
}

size_t fixture_tensor_count(void) {
    tensor_spec specs[FX_MAX_TENSORS];
    return list_tensors(specs);
}

const char *fixture_tensor_name(size_t index) {
    static tensor_spec specs[FX_MAX_TENSORS];
    size_t n = list_tensors(specs);
    return index < n ? specs[index].name : NULL;
}

size_t fixture_entry_offset(const fixture *f, size_t index) {
    return (size_t)fx_get_u64(f->data + FX_HDR_TABLE_OFFSET) + index * FX_ENTRY_SIZE;
}

long fixture_find_entry(const fixture *f, const char *name) {
    uint32_t count = fx_get_u32(f->data + FX_HDR_TENSOR_COUNT);
    for (uint32_t i = 0; i < count; i++) {
        const unsigned char *e = f->data + fixture_entry_offset(f, i);
        if (strncmp((const char *)e, name, FX_NAME_SIZE) == 0) {
            return (long)i;
        }
    }
    return -1;
}

#ifdef _WIN32
/* Opens a file with a UTF-8 path; the narrow CRT functions use the ANSI code page. */
static FILE *open_file(const char *path, const wchar_t *mode) {
    wchar_t wide[1024];
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, 1024) == 0) {
        return NULL;
    }
    return _wfopen(wide, mode);
}

int fixture_remove_file(const char *path) {
    wchar_t wide[1024];
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, 1024) == 0) {
        return -1;
    }
    return _wremove(wide) == 0 ? 0 : -1;
}
#define FX_WRITE_MODE L"wb"
#else
static FILE *open_file(const char *path, const char *mode) {
    return fopen(path, mode);
}

int fixture_remove_file(const char *path) {
    return remove(path) == 0 ? 0 : -1;
}
#define FX_WRITE_MODE "wb"
#endif

int fixture_write_file(const unsigned char *data, size_t size, const char *path) {
    FILE *file = open_file(path, FX_WRITE_MODE);
    if (file == NULL) {
        return -1;
    }
    size_t written = size > 0 ? fwrite(data, 1, size, file) : 0;
    int closed = fclose(file);
    return written == size && closed == 0 ? 0 : -1;
}
