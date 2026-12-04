/*
 * Tokenizer for SentencePiece unigram models. It reproduces the pipeline the
 * Hugging Face tokenizer runs for XLM-RoBERTa models (docs/tokenizer.md):
 *
 *   1. split out special tokens (<s>, <mask>, ...) written in the input
 *   2. normalize with the SentencePiece normalization map, per grapheme
 *   3. split on whitespace; start each word with U+2581 and split before
 *      every U+2581
 *   4. find the most likely pieces of each word with the Viterbi algorithm
 *   5. add <s> and </s>
 */
#include "tokenizer.h"

#include <stdlib.h>
#include <string.h>

#include "unicode_data.h"

/* SentencePiece piece types. */
enum { PIECE_UNKNOWN = 2, PIECE_CONTROL = 3, PIECE_USER_DEFINED = 4 };

/* Score penalty of an unknown character, below the lowest piece score (K_UNK_PENALTY). */
#define UNK_PENALTY 10.0

/* Clusters shorter than this are normalized as a whole (Hugging Face's Precompiled). */
#define GRAPHEME_LOOKUP_LIMIT 6

/* U+2581 LOWER ONE EIGHTH BLOCK, which marks the start of a word. */
static const unsigned char METASPACE[3] = {0xE2, 0x96, 0x81};

/* ---- Growable buffers ---------------------------------------------------- */

typedef struct byte_buffer {
    unsigned char *data;
    size_t size;
    size_t capacity;
} byte_buffer;

typedef struct id_buffer {
    int32_t *data;
    size_t size;
    size_t capacity;
} id_buffer;

/*
 * Reallocates `data` to hold at least `needed` elements, doubling the
 * capacity. Returns the new block and updates *capacity, or returns NULL and
 * leaves both unchanged.
 */
static void *grow(void *data, size_t *capacity, size_t needed, size_t element_size) {
    size_t capacity_new = *capacity > 0 ? *capacity : 64;
    while (capacity_new < needed) {
        if (capacity_new > SIZE_MAX / 2 / element_size) {
            return NULL;
        }
        capacity_new *= 2;
    }
    void *grown = realloc(data, capacity_new * element_size);
    if (grown != NULL) {
        *capacity = capacity_new;
    }
    return grown;
}

static int append_bytes(byte_buffer *b, const void *bytes, size_t n) {
    if (n == 0) {
        return 0;
    }
    if (b->size > SIZE_MAX - n) {
        return -1;
    }
    if (b->size + n > b->capacity) {
        unsigned char *grown = grow(b->data, &b->capacity, b->size + n, 1);
        if (grown == NULL) {
            return -1;
        }
        b->data = grown;
    }
    memcpy(b->data + b->size, bytes, n);
    b->size += n;
    return 0;
}

static int append_id(id_buffer *b, uint32_t id) {
    if (b->size + 1 > b->capacity) {
        int32_t *grown = grow(b->data, &b->capacity, b->size + 1, sizeof *b->data);
        if (grown == NULL) {
            return -1;
        }
        b->data = grown;
    }
    b->data[b->size++] = (int32_t)id;
    return 0;
}

/* ---- UTF-8 ----------------------------------------------------------------- */

/* Decodes the code point at s[0..n). Returns its length, or 0 if the bytes are not valid UTF-8. */
static size_t utf8_decode(const unsigned char *s, size_t n, uint32_t *cp) {
    if (n == 0) {
        return 0;
    }
    unsigned char c = s[0];
    if (c < 0x80) {
        *cp = c;
        return 1;
    }
    size_t len;
    uint32_t min;
    uint32_t value;
    if (c >= 0xC2 && c <= 0xDF) {
        len = 2;
        min = 0x80;
        value = c & 0x1Fu;
    } else if (c >= 0xE0 && c <= 0xEF) {
        len = 3;
        min = 0x800;
        value = c & 0x0Fu;
    } else if (c >= 0xF0 && c <= 0xF4) {
        len = 4;
        min = 0x10000;
        value = c & 0x07u;
    } else {
        return 0;
    }
    if (n < len) {
        return 0;
    }
    for (size_t i = 1; i < len; i++) {
        if ((s[i] & 0xC0) != 0x80) {
            return 0;
        }
        value = value << 6 | (s[i] & 0x3Fu);
    }
    if (value < min || value > 0x10FFFF || (value >= 0xD800 && value <= 0xDFFF)) {
        return 0;
    }
    *cp = value;
    return len;
}

static int utf8_valid(const unsigned char *s, size_t n) {
    uint32_t cp;
    for (size_t pos = 0; pos < n;) {
        size_t len = utf8_decode(s + pos, n - pos, &cp);
        if (len == 0) {
            return 0;
        }
        pos += len;
    }
    return 1;
}

/* Length of the UTF-8 sequence that starts with byte `c`, for valid text. */
static size_t utf8_length(unsigned char c) {
    return c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
}

/* Rust's char::is_whitespace (the Unicode White_Space property), used by WhitespaceSplit. */
static int is_whitespace(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
           cp == 0x205F || cp == 0x3000;
}

/* ---- Grapheme clusters ------------------------------------------------------ */

static te_gcb grapheme_break(uint32_t cp) {
    if (cp >= 0xAC00 && cp <= 0xD7A3) {
        return (cp - 0xAC00) % 28 == 0 ? TE_GCB_LV : TE_GCB_LVT;
    }
    size_t lo = 0;
    size_t hi = te_gcb_range_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cp < te_gcb_ranges[mid].first) {
            hi = mid;
        } else if (cp > te_gcb_ranges[mid].last) {
            lo = mid + 1;
        } else {
            return te_gcb_ranges[mid].value;
        }
    }
    return TE_GCB_OTHER;
}

/*
 * Whether two adjacent code points belong to one extended grapheme cluster
 * (UAX #29 rules GB3 to GB9b). The emoji and regional indicator rules
 * (GB11 to GB13) are left out: they only join clusters that are already six
 * bytes or longer, and those are normalized one code point at a time anyway.
 */
static int joins_cluster(te_gcb before, te_gcb after) {
    if (before == TE_GCB_CR && after == TE_GCB_LF) {
        return 1;
    }
    if (before == TE_GCB_CR || before == TE_GCB_LF || before == TE_GCB_CONTROL ||
        after == TE_GCB_CR || after == TE_GCB_LF || after == TE_GCB_CONTROL) {
        return 0;
    }
    if (before == TE_GCB_L &&
        (after == TE_GCB_L || after == TE_GCB_V || after == TE_GCB_LV || after == TE_GCB_LVT)) {
        return 1;
    }
    if ((before == TE_GCB_LV || before == TE_GCB_V) && (after == TE_GCB_V || after == TE_GCB_T)) {
        return 1;
    }
    if ((before == TE_GCB_LVT || before == TE_GCB_T) && after == TE_GCB_T) {
        return 1;
    }
    return after == TE_GCB_EXTEND || after == TE_GCB_ZWJ || after == TE_GCB_SPACING_MARK ||
           before == TE_GCB_PREPEND;
}

/* End of the grapheme cluster that starts at s[pos], in valid UTF-8 text of n bytes. */
static size_t cluster_end(const unsigned char *s, size_t n, size_t pos) {
    uint32_t cp = 0;
    pos += utf8_decode(s + pos, n - pos, &cp);
    te_gcb before = grapheme_break(cp);
    while (pos < n) {
        size_t len = utf8_decode(s + pos, n - pos, &cp);
        te_gcb after = grapheme_break(cp);
        if (!joins_cluster(before, after)) {
            break;
        }
        before = after;
        pos += len;
    }
    return pos;
}

/* ---- Normalization map --------------------------------------------------- */

static uint32_t read_u32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint32_t unit_at(const te_tokenizer *tok, size_t index) {
    return read_u32(tok->units + 4 * index);
}

static size_t unit_offset(uint32_t unit) {
    return (size_t)(unit >> 10) << ((unit & (1u << 9)) >> 6);
}

/*
 * Returns the replacement of the shortest key in the normalization map that
 * is a prefix of s[0..n), or NULL. Every index is checked, so a corrupted map
 * gives wrong results but never reads outside the tensor.
 */
static const char *shortest_match(const te_tokenizer *tok, const unsigned char *s, size_t n) {
    if (tok->n_units == 0) {
        return NULL;
    }
    size_t pos = unit_offset(unit_at(tok, 0));
    for (size_t i = 0; i < n && s[i] != 0; i++) {
        pos ^= s[i];
        if (pos >= tok->n_units) {
            return NULL;
        }
        uint32_t unit = unit_at(tok, pos);
        if ((unit & (0x80000000u | 0xFFu)) != s[i]) {
            return NULL;
        }
        pos ^= unit_offset(unit);
        if (pos >= tok->n_units) {
            return NULL;
        }
        if (unit & (1u << 8)) {
            uint32_t value = unit_at(tok, pos) & 0x7FFFFFFFu;
            return value < tok->normalized_size ? tok->normalized + value : NULL;
        }
    }
    return NULL;
}

/*
 * Normalizes s[0..n) as Hugging Face's Precompiled normalizer does: a
 * grapheme cluster shorter than six bytes whose start matches a key is
 * replaced as a whole; otherwise each code point is looked up on its own.
 */
static int normalize(const te_tokenizer *tok, const unsigned char *s, size_t n, byte_buffer *out) {
    for (size_t pos = 0; pos < n;) {
        size_t end = cluster_end(s, n, pos);
        const char *replacement = NULL;
        if (end - pos < GRAPHEME_LOOKUP_LIMIT) {
            replacement = shortest_match(tok, s + pos, end - pos);
        }
        if (replacement != NULL) {
            if (append_bytes(out, replacement, strlen(replacement)) != 0) {
                return -1;
            }
        } else {
            for (size_t p = pos; p < end;) {
                size_t len = utf8_length(s[p]);
                replacement = shortest_match(tok, s + p, len);
                int failed = replacement != NULL
                                 ? append_bytes(out, replacement, strlen(replacement))
                                 : append_bytes(out, s + p, len);
                if (failed) {
                    return -1;
                }
                p += len;
            }
        }
        pos = end;
    }
    return 0;
}

/* ---- Vocabulary lookup --------------------------------------------------- */

static uint32_t hash_bytes(const unsigned char *s, size_t n) {
    uint32_t h = 2166136261u; /* FNV-1a */
    for (size_t i = 0; i < n; i++) {
        h = (h ^ s[i]) * 16777619u;
    }
    return h;
}

static const unsigned char *piece_at(const te_tokenizer *tok, uint32_t id, size_t *size) {
    *size = tok->offsets[id + 1] - tok->offsets[id];
    return tok->pieces + tok->offsets[id];
}

/* Returns the ID of the piece s[0..n), or -1. */
static long find_piece(const te_tokenizer *tok, const unsigned char *s, size_t n) {
    for (size_t slot = hash_bytes(s, n) & tok->slot_mask;; slot = (slot + 1) & tok->slot_mask) {
        uint32_t entry = tok->slots[slot];
        if (entry == 0) {
            return -1;
        }
        size_t size;
        const unsigned char *piece = piece_at(tok, entry - 1, &size);
        if (size == n && memcmp(piece, s, n) == 0) {
            return (long)(entry - 1);
        }
    }
}

/* ---- Unigram model --------------------------------------------------------- */

typedef struct path_node {
    double score;  /* score of the best path that ends here */
    size_t start;  /* where its last piece starts */
    uint32_t id;   /* its last piece */
    int reachable; /* whether any path ends here */
} path_node;

/*
 * Appends the IDs of the most likely segmentation of word[0..n), as Hugging
 * Face's Unigram model does: ties keep the first candidate found (shorter
 * pieces first), unknown characters score UNK_PENALTY below the lowest
 * piece, and runs of unknown characters become one unknown token.
 */
static int segment(const te_tokenizer *tok, const unsigned char *word, size_t n, path_node *nodes,
                   id_buffer *out) {
    for (size_t i = 0; i <= n; i++) {
        nodes[i].reachable = 0;
    }
    nodes[0].reachable = 1;
    nodes[0].score = 0.0;

    for (size_t pos = 0; pos < n;) {
        size_t char_size = utf8_length(word[pos]);
        double base = nodes[pos].score;
        int has_single_char_piece = 0;
        /* Try every piece that starts here, shortest first, ending on character boundaries. */
        for (size_t end = pos + char_size; end - pos <= tok->max_piece_size;
             end += utf8_length(word[end])) {
            long id = find_piece(tok, word + pos, end - pos);
            if (id >= 0) {
                double candidate = base + (double)tok->scores[id];
                if (!nodes[end].reachable || candidate > nodes[end].score) {
                    nodes[end] = (path_node){candidate, pos, (uint32_t)id, 1};
                }
                if (end - pos == char_size) {
                    has_single_char_piece = 1;
                }
            }
            if (end == n) {
                break;
            }
        }
        if (!has_single_char_piece) {
            size_t end = pos + char_size;
            double candidate = base + tok->unk_score;
            if (!nodes[end].reachable || candidate > nodes[end].score) {
                nodes[end] = (path_node){candidate, pos, tok->unk_id, 1};
            }
        }
        pos += char_size;
    }

    /* Walk back from the end, fusing runs of unknown tokens, then reverse. */
    size_t first = out->size;
    size_t end = n;
    while (end > 0) {
        size_t start = nodes[end].start;
        uint32_t id = nodes[end].id;
        if (id == tok->unk_id) {
            while (start > 0 && nodes[start].id == tok->unk_id) {
                start = nodes[start].start;
            }
            /* The fused text is looked up again, as Hugging Face does. */
            long fused = find_piece(tok, word + start, end - start);
            id = fused >= 0 ? (uint32_t)fused : tok->unk_id;
        }
        if (append_id(out, id) != 0) {
            return -1;
        }
        end = start;
    }
    for (size_t i = first, j = out->size; i + 1 < j; i++, j--) {
        int32_t swap = out->data[i];
        out->data[i] = out->data[j - 1];
        out->data[j - 1] = swap;
    }
    return 0;
}

/*
 * Splits normalized text on whitespace, gives each word a leading U+2581,
 * splits before every U+2581 and segments each part (WhitespaceSplit, then
 * Metaspace with prepend_scheme "always" and split enabled).
 */
static te_status encode_words(const te_tokenizer *tok, const unsigned char *s, size_t n,
                              byte_buffer *word, id_buffer *out) {
    path_node *nodes = NULL;
    size_t nodes_capacity = 0;
    te_status status = TE_OK;

    for (size_t pos = 0; pos < n && status == TE_OK;) {
        uint32_t cp = 0;
        size_t len = utf8_decode(s + pos, n - pos, &cp);
        if (is_whitespace(cp)) {
            pos += len;
            continue;
        }
        size_t start = pos;
        while (pos < n) {
            len = utf8_decode(s + pos, n - pos, &cp);
            if (is_whitespace(cp)) {
                break;
            }
            pos += len;
        }

        word->size = 0;
        if ((pos - start < sizeof METASPACE || memcmp(s + start, METASPACE, sizeof METASPACE)) &&
            append_bytes(word, METASPACE, sizeof METASPACE) != 0) {
            status = TE_ERR_OUT_OF_MEMORY;
            break;
        }
        if (append_bytes(word, s + start, pos - start) != 0) {
            status = TE_ERR_OUT_OF_MEMORY;
            break;
        }
        if (word->size + 1 > nodes_capacity) {
            path_node *grown = grow(nodes, &nodes_capacity, word->size + 1, sizeof *nodes);
            if (grown == NULL) {
                status = TE_ERR_OUT_OF_MEMORY;
                break;
            }
            nodes = grown;
        }
        /* Each part runs from one U+2581 to the next. */
        size_t part = 0;
        for (size_t i = sizeof METASPACE; i <= word->size; i++) {
            if (i == word->size || (word->size - i >= sizeof METASPACE &&
                                    memcmp(word->data + i, METASPACE, sizeof METASPACE) == 0)) {
                if (segment(tok, word->data + part, i - part, nodes, out) != 0) {
                    status = TE_ERR_OUT_OF_MEMORY;
                    break;
                }
                part = i;
            }
        }
    }
    free(nodes);
    return status;
}

/* Returns the special piece that starts at s[0..n), longest first, or -1. */
static long match_special(const te_tokenizer *tok, const unsigned char *s, size_t n) {
    for (size_t i = 0; i < tok->n_specials; i++) {
        size_t size;
        const unsigned char *piece = piece_at(tok, tok->specials[i], &size);
        if (size <= n && memcmp(piece, s, size) == 0) {
            return (long)tok->specials[i];
        }
    }
    return -1;
}

/* Normalizes and segments text[0..n), which contains no special tokens. */
static te_status encode_segment(const te_tokenizer *tok, const unsigned char *text, size_t n,
                                byte_buffer *normalized, byte_buffer *word, id_buffer *out) {
    if (n == 0) {
        return TE_OK;
    }
    normalized->size = 0;
    if (normalize(tok, text, n, normalized) != 0) {
        return TE_ERR_OUT_OF_MEMORY;
    }
    /* Replacements come from the model file, so check them before going on. */
    if (!utf8_valid(normalized->data, normalized->size)) {
        return TE_ERR_BAD_MODEL;
    }
    return encode_words(tok, normalized->data, normalized->size, word, out);
}

te_status te_tokenizer_encode(const te_tokenizer *tok, const unsigned char *text, size_t size,
                              int32_t *ids, size_t max_ids, size_t *n_ids) {
    if (!utf8_valid(text, size)) {
        return TE_ERR_INVALID_ARGUMENT;
    }
    byte_buffer normalized = {0};
    byte_buffer word = {0};
    id_buffer out = {0};
    te_status status = append_id(&out, tok->bos_id) == 0 ? TE_OK : TE_ERR_OUT_OF_MEMORY;

    size_t segment_start = 0;
    for (size_t pos = 0; pos < size && status == TE_OK;) {
        long special = match_special(tok, text + pos, size - pos);
        if (special < 0) {
            pos += utf8_length(text[pos]);
            continue;
        }
        status = encode_segment(tok, text + segment_start, pos - segment_start, &normalized, &word,
                                &out);
        if (status == TE_OK && append_id(&out, (uint32_t)special) != 0) {
            status = TE_ERR_OUT_OF_MEMORY;
        }
        size_t special_size;
        piece_at(tok, (uint32_t)special, &special_size);
        pos += special_size;
        segment_start = pos;
    }
    if (status == TE_OK) {
        status = encode_segment(tok, text + segment_start, size - segment_start, &normalized, &word,
                                &out);
    }
    if (status == TE_OK && append_id(&out, tok->eos_id) != 0) {
        status = TE_ERR_OUT_OF_MEMORY;
    }

    if (status == TE_OK) {
        size_t copied = out.size < max_ids ? out.size : max_ids;
        if (copied > 0) {
            memcpy(ids, out.data, copied * sizeof *ids);
        }
        *n_ids = out.size;
        if (out.size > max_ids) {
            status = TE_ERR_BUFFER_TOO_SMALL;
        }
    }
    free(normalized.data);
    free(word.data);
    free(out.data);
    return status;
}

/* ---- Setup ----------------------------------------------------------------- */

static int compare_special(const void *a, const void *b, const te_tokenizer *tok) {
    size_t size_a;
    size_t size_b;
    piece_at(tok, *(const uint32_t *)a, &size_a);
    piece_at(tok, *(const uint32_t *)b, &size_b);
    return size_a > size_b ? -1 : size_a < size_b ? 1 : 0;
}

/* Sorts special pieces longest first (insertion sort: there are only a few). */
static void sort_specials(te_tokenizer *tok) {
    for (size_t i = 1; i < tok->n_specials; i++) {
        uint32_t current = tok->specials[i];
        size_t j = i;
        while (j > 0 && compare_special(&tok->specials[j - 1], &current, tok) > 0) {
            tok->specials[j] = tok->specials[j - 1];
            j--;
        }
        tok->specials[j] = current;
    }
}

static te_status parse_charsmap(te_tokenizer *tok, const te_tensor *charsmap) {
    if (charsmap == NULL) {
        return TE_OK;
    }
    const unsigned char *data = charsmap->data;
    if (charsmap->size < 4) {
        return TE_ERR_BAD_MODEL;
    }
    uint32_t trie_size = read_u32(data);
    if (trie_size < 4 || trie_size % 4 != 0 || trie_size > charsmap->size - 4) {
        return TE_ERR_BAD_MODEL;
    }
    tok->units = data + 4;
    tok->n_units = trie_size / 4;
    tok->normalized = (const char *)data + 4 + trie_size;
    tok->normalized_size = charsmap->size - 4 - trie_size;
    /* Every replacement must end with a NUL inside the tensor. */
    if (tok->normalized_size > 0 && tok->normalized[tok->normalized_size - 1] != '\0') {
        return TE_ERR_BAD_MODEL;
    }
    return TE_OK;
}

te_status te_tokenizer_init(te_tokenizer *tok, const te_model_config *config,
                            const te_tensor *pieces, const te_tensor *offsets,
                            const te_tensor *scores, const te_tensor *types,
                            const te_tensor *charsmap) {
    memset(tok, 0, sizeof *tok);
    tok->n_tokens = config->n_tokens;
    tok->pieces = pieces->data;
    tok->offsets = offsets->data;
    tok->scores = scores->data;
    tok->types = types->data;
    tok->bos_id = config->bos_id;
    tok->eos_id = config->eos_id;
    tok->unk_id = config->unk_id;

    te_status status = parse_charsmap(tok, charsmap);
    if (status != TE_OK) {
        return status;
    }

    size_t n_slots = 1;
    while (n_slots < 2 * (size_t)tok->n_tokens) {
        n_slots *= 2;
    }
    tok->slots = calloc(n_slots, sizeof *tok->slots);
    tok->specials = calloc(tok->n_tokens, sizeof *tok->specials);
    if (tok->slots == NULL || tok->specials == NULL) {
        te_tokenizer_free(tok);
        return TE_ERR_OUT_OF_MEMORY;
    }
    tok->slot_mask = n_slots - 1;

    float min_score = 0.0f;
    for (uint32_t id = 0; id < tok->n_tokens; id++) {
        size_t size;
        const unsigned char *piece = piece_at(tok, id, &size);
        if (size > tok->max_piece_size) {
            tok->max_piece_size = size;
        }
        if (id == 0 || tok->scores[id] < min_score) {
            min_score = tok->scores[id];
        }
        unsigned type = tok->types[id];
        if (type == PIECE_CONTROL || type == PIECE_UNKNOWN || type == PIECE_USER_DEFINED) {
            tok->specials[tok->n_specials++] = id;
        }
        /* A repeated piece maps to its last ID, like the Hugging Face vocabulary map. */
        size_t slot = hash_bytes(piece, size) & tok->slot_mask;
        for (;; slot = (slot + 1) & tok->slot_mask) {
            uint32_t entry = tok->slots[slot];
            size_t other_size = 0;
            if (entry != 0) {
                const unsigned char *other = piece_at(tok, entry - 1, &other_size);
                if (other_size != size || memcmp(other, piece, size) != 0) {
                    continue;
                }
            }
            tok->slots[slot] = id + 1;
            break;
        }
    }
    tok->unk_score = (double)min_score - UNK_PENALTY;
    sort_specials(tok);
    return TE_OK;
}

void te_tokenizer_free(te_tokenizer *tok) {
    free(tok->slots);
    free(tok->specials);
    tok->slots = NULL;
    tok->specials = NULL;
}
