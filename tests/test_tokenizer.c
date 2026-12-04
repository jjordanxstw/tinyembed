/*
 * Tokenizes text with the fixture model, whose vocabulary is
 *   0 <s>  1 <pad>  2 </s>  3 <unk>  4 _hello  5 _world  6 _  7 h  8 e  9 l  10 o  11 <mask>
 * (_ is U+2581) and whose normalization map is listed in tests/fixture.c.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "fixture.h"
#include "test_util.h"
#include "tinyembed/tinyembed.h"

#define MAX_IDS 32

static te_model *model;

/* Tokenizes `size` bytes of `text` and compares the IDs with `expected` (ending with -1). */
static void check_ids(const char *text, size_t size, const int32_t *expected, int line) {
    int32_t ids[MAX_IDS];
    size_t n_ids = 0;
    te_status status = te_tokenize(model, text, size, ids, MAX_IDS, &n_ids);
    size_t n_expected = 0;
    while (expected[n_expected] >= 0) {
        n_expected++;
    }
    int ok = status == TE_OK && n_ids == n_expected &&
             memcmp(ids, expected, n_expected * sizeof *ids) == 0;
    te_check(ok, text, __FILE__, line);
    if (!ok) {
        fprintf(stderr, "  status %d, got", (int)status);
        for (size_t i = 0; i < n_ids && i < MAX_IDS; i++) {
            fprintf(stderr, " %ld", (long)ids[i]);
        }
        fprintf(stderr, "\n");
    }
}

#define CHECK_IDS(text, ...)                                                                       \
    do {                                                                                           \
        static const int32_t expected_[] = {__VA_ARGS__, -1};                                      \
        check_ids((text), sizeof(text) - 1, expected_, __LINE__);                                  \
    } while (0)

static void test_words_and_whitespace(void) {
    CHECK_IDS("", 0, 2);
    CHECK_IDS("hello", 0, 4, 2);
    CHECK_IDS("hello world", 0, 4, 5, 2);
    CHECK_IDS("  hello \t\n world  ", 0, 4, 5, 2);
    CHECK_IDS(" \t\r\n ", 0, 2);
    /* Pieces are chosen by total score: _ h o l e is the only segmentation. */
    CHECK_IDS("hole", 0, 6, 7, 10, 9, 8, 2);
    /* Without a leading U+2581, "world" is w o r l d: o and l are known, the rest is not. */
    CHECK_IDS("helloworld", 0, 4, 3, 10, 3, 9, 3, 2);
}

static void test_unknown_characters(void) {
    CHECK_IDS("hex", 0, 6, 7, 8, 3, 2);
    /* Runs of unknown characters become one token. */
    CHECK_IDS("xyz", 0, 6, 3, 2);
    CHECK_IDS("hxyzo", 0, 6, 7, 3, 10, 2);
    /* Thai text is not in this vocabulary. */
    CHECK_IDS("\xe0\xb8\xaa\xe0\xb8\xa7\xe0\xb8\xb1\xe0\xb8\xaa\xe0\xb8\x94\xe0\xb8\xb5", 0, 6, 3,
              2);
    /* An embedded NUL is an ordinary (unknown) character. */
    CHECK_IDS("h\0o", 0, 6, 7, 3, 10, 2);
}

static void test_special_tokens(void) {
    CHECK_IDS("<mask>", 0, 11, 2);
    CHECK_IDS("hello<mask>world", 0, 4, 11, 5, 2);
    /* Whitespace around a special token is dropped. */
    CHECK_IDS("hello <mask> world", 0, 4, 11, 5, 2);
    CHECK_IDS("<s></s><pad><unk>", 0, 0, 2, 1, 3, 2);
    /* An incomplete special token is ordinary text. */
    CHECK_IDS("<mask", 0, 6, 3, 2);
}

static void test_normalization(void) {
    /* U+FF48 FULLWIDTH H becomes h. */
    CHECK_IDS("\xef\xbd\x88"
              "ello",
              0, 4, 2);
    /* U+00A0 NO-BREAK SPACE separates words. */
    CHECK_IDS("hello\xc2\xa0world", 0, 4, 5, 2);
    /* U+200B ZERO WIDTH SPACE is removed. */
    CHECK_IDS("hel\xe2\x80\x8blo", 0, 4, 2);
    /* A two-character key: o followed by U+0308 COMBINING DIAERESIS becomes o. */
    CHECK_IDS("hello\xcc\x88", 0, 4, 2);
}

static void test_grapheme_clusters(void) {
    /*
     * U+FF45 FULLWIDTH E plus U+0301 COMBINING ACUTE is one five-byte cluster.
     * Hugging Face replaces such a cluster with the value of its shortest
     * matching prefix, so the accent disappears with it.
     */
    CHECK_IDS("\xef\xbd\x85\xcc\x81", 0, 6, 8, 2);
    /* With a second accent the cluster is seven bytes: each character is mapped on its own. */
    CHECK_IDS("\xef\xbd\x85\xcc\x81\xcc\x81", 0, 6, 8, 3, 2);
    /* CR LF is one cluster; both are whitespace. */
    CHECK_IDS("hello\r\nworld", 0, 4, 5, 2);
}

static void test_word_markers_in_the_input(void) {
    /* A U+2581 in the text starts a new part, as in Hugging Face's Metaspace. */
    CHECK_IDS("hello\xe2\x96\x81world", 0, 4, 5, 2);
    CHECK_IDS("\xe2\x96\x81hello", 0, 4, 2);
    CHECK_IDS("\xe2\x96\x81\xe2\x96\x81hello", 0, 6, 4, 2);
}

static void test_buffer_sizes(void) {
    int32_t ids[MAX_IDS];
    size_t n_ids = 99;
    CHECK_EQ_INT(te_tokenize(model, "hello world", 11, NULL, 0, &n_ids), TE_ERR_BUFFER_TOO_SMALL);
    CHECK_EQ_INT(n_ids, 4);

    memset(ids, 0x7f, sizeof ids);
    CHECK_EQ_INT(te_tokenize(model, "hello world", 11, ids, 2, &n_ids), TE_ERR_BUFFER_TOO_SMALL);
    CHECK_EQ_INT(n_ids, 4);
    CHECK(ids[0] == 0 && ids[1] == 4);
    CHECK(ids[2] == 0x7f7f7f7f); /* nothing written past max_ids */

    CHECK_EQ_INT(te_tokenize(model, "hello world", 11, ids, 4, &n_ids), TE_OK);
    CHECK_EQ_INT(n_ids, 4);
    CHECK(ids[3] == 2);
    CHECK_EQ_INT(te_tokenize(model, NULL, 0, ids, MAX_IDS, &n_ids), TE_OK);
    CHECK_EQ_INT(n_ids, 2);
}

static void test_invalid_input(void) {
    int32_t ids[MAX_IDS];
    size_t n_ids = 99;
    static const char *const invalid[] = {
        "\xff",             /* never valid */
        "\xc0\x80",         /* overlong NUL */
        "\xe0\x80\xaf",     /* overlong '/' */
        "\xed\xa0\x80",     /* UTF-16 surrogate */
        "\xf4\x90\x80\x80", /* above U+10FFFF */
        "ok\xe2\x96",       /* truncated sequence */
        "\x80",             /* lone continuation byte */
    };
    for (size_t i = 0; i < sizeof invalid / sizeof invalid[0]; i++) {
        CHECK_EQ_INT(te_tokenize(model, invalid[i], strlen(invalid[i]), ids, MAX_IDS, &n_ids),
                     TE_ERR_INVALID_ARGUMENT);
        CHECK_EQ_INT(n_ids, 0);
    }
    CHECK_EQ_INT(te_tokenize(NULL, "a", 1, ids, MAX_IDS, &n_ids), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_tokenize(model, NULL, 1, ids, MAX_IDS, &n_ids), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_tokenize(model, "a", 1, NULL, 1, &n_ids), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_tokenize(model, "a", 1, ids, MAX_IDS, NULL), TE_ERR_INVALID_ARGUMENT);
}

static void test_token_pieces(void) {
    for (int32_t id = 0; id < (int32_t)FX_N_TOKENS; id++) {
        const char *piece = NULL;
        size_t size = 0;
        CHECK_EQ_INT(te_token_piece(model, id, &piece, &size), TE_OK);
        CHECK(size == strlen(fixture_pieces[id]));
        CHECK(piece != NULL && memcmp(piece, fixture_pieces[id], size) == 0);
    }
    const char *piece = "x";
    size_t size = 1;
    CHECK_EQ_INT(te_token_piece(model, -1, &piece, &size), TE_ERR_INVALID_ARGUMENT);
    CHECK(piece == NULL && size == 0);
    CHECK_EQ_INT(te_token_piece(model, FX_N_TOKENS, &piece, &size), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_token_piece(NULL, 0, &piece, &size), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_token_piece(model, 0, NULL, &size), TE_ERR_INVALID_ARGUMENT);
    CHECK_EQ_INT(te_token_piece(model, 0, &piece, NULL), TE_ERR_INVALID_ARGUMENT);
}

/* A corrupted trie may give wrong results, but must not read outside the tensor. */
static void test_corrupted_normalization_map(const fixture *valid) {
    fixture f;
    if (fixture_copy(&f, valid, valid->size) != 0) {
        FAIL("out of memory");
        return;
    }
    long entry = fixture_find_entry(&f, "tokenizer.charsmap");
    CHECK(entry >= 0);
    size_t offset =
        (size_t)fx_get_u64(f.data + fixture_entry_offset(&f, (size_t)entry) + FX_ENT_OFFSET);
    uint32_t trie_size = fx_get_u32(f.data + offset);
    static const uint32_t patterns[] = {0xFFFFFFFFu, 0x7FFFFF00u, 0x0000FFFFu, 0x80000000u};
    for (size_t p = 0; p < sizeof patterns / sizeof patterns[0]; p++) {
        for (uint32_t i = 0; i < trie_size; i += 4) {
            fx_put_u32(f.data + offset + 4 + i, patterns[p] ^ i);
        }
        te_model *corrupt = NULL;
        CHECK_EQ_INT(te_model_load_from_memory(f.data, f.size, &corrupt), TE_OK);
        if (corrupt != NULL) {
            int32_t ids[MAX_IDS];
            size_t n_ids = 0;
            static const char text[] = "\xef\xbd\x88"
                                       "ello o\xcc\x88 \xc2\xa0\xe2\x80\x8b";
            CHECK_EQ_INT(te_tokenize(corrupt, text, sizeof text - 1, ids, MAX_IDS, &n_ids), TE_OK);
            te_model_free(corrupt);
        }
    }
    fixture_free(&f);
}

int main(void) {
    fixture f;
    if (fixture_build(&f) != 0) {
        return 1;
    }
    CHECK_EQ_INT(te_model_load_from_memory(f.data, f.size, &model), TE_OK);
    if (model != NULL) {
        test_words_and_whitespace();
        test_unknown_characters();
        test_special_tokens();
        test_normalization();
        test_grapheme_clusters();
        test_word_markers_in_the_input();
        test_buffer_sizes();
        test_invalid_input();
        test_token_pieces();
        te_model_free(model);
    }
    test_corrupted_normalization_map(&f);
    fixture_free(&f);
    return TEST_EXIT_CODE();
}
