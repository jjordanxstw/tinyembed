/*
 * Compares te_tokenize on a real model with the token IDs of the Hugging Face
 * tokenizer (tests/data/tokenizer_cases.tsv, made by
 * tools/make_tokenizer_cases.py).
 *
 * usage: test_tokenizer_model CASES MODEL [--require]
 *
 * If MODEL does not exist the test is skipped (exit code 77), unless
 * --require is given, as in CI, where a missing model is a failure.
 */
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_util.h"
#include "tinyembed/tinyembed.h"

#define SKIP_EXIT_CODE 77
#define MAX_IDS 1024
#define MAX_REPORTED 10

/* Reads a whole file into a NUL-terminated buffer. Returns NULL on failure. */
static char *read_file(const char *path) {
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return NULL;
    }
    char *data = NULL;
    size_t size = 0;
    char chunk[4096];
    size_t n;
    while ((n = fread(chunk, 1, sizeof chunk, file)) > 0) {
        char *grown = realloc(data, size + n + 1);
        if (grown == NULL) {
            free(data);
            fclose(file);
            return NULL;
        }
        data = grown;
        memcpy(data + size, chunk, n);
        size += n;
    }
    int failed = ferror(file);
    fclose(file);
    if (failed || data == NULL) {
        free(data);
        return NULL;
    }
    data[size] = '\0';
    return data;
}

static int hex_value(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    return -1;
}

/* Decodes `hex_size` hex digits into `out`. Returns the byte count, or -1. */
static long decode_hex(const char *hex, size_t hex_size, unsigned char *out) {
    if (hex_size % 2 != 0) {
        return -1;
    }
    for (size_t i = 0; i < hex_size; i += 2) {
        int hi = hex_value(hex[i]);
        int lo = hex_value(hex[i + 1]);
        if (hi < 0 || lo < 0) {
            return -1;
        }
        out[i / 2] = (unsigned char)(hi << 4 | lo);
    }
    return (long)(hex_size / 2);
}

/* Parses space-separated IDs up to the end of the line. Returns the count, or -1. */
static long parse_ids(const char *text, const char *end, int32_t *ids) {
    long count = 0;
    while (text < end) {
        char *next = NULL;
        errno = 0;
        long value = strtol(text, &next, 10);
        if (next == text || errno != 0 || value < 0 || value > INT32_MAX || count == MAX_IDS) {
            return -1;
        }
        ids[count++] = (int32_t)value;
        text = next;
        while (text < end && *text == ' ') {
            text++;
        }
    }
    return count;
}

static void print_ids(const char *label, const int32_t *ids, size_t count) {
    fprintf(stderr, "  %s:", label);
    for (size_t i = 0; i < count; i++) {
        fprintf(stderr, " %ld", (long)ids[i]);
    }
    fprintf(stderr, "\n");
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4 || (argc == 4 && strcmp(argv[3], "--require") != 0)) {
        fprintf(stderr, "usage: test_tokenizer_model CASES MODEL [--require]\n");
        return 2;
    }
    const char *cases_path = argv[1];
    const char *model_path = argv[2];
    int required = argc == 4;

    FILE *probe = fopen(model_path, "rb");
    if (probe == NULL) {
        fprintf(stderr, "%s: model not found\n", model_path);
        if (required) {
            return 1;
        }
        fprintf(stderr, "skipped: export the model (see README) to run this test\n");
        return SKIP_EXIT_CODE;
    }
    fclose(probe);

    te_model *model = NULL;
    CHECK_EQ_INT(te_model_load(model_path, &model), TE_OK);
    char *cases = read_file(cases_path);
    CHECK(cases != NULL);
    if (model == NULL || cases == NULL) {
        te_model_free(model);
        free(cases);
        return 1;
    }

    static int32_t expected[MAX_IDS];
    static int32_t actual[MAX_IDS];
    static unsigned char text[MAX_IDS * 4];
    size_t n_cases = 0;
    size_t n_failed = 0;
    for (char *line = cases; *line != '\0';) {
        char *end = strchr(line, '\n');
        if (end == NULL) {
            end = line + strlen(line);
        }
        if (*line != '#' && end > line) {
            char *tab = memchr(line, '\t', (size_t)(end - line));
            long text_size = -1;
            long n_expected = -1;
            if (tab != NULL && (size_t)(tab - line) / 2 <= sizeof text) {
                text_size = decode_hex(line, (size_t)(tab - line), text);
                n_expected = parse_ids(tab + 1, end, expected);
            }
            CHECK(text_size >= 0 && n_expected > 0);
            if (text_size >= 0 && n_expected > 0) {
                n_cases++;
                size_t n_actual = 0;
                te_status status = te_tokenize(model, (const char *)text, (size_t)text_size, actual,
                                               MAX_IDS, &n_actual);
                if (status != TE_OK || n_actual != (size_t)n_expected ||
                    memcmp(actual, expected, n_actual * sizeof *actual) != 0) {
                    if (++n_failed <= MAX_REPORTED) {
                        fprintf(stderr, "mismatch for \"%.*s\" (status %d)\n", (int)text_size,
                                (const char *)text, (int)status);
                        print_ids("expected", expected, (size_t)n_expected);
                        print_ids("actual", actual, n_actual < MAX_IDS ? n_actual : MAX_IDS);
                    }
                }
            }
        }
        line = *end == '\n' ? end + 1 : end;
    }

    printf("%lu cases, %lu mismatches\n", (unsigned long)n_cases, (unsigned long)n_failed);
    CHECK(n_cases > 0);
    CHECK_EQ_INT(n_failed, 0);
    te_model_free(model);
    free(cases);
    return TEST_EXIT_CODE();
}
