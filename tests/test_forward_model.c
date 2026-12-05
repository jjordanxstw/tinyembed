/*
 * Compares the forward pass on the real model with PyTorch
 * (tests/data/forward_reference.txt, made by tools/make_reference.py; see
 * docs/adr/0007-reference-outputs-for-the-forward-pass.md):
 *
 * - the token IDs, after truncation to the context's 512 tokens;
 * - the hidden states of every layer, through the sketch in the file: for
 *   each token, the L2 norm of its vector and its values at a few dimensions;
 * - the final embeddings, computed in one batch, by maximum absolute
 *   difference and cosine similarity.
 *
 * The tolerances are explained in docs/forward-pass.md, and for int8 models
 * (--int8) in docs/performance.md.
 *
 * usage: test_forward_model REFERENCE MODEL [--require] [--int8]
 *
 * If MODEL does not exist the test is skipped (exit code 77), unless
 * --require is given, as in CI, where a missing model is a failure.
 */
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_util.h"
#include "tinyembed/tinyembed.h"

#define SKIP_EXIT_CODE 77

typedef struct tolerances {
    double layer_value; /* sketched hidden-state values: absolute difference */
    double layer_norm;  /* token norms: difference relative to the reference */
    double embedding;   /* embedding values: absolute difference */
    double min_cosine;  /* embeddings: cosine similarity */
} tolerances;

/*
 * f32: about 30 times the largest differences measured with GCC on x86-64
 * (docs/forward-pass.md), to leave room for other compilers and math
 * libraries. Hidden-state values are below 10 in magnitude, embedding values
 * below 1.
 */
static const tolerances f32_tolerances = {5e-5, 1e-5, 5e-6, 0.999999};

/*
 * int8 weights against the f32 PyTorch model: about 5 times the measured
 * quantization error (docs/performance.md).
 */
static const tolerances int8_tolerances = {0.1, 0.03, 0.02, 0.999};

#define MAX_CASES 16
#define MAX_DIMS 16

typedef struct ref_case {
    char *text; /* not NUL-terminated */
    size_t text_size;
    int32_t *ids;
    size_t n_ids;
    double *layers; /* n_layers lines of n_ids * (1 + n_dims) values, or NULL */
    size_t n_layers;
    double *embedding;
    size_t embedding_size;
} ref_case;

typedef struct reference {
    size_t dims[MAX_DIMS];
    size_t n_dims;
    ref_case cases[MAX_CASES];
    size_t n_cases;
} reference;

/* ---- Parsing ------------------------------------------------------------------ */

static int hex_value(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    return -1;
}

/* Parses the numbers in [text, end) and appends them to *values. Returns the count, or -1. */
static long parse_numbers(const char *text, const char *end, double **values, size_t *n_values) {
    long count = 0;
    while (text < end) {
        while (text < end && *text == ' ') {
            text++;
        }
        if (text == end) {
            break;
        }
        char *next = NULL;
        errno = 0;
        double value = strtod(text, &next);
        if (next == text || next > end || errno != 0) {
            return -1;
        }
        double *grown = realloc(*values, (*n_values + 1) * sizeof **values);
        if (grown == NULL) {
            return -1;
        }
        *values = grown;
        (*values)[(*n_values)++] = value;
        count++;
        text = next;
    }
    return count;
}

/* Parses one line ("key values...") into `ref`. Returns 0 on success. */
static int parse_line(reference *ref, const char *line, const char *end) {
    const char *space = memchr(line, ' ', (size_t)(end - line));
    const char *rest = space != NULL ? space + 1 : end;
    size_t key_size = (size_t)((space != NULL ? space : end) - line);
    ref_case *c = ref->n_cases > 0 ? &ref->cases[ref->n_cases - 1] : NULL;
    double *values = NULL;
    size_t n_values = 0;
    int ok = 0;

    if (key_size == 4 && memcmp(line, "dims", 4) == 0) {
        ok = parse_numbers(rest, end, &values, &n_values) > 0 && n_values <= MAX_DIMS;
        for (size_t i = 0; ok && i < n_values; i++) {
            ref->dims[i] = (size_t)values[i];
        }
        ref->n_dims = n_values;
    } else if (key_size == 4 && memcmp(line, "case", 4) == 0 && ref->n_cases < MAX_CASES) {
        c = &ref->cases[ref->n_cases++];
        size_t hex_size = (size_t)(end - rest);
        c->text = malloc(hex_size / 2 + 1);
        ok = c->text != NULL && hex_size % 2 == 0;
        for (size_t i = 0; ok && i < hex_size; i += 2) {
            int hi = hex_value(rest[i]);
            int lo = hex_value(rest[i + 1]);
            ok = hi >= 0 && lo >= 0;
            c->text[i / 2] = (char)(hi << 4 | lo);
        }
        c->text_size = hex_size / 2;
    } else if (key_size == 3 && memcmp(line, "ids", 3) == 0 && c != NULL) {
        ok = parse_numbers(rest, end, &values, &n_values) > 0;
        c->ids = ok ? malloc(n_values * sizeof *c->ids) : NULL;
        ok = c->ids != NULL;
        for (size_t i = 0; ok && i < n_values; i++) {
            c->ids[i] = (int32_t)values[i];
        }
        c->n_ids = n_values;
    } else if (key_size == 5 && memcmp(line, "layer", 5) == 0 && c != NULL) {
        size_t before = c->n_layers * c->n_ids * (1 + ref->n_dims);
        size_t line_size = c->n_ids * (1 + ref->n_dims);
        size_t total = before;
        /* The first number is the layer index. */
        ok = parse_numbers(rest, end, &c->layers, &total) == (long)(1 + line_size) &&
             (size_t)c->layers[before] == c->n_layers;
        if (ok) {
            memmove(c->layers + before, c->layers + before + 1, line_size * sizeof *c->layers);
            c->n_layers++;
        }
    } else if (key_size == 9 && memcmp(line, "embedding", 9) == 0 && c != NULL) {
        ok = parse_numbers(rest, end, &c->embedding, &c->embedding_size) > 0;
    }
    free(values);
    return ok ? 0 : -1;
}

static int parse_reference(reference *ref, char *text) {
    for (char *line = text; *line != '\0';) {
        char *end = strchr(line, '\n');
        if (end == NULL) {
            end = line + strlen(line);
        }
        if (end > line && *line != '#' && parse_line(ref, line, end) != 0) {
            fprintf(stderr, "cannot parse reference line: %.40s\n", line);
            return -1;
        }
        line = *end == '\n' ? end + 1 : end;
    }
    return ref->n_cases > 0 && ref->n_dims > 0 ? 0 : -1;
}

static void free_reference(reference *ref) {
    for (size_t i = 0; i < ref->n_cases; i++) {
        free(ref->cases[i].text);
        free(ref->cases[i].ids);
        free(ref->cases[i].layers);
        free(ref->cases[i].embedding);
    }
}

/* ---- Checks ------------------------------------------------------------------- */

/* Tokenizes a case like te_embed does and compares the IDs with the reference. */
static void check_ids(const te_model *model, size_t max_tokens, size_t index, const ref_case *c) {
    size_t n = 0;
    int32_t *ids = NULL;
    te_status status = te_tokenize(model, c->text, c->text_size, NULL, 0, &n);
    if (status == TE_ERR_BUFFER_TOO_SMALL && n > 0) {
        ids = malloc(n * sizeof *ids);
        status = ids != NULL ? te_tokenize(model, c->text, c->text_size, ids, n, &n)
                             : TE_ERR_OUT_OF_MEMORY;
    }
    if (status == TE_OK && n > max_tokens) {
        ids[max_tokens - 1] = (int32_t)te_model_get_config(model)->eos_id;
        n = max_tokens;
    }
    int same = status == TE_OK && n == c->n_ids && memcmp(ids, c->ids, n * sizeof *ids) == 0;
    if (!same) {
        fprintf(stderr, "case %lu: token IDs differ (status %d, %lu IDs, expected %lu)\n",
                (unsigned long)index, (int)status, (unsigned long)n, (unsigned long)c->n_ids);
        FAIL("token IDs");
    }
    free(ids);
}

typedef struct layer_error {
    double value; /* largest absolute difference of a sketched value */
    double norm;  /* largest relative difference of a token norm */
} layer_error;

/* Runs te_hidden_states on a case's IDs and compares every layer's sketch. */
static void check_layers(te_context *ctx, const te_model_config *config, const reference *ref,
                         const ref_case *c, layer_error *errors) {
    const size_t h = config->hidden_size;
    const size_t layer_size = c->n_ids * h;
    const size_t n_states = (size_t)config->n_layers + 1;
    if (c->n_layers != n_states) {
        FAIL("the reference has a different number of layers");
        return;
    }
    float *states = malloc(n_states * layer_size * sizeof *states);
    if (states == NULL) {
        FAIL("out of memory");
        return;
    }
    CHECK_EQ_INT(te_hidden_states(ctx, c->ids, c->n_ids, states, n_states * layer_size), TE_OK);
    for (size_t l = 0; l < n_states; l++) {
        for (size_t t = 0; t < c->n_ids; t++) {
            const float *vector = states + l * layer_size + t * h;
            const double *want = c->layers + (l * c->n_ids + t) * (1 + ref->n_dims);
            double squares = 0.0;
            for (size_t d = 0; d < h; d++) {
                squares += (double)vector[d] * vector[d];
            }
            double norm_error = fabs(sqrt(squares) - want[0]) / want[0];
            if (norm_error > errors[l].norm) {
                errors[l].norm = norm_error;
            }
            for (size_t i = 0; i < ref->n_dims; i++) {
                double value_error = fabs(vector[ref->dims[i]] - want[1 + i]);
                if (value_error > errors[l].value) {
                    errors[l].value = value_error;
                }
            }
        }
    }
    free(states);
}

/* Compares an embedding with the reference. Returns the cosine similarity. */
static double check_embedding(const float *got, const ref_case *c, double *max_error) {
    double dot = 0.0;
    double got_squares = 0.0;
    double want_squares = 0.0;
    *max_error = 0.0;
    for (size_t d = 0; d < c->embedding_size; d++) {
        double error = fabs(got[d] - c->embedding[d]);
        if (error > *max_error) {
            *max_error = error;
        }
        dot += got[d] * c->embedding[d];
        got_squares += (double)got[d] * got[d];
        want_squares += c->embedding[d] * c->embedding[d];
    }
    return dot / sqrt(got_squares * want_squares);
}

static void run(const te_model *model, te_context *ctx, const reference *ref,
                const tolerances *tol) {
    const te_model_config *config = te_model_get_config(model);
    const size_t h = config->hidden_size;
    const size_t max_tokens = te_context_max_tokens(ctx);

    for (size_t i = 0; i < ref->n_cases; i++) {
        check_ids(model, max_tokens, i, &ref->cases[i]);
        CHECK_EQ_INT(ref->cases[i].embedding_size, h);
    }
    if (te_test_failures > 0) {
        return;
    }

    /* Hidden states, layer by layer. */
    layer_error errors[64] = {{0.0, 0.0}};
    const size_t n_states = (size_t)config->n_layers + 1;
    CHECK(n_states <= 64);
    for (size_t i = 0; i < ref->n_cases && n_states <= 64; i++) {
        if (ref->cases[i].layers != NULL) {
            check_layers(ctx, config, ref, &ref->cases[i], errors);
        }
    }
    printf("hidden states (largest difference over the sketched values and token norms):\n");
    for (size_t l = 0; l < n_states && l < 64; l++) {
        printf("  layer %2lu  values %.2e  norms %.2e (relative)\n", (unsigned long)l,
               errors[l].value, errors[l].norm);
        CHECK(errors[l].value <= tol->layer_value);
        CHECK(errors[l].norm <= tol->layer_norm);
    }

    /* Embeddings: all texts in one batch, which packs them into several passes. */
    const char *texts[MAX_CASES];
    size_t sizes[MAX_CASES];
    for (size_t i = 0; i < ref->n_cases; i++) {
        texts[i] = ref->cases[i].text;
        sizes[i] = ref->cases[i].text_size;
    }
    float *embeddings = malloc(ref->n_cases * h * sizeof *embeddings);
    if (embeddings == NULL) {
        FAIL("out of memory");
        return;
    }
    CHECK_EQ_INT(te_embed_batch(ctx, texts, sizes, ref->n_cases, embeddings, ref->n_cases * h),
                 TE_OK);
    printf("embeddings:\n");
    for (size_t i = 0; i < ref->n_cases; i++) {
        double max_error;
        double cosine = check_embedding(embeddings + i * h, &ref->cases[i], &max_error);
        printf("  case %lu  %3lu tokens  max difference %.2e  cosine similarity 1 - %.1e\n",
               (unsigned long)i, (unsigned long)ref->cases[i].n_ids, max_error, 1.0 - cosine);
        CHECK(max_error <= tol->embedding);
        CHECK(cosine >= tol->min_cosine);
    }

    /* te_embed on one thread gives the same values as the batch on all threads. */
    float *single = malloc(h * sizeof *single);
    CHECK(single != NULL);
    CHECK_EQ_INT(te_context_set_threads(ctx, 1), TE_OK);
    if (single != NULL) {
        CHECK_EQ_INT(te_embed(ctx, texts[0], sizes[0], single, h), TE_OK);
        CHECK(memcmp(single, embeddings, h * sizeof *single) == 0);
    }
    free(single);
    free(embeddings);
}

int main(int argc, char **argv) {
    int required = 0;
    const tolerances *tol = &f32_tolerances;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--require") == 0) {
            required = 1;
        } else if (strcmp(argv[i], "--int8") == 0) {
            tol = &int8_tolerances;
        } else {
            argc = 0;
        }
    }
    if (argc < 3) {
        fprintf(stderr, "usage: test_forward_model REFERENCE MODEL [--require] [--int8]\n");
        return 2;
    }
    const char *reference_path = argv[1];
    const char *model_path = argv[2];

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

    static reference ref;
    char *text = te_read_file(reference_path);
    CHECK(text != NULL);
    CHECK(text != NULL && parse_reference(&ref, text) == 0);
    free(text);

    te_model *model = NULL;
    te_context *ctx = NULL;
    CHECK_EQ_INT(te_model_load(model_path, &model), TE_OK);
    CHECK_EQ_INT(te_context_create(model, 0, &ctx), TE_OK);
    /* All CPUs: the results are the same as with one thread, which the end of run() checks. */
    CHECK_EQ_INT(te_context_set_threads(ctx, 0), TE_OK);
    if (te_test_failures == 0) {
        printf("kernels: %s\n", te_context_kernels(ctx));
        run(model, ctx, &ref, tol);
    }
    te_context_free(ctx);
    te_model_free(model);
    free_reference(&ref);
    return TEST_EXIT_CODE();
}
