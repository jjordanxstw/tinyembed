#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tinyembed/tinyembed.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <shellapi.h>
#endif

#define PROGRAM "tinyembed-cli"

/* Exit codes. */
enum { EXIT_OK = 0, EXIT_FAILED = 1, EXIT_USAGE = 2 };

static void print_usage(FILE *out) {
    fprintf(out,
            "usage: " PROGRAM " [--help] [--version]\n"
            "       " PROGRAM " inspect MODEL\n"
            "       " PROGRAM " tokenize MODEL TEXT\n"
            "       " PROGRAM " embed [--json] [--threads N] MODEL TEXT...\n"
            "\n"
            "Text embedding inference with tinyembed.\n"
            "\n"
            "commands:\n"
            "  inspect MODEL        print the settings and tensor table of a .temb model "
            "file\n"
            "  tokenize MODEL TEXT  print the token IDs and pieces of TEXT (UTF-8)\n"
            "  embed MODEL TEXT...  print the embedding of each TEXT (UTF-8) on its own line,\n"
            "                       as space-separated numbers; with --json, as one JSON\n"
            "                       array that holds an array of numbers per TEXT; --threads\n"
            "                       sets the number of threads (default 1, 0: one per CPU)\n");
}

/* Formats a byte count with a binary unit, such as "1.5 MiB". */
static void format_bytes(char *out, size_t out_size, size_t bytes) {
    static const char *const units[] = {"KiB", "MiB", "GiB", "TiB"};
    if (bytes < 1024) {
        snprintf(out, out_size, "%zu B", bytes);
        return;
    }
    double value = (double)bytes / 1024.0;
    size_t unit = 0;
    while (value >= 1024.0 && unit + 1 < sizeof units / sizeof units[0]) {
        value /= 1024.0;
        unit++;
    }
    snprintf(out, out_size, "%.1f %s", value, units[unit]);
}

/* Formats a tensor shape as "rows x cols". */
static void format_shape(char *out, size_t out_size, const te_tensor *t) {
    size_t used = 0;
    out[0] = '\0';
    for (uint32_t d = 0; d < t->n_dims && used < out_size; d++) {
        int n = snprintf(out + used, out_size - used, d == 0 ? "%lu" : " x %lu",
                         (unsigned long)t->shape[d]);
        if (n < 0) {
            break;
        }
        used += (size_t)n;
    }
}

static void print_model(const char *path, const te_model *model) {
    const te_model_config *c = te_model_get_config(model);
    const unsigned flags = c->tokenizer_flags;

    size_t total = 0;
    for (size_t i = 0; i < te_model_tensor_count(model); i++) {
        const te_tensor *t = NULL;
        if (te_model_tensor_at(model, i, &t) == TE_OK) {
            total += t->size;
        }
    }
    char total_text[32];
    format_bytes(total_text, sizeof total_text, total);

    printf("file:              %s\n", path);
    printf("architecture:      %s\n", c->arch == TE_ARCH_BERT ? "bert" : "unknown");
    printf("layers:            %lu\n", (unsigned long)c->n_layers);
    printf("hidden size:       %lu\n", (unsigned long)c->hidden_size);
    printf("attention heads:   %lu\n", (unsigned long)c->n_heads);
    printf("intermediate size: %lu\n", (unsigned long)c->intermediate_size);
    printf("vocabulary size:   %lu\n", (unsigned long)c->vocab_size);
    printf("max positions:     %lu (first position ID %lu)\n", (unsigned long)c->max_positions,
           (unsigned long)c->position_offset);
    printf("token types:       %lu\n", (unsigned long)c->type_vocab_size);
    printf("layer norm eps:    %g\n", (double)c->layer_norm_eps);
    printf("activation:        %s\n", c->activation == TE_ACTIVATION_GELU ? "gelu" : "unknown");
    printf("pooling:           %s\n", c->pooling == TE_POOLING_MEAN ? "mean" : "unknown");
    printf("tokenizer:         %s, %lu tokens\n",
           c->tokenizer_type == TE_TOKENIZER_SENTENCEPIECE_UNIGRAM ? "sentencepiece unigram"
                                                                   : "unknown",
           (unsigned long)c->n_tokens);
    printf("special tokens:    bos %lu, eos %lu, pad %lu, unk %lu\n", (unsigned long)c->bos_id,
           (unsigned long)c->eos_id, (unsigned long)c->pad_id, (unsigned long)c->unk_id);
    printf("normalizer:        add dummy prefix: %s, remove extra whitespaces: %s, "
           "escape whitespaces: %s\n",
           (flags & TE_TOKENIZER_ADD_DUMMY_PREFIX) ? "yes" : "no",
           (flags & TE_TOKENIZER_REMOVE_EXTRA_WHITESPACES) ? "yes" : "no",
           (flags & TE_TOKENIZER_ESCAPE_WHITESPACES) ? "yes" : "no");
    printf("tensors:           %zu (%s)\n", te_model_tensor_count(model), total_text);
    printf("\n");

    printf("%5s  %-5s  %-16s  %12s  %s\n", "#", "dtype", "shape", "bytes", "name");
    for (size_t i = 0; i < te_model_tensor_count(model); i++) {
        const te_tensor *t = NULL;
        if (te_model_tensor_at(model, i, &t) != TE_OK) {
            continue;
        }
        char shape[64];
        format_shape(shape, sizeof shape, t);
        printf("%5zu  %-5s  %-16s  %12zu  %s\n", i, te_dtype_name(t->dtype), shape, t->size,
               t->name);
    }
}

static int cmd_inspect(int argc, char **argv) {
    if (argc != 1) {
        fprintf(stderr, PROGRAM ": inspect needs exactly one model file\n\n");
        print_usage(stderr);
        return EXIT_USAGE;
    }
    const char *path = argv[0];
    te_model *model = NULL;
    te_status status = te_model_load(path, &model);
    if (status != TE_OK) {
        fprintf(stderr, PROGRAM ": cannot load '%s': %s\n", path, te_status_string(status));
        return EXIT_FAILED;
    }
    print_model(path, model);
    te_model_free(model);
    return EXIT_OK;
}

static int cmd_tokenize(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, PROGRAM ": tokenize needs a model file and a text\n\n");
        print_usage(stderr);
        return EXIT_USAGE;
    }
    te_model *model = NULL;
    te_status status = te_model_load(argv[0], &model);
    if (status != TE_OK) {
        fprintf(stderr, PROGRAM ": cannot load '%s': %s\n", argv[0], te_status_string(status));
        return EXIT_FAILED;
    }

    const char *text = argv[1];
    size_t n_ids = 0;
    int32_t *ids = NULL;
    status = te_tokenize(model, text, strlen(text), NULL, 0, &n_ids);
    if (status == TE_ERR_BUFFER_TOO_SMALL) {
        ids = malloc(n_ids * sizeof *ids);
        status = ids != NULL ? te_tokenize(model, text, strlen(text), ids, n_ids, &n_ids)
                             : TE_ERR_OUT_OF_MEMORY;
    }
    if (status != TE_OK) {
        fprintf(stderr, PROGRAM ": cannot tokenize: %s\n", te_status_string(status));
        free(ids);
        te_model_free(model);
        return EXIT_FAILED;
    }
    for (size_t i = 0; i < n_ids; i++) {
        const char *piece = "";
        size_t piece_size = 0;
        te_token_piece(model, ids[i], &piece, &piece_size);
        printf("%ld\t%.*s\n", (long)ids[i], (int)piece_size, piece);
    }
    free(ids);
    te_model_free(model);
    return EXIT_OK;
}

/*
 * Prints n_texts embeddings of `size` values. Nine significant digits are
 * enough to read every float back exactly.
 */
static void print_embeddings(const float *embeddings, size_t n_texts, size_t size, int json) {
    const char *separator = json ? "," : " ";
    if (json) {
        fputs("[", stdout);
    }
    for (size_t i = 0; i < n_texts; i++) {
        const float *e = embeddings + i * size;
        if (json) {
            fputs(i == 0 ? "[" : ",[", stdout);
        }
        for (size_t d = 0; d < size; d++) {
            if (d > 0) {
                fputs(separator, stdout);
            }
            printf("%.9g", (double)e[d]);
        }
        fputs(json ? "]" : "\n", stdout);
    }
    if (json) {
        fputs("]\n", stdout);
    }
}

/* Parses a non-negative decimal count. Returns 0 on success. */
static int parse_count(const char *text, size_t *out) {
    char *end = NULL;
    if (text[0] < '0' || text[0] > '9') {
        return -1;
    }
    unsigned long value = strtoul(text, &end, 10);
    if (*end != '\0') {
        return -1;
    }
    *out = (size_t)value;
    return 0;
}

static int cmd_embed(int argc, char **argv) {
    int json = 0;
    size_t n_threads = 1;
    for (; argc > 0 && strncmp(argv[0], "--", 2) == 0; argc--, argv++) {
        if (strcmp(argv[0], "--json") == 0) {
            json = 1;
        } else if (strcmp(argv[0], "--threads") == 0) {
            if (argc < 2 || parse_count(argv[1], &n_threads) != 0) {
                fprintf(stderr, PROGRAM ": --threads needs a number\n\n");
                print_usage(stderr);
                return EXIT_USAGE;
            }
            argc--;
            argv++;
        } else {
            fprintf(stderr, PROGRAM ": unknown option '%s' for embed\n\n", argv[0]);
            print_usage(stderr);
            return EXIT_USAGE;
        }
    }
    if (argc < 2) {
        fprintf(stderr, PROGRAM ": embed needs a model file and at least one text\n\n");
        print_usage(stderr);
        return EXIT_USAGE;
    }
    te_model *model = NULL;
    te_status status = te_model_load(argv[0], &model);
    if (status != TE_OK) {
        fprintf(stderr, PROGRAM ": cannot load '%s': %s\n", argv[0], te_status_string(status));
        return EXIT_FAILED;
    }

    const char *const *texts = (const char *const *)(argv + 1);
    const size_t n_texts = (size_t)argc - 1;
    const size_t size = te_model_get_config(model)->hidden_size;
    te_context *ctx = NULL;
    size_t *sizes = malloc(n_texts * sizeof *sizes);
    float *embeddings = malloc(n_texts * size * sizeof *embeddings);
    status = sizes != NULL && embeddings != NULL ? te_context_create(model, 0, &ctx)
                                                 : TE_ERR_OUT_OF_MEMORY;
    if (status == TE_OK) {
        status = te_context_set_threads(ctx, n_threads);
    }
    if (status == TE_OK) {
        for (size_t i = 0; i < n_texts; i++) {
            sizes[i] = strlen(texts[i]);
        }
        status = te_embed_batch(ctx, texts, sizes, n_texts, embeddings, n_texts * size);
    }
    if (status == TE_OK) {
        print_embeddings(embeddings, n_texts, size, json);
    } else {
        fprintf(stderr, PROGRAM ": cannot embed: %s\n", te_status_string(status));
    }
    te_context_free(ctx);
    free(embeddings);
    free(sizes);
    te_model_free(model);
    return status == TE_OK ? EXIT_OK : EXIT_FAILED;
}

static int run(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "embed") == 0) {
        return cmd_embed(argc - 2, argv + 2);
    }
    if (argc >= 2 && strcmp(argv[1], "inspect") == 0) {
        return cmd_inspect(argc - 2, argv + 2);
    }
    if (argc >= 2 && strcmp(argv[1], "tokenize") == 0) {
        return cmd_tokenize(argc - 2, argv + 2);
    }
    if (argc == 2 && strcmp(argv[1], "--version") == 0) {
        printf("tinyembed %s\n", te_version());
        return EXIT_OK;
    }
    if (argc <= 1 || (argc == 2 && strcmp(argv[1], "--help") == 0)) {
        print_usage(stdout);
        return EXIT_OK;
    }

    fprintf(stderr, PROGRAM ": unknown arguments\n\n");
    print_usage(stderr);
    return EXIT_USAGE;
}

#ifdef _WIN32
/*
 * The narrow argv of a Windows program is in the ANSI code page, which
 * cannot represent most non-ASCII text (Thai, for example). Rebuilds it as
 * UTF-8 from the wide command line. Returns NULL on failure.
 */
static char **utf8_arguments(int *argc) {
    int n = 0;
    wchar_t **wide = CommandLineToArgvW(GetCommandLineW(), &n);
    if (wide == NULL) {
        return NULL;
    }
    char **args = calloc((size_t)n + 1, sizeof *args);
    for (int i = 0; args != NULL && i < n; i++) {
        int size = WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, NULL, 0, NULL, NULL);
        args[i] = size > 0 ? malloc((size_t)size) : NULL;
        if (args[i] == NULL ||
            WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, args[i], size, NULL, NULL) != size) {
            for (int j = 0; j <= i; j++) {
                free(args[j]);
            }
            free(args);
            args = NULL;
        }
    }
    LocalFree(wide);
    *argc = n;
    return args;
}

int main(void) {
    int argc = 0;
    char **argv = utf8_arguments(&argc);
    if (argv == NULL) {
        fprintf(stderr, PROGRAM ": cannot read the command line\n");
        return EXIT_FAILED;
    }
    /* Show UTF-8 output correctly in a console; pipes and files get the bytes unchanged. */
    UINT console_code_page = GetConsoleOutputCP();
    SetConsoleOutputCP(CP_UTF8);
    int result = run(argc, argv);
    fflush(stdout);
    if (console_code_page != 0) {
        SetConsoleOutputCP(console_code_page);
    }
    for (int i = 0; i < argc; i++) {
        free(argv[i]);
    }
    free(argv);
    return result;
}
#else
int main(int argc, char **argv) {
    return run(argc, argv);
}
#endif
