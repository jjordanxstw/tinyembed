#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tinyembed/tinyembed.h"

#define PROGRAM "tinyembed-cli"

/* Exit codes. */
enum { EXIT_OK = 0, EXIT_FAILED = 1, EXIT_USAGE = 2 };

static void print_usage(FILE *out) {
    fprintf(out, "usage: " PROGRAM " [--help] [--version]\n"
                 "       " PROGRAM " inspect MODEL\n"
                 "       " PROGRAM " tokenize MODEL TEXT\n"
                 "\n"
                 "Text embedding inference with tinyembed.\n"
                 "\n"
                 "commands:\n"
                 "  inspect MODEL        print the settings and tensor table of a .temb model "
                 "file\n"
                 "  tokenize MODEL TEXT  print the token IDs and pieces of TEXT (UTF-8)\n");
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

int main(int argc, char **argv) {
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
