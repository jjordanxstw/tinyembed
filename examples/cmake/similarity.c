/*
 * Embeds two texts and prints their cosine similarity, using an installed
 * tinyembed (see CMakeLists.txt in this directory).
 *
 * usage: similarity MODEL TEXT_A TEXT_B
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <tinyembed/tinyembed.h>

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: similarity MODEL TEXT_A TEXT_B\n");
        return 2;
    }
    /* A shared library from a different minor version may not be compatible (docs/abi.md). */
    if (te_version_number() / 100 != TINYEMBED_VERSION_NUMBER / 100) {
        fprintf(stderr, "tinyembed %s does not match the headers (%s)\n", te_version(),
                TINYEMBED_VERSION_STRING);
        return 1;
    }

    te_model *model = NULL;
    te_context *ctx = NULL;
    te_status status = te_model_load(argv[1], &model);
    if (status == TE_OK) {
        status = te_context_create(model, 0, &ctx);
    }
    if (status != TE_OK) {
        fprintf(stderr, "cannot load %s: %s\n", argv[1], te_status_string(status));
        te_model_free(model);
        return 1;
    }

    const size_t dim = te_model_get_config(model)->hidden_size;
    float *embeddings = malloc(2 * dim * sizeof *embeddings);
    const char *texts[2] = {argv[2], argv[3]};
    const size_t sizes[2] = {strlen(argv[2]), strlen(argv[3])};
    status = embeddings != NULL ? te_embed_batch(ctx, texts, sizes, 2, embeddings, 2 * dim)
                                : TE_ERR_OUT_OF_MEMORY;
    if (status == TE_OK) {
        /* The embeddings are normalized, so their dot product is the cosine similarity. */
        double cosine = 0.0;
        for (size_t d = 0; d < dim; d++) {
            cosine += (double)embeddings[d] * embeddings[dim + d];
        }
        printf("tinyembed %s, %lu dimensions, cosine similarity %.4f\n", te_version(),
               (unsigned long)dim, cosine);
    } else {
        fprintf(stderr, "cannot embed: %s\n", te_status_string(status));
    }

    free(embeddings);
    te_context_free(ctx);
    te_model_free(model);
    return status == TE_OK ? 0 : 1;
}
