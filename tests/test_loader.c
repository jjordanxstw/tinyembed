/* Loads the fixture model from memory and checks what the loader reports. */
#include <stdlib.h>
#include <string.h>

#include "fixture.h"
#include "test_util.h"
#include "tinyembed/tinyembed.h"

static fixture valid;

/* Loads a copy of `f` truncated to `size` bytes; checks the output pointer contract. */
static te_status load_prefix(const fixture *f, size_t size) {
    fixture copy;
    if (fixture_copy(&copy, f, size) != 0) {
        FAIL("out of memory");
        return TE_ERR_OUT_OF_MEMORY;
    }
    te_model *model = (te_model *)&copy; /* a sentinel the loader must overwrite */
    te_status status = te_model_load_from_memory(copy.data, copy.size, &model);
    CHECK(status == TE_OK ? model != NULL : model == NULL);
    if (status == TE_OK) {
        te_model_free(model);
    }
    fixture_free(&copy);
    return status;
}

static te_status load(const fixture *f) {
    return load_prefix(f, f->size);
}

static void test_valid_fixture_loads(void) {
    te_model *model = NULL;
    CHECK(te_model_load_from_memory(valid.data, valid.size, &model) == TE_OK);
    if (model == NULL) {
        return;
    }

    const te_model_config *c = te_model_get_config(model);
    CHECK(c != NULL);
    if (c != NULL) {
        CHECK(c->arch == TE_ARCH_BERT);
        CHECK(c->n_layers == FX_N_LAYERS);
        CHECK(c->hidden_size == FX_HIDDEN_SIZE);
        CHECK(c->n_heads == FX_N_HEADS);
        CHECK(c->intermediate_size == FX_INTERMEDIATE_SIZE);
        CHECK(c->vocab_size == FX_VOCAB_SIZE);
        CHECK(c->max_positions == FX_MAX_POSITIONS);
        CHECK(c->type_vocab_size == FX_TYPE_VOCAB_SIZE);
        CHECK(c->position_offset == 0);
        CHECK(c->layer_norm_eps == 1e-12f);
        CHECK(c->activation == TE_ACTIVATION_GELU);
        CHECK(c->pooling == TE_POOLING_MEAN);
        CHECK(c->tokenizer_type == TE_TOKENIZER_SENTENCEPIECE_UNIGRAM);
        CHECK(c->n_tokens == FX_N_TOKENS);
        CHECK(c->bos_id == FX_BOS_ID);
        CHECK(c->eos_id == FX_EOS_ID);
        CHECK(c->pad_id == FX_PAD_ID);
        CHECK(c->unk_id == FX_UNK_ID);
        CHECK(c->tokenizer_flags ==
              (TE_TOKENIZER_ADD_DUMMY_PREFIX | TE_TOKENIZER_REMOVE_EXTRA_WHITESPACES |
               TE_TOKENIZER_ESCAPE_WHITESPACES));
    }
    CHECK(te_model_tensor_count(model) == fixture_tensor_count());

    /* Tensors keep file order and point into the image, not into a copy. */
    for (size_t i = 0; i < te_model_tensor_count(model); i++) {
        const te_tensor *t = NULL;
        CHECK(te_model_tensor_at(model, i, &t) == TE_OK);
        if (t == NULL) {
            continue;
        }
        const unsigned char *entry = valid.data + fixture_entry_offset(&valid, i);
        CHECK(strcmp(t->name, fixture_tensor_name(i)) == 0);
        CHECK((const unsigned char *)t->data == valid.data + fx_get_u64(entry + FX_ENT_OFFSET));
        CHECK(t->size == fx_get_u64(entry + FX_ENT_SIZE));
        CHECK((uintptr_t)t->data % FX_ALIGNMENT == 0);
        CHECK(t->n_dims >= 1 && t->n_dims <= TE_MAX_DIMS);
        size_t count = 1;
        for (uint32_t d = 0; d < TE_MAX_DIMS; d++) {
            count *= t->shape[d];
        }
        CHECK(count * te_dtype_size(t->dtype) == t->size);
    }

    const te_tensor *word = NULL;
    CHECK(te_model_find_tensor(model, "embeddings.word_embeddings.weight", &word) == TE_OK);
    if (word != NULL) {
        CHECK(word->dtype == TE_DTYPE_F32);
        CHECK(word->n_dims == 2);
        CHECK(word->shape[0] == FX_VOCAB_SIZE && word->shape[1] == FX_HIDDEN_SIZE);
        CHECK(word->shape[2] == 1 && word->shape[3] == 1);
        CHECK(word->size == FX_VOCAB_SIZE * FX_HIDDEN_SIZE * sizeof(float));
        const float *values = word->data;
        CHECK(values[0] == fixture_f32_value(0, 0));
        CHECK(values[FX_HIDDEN_SIZE + 3] == fixture_f32_value(0, FX_HIDDEN_SIZE + 3));
    }

    const te_tensor *bias = NULL;
    CHECK(te_model_find_tensor(model, "encoder.layer.1.intermediate.dense.bias", &bias) == TE_OK);
    if (bias != NULL) {
        CHECK(bias->n_dims == 1);
        CHECK(bias->shape[0] == FX_INTERMEDIATE_SIZE && bias->shape[1] == 1);
    }

    const te_tensor *pieces = NULL;
    CHECK(te_model_find_tensor(model, "tokenizer.pieces", &pieces) == TE_OK);
    if (pieces != NULL) {
        CHECK(pieces->dtype == TE_DTYPE_U8);
        CHECK(memcmp(pieces->data, "<s><pad></s><unk>", 17) == 0);
    }

    const te_tensor *missing = word;
    CHECK(te_model_find_tensor(model, "no.such.tensor", &missing) == TE_ERR_NOT_FOUND);
    CHECK(missing == NULL);
    CHECK(te_model_find_tensor(model, "", &missing) == TE_ERR_NOT_FOUND);
    CHECK(te_model_find_tensor(model, "embeddings.word_embeddings.weightX", &missing) ==
          TE_ERR_NOT_FOUND);

    te_model_free(model);
}

static void test_arguments(void) {
    te_model *model = NULL;
    const te_tensor *t = NULL;
    CHECK(te_model_load_from_memory(NULL, valid.size, &model) == TE_ERR_INVALID_ARGUMENT);
    CHECK(model == NULL);
    CHECK(te_model_load_from_memory(valid.data, valid.size, NULL) == TE_ERR_INVALID_ARGUMENT);
    CHECK(te_model_load(NULL, &model) == TE_ERR_INVALID_ARGUMENT);
    CHECK(te_model_load("unused.temb", NULL) == TE_ERR_INVALID_ARGUMENT);

    /* The image must be 64-byte aligned so tensors can be used in place. */
    unsigned char *block = malloc(valid.size + 2 * FX_ALIGNMENT);
    CHECK(block != NULL);
    if (block != NULL) {
        size_t shift = (size_t)((FX_ALIGNMENT - (uintptr_t)block % FX_ALIGNMENT) % FX_ALIGNMENT);
        unsigned char *aligned = block + shift;
        for (size_t offset = 1; offset < FX_ALIGNMENT; offset *= 2) {
            memcpy(aligned + offset, valid.data, valid.size);
            CHECK(te_model_load_from_memory(aligned + offset, valid.size, &model) ==
                  TE_ERR_INVALID_ARGUMENT);
            CHECK(model == NULL);
        }
        free(block);
    }

    /* Accessors accept NULL models. */
    te_model_free(NULL);
    CHECK(te_model_get_config(NULL) == NULL);
    CHECK(te_model_tensor_count(NULL) == 0);
    CHECK(te_model_tensor_at(NULL, 0, &t) == TE_ERR_INVALID_ARGUMENT);
    CHECK(te_model_find_tensor(NULL, "x", &t) == TE_ERR_INVALID_ARGUMENT);

    CHECK(te_model_load_from_memory(valid.data, valid.size, &model) == TE_OK);
    CHECK(te_model_tensor_at(model, 0, NULL) == TE_ERR_INVALID_ARGUMENT);
    t = (const te_tensor *)&valid;
    CHECK(te_model_tensor_at(model, te_model_tensor_count(model), &t) == TE_ERR_INVALID_ARGUMENT);
    CHECK(t == NULL);
    CHECK(te_model_tensor_at(model, (size_t)-1, &t) == TE_ERR_INVALID_ARGUMENT);
    CHECK(te_model_find_tensor(model, NULL, &t) == TE_ERR_INVALID_ARGUMENT);
    CHECK(te_model_find_tensor(model, "tokenizer.types", NULL) == TE_ERR_INVALID_ARGUMENT);
    te_model_free(model);
}

static void test_dtypes(void) {
    CHECK(strcmp(te_dtype_name(TE_DTYPE_F32), "f32") == 0);
    CHECK(strcmp(te_dtype_name(TE_DTYPE_F16), "f16") == 0);
    CHECK(strcmp(te_dtype_name(TE_DTYPE_I32), "i32") == 0);
    CHECK(strcmp(te_dtype_name(TE_DTYPE_I8), "i8") == 0);
    CHECK(strcmp(te_dtype_name(TE_DTYPE_U8), "u8") == 0);
    CHECK(strcmp(te_dtype_name((te_dtype)5), "unknown") == 0);
    CHECK(te_dtype_size(TE_DTYPE_F32) == 4);
    CHECK(te_dtype_size(TE_DTYPE_F16) == 2);
    CHECK(te_dtype_size(TE_DTYPE_I32) == 4);
    CHECK(te_dtype_size(TE_DTYPE_I8) == 1);
    CHECK(te_dtype_size(TE_DTYPE_U8) == 1);
    CHECK(te_dtype_size((te_dtype)5) == 0);
}

/* Extra tensors are allowed: a one-layer model ignores the second layer's weights. */
static void test_extra_tensors_are_ignored(void) {
    fixture f;
    if (fixture_copy(&f, &valid, valid.size) != 0) {
        FAIL("out of memory");
        return;
    }
    fx_put_u32(f.data + FX_HDR_N_LAYERS, 1);
    CHECK(load(&f) == TE_OK);
    fixture_free(&f);
}

int main(void) {
    if (fixture_build(&valid) != 0) {
        return 1;
    }
    test_valid_fixture_loads();
    test_arguments();
    test_dtypes();
    test_extra_tensors_are_ignored();
    CHECK(load_prefix(&valid, valid.size) == TE_OK);
    fixture_free(&valid);
    return TEST_EXIT_CODE();
}
