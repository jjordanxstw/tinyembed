/* Loads fixture models through te_model_load, which memory-maps the file. */
#include <stdint.h>
#include <string.h>

#include "fixture.h"
#include "test_util.h"
#include "tinyembed/tinyembed.h"

static fixture valid;

/* Writes the first `size` bytes of the fixture to `path` and loads the file. */
static te_status load_file(const char *path, size_t size) {
    if (fixture_write_file(valid.data, size, path) != 0) {
        FAIL("cannot write the fixture file");
        return TE_ERR_IO;
    }
    te_model *model = NULL;
    te_status status = te_model_load(path, &model);
    CHECK(status == TE_OK ? model != NULL : model == NULL);
    te_model_free(model);
    CHECK(fixture_remove_file(path) == 0);
    return status;
}

static void test_valid_file(void) {
    const char *path = "test_model_file_valid.temb";
    CHECK(fixture_write_file(valid.data, valid.size, path) == 0);

    te_model *model = NULL;
    CHECK_EQ_INT(te_model_load(path, &model), TE_OK);
    if (model != NULL) {
        const te_model_config *c = te_model_get_config(model);
        CHECK(c->n_layers == FX_N_LAYERS);
        CHECK(c->hidden_size == FX_HIDDEN_SIZE);
        CHECK(c->n_tokens == FX_N_TOKENS);
        CHECK(te_model_tensor_count(model) == fixture_tensor_count());

        const te_tensor *t = NULL;
        CHECK(te_model_find_tensor(model, "embeddings.position_embeddings.weight", &t) == TE_OK);
        if (t != NULL) {
            /* Data comes from the mapping, which is page aligned. */
            CHECK((uintptr_t)t->data % FX_ALIGNMENT == 0);
            const float *values = t->data;
            long index = fixture_find_entry(&valid, t->name);
            CHECK(index >= 0);
            CHECK(values[5] == fixture_f32_value((size_t)index, 5));
        }
        te_model_free(model);
    }
    /* The file can be removed once the model is released. */
    CHECK(fixture_remove_file(path) == 0);
}

static void test_utf8_path(void) {
    /* "model" in Thai; on Windows this checks the UTF-8 to UTF-16 conversion. */
    CHECK_EQ_INT(load_file("test_model_file_\xe0\xb9\x82\xe0\xb8\xa1\xe0\xb9\x80\xe0\xb8\x94"
                           "\xe0\xb8\xa5.temb",
                           valid.size),
                 TE_OK);
}

static void test_bad_files(void) {
    te_model *model = NULL;
    CHECK_EQ_INT(te_model_load("test_model_file_does_not_exist.temb", &model), TE_ERR_IO);
    CHECK(model == NULL);
    CHECK_EQ_INT(te_model_load(".", &model), TE_ERR_IO); /* a directory */
    CHECK(model == NULL);
    CHECK_EQ_INT(te_model_load("", &model), TE_ERR_IO);

    CHECK_EQ_INT(load_file("test_model_file_empty.temb", 0), TE_ERR_TRUNCATED);
    CHECK_EQ_INT(load_file("test_model_file_short.temb", 100), TE_ERR_TRUNCATED);
    CHECK_EQ_INT(load_file("test_model_file_truncated.temb", valid.size - 1), TE_ERR_TRUNCATED);

    CHECK(fixture_write_file((const unsigned char *)"not a model, just some text\n", 28,
                             "test_model_file_text.temb") == 0);
    CHECK_EQ_INT(te_model_load("test_model_file_text.temb", &model), TE_ERR_BAD_MAGIC);
    CHECK(model == NULL);
    CHECK(fixture_remove_file("test_model_file_text.temb") == 0);
}

int main(void) {
    if (fixture_build(&valid) != 0) {
        return 1;
    }
    test_valid_file();
    test_utf8_path();
    test_bad_files();
    fixture_free(&valid);
    return TEST_EXIT_CODE();
}
