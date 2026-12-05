/*
 * Writes the fixture model to a file, for tests that run tinyembed-cli and
 * for the Python tests. With --quantize GROUP, the matrices are int8 with one
 * scale per GROUP columns.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fixture.h"

int main(int argc, char **argv) {
    fixture_options options = {NULL, 0};
    if (argc == 4 && strcmp(argv[1], "--quantize") == 0) {
        options.group_size = (uint32_t)strtoul(argv[2], NULL, 10);
        argc -= 2;
        argv += 2;
    }
    if (argc != 2 || (options.group_size != 0 && FX_HIDDEN_SIZE % options.group_size != 0)) {
        fprintf(stderr, "usage: make_fixture [--quantize GROUP] OUTPUT.temb\n");
        return 2;
    }
    fixture f;
    if (fixture_build_with(&f, &options) != 0) {
        fprintf(stderr, "make_fixture: out of memory\n");
        return 1;
    }
    int result = fixture_write_file(f.data, f.size, argv[1]);
    fixture_free(&f);
    if (result != 0) {
        fprintf(stderr, "make_fixture: cannot write %s\n", argv[1]);
        return 1;
    }
    return 0;
}
