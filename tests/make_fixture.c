/* Writes the fixture model to a file, for tests that run tinyembed-cli. */
#include <stdio.h>

#include "fixture.h"

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: make_fixture OUTPUT.temb\n");
        return 2;
    }
    fixture f;
    if (fixture_build(&f) != 0) {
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
