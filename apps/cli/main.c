#include <stdio.h>
#include <string.h>

#include "tinyembed/tinyembed.h"

static void print_usage(FILE *out, const char *program) {
    fprintf(out,
            "usage: %s [--help] [--version]\n"
            "\n"
            "Text embedding inference with tinyembed. Commands for loading a model\n"
            "and embedding text arrive in later releases.\n",
            program);
}

int main(int argc, char **argv) {
    const char *program = argc > 0 ? argv[0] : "tinyembed-cli";

    if (argc == 2 && strcmp(argv[1], "--version") == 0) {
        printf("tinyembed %s\n", te_version());
        return 0;
    }
    if (argc == 1 || (argc == 2 && strcmp(argv[1], "--help") == 0)) {
        print_usage(stdout, program);
        return 0;
    }

    fprintf(stderr, "%s: unknown arguments\n\n", program);
    print_usage(stderr, program);
    return 2;
}
