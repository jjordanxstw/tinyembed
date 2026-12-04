#include <stdio.h>
#include <string.h>

#include "test_util.h"
#include "tinyembed/tinyembed.h"

static void test_version_string_matches_macros(void) {
    char expected[32];
    snprintf(expected, sizeof expected, "%d.%d.%d", TINYEMBED_VERSION_MAJOR,
             TINYEMBED_VERSION_MINOR, TINYEMBED_VERSION_PATCH);

    CHECK(te_version() != NULL);
    CHECK(strcmp(te_version(), expected) == 0);
    CHECK(strcmp(te_version(), TINYEMBED_VERSION_STRING) == 0);
}

int main(void) {
    test_version_string_matches_macros();
    return TEST_EXIT_CODE();
}
