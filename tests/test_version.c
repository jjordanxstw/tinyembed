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

static void test_version_number(void) {
    CHECK(TINYEMBED_VERSION_NUMBER == TINYEMBED_MAKE_VERSION(TINYEMBED_VERSION_MAJOR,
                                                             TINYEMBED_VERSION_MINOR,
                                                             TINYEMBED_VERSION_PATCH));
    CHECK(TINYEMBED_MAKE_VERSION(1, 2, 3) == 10203);
    CHECK(TINYEMBED_MAKE_VERSION(0, 10, 0) > TINYEMBED_MAKE_VERSION(0, 9, 99));
    CHECK_EQ_INT(te_version_number(), TINYEMBED_VERSION_NUMBER);
#if TINYEMBED_VERSION_NUMBER < TINYEMBED_MAKE_VERSION(0, 1, 0)
    FAIL("the version macros cannot be used in #if");
#endif
}

int main(void) {
    test_version_string_matches_macros();
    test_version_number();
    return TEST_EXIT_CODE();
}
