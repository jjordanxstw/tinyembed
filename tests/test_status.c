#include <string.h>

#include "test_util.h"
#include "tinyembed/tinyembed.h"

#define FIRST_STATUS TE_OK
#define LAST_STATUS TE_ERR_THREAD

static void test_every_status_has_a_distinct_description(void) {
    for (int a = FIRST_STATUS; a <= LAST_STATUS; a++) {
        const char *text = te_status_string((te_status)a);
        CHECK(text != NULL);
        CHECK(text != NULL && text[0] != '\0');
        CHECK(text != NULL && strcmp(text, "unknown status") != 0);
        for (int b = FIRST_STATUS; b < a; b++) {
            CHECK(strcmp(text, te_status_string((te_status)b)) != 0);
        }
    }
}

static void test_status_values_are_stable(void) {
    /* The numeric values are part of the API. */
    CHECK(TE_OK == 0);
    CHECK(TE_ERR_INVALID_ARGUMENT == 1);
    CHECK(TE_ERR_IO == 3);
    CHECK(TE_ERR_TRUNCATED == 6);
    CHECK(TE_ERR_NOT_FOUND == 14);
    CHECK(TE_ERR_BUFFER_TOO_SMALL == 15);
    CHECK(TE_ERR_THREAD == 16);
}

static void test_unknown_status(void) {
    CHECK(strcmp(te_status_string((te_status)1000), "unknown status") == 0);
    CHECK(strcmp(te_status_string((te_status)-1), "unknown status") == 0);
}

int main(void) {
    test_every_status_has_a_distinct_description();
    test_status_values_are_stable();
    test_unknown_status();
    return TEST_EXIT_CODE();
}
