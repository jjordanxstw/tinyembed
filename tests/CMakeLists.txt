add_executable(test_version test_version.c)
target_link_libraries(test_version PRIVATE tinyembed::tinyembed)
tinyembed_set_warnings(test_version)
add_test(NAME version COMMAND test_version)

if(TARGET tinyembed-cli)
    add_test(NAME cli_version COMMAND tinyembed-cli --version)
    set_tests_properties(cli_version PROPERTIES
        PASS_REGULAR_EXPRESSION "^tinyembed ${PROJECT_VERSION}\n$")

    add_test(NAME cli_rejects_unknown_arguments COMMAND tinyembed-cli --not-a-flag)
    set_tests_properties(cli_rejects_unknown_arguments PROPERTIES WILL_FAIL TRUE)
endif()
