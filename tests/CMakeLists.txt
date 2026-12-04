# Adds a test executable built from tests/<name>.c and registers it with CTest.
function(tinyembed_add_test name)
    add_executable(test_${name} test_${name}.c ${ARGN})
    target_link_libraries(test_${name} PRIVATE tinyembed::tinyembed)
    tinyembed_set_warnings(test_${name})
    add_test(NAME ${name} COMMAND test_${name})
endfunction()

tinyembed_add_test(version)
tinyembed_add_test(status)

if(TARGET tinyembed-cli)
    add_test(NAME cli_version COMMAND tinyembed-cli --version)
    set_tests_properties(cli_version PROPERTIES
        PASS_REGULAR_EXPRESSION "^tinyembed ${PROJECT_VERSION}\n$")

    add_test(NAME cli_rejects_unknown_arguments COMMAND tinyembed-cli --not-a-flag)
    set_tests_properties(cli_rejects_unknown_arguments PROPERTIES WILL_FAIL TRUE)
endif()
