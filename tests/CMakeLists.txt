# Applies the settings every test target shares.
function(tinyembed_test_settings target)
    tinyembed_set_warnings(${target})
    if(MSVC)
        # Tests write files with fopen, which MSVC deprecates in favour of Annex K functions.
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
endfunction()

# Builds tiny .temb model images for the tests, so no download is needed.
add_library(tinyembed_test_fixture STATIC fixture.c)
tinyembed_test_settings(tinyembed_test_fixture)

# Adds a test executable built from tests/test_<name>.c and registers it with CTest.
function(tinyembed_add_test name)
    add_executable(test_${name} test_${name}.c)
    target_link_libraries(test_${name} PRIVATE tinyembed::tinyembed tinyembed_test_fixture)
    tinyembed_test_settings(test_${name})
    add_test(NAME ${name} COMMAND test_${name})
endfunction()

tinyembed_add_test(version)
tinyembed_add_test(status)
tinyembed_add_test(loader)
tinyembed_add_test(corrupt)
tinyembed_add_test(model_file)

if(TARGET tinyembed-cli)
    add_test(NAME cli_version COMMAND tinyembed-cli --version)
    set_tests_properties(cli_version PROPERTIES
        PASS_REGULAR_EXPRESSION "^tinyembed ${PROJECT_VERSION}\n$")

    add_test(NAME cli_rejects_unknown_arguments COMMAND tinyembed-cli --not-a-flag)
    set_tests_properties(cli_rejects_unknown_arguments PROPERTIES WILL_FAIL TRUE)
endif()
