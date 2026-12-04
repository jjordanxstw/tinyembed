# Applies the settings every test target shares.
function(tinyembed_test_settings target)
    tinyembed_set_warnings(${target})
    if(MSVC)
        # Tests write files with fopen, which MSVC deprecates in favour of Annex K functions.
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
endfunction()

# Assertion helpers, and a builder for tiny .temb model images so no download is needed.
add_library(tinyembed_test_support STATIC test_util.c fixture.c)
tinyembed_test_settings(tinyembed_test_support)
if(NOT MSVC)
    target_link_libraries(tinyembed_test_support PUBLIC m)
endif()

# Adds a test executable built from tests/test_<name>.c and registers it with CTest.
# Extra arguments are passed to the test program.
function(tinyembed_add_test name)
    add_executable(test_${name} test_${name}.c)
    target_link_libraries(test_${name} PRIVATE tinyembed::tinyembed tinyembed_test_support)
    tinyembed_test_settings(test_${name})
    add_test(NAME ${name} COMMAND test_${name} ${ARGN})
endfunction()

tinyembed_add_test(version)
tinyembed_add_test(status)
tinyembed_add_test(loader)
tinyembed_add_test(corrupt)
tinyembed_add_test(model_file)
tinyembed_add_test(tokenizer)
tinyembed_add_test(forward)

# The kernels are internal and a shared library does not export them, so this test compiles them.
add_executable(test_kernels test_kernels.c "${PROJECT_SOURCE_DIR}/src/kernels.c")
target_include_directories(test_kernels PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(test_kernels PRIVATE tinyembed_test_support)
tinyembed_test_settings(test_kernels)
add_test(NAME kernels COMMAND test_kernels)

# Tests that need the exported model are skipped without it, unless it is required.
if(TINYEMBED_REQUIRE_TEST_MODEL)
    set(require_model --require)
endif()

# Compares token IDs on the real model with the Hugging Face tokenizer.
tinyembed_add_test(tokenizer_model "${CMAKE_CURRENT_SOURCE_DIR}/data/tokenizer_cases.tsv"
    "${TINYEMBED_TEST_MODEL}" ${require_model})
set_tests_properties(tokenizer_model PROPERTIES SKIP_RETURN_CODE 77)

# Compares the forward pass on the real model with PyTorch.
tinyembed_add_test(forward_model "${CMAKE_CURRENT_SOURCE_DIR}/data/forward_reference.txt"
    "${TINYEMBED_TEST_MODEL}" ${require_model})
set_tests_properties(forward_model PROPERTIES SKIP_RETURN_CODE 77)

if(TARGET tinyembed-cli)
    add_test(NAME cli_version COMMAND tinyembed-cli --version)
    set_tests_properties(cli_version PROPERTIES
        PASS_REGULAR_EXPRESSION "^tinyembed ${PROJECT_VERSION}\n$")

    add_test(NAME cli_rejects_unknown_arguments COMMAND tinyembed-cli --not-a-flag)
    set_tests_properties(cli_rejects_unknown_arguments PROPERTIES WILL_FAIL TRUE)

    # Writes the fixture model to a file for the CLI tests.
    add_executable(make_fixture make_fixture.c)
    target_link_libraries(make_fixture PRIVATE tinyembed_test_support)
    tinyembed_test_settings(make_fixture)
    add_test(NAME cli_fixture_model COMMAND make_fixture cli_fixture.temb)
    set_tests_properties(cli_fixture_model PROPERTIES FIXTURES_SETUP cli_model)

    # Runs tinyembed-cli with the comma-separated `args` and checks its exit code.
    # Extra arguments are passed to cmake/check_command.cmake.
    function(tinyembed_add_cli_test name args expect_exit)
        add_test(NAME ${name}
            COMMAND ${CMAKE_COMMAND} "-DPROGRAM=$<TARGET_FILE:tinyembed-cli>" "-DARGS=${args}"
                    "-DEXPECT_EXIT=${expect_exit}" ${ARGN}
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_command.cmake")
        set_tests_properties(${name} PROPERTIES FIXTURES_REQUIRED cli_model)
    endfunction()

    tinyembed_add_cli_test(cli_inspect "inspect,cli_fixture.temb" 0
        "-DEXPECT_STDOUT_FILE=${CMAKE_CURRENT_SOURCE_DIR}/data/inspect_fixture.txt")
    tinyembed_add_cli_test(cli_inspect_missing_file "inspect,does_not_exist.temb" 1
        "-DEXPECT_STDERR_REGEX=cannot load 'does_not_exist.temb': file could not be opened")
    tinyembed_add_cli_test(cli_inspect_needs_one_file "inspect" 2
        "-DEXPECT_STDERR_REGEX=inspect needs exactly one model file")
    tinyembed_add_cli_test(cli_inspect_rejects_two_files "inspect,a.temb,b.temb" 2
        "-DEXPECT_STDERR_REGEX=inspect needs exactly one model file")
    tinyembed_add_cli_test(cli_tokenize "tokenize,cli_fixture.temb,hello world" 0
        "-DEXPECT_STDOUT_FILE=${CMAKE_CURRENT_SOURCE_DIR}/data/tokenize_fixture.txt")
    tinyembed_add_cli_test(cli_tokenize_needs_text "tokenize,cli_fixture.temb" 2
        "-DEXPECT_STDERR_REGEX=tokenize needs a model file and a text")
    tinyembed_add_cli_test(cli_tokenize_missing_file "tokenize,does_not_exist.temb,hello" 1
        "-DEXPECT_STDERR_REGEX=cannot load 'does_not_exist.temb'")
endif()
