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

# The kernels are internal and a shared library does not export them, so this test links their
# object library.
add_executable(test_kernels test_kernels.c $<TARGET_OBJECTS:tinyembed_kernels>)
target_include_directories(test_kernels PRIVATE "${PROJECT_SOURCE_DIR}/src")
target_compile_definitions(test_kernels PRIVATE
    $<TARGET_PROPERTY:tinyembed_kernels,INTERFACE_COMPILE_DEFINITIONS>)
target_link_libraries(test_kernels PRIVATE tinyembed_test_support)
tinyembed_test_settings(test_kernels)
add_test(NAME kernels COMMAND test_kernels)

# The scalar kernels stay the reference: run the forward pass with them too.
add_test(NAME kernels_scalar COMMAND test_kernels --expect-scalar)
add_test(NAME forward_scalar COMMAND test_forward)
set_tests_properties(kernels_scalar forward_scalar PROPERTIES ENVIRONMENT TINYEMBED_SIMD=0)

# Checks which symbols the library defines (docs/abi.md). Sanitizers add symbols of their own.
if(CMAKE_NM AND CMAKE_SYSTEM_NAME MATCHES "^(Linux|Darwin)$" AND NOT TINYEMBED_SANITIZE
   AND NOT TINYEMBED_SANITIZE_THREAD)
    if(BUILD_SHARED_LIBS)
        set(shared ON)
    else()
        set(shared OFF)
    endif()
    add_test(NAME library_symbols
        COMMAND ${CMAKE_COMMAND} "-DNM=${CMAKE_NM}" "-DLIBRARY=$<TARGET_FILE:tinyembed>"
                "-DHEADER=${PROJECT_SOURCE_DIR}/include/tinyembed/tinyembed.h" "-DSHARED=${shared}"
                "-DSYSTEM=${CMAKE_SYSTEM_NAME}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_symbols.cmake")
endif()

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
add_test(NAME forward_model_scalar COMMAND test_forward_model
    "${CMAKE_CURRENT_SOURCE_DIR}/data/forward_reference.txt" "${TINYEMBED_TEST_MODEL}"
    ${require_model})
set_tests_properties(forward_model_scalar PROPERTIES SKIP_RETURN_CODE 77
    ENVIRONMENT TINYEMBED_SIMD=0)

# The int8 model against the same PyTorch reference, with the tolerances of quantization.
add_test(NAME forward_model_int8 COMMAND test_forward_model
    "${CMAKE_CURRENT_SOURCE_DIR}/data/forward_reference.txt" "${TINYEMBED_TEST_MODEL_INT8}"
    ${require_model} --int8)
set_tests_properties(forward_model_int8 PROPERTIES SKIP_RETURN_CODE 77)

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
    # Non-ASCII arguments arrive as UTF-8 on every platform. The fixture's normalization map
    # turns the fullwidth letters U+FF48 and U+FF45 into "h" and "e".
    tinyembed_add_cli_test(cli_tokenize_non_ascii "tokenize,cli_fixture.temb,ｈｅllo world" 0
        "-DEXPECT_STDOUT_FILE=${CMAKE_CURRENT_SOURCE_DIR}/data/tokenize_fixture.txt")
    tinyembed_add_cli_test(cli_tokenize_needs_text "tokenize,cli_fixture.temb" 2
        "-DEXPECT_STDERR_REGEX=tokenize needs a model file and a text")
    tinyembed_add_cli_test(cli_tokenize_missing_file "tokenize,does_not_exist.temb,hello" 1
        "-DEXPECT_STDERR_REGEX=cannot load 'does_not_exist.temb'")

    # The fixture model's embeddings have 8 values. Their exact digits depend on the C
    # library's erf and exp, so only the format is checked; test_forward checks the values.
    set(number "-?[0-9][-+.e0-9]*")
    string(REPEAT " ${number}" 7 more_numbers)
    string(REPEAT ",${number}" 7 more_json_numbers)
    set(json_array "[[]${number}${more_json_numbers}[]]")
    tinyembed_add_cli_test(cli_embed "embed,cli_fixture.temb,hello world,hello" 0
        -DEXPECT_STDOUT_LINES=2 "-DEXPECT_STDOUT_LINE_REGEX=^${number}${more_numbers}$")
    tinyembed_add_cli_test(cli_embed_json "embed,--json,cli_fixture.temb,hello world,hello" 0
        -DEXPECT_STDOUT_LINES=1 "-DEXPECT_STDOUT_LINE_REGEX=^[[]${json_array},${json_array}[]]$")
    tinyembed_add_cli_test(cli_embed_threads "embed,--threads,3,cli_fixture.temb,hello world" 0
        -DEXPECT_STDOUT_LINES=1 "-DEXPECT_STDOUT_LINE_REGEX=^${number}${more_numbers}$")
    tinyembed_add_cli_test(cli_embed_threads_needs_number "embed,--threads,x,cli_fixture.temb,hi" 2
        "-DEXPECT_STDERR_REGEX=--threads needs a number")
    tinyembed_add_cli_test(cli_embed_needs_text "embed,cli_fixture.temb" 2
        "-DEXPECT_STDERR_REGEX=embed needs a model file and at least one text")
    tinyembed_add_cli_test(cli_embed_rejects_unknown_option "embed,--xml,cli_fixture.temb,hello" 2
        "-DEXPECT_STDERR_REGEX=unknown option '--xml' for embed")
    tinyembed_add_cli_test(cli_embed_missing_file "embed,does_not_exist.temb,hello" 1
        "-DEXPECT_STDERR_REGEX=cannot load 'does_not_exist.temb'")
endif()

# Runs the benchmark briefly on the fixture model, to check that it works and what it prints.
if(TARGET tinyembed-bench AND TARGET tinyembed-cli)
    function(tinyembed_add_bench_test name args expect_exit)
        add_test(NAME ${name}
            COMMAND ${CMAKE_COMMAND} "-DPROGRAM=$<TARGET_FILE:tinyembed-bench>" "-DARGS=${args}"
                    "-DEXPECT_EXIT=${expect_exit}" ${ARGN}
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_command.cmake")
        set_tests_properties(${name} PROPERTIES FIXTURES_REQUIRED cli_model)
    endfunction()

    tinyembed_add_bench_test(bench_text "--repeat,2,--warmup,0,cli_fixture.temb" 0
        -DEXPECT_STDOUT_LINES=7 "-DEXPECT_STDOUT_LINE_REGEX=^[a-z ]+: ")
    tinyembed_add_bench_test(bench_json
        "--repeat,1,--threads,2,--texts,${PROJECT_SOURCE_DIR}/apps/bench/texts.txt,--json,cli_fixture.temb"
        0 -DEXPECT_STDOUT_LINES=1
        "-DEXPECT_STDOUT_LINE_REGEX=^[{].*threads.: 2,.*texts.: 16,.*tokens_per_s.*[}]$")
    tinyembed_add_bench_test(bench_needs_model "--repeat,1" 2 "-DEXPECT_STDERR_REGEX=usage:")
    tinyembed_add_bench_test(bench_missing_texts "--texts,does_not_exist.txt,cli_fixture.temb" 1
        "-DEXPECT_STDERR_REGEX=cannot read texts")
endif()
