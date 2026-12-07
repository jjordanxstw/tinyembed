cmake_minimum_required(VERSION 3.21)

project(tinyembed
    VERSION 0.1.0
    DESCRIPTION "Dependency-free text embedding inference in C"
    HOMEPAGE_URL "https://github.com/jjordanxstw/tinyembed"
    LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(PROJECT_IS_TOP_LEVEL)
    # Keep executables and shared libraries side by side so tests find DLLs on Windows.
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
endif()

option(TINYEMBED_BUILD_TESTS "Build the test suite" ${PROJECT_IS_TOP_LEVEL})
option(TINYEMBED_BUILD_CLI "Build the tinyembed-cli tool" ${PROJECT_IS_TOP_LEVEL})
option(TINYEMBED_BUILD_BENCH "Build the tinyembed-bench benchmark" ${PROJECT_IS_TOP_LEVEL})
option(TINYEMBED_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(TINYEMBED_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(TINYEMBED_SANITIZE_THREAD "Build with ThreadSanitizer" OFF)
option(TINYEMBED_SIMD "Build SIMD kernels: AVX2 and FMA on x86-64, NEON on ARM64" ON)
set(TINYEMBED_TEST_MODEL "${PROJECT_SOURCE_DIR}/models/multilingual-e5-small.temb" CACHE FILEPATH
    "Exported model for the tests that need real weights; they are skipped if it is missing")
set(TINYEMBED_TEST_MODEL_INT8 "${PROJECT_SOURCE_DIR}/models/multilingual-e5-small-q8.temb" CACHE FILEPATH
    "Exported int8 model (export_model.py --quantize int8) for the int8 tests; skipped if missing")
option(TINYEMBED_REQUIRE_TEST_MODEL "Fail, instead of skipping, tests whose model is missing" OFF)

include(GNUInstallDirs)
include(GenerateExportHeader)

# Applies the project's warning flags to a target.
function(tinyembed_set_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4)
        if(TINYEMBED_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
            -Wstrict-prototypes -Wmissing-prototypes)
        if(TINYEMBED_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
    endif()
endfunction()

if(TINYEMBED_SANITIZE)
    if(MSVC)
        message(FATAL_ERROR "TINYEMBED_SANITIZE is only supported with GCC and Clang")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

if(TINYEMBED_SANITIZE_THREAD)
    if(MSVC OR TINYEMBED_SANITIZE)
        message(FATAL_ERROR "TINYEMBED_SANITIZE_THREAD needs GCC or Clang and excludes TINYEMBED_SANITIZE")
    endif()
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
    add_link_options(-fsanitize=thread)
endif()

configure_file(cmake/version.h.in "${PROJECT_BINARY_DIR}/include/tinyembed/version.h" @ONLY)

set(TINYEMBED_SOURCES
    src/tinyembed.c
    src/model.c
    src/tokenizer.c
    src/unicode_data.c
    src/encoder.c
    src/thread_pool.c)
if(WIN32)
    list(APPEND TINYEMBED_SOURCES src/platform_win32.c)
else()
    list(APPEND TINYEMBED_SOURCES src/platform_posix.c)
endif()

# The kernels are an object library so that the kernel tests can compile them too: they are
# internal, and a shared library does not export them. SIMD versions are chosen at run time.
add_library(tinyembed_kernels OBJECT src/kernels.c)
set_target_properties(tinyembed_kernels PROPERTIES
    C_VISIBILITY_PRESET hidden
    POSITION_INDEPENDENT_CODE "${BUILD_SHARED_LIBS}")
tinyembed_set_warnings(tinyembed_kernels)
if(TINYEMBED_SIMD AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        target_sources(tinyembed_kernels PRIVATE src/kernels_avx2.c)
        target_compile_definitions(tinyembed_kernels PUBLIC TE_HAVE_AVX2)
        if(MSVC)
            set_source_files_properties(src/kernels_avx2.c PROPERTIES COMPILE_OPTIONS /arch:AVX2)
        else()
            set_source_files_properties(src/kernels_avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
        endif()
        # The int8 matrix multiply with AVX-VNNI, where the compiler supports it.
        include(CheckCSourceCompiles)
        if(MSVC)
            set(CMAKE_REQUIRED_FLAGS /arch:AVX2)
            set(tinyembed_vnni_options /arch:AVX2)
        else()
            set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mavxvnni")
            set(tinyembed_vnni_options "-mavx2;-mfma;-mavxvnni")
        endif()
        check_c_source_compiles("
            #include <immintrin.h>
            int main(void) {
                __m256i a = _mm256_setzero_si256();
                a = _mm256_dpbusd_avx_epi32(a, a, a);
                return _mm256_cvtsi256_si32(a);
            }" TINYEMBED_HAVE_AVXVNNI)
        unset(CMAKE_REQUIRED_FLAGS)
        if(TINYEMBED_HAVE_AVXVNNI)
            target_sources(tinyembed_kernels PRIVATE src/kernels_avxvnni.c)
            target_compile_definitions(tinyembed_kernels PUBLIC TE_HAVE_AVXVNNI)
            set_source_files_properties(src/kernels_avxvnni.c PROPERTIES
                COMPILE_OPTIONS "${tinyembed_vnni_options}")
        endif()
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
        target_sources(tinyembed_kernels PRIVATE src/kernels_neon.c)
        target_compile_definitions(tinyembed_kernels PUBLIC TE_HAVE_NEON)
    endif()
endif()

add_library(tinyembed ${TINYEMBED_SOURCES} $<TARGET_OBJECTS:tinyembed_kernels>)
add_library(tinyembed::tinyembed ALIAS tinyembed)

generate_export_header(tinyembed
    EXPORT_FILE_NAME "${PROJECT_BINARY_DIR}/include/tinyembed/export.h")

target_include_directories(tinyembed
    PUBLIC
        "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
        "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")

# Before 1.0 a minor release may break the ABI (docs/abi.md), so the soname carries it.
if(PROJECT_VERSION_MAJOR EQUAL 0)
    set(TINYEMBED_SOVERSION "0.${PROJECT_VERSION_MINOR}")
else()
    set(TINYEMBED_SOVERSION "${PROJECT_VERSION_MAJOR}")
endif()
set_target_properties(tinyembed PROPERTIES
    C_VISIBILITY_PRESET hidden
    VERSION ${PROJECT_VERSION}
    SOVERSION ${TINYEMBED_SOVERSION})

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(tinyembed PUBLIC TINYEMBED_STATIC_DEFINE)
endif()

# The encoder includes kernels.h, which needs the same SIMD definitions.
target_compile_definitions(tinyembed PRIVATE
    $<TARGET_PROPERTY:tinyembed_kernels,INTERFACE_COMPILE_DEFINITIONS>)

# Functions such as erf and exp live in a separate math library on Unix-like systems.
if(NOT MSVC)
    target_link_libraries(tinyembed PRIVATE m)
endif()

# The thread pool uses pthreads on POSIX systems and Win32 threads on Windows.
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
target_link_libraries(tinyembed PRIVATE Threads::Threads)

tinyembed_set_warnings(tinyembed)

if(TINYEMBED_BUILD_CLI)
    add_executable(tinyembed-cli apps/cli/main.c)
    target_link_libraries(tinyembed-cli PRIVATE tinyembed::tinyembed)
    if(WIN32)
        # CommandLineToArgvW, to read the command line as UTF-8.
        target_link_libraries(tinyembed-cli PRIVATE shell32)
    endif()
    tinyembed_set_warnings(tinyembed-cli)
    # An installed CLI finds a shared library in the lib directory next to its
    # own, wherever the installation is moved. Windows looks next to the
    # executable, where the DLL is installed.
    if(BUILD_SHARED_LIBS AND NOT WIN32)
        if(APPLE)
            set(TINYEMBED_ORIGIN "@loader_path")
        else()
            set(TINYEMBED_ORIGIN "$ORIGIN")
        endif()
        file(RELATIVE_PATH TINYEMBED_BIN_TO_LIB
            "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_LIBDIR}")
        set_target_properties(tinyembed-cli PROPERTIES
            INSTALL_RPATH "${TINYEMBED_ORIGIN}/${TINYEMBED_BIN_TO_LIB}")
    endif()
endif()

if(TINYEMBED_BUILD_BENCH)
    add_executable(tinyembed-bench apps/bench/main.c)
    target_link_libraries(tinyembed-bench PRIVATE tinyembed::tinyembed)
    if(WIN32)
        # GetProcessMemoryInfo, for the peak memory.
        target_link_libraries(tinyembed-bench PRIVATE psapi)
    endif()
    tinyembed_set_warnings(tinyembed-bench)
endif()

if(TINYEMBED_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ---- Installation and package -------------------------------------------------
include(CMakePackageConfigHelpers)
set(TINYEMBED_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/tinyembed")

install(TARGETS tinyembed EXPORT tinyembedTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ "${PROJECT_BINARY_DIR}/include/"
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.h")
if(TINYEMBED_BUILD_CLI)
    install(TARGETS tinyembed-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

# find_package(tinyembed): imported target tinyembed::tinyembed.
install(EXPORT tinyembedTargets
    NAMESPACE tinyembed::
    DESTINATION ${TINYEMBED_CMAKE_DIR})
configure_package_config_file(cmake/tinyembedConfig.cmake.in
    "${PROJECT_BINARY_DIR}/tinyembedConfig.cmake"
    INSTALL_DESTINATION ${TINYEMBED_CMAKE_DIR})
# Before 1.0 a minor release may break the API (docs/abi.md).
if(PROJECT_VERSION_MAJOR EQUAL 0)
    set(TINYEMBED_COMPATIBILITY SameMinorVersion)
else()
    set(TINYEMBED_COMPATIBILITY SameMajorVersion)
endif()
write_basic_package_version_file("${PROJECT_BINARY_DIR}/tinyembedConfigVersion.cmake"
    COMPATIBILITY ${TINYEMBED_COMPATIBILITY})
install(FILES "${PROJECT_BINARY_DIR}/tinyembedConfig.cmake"
    "${PROJECT_BINARY_DIR}/tinyembedConfigVersion.cmake"
    DESTINATION ${TINYEMBED_CMAKE_DIR})

# pkg-config, for build systems other than CMake (and cgo). The file finds its prefix
# relative to itself, so the installation can be moved.
# One ".." per component of the pkgconfig directory: lib/pkgconfig gives ../..
string(REGEX REPLACE "[^/]+" ".." TINYEMBED_PC_PREFIX "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
if(BUILD_SHARED_LIBS)
    set(TINYEMBED_PC_CFLAGS "")
    set(TINYEMBED_PC_LIBS "")
else()
    # A static library brings its own dependencies; cgo does not pass --static.
    set(TINYEMBED_PC_CFLAGS " -DTINYEMBED_STATIC_DEFINE")
    set(TINYEMBED_PC_LIBS " -lm -pthread")
endif()
configure_file(cmake/tinyembed.pc.in "${PROJECT_BINARY_DIR}/tinyembed.pc" @ONLY)
install(FILES "${PROJECT_BINARY_DIR}/tinyembed.pc" DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
