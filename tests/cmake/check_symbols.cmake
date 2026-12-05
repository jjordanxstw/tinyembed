# Checks the symbols that the built library defines. Used by CTest as
#   cmake -DNM=... -DLIBRARY=... -DHEADER=... -DSHARED=ON|OFF -DSYSTEM=Linux|Darwin
#         -P check_symbols.cmake
# A shared library must export exactly the functions that the header declares
# with TINYEMBED_EXPORT (docs/abi.md). In a static library every global symbol
# must start with te_, so that none can clash with a symbol of the program.

cmake_minimum_required(VERSION 3.21)

# Public functions: the identifier just before "(" in each TINYEMBED_EXPORT declaration.
file(READ "${HEADER}" header)
string(REGEX MATCHALL "TINYEMBED_EXPORT[^(;]*\\(" declarations "${header}")
set(expected "")
foreach(declaration IN LISTS declarations)
    string(REGEX REPLACE ".*[ *]([A-Za-z0-9_]+)\\($" "\\1" name "${declaration}")
    list(APPEND expected "${name}")
endforeach()
list(SORT expected)

if(SHARED)
    if(SYSTEM STREQUAL "Darwin")
        set(args -gU)
    else()
        set(args -D --defined-only)
    endif()
else()
    if(SYSTEM STREQUAL "Darwin")
        set(args -gU)
    else()
        set(args -g --defined-only)
    endif()
endif()
execute_process(COMMAND "${NM}" ${args} "${LIBRARY}"
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "${NM} failed: ${errors}")
endif()

# Lines look like "0000000000001234 T te_version"; Mach-O names start with an underscore.
string(REPLACE "\n" ";" lines "${output}")
set(defined "")
foreach(line IN LISTS lines)
    if(line MATCHES "^[0-9A-Fa-f]* *[A-Z] ([^ ]+)$")
        set(name "${CMAKE_MATCH_1}")
        if(SYSTEM STREQUAL "Darwin")
            string(REGEX REPLACE "^_" "" name "${name}")
        endif()
        list(APPEND defined "${name}")
    endif()
endforeach()
list(REMOVE_DUPLICATES defined)
list(SORT defined)

if(SHARED)
    if(NOT defined STREQUAL expected)
        set(extra ${defined})
        list(REMOVE_ITEM extra ${expected})
        set(missing ${expected})
        list(REMOVE_ITEM missing ${defined})
        message(FATAL_ERROR "exported symbols differ from the header\n"
                            "exported but not declared: ${extra}\n"
                            "declared but not exported: ${missing}")
    endif()
    list(LENGTH expected count)
    message(STATUS "${count} exported symbols, all declared in the header")
else()
    set(foreign ${defined})
    list(FILTER foreign EXCLUDE REGEX "^te_")
    if(foreign)
        message(FATAL_ERROR "global symbols without the te_ prefix: ${foreign}")
    endif()
    foreach(name IN LISTS expected)
        if(NOT name IN_LIST defined)
            message(FATAL_ERROR "declared but not defined: ${name}")
        endif()
    endforeach()
    message(STATUS "every global symbol starts with te_")
endif()
