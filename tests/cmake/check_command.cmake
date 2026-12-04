# Runs a command and checks its exit code and output. Used by CTest as
#   cmake -DPROGRAM=... -DARGS=a,b -DEXPECT_EXIT=0 [-DEXPECT_STDOUT_FILE=...]
#         [-DEXPECT_STDOUT_LINES=n] [-DEXPECT_STDOUT_LINE_REGEX=...]
#         [-DEXPECT_STDERR_REGEX=...] -P check_command.cmake
# ARGS is a comma-separated list. Line endings are normalized before comparing.
# EXPECT_STDOUT_LINES is the number of lines of stdout, and every one of them
# must match EXPECT_STDOUT_LINE_REGEX.

string(REPLACE "," ";" args "${ARGS}")
execute_process(
    COMMAND "${PROGRAM}" ${args}
    RESULT_VARIABLE exit_code
    OUTPUT_VARIABLE stdout
    ERROR_VARIABLE stderr)

string(REPLACE "\r\n" "\n" stdout "${stdout}")
string(REPLACE "\r\n" "\n" stderr "${stderr}")

if(NOT exit_code STREQUAL "${EXPECT_EXIT}")
    message(FATAL_ERROR "exit code ${exit_code}, expected ${EXPECT_EXIT}\n"
                        "stdout:\n${stdout}\nstderr:\n${stderr}")
endif()

if(DEFINED EXPECT_STDOUT_FILE)
    file(READ "${EXPECT_STDOUT_FILE}" expected)
    string(REPLACE "\r\n" "\n" expected "${expected}")
    if(NOT stdout STREQUAL expected)
        message(FATAL_ERROR "stdout differs from ${EXPECT_STDOUT_FILE}\n"
                            "got:\n${stdout}\nexpected:\n${expected}")
    endif()
endif()

if(DEFINED EXPECT_STDOUT_LINES OR DEFINED EXPECT_STDOUT_LINE_REGEX)
    string(REGEX REPLACE "\n$" "" body "${stdout}")
    string(REPLACE "\n" ";" lines "${body}")
    list(LENGTH lines n_lines)
    if(DEFINED EXPECT_STDOUT_LINES AND NOT n_lines EQUAL EXPECT_STDOUT_LINES)
        message(FATAL_ERROR "stdout has ${n_lines} lines, expected ${EXPECT_STDOUT_LINES}\n"
                            "stdout:\n${stdout}")
    endif()
    if(DEFINED EXPECT_STDOUT_LINE_REGEX)
        foreach(line IN LISTS lines)
            if(NOT line MATCHES "${EXPECT_STDOUT_LINE_REGEX}")
                message(FATAL_ERROR "stdout line does not match '${EXPECT_STDOUT_LINE_REGEX}':\n"
                                    "${line}")
            endif()
        endforeach()
    endif()
endif()

if(DEFINED EXPECT_STDERR_REGEX AND NOT stderr MATCHES "${EXPECT_STDERR_REGEX}")
    message(FATAL_ERROR "stderr does not match '${EXPECT_STDERR_REGEX}'\nstderr:\n${stderr}")
endif()
