# Runs a command and checks its exit code and output. Used by CTest as
#   cmake -DPROGRAM=... -DARGS=a,b -DEXPECT_EXIT=0 [-DEXPECT_STDOUT_FILE=...]
#         [-DEXPECT_STDERR_REGEX=...] -P check_command.cmake
# ARGS is a comma-separated list. Line endings are normalized before comparing.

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

if(DEFINED EXPECT_STDERR_REGEX AND NOT stderr MATCHES "${EXPECT_STDERR_REGEX}")
    message(FATAL_ERROR "stderr does not match '${EXPECT_STDERR_REGEX}'\nstderr:\n${stderr}")
endif()
