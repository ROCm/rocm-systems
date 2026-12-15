# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(NOT DEFINED TEST_EXECUTABLE)
    message(FATAL_ERROR "TEST_EXECUTABLE is required")
endif()
if(NOT DEFINED TEST_PRELOAD)
    message(FATAL_ERROR "TEST_PRELOAD is required")
endif()
if(NOT DEFINED TEST_CONFIG)
    message(FATAL_ERROR "TEST_CONFIG is required")
endif()

set(_runtime "$ENV{ROCJITSU_RUNTIME_DIR}")
if(_runtime STREQUAL "")
    message(FATAL_ERROR "ROCJITSU_RUNTIME_DIR is required")
endif()

file(MAKE_DIRECTORY "${_runtime}")
file(WRITE "${_runtime}/config_path" "${TEST_CONFIG}\n")

set(_selected "${_runtime}/selected-daemon")
file(REMOVE_RECURSE "${_selected}")

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env "LD_PRELOAD=${TEST_PRELOAD}"
        "ROCJITSU_RUNTIME_DIR=${_runtime}"
        "ROCJITSU_INVOCATION_DIR=${_selected}"
        "ROCJITSU_REQUIRE_SELECTED_DAEMON=1" "${TEST_EXECUTABLE}"
        "--gtest_filter=InterposerAttachTest.MissingSelectedDaemonDoesNotOpenLocalBackend"
    RESULT_VARIABLE _result
    OUTPUT_VARIABLE _stdout
    ERROR_VARIABLE _stderr
)

if(NOT _result EQUAL 0)
    message(
        FATAL_ERROR
        "selected-daemon loss test failed with ${_result}\nstdout:\n${_stdout}\nstderr:\n${_stderr}"
    )
endif()
