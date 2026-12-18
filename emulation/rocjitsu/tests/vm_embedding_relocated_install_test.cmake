# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

foreach(
    _required
    IN
    ITEMS
        TEST_CMAKE_COMMAND
        TEST_BUILD_DIR
        TEST_PREFIX
        TEST_LIBRARY_RELDIR
        TEST_LIBRARY_NAME
        TEST_HELPER_RELPATH
        TEST_EXECUTABLE
)
    if(NOT DEFINED ${_required})
        message(FATAL_ERROR "${_required} is required")
    endif()
endforeach()

set(_original_prefix "${TEST_PREFIX}/original")
set(_relocated_prefix "${TEST_PREFIX}/relocated")
file(REMOVE_RECURSE "${TEST_PREFIX}")
execute_process(
    COMMAND
        "${TEST_CMAKE_COMMAND}" --install "${TEST_BUILD_DIR}" --prefix
        "${_original_prefix}" --component rocjitsu-embed
    RESULT_VARIABLE _install_result
    OUTPUT_VARIABLE _install_output
    ERROR_VARIABLE _install_error
)
if(NOT _install_result EQUAL 0)
    message(
        FATAL_ERROR
        "rocjitsu-embed component install failed with ${_install_result}\nstdout:\n${_install_output}\nstderr:\n${_install_error}"
    )
endif()

set(_library "${_relocated_prefix}/${TEST_LIBRARY_RELDIR}/${TEST_LIBRARY_NAME}")
set(_helper "${_relocated_prefix}/${TEST_HELPER_RELPATH}")
file(RENAME "${_original_prefix}" "${_relocated_prefix}")
if(NOT EXISTS "${_library}")
    message(FATAL_ERROR "rocjitsu-embed component omitted ${_library}")
endif()
if(NOT EXISTS "${_helper}")
    message(FATAL_ERROR "rocjitsu-embed component omitted ${_helper}")
endif()

execute_process(
    COMMAND
        "${TEST_CMAKE_COMMAND}" -E env --unset=LD_PRELOAD
        "RJ_VM_API_LIBRARY_OVERRIDE=${_library}"
        "RJ_VM_API_MEMORY_HELPER_OVERRIDE=${_helper}" "${TEST_EXECUTABLE}"
        "--gtest_filter=VmEmbeddingApi.ResolvesMemoryHelperFromLoadTimeOrigin:VmEmbeddingApi.UnloadsAfterSteppingAKernelOnALiveHostThread"
    RESULT_VARIABLE _test_result
    OUTPUT_VARIABLE _test_output
    ERROR_VARIABLE _test_error
)
if(NOT _test_result EQUAL 0)
    message(
        FATAL_ERROR
        "relocated rocjitsu-embed lifecycle failed with ${_test_result}\nstdout:\n${_test_output}\nstderr:\n${_test_error}"
    )
endif()
