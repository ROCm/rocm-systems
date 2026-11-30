# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

file(REMOVE_RECURSE "${RJ_BINARY_DIR}")
execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}/subproject" -B
        "${RJ_BINARY_DIR}" "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
        "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DRJ_RUNTIME_API_HEADERS_SOURCE_DIR=${RJ_RUNTIME_API_HEADERS_SOURCE_DIR}"
        "-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=${GOOGLETEST_SOURCE_DIR}"
        "-DFETCHCONTENT_SOURCE_DIR_FLATBUFFERS=${FLATBUFFERS_SOURCE_DIR}"
        "-DFETCHCONTENT_BASE_DIR=${RJ_BINARY_DIR}/third_party"
        -DBUILD_TESTING=ON
    COMMAND_ERROR_IS_FATAL ANY
)

# This test reads RocJITsu sources using the path from its CTest registration.
execute_process(
    COMMAND
        "${CTEST_COMMAND}" --test-dir "${RJ_BINARY_DIR}/rocjitsu" --build-config
        Debug --no-tests=error --output-on-failure -R
        "^CommandProcessorSdmaBoundaryTest$"
    COMMAND_ERROR_IS_FATAL ANY
)
