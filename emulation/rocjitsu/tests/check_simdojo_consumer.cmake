# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Copy the consumer outside the source tree and cover paths containing spaces.
file(MAKE_DIRECTORY "${TEST_BINARY_DIR}/consumer source")
file(
    COPY "${CMAKE_CURRENT_LIST_DIR}/simdojo/consumer/"
    DESTINATION "${TEST_BINARY_DIR}/consumer source"
)
foreach(parent_dependencies IN ITEMS OFF ON)
    set(build_dir "${TEST_BINARY_DIR}/consumer build ${parent_dependencies}")
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}" -S "${TEST_BINARY_DIR}/consumer source" -B
            "${build_dir}" -G "${TEST_GENERATOR}"
            "-DCMAKE_CXX_COMPILER=${TEST_CXX_COMPILER}"
            "-DCMAKE_CXX_COMPILER_ARG1=${TEST_CXX_COMPILER_ARG1}"
            "-DCMAKE_BUILD_TYPE=${TEST_CONFIG}"
            "-DSIMDOJO_SOURCE_DIR=${SIMDOJO_SOURCE_DIR}"
            "-DPARENT_PROVIDES_DEPENDENCIES=${parent_dependencies}"
        COMMAND_ERROR_IS_FATAL ANY
    )
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}" --build "${build_dir}" --config "${TEST_CONFIG}"
        COMMAND_ERROR_IS_FATAL ANY
    )
    execute_process(
        COMMAND
            "${CMAKE_CTEST_COMMAND}" --test-dir "${build_dir}" -C
            "${TEST_CONFIG}" --output-on-failure
        COMMAND_ERROR_IS_FATAL ANY
    )
endforeach()
