# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.22)
project(simdojo_consumer LANGUAGES CXX)

# Exercise both a standalone consumer and a parent that already owns dependencies.
if(PARENT_PROVIDES_DEPENDENCIES)
    find_package(Threads REQUIRED)
    add_subdirectory(
        "${SIMDOJO_SOURCE_DIR}/../util"
        "${CMAKE_CURRENT_BINARY_DIR}/util"
    )
endif()

add_subdirectory("${SIMDOJO_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/simdojo")
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE simdojo)

enable_testing()
add_test(NAME consumer COMMAND consumer)
