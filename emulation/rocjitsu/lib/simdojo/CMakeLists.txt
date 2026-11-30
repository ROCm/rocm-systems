# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

find_package(Threads REQUIRED)
if(NOT TARGET util)
    add_subdirectory(
        "${CMAKE_CURRENT_SOURCE_DIR}/../util"
        "${CMAKE_CURRENT_BINARY_DIR}/util"
    )
endif()

add_library(simdojo INTERFACE)
target_compile_features(simdojo INTERFACE cxx_std_20)
target_include_directories(
    simdojo
    INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(simdojo INTERFACE util Threads::Threads)
