# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.22)
project(rocjitsu_parent)

# Check that RocJITsu configures through add_subdirectory() with BUILD_TESTING=ON
# and writes its generated schema header under its PROJECT_BINARY_DIR.
set(rocjitsu_binary_dir "${CMAKE_CURRENT_BINARY_DIR}/rocjitsu")
set(generated_header "${rocjitsu_binary_dir}/generated/embedded_schema.h")
# A header left by a previous configure could hide a regression.
file(REMOVE "${generated_header}")
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../.." "${rocjitsu_binary_dir}")

if(NOT EXISTS "${generated_header}")
    message(FATAL_ERROR "RocJITsu did not generate ${generated_header}")
endif()
