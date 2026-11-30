# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.22)
project(rocjitsu_parent)

set(rocjitsu_binary_dir "${CMAKE_CURRENT_BINARY_DIR}/rocjitsu")
set(generated_header "${rocjitsu_binary_dir}/generated/embedded_schema.h")
file(REMOVE "${generated_header}")
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../.." "${rocjitsu_binary_dir}")

if(NOT EXISTS "${generated_header}")
    message(FATAL_ERROR "RocJITsu did not generate ${generated_header}")
endif()
