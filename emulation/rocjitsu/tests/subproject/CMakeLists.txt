# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.22)
project(rocjitsu_parent)

include(CTest)
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../.." rocjitsu)
