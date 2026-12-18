# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Configure this directory as a standalone project to exercise the same suite
# without inheriting rocjitsu's language standard, definitions or CPU flags.
cmake_minimum_required(VERSION 3.22)
project(cu_driver LANGUAGES C CXX)
set(BUILD_TESTING OFF)
add_subdirectory(../.. rocjitsu EXCLUDE_FROM_ALL)
add_executable(cu_driver ../wavefront_slot_test.cpp)
target_link_libraries(cu_driver PRIVATE rocjitsu_cu_execution GTest::gtest_main)
enable_testing()
add_test(NAME cu_driver COMMAND cu_driver)
