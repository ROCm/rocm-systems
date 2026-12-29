# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Compiles the source under test instead of linking the tool or the PAPI service: those
# pull in <papi.h>. These tests build without PAPI installed.
add_library(
    avail-tests
    OBJECT
    test_cpu_hw_counter_rows.cpp
    ${CMAKE_CURRENT_LIST_DIR}/../cpu_hw_counter_rows.cpp
)

target_include_directories(
    avail-tests
    PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../.. ${PROJECT_SOURCE_DIR}/source/lib
)

target_link_libraries(
    avail-tests
    PRIVATE
        rocprofiler-systems-googletest-library
        rocprofiler-systems::rocprofiler-systems-headers
        rocprofiler-systems::rocprofiler-systems-compile-definitions
        rocprofiler-systems::rocprofiler-systems-timemory
)
