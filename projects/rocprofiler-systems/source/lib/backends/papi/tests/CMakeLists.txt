# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Deliberately does not link rocprofiler-systems-papi-backend: that target pulls in
# <papi.h>. These tests drive backend<> through a mock wrapper, so they build without
# PAPI installed.
add_library(papi-backend-tests OBJECT compile_check.cpp)

target_link_libraries(
    papi-backend-tests
    PUBLIC
        rocprofiler-systems-googletest-library
        rocprofiler-systems::rocprofiler-systems-headers
        rocprofiler-systems::rocprofiler-systems-compile-definitions
        rocprofiler-systems-logger
)

target_include_directories(
    papi-backend-tests
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE ${PROJECT_SOURCE_DIR}/source/lib ${PROJECT_BINARY_DIR}/source/lib
)
