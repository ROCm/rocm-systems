# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Deliberately does not link rocprofiler-systems-papi-backend: that target pulls in
# <papi.h>. These tests build without PAPI installed.
add_library(
    cpu-hw-counter-service-tests
    OBJECT
    test_papi_service.cpp
    test_thread_counts.cpp
)

target_link_libraries(
    cpu-hw-counter-service-tests
    PRIVATE
        rocprofiler-systems-googletest-library
        rocprofiler-systems::rocprofiler-systems-headers
        rocprofiler-systems::rocprofiler-systems-compile-definitions
        rocprofiler-systems-logger
        rocprofiler-systems::rocprofiler-systems-timemory
)

target_include_directories(
    cpu-hw-counter-service-tests
    PRIVATE ${PROJECT_SOURCE_DIR}/source/lib ${PROJECT_BINARY_DIR}/source/lib
)
