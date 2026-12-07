# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Deliberately does not link rocprofiler-systems-cpu-hw-counter-service: it pulls in
# <papi.h>. These tests drive papi_service<> through the PAPI backend's mock wrapper, so
# they build without PAPI installed.
add_library(
    cpu-hw-counter-service-tests
    OBJECT
    test_thread_counts.cpp
    test_papi_service.cpp
    test_perf_access.cpp
)

target_link_libraries(
    cpu-hw-counter-service-tests
    PUBLIC
        rocprofiler-systems-googletest-library
        rocprofiler-systems::rocprofiler-systems-headers
        rocprofiler-systems::rocprofiler-systems-compile-definitions
        rocprofiler-systems-logger
)

target_include_directories(
    cpu-hw-counter-service-tests
    PRIVATE ${PROJECT_SOURCE_DIR}/source/lib ${PROJECT_BINARY_DIR}/source/lib
)
