# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Deliberately does not link rocprofiler-systems-papi-backend: that target pulls in
# <papi.h>. These tests build without PAPI installed.
add_library(papi-counter-service-tests OBJECT test_papi_service.cpp)

target_link_libraries(
    papi-counter-service-tests
    PRIVATE
        rocprofiler-systems-googletest-library
        rocprofiler-systems::rocprofiler-systems-headers
        rocprofiler-systems::rocprofiler-systems-compile-definitions
        rocprofiler-systems-logger
        rocprofiler-systems::rocprofiler-systems-timemory
)

target_include_directories(
    papi-counter-service-tests
    PRIVATE ${PROJECT_SOURCE_DIR}/source/lib ${PROJECT_BINARY_DIR}/source/lib
)
