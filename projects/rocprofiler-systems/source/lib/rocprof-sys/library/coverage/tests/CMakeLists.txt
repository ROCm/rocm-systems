# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Coverage Tests
add_library(lib-coverage-tests OBJECT test_aggregation.cpp)

target_link_libraries(
    lib-coverage-tests
    PUBLIC
        rocprofiler-systems-headers # defines.hpp
        rocprofiler-systems-logger
        rocprofiler-systems-googletest-library
        rocprofiler-systems-timemory # coverage.hpp includes timemory cereal headers
)

target_include_directories(
    lib-coverage-tests
    PRIVATE ${PROJECT_SOURCE_DIR}/source/lib/rocprof-sys ${PROJECT_SOURCE_DIR}/source/lib
)
