# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(lib-thread-data-tests OBJECT test_thread_data.cpp)

target_link_libraries(
    lib-thread-data-tests
    PRIVATE
        rocprofiler-systems-headers
        rocprofiler-systems-logger
        rocprofiler-systems-googletest-library
        rocprofiler-systems-timemory
        rocprofiler-systems-core-library
)

target_include_directories(
    lib-thread-data-tests
    PRIVATE ${PROJECT_SOURCE_DIR}/source/lib/rocprof-sys ${PROJECT_SOURCE_DIR}/source/lib
)
