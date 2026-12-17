# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(library-collector-slot-tests OBJECT test_collector_slot.cpp)

target_link_libraries(
    library-collector-slot-tests
    PRIVATE rocprofiler-systems-googletest-library rocprofiler-systems-core-library
)

target_include_directories(
    library-collector-slot-tests
    PRIVATE ${PROJECT_SOURCE_DIR}/source/lib ${PROJECT_SOURCE_DIR}/source/lib/rocprof-sys
)

add_library(
    library-source-factory-tests
    OBJECT
    test_create_provider.cpp
    test_broadcast_counters.cpp
)

target_link_libraries(
    library-source-factory-tests
    PRIVATE
        rocprofiler-systems-googletest-library
        rocprofiler-systems-core-library
        rocprofiler-systems-logger
        rocprofiler-systems::rocprofiler-systems-headers
        rocprofiler-systems::rocprofiler-systems-rocm
        rocprofiler-systems::rocprofiler-systems-timemory
        rocprofiler-systems::rocprofiler-systems-compile-definitions
        rocprofiler-systems::rocprofiler-systems-interface-library
)

target_include_directories(
    library-source-factory-tests
    PRIVATE
        ${PROJECT_SOURCE_DIR}/source/lib
        ${PROJECT_SOURCE_DIR}/source/lib/rocprof-sys
        ${PROJECT_BINARY_DIR}/source/lib
)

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
