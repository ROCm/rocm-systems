# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(ROCPROFSYS_USE_PAPI)
    add_library(rocprofiler-systems-cpu-hw-counter-service INTERFACE)
    add_library(
        rocprofiler-systems::rocprofiler-systems-cpu-hw-counter-service
        ALIAS rocprofiler-systems-cpu-hw-counter-service
    )

    target_include_directories(
        rocprofiler-systems-cpu-hw-counter-service
        INTERFACE
            $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/source/lib>
            $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/source/lib>
    )

    target_link_libraries(
        rocprofiler-systems-cpu-hw-counter-service
        INTERFACE
            rocprofiler-systems::rocprofiler-systems-papi-backend
            rocprofiler-systems::rocprofiler-systems-threads-service
            rocprofiler-systems-logger
            rocprofiler-systems::rocprofiler-systems-headers
            rocprofiler-systems::rocprofiler-systems-compile-definitions
            rocprofiler-systems::rocprofiler-systems-timemory
    )
endif()

if(ROCPROFSYS_BUILD_TESTING)
    add_subdirectory(tests)
endif()
