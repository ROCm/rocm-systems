# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(ROCPROFSYS_BUILD_TESTING)
    add_subdirectory(tests)
endif()

add_library(rocprofiler-systems-papi-backend INTERFACE)
add_library(
    rocprofiler-systems::rocprofiler-systems-papi-backend
    ALIAS rocprofiler-systems-papi-backend
)

target_link_libraries(
    rocprofiler-systems-papi-backend
    INTERFACE
        rocprofiler-systems::rocprofiler-systems-papi
        rocprofiler-systems::rocprofiler-systems-policies-library
        rocprofiler-systems-logger
)
