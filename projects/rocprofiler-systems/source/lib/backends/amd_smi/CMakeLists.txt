# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(rocprofiler-systems-amd-smi-backend INTERFACE)
add_library(
    rocprofiler-systems::rocprofiler-systems-amd-smi-backend
    ALIAS rocprofiler-systems-amd-smi-backend
)

target_link_libraries(
    rocprofiler-systems-amd-smi-backend
    INTERFACE
        rocprofiler-systems::rocprofiler-systems-headers
        rocprofiler-systems::rocprofiler-systems-compile-definitions
        rocprofiler-systems::rocprofiler-systems-rocm
        rocprofiler-systems::rocprofiler-systems-common-library
)

if(ROCPROFSYS_BUILD_TESTING)
    add_subdirectory(tests)
endif()
