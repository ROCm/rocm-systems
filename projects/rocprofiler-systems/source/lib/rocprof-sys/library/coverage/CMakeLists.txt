# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

#
set(coverage_sources)
set(coverage_headers
    ${CMAKE_CURRENT_LIST_DIR}/aggregation.hpp
    ${CMAKE_CURRENT_LIST_DIR}/impl.hpp
)

target_sources(
    rocprofiler-systems-object-library
    PRIVATE ${coverage_sources} ${coverage_headers}
)

if(ROCPROFSYS_BUILD_TESTING)
    add_subdirectory(tests)
endif()
