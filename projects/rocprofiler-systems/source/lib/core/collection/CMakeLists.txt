# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set(collection_sources
    ${CMAKE_CURRENT_LIST_DIR}/fork_gate.cpp
    ${CMAKE_CURRENT_LIST_DIR}/poll_driver.cpp
    ${CMAKE_CURRENT_LIST_DIR}/poll_loop.cpp
    ${CMAKE_CURRENT_LIST_DIR}/sample_collector.cpp
)

set(collection_headers
    ${CMAKE_CURRENT_LIST_DIR}/counter_schema.hpp
    ${CMAKE_CURRENT_LIST_DIR}/fork_gate.hpp
    ${CMAKE_CURRENT_LIST_DIR}/poll_driver.hpp
    ${CMAKE_CURRENT_LIST_DIR}/poll_loop.hpp
    ${CMAKE_CURRENT_LIST_DIR}/sample_collector.hpp
    ${CMAKE_CURRENT_LIST_DIR}/sink_interface.hpp
    ${CMAKE_CURRENT_LIST_DIR}/source_interface.hpp
    ${CMAKE_CURRENT_LIST_DIR}/source_options.hpp
)

target_sources(
    rocprofiler-systems-core-library
    PRIVATE ${collection_sources} ${collection_headers}
)

if(ROCPROFSYS_BUILD_TESTING)
    add_subdirectory(tests)
endif()
