# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set(collection_sources
    ${CMAKE_CURRENT_LIST_DIR}/fork_gate.cpp
    ${CMAKE_CURRENT_LIST_DIR}/poll_loop.cpp
)

set(collection_headers
    ${CMAKE_CURRENT_LIST_DIR}/counter_schema.hpp
    ${CMAKE_CURRENT_LIST_DIR}/fork_gate.hpp
    ${CMAKE_CURRENT_LIST_DIR}/poll_loop.hpp
    ${CMAKE_CURRENT_LIST_DIR}/sink_interface.hpp
)

target_sources(
    rocprofiler-systems-core-library
    PRIVATE ${collection_sources} ${collection_headers}
)
