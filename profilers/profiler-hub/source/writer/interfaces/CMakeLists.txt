# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# What the core and storage agree on: the rows and the storage interface.
target_sources(
    profiler-hub-writer-objects
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/rows.hpp
        ${CMAKE_CURRENT_LIST_DIR}/storage.hpp
)
