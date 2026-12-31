# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# The database behind an interface. Knows neither rows nor versions.
target_sources(
    profiler-hub-writer-objects
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/database.hpp
        ${CMAKE_CURRENT_LIST_DIR}/sqlite_database.cpp
        ${CMAKE_CURRENT_LIST_DIR}/sqlite_database.hpp
)
