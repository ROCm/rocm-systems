# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Storage side: turns rows into SQL for one schema version.
target_sources(
    profiler-hub-writer-objects
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/build_storage.cpp
        ${CMAKE_CURRENT_LIST_DIR}/build_storage.hpp
        ${CMAKE_CURRENT_LIST_DIR}/default_storage_factory.cpp
        ${CMAKE_CURRENT_LIST_DIR}/storage_factory.cpp
        ${CMAKE_CURRENT_LIST_DIR}/insert_sql_types.hpp
        ${CMAKE_CURRENT_LIST_DIR}/schema.cpp
        ${CMAKE_CURRENT_LIST_DIR}/schema.hpp
        ${CMAKE_CURRENT_LIST_DIR}/trace_id.cpp
        ${CMAKE_CURRENT_LIST_DIR}/trace_id.hpp
        ${CMAKE_CURRENT_LIST_DIR}/versions.cpp
        ${CMAKE_CURRENT_LIST_DIR}/versions.hpp
        ${CMAKE_CURRENT_LIST_DIR}/v1/insert_sql.hpp
        ${CMAKE_CURRENT_LIST_DIR}/v1/storage.cpp
        ${CMAKE_CURRENT_LIST_DIR}/v1/storage.hpp
)
