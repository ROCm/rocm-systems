# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Writer side (core): turns client records into rows (validation, ids, interning,
# transactions). Knows no SQL.
target_sources(
    profiler-hub-writer-objects
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/basic_writer_impl.hpp
        ${CMAKE_CURRENT_LIST_DIR}/id_allocator.hpp
        ${CMAKE_CURRENT_LIST_DIR}/string_table.cpp
        ${CMAKE_CURRENT_LIST_DIR}/string_table.hpp
        ${CMAKE_CURRENT_LIST_DIR}/keys.hpp
        ${CMAKE_CURRENT_LIST_DIR}/registry.hpp
        ${CMAKE_CURRENT_LIST_DIR}/string_cache.cpp
        ${CMAKE_CURRENT_LIST_DIR}/string_cache.hpp
        ${CMAKE_CURRENT_LIST_DIR}/transaction.cpp
        ${CMAKE_CURRENT_LIST_DIR}/transaction.hpp
        ${CMAKE_CURRENT_LIST_DIR}/writer_state.cpp
        ${CMAKE_CURRENT_LIST_DIR}/writer_state.hpp
        ${CMAKE_CURRENT_LIST_DIR}/v1/basic_writer_impl.cpp
        ${CMAKE_CURRENT_LIST_DIR}/v1/insert_records.cpp
        ${CMAKE_CURRENT_LIST_DIR}/v1/json.cpp
        ${CMAKE_CURRENT_LIST_DIR}/v1/json.hpp
        ${CMAKE_CURRENT_LIST_DIR}/v1/records.hpp
        ${CMAKE_CURRENT_LIST_DIR}/v1/register_records.cpp
)
