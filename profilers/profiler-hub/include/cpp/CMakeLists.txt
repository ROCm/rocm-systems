# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set(profiler-hub_public_headers
    ${CMAKE_CURRENT_LIST_DIR}/writer_old.hpp
    ${CMAKE_CURRENT_LIST_DIR}/reader.hpp
    ${CMAKE_CURRENT_LIST_DIR}/trimmer.hpp
    ${CMAKE_CURRENT_LIST_DIR}/storage.hpp
    ${CMAKE_CURRENT_LIST_DIR}/version.hpp
    ${CMAKE_CURRENT_LIST_DIR}/writer_types_old.hpp
    ${CMAKE_CURRENT_LIST_DIR}/reader_types.hpp
    ${CMAKE_CURRENT_LIST_DIR}/shared_types.hpp
    PARENT_SCOPE
)
