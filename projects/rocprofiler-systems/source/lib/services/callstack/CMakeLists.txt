# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(rocprofiler-systems-callstack-service STATIC)
add_library(
    rocprofiler-systems::rocprofiler-systems-callstack-service
    ALIAS rocprofiler-systems-callstack-service
)

target_sources(
    rocprofiler-systems-callstack-service
    PRIVATE ${CMAKE_CURRENT_LIST_DIR}/reader.cpp
    PUBLIC ${CMAKE_CURRENT_LIST_DIR}/reader.hpp
)

target_include_directories(
    rocprofiler-systems-callstack-service
    PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/source/lib>
)

target_link_libraries(
    rocprofiler-systems-callstack-service
    PUBLIC cpu_snap::core
    PRIVATE
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-compile-options>
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-sanitizer>
)
