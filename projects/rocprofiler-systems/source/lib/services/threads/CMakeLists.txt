# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

add_library(rocprofiler-systems-threads-service STATIC)
add_library(
    rocprofiler-systems::rocprofiler-systems-threads-service
    ALIAS rocprofiler-systems-threads-service
)

target_sources(
    rocprofiler-systems-threads-service
    PRIVATE
        ${CMAKE_CURRENT_LIST_DIR}/application_thread_list.cpp
        ${CMAKE_CURRENT_LIST_DIR}/internal_thread_list.cpp
        ${CMAKE_CURRENT_LIST_DIR}/thread_registry.cpp
    PUBLIC
        ${CMAKE_CURRENT_LIST_DIR}/application_thread_list.hpp
        ${CMAKE_CURRENT_LIST_DIR}/internal_thread_list.hpp
        ${CMAKE_CURRENT_LIST_DIR}/scoped_thread_registration.hpp
        ${CMAKE_CURRENT_LIST_DIR}/thread_registry.hpp
        ${CMAKE_CURRENT_LIST_DIR}/thread_subscriber_interface.hpp
        ${CMAKE_CURRENT_LIST_DIR}/types.hpp
)

target_include_directories(
    rocprofiler-systems-threads-service
    PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/source/lib>
)

target_link_libraries(
    rocprofiler-systems-threads-service
    PUBLIC
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-common-library>
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-logger>
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-posix-backend>
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-headers>
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-timemory>
    PRIVATE
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-compile-options>
        $<BUILD_INTERFACE:rocprofiler-systems::rocprofiler-systems-sanitizer>
)

if(ROCPROFSYS_BUILD_TESTING)
    add_subdirectory(tests)
endif()
