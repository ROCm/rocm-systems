# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.25)
project(profiler-hub_find_package_test LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)

find_package(profiler-hub REQUIRED COMPONENTS static)

add_executable(profiler-hub_consumer consumer.cpp)
target_link_libraries(profiler-hub_consumer PRIVATE profiler-hub::profiler-hub)

enable_testing()
add_test(NAME profiler-hub_consumer_smoke COMMAND profiler-hub_consumer)

foreach(_target profiler-hub profiler-hub-static)
    add_executable(${_target}_writer_consumer writer_consumer.cpp)
    target_compile_definitions(
        ${_target}_writer_consumer
        PRIVATE PROFILER_HUB_WRITER_API_VERSION=1
    )
    target_link_libraries(
        ${_target}_writer_consumer
        PRIVATE profiler-hub::${_target}
    )
    add_test(
        NAME ${_target}_writer_consumer
        COMMAND ${_target}_writer_consumer "${_target}-writer-smoke.db"
    )
endforeach()
