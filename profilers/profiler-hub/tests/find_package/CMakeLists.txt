# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.25)
project(profiler-hub_find_package_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(profiler-hub REQUIRED)

add_executable(profiler-hub_consumer consumer.cpp)
target_link_libraries(profiler-hub_consumer PRIVATE profiler-hub::profiler-hub)

enable_testing()
add_test(NAME profiler-hub_consumer_smoke COMMAND profiler-hub_consumer)

add_executable(profiler-hub_writer_consumer writer_consumer.cpp)
target_compile_definitions(
    profiler-hub_writer_consumer
    PRIVATE PROFILER_HUB_WRITER_API_VERSION=1
)
target_link_libraries(
    profiler-hub_writer_consumer
    PRIVATE profiler-hub::profiler-hub
)
add_test(
    NAME profiler-hub_writer_consumer
    COMMAND profiler-hub_writer_consumer "profiler-hub-writer-smoke.db"
)
