# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# One executable per write API version, because a program pins exactly one. This one stays
# pinned to version 1 when later versions are added.
add_executable(
    profiler-hub_writer_v1_tests
    writer_v1_test.cpp
    # Independent of the version. It is built once, with the first version.
    ../storage_internals_test.cpp
)

target_compile_definitions(
    profiler-hub_writer_v1_tests
    PRIVATE PROFILER_HUB_WRITER_API_VERSION=1
)

target_include_directories(
    profiler-hub_writer_v1_tests
    PRIVATE ${CMAKE_SOURCE_DIR}/source ${CMAKE_SOURCE_DIR}/tests/unit/writer
)

# The static library: the database interface the tests mock is hidden in the shared one.
# It does not pass on its in-tree dependencies, so they are listed here. SQLite is not
# among them: these tests never use the default storage factory.
target_link_libraries(
    profiler-hub_writer_v1_tests
    PRIVATE
        profiler-hub-static
        profiler-hub_queries
        fmt::fmt
        spdlog::spdlog
        GTest::gtest
        GTest::gtest_main
        GTest::gmock
        Threads::Threads
)
if(PROFILER_HUB_ENABLE_PYTORCH_KINETO)
    target_link_libraries(profiler-hub_writer_v1_tests PRIVATE ZLIB::ZLIB)
endif()

if(PROFILER_HUB_ENABLE_COVERAGE)
    profiler_hub_add_coverage_flags(profiler-hub_writer_v1_tests)
endif()

gtest_discover_tests(
    profiler-hub_writer_v1_tests
    DISCOVERY_MODE PRE_TEST
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    PROPERTIES LABELS "unit"
)
