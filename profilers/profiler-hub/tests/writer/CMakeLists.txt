# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# ------------------------------------------------------------ #
# Tests of the writer
#
# api_v1/   API v1 (schema 3.0.0 to 3.0.4): one test per schema, break and mandatory tests
# api_v2/   API v2 (schema 3.0.5 to 3.1.1): the same kinds of tests
# users/    How a user writes a trace with each version, and which error a wrong call gives
# ------------------------------------------------------------ #

include(gtest)

set(WRITER_TEST_SOURCES
    writer_test.cpp
    api_flat_versions_test.cpp
    api_v1/rocpd_schema_3_0_0_test.cpp
    api_v1/rocpd_schema_3_0_1_test.cpp
    api_v1/rocpd_schema_3_0_2_test.cpp
    api_v1/rocpd_schema_3_0_3_test.cpp
    api_v1/rocpd_schema_3_0_4_test.cpp
    api_v1/api_v1_flat_test.cpp
    api_v1/api_v1_break_test.cpp
    api_v1/api_v1_mandatory_value_test.cpp
    api_v1/api_v1_counter_collection_test.cpp
    api_v2/rocpd_schema_3_0_5_test.cpp
    api_v2/rocpd_schema_3_1_0_test.cpp
    api_v2/rocpd_schema_3_1_1_test.cpp
    api_v2/api_v2_flat_test.cpp
    api_v2/api_v2_break_test.cpp
    api_v2/api_v2_mandatory_value_test.cpp
)

add_executable(profiler-hub_writer_tests ${WRITER_TEST_SOURCES})

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

target_link_libraries(
    profiler-hub_writer_tests
    PRIVATE
        profiler-hub
        profiler-hub-sqlite3
        GTest::gtest
        GTest::gtest_main
        spdlog::spdlog
        Threads::Threads
)

# Same values storage_impl.cpp reports from get_storage_version(). Both come from
# the VERSION file via project(), so a version bump does not require a test edit.
target_compile_definitions(
    profiler-hub_writer_tests
    PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:PROFILER_HUB_VERSION_MAJOR=${profiler-hub_VERSION_MAJOR}>
        $<$<COMPILE_LANGUAGE:CXX>:PROFILER_HUB_VERSION_MINOR=${profiler-hub_VERSION_MINOR}>
        $<$<COMPILE_LANGUAGE:CXX>:PROFILER_HUB_VERSION_PATCH=${profiler-hub_VERSION_PATCH}>
        $<$<COMPILE_LANGUAGE:CXX>:PROFILER_HUB_ENABLE_LOGGING=$<BOOL:${PROFILER_HUB_ENABLE_LOGGING}>>
)

if(PH_USE_NOMUTEX_OPTIMIZATION)
    target_compile_definitions(
        profiler-hub_writer_tests
        PRIVATE PH_USE_NOMUTEX_OPTIMIZATION
    )
endif()

add_dependencies(profiler-hub_writer_tests profiler-hub)

# schema_v3_check.hpp and writer_test.cpp include headers of the library sources.
target_include_directories(
    profiler-hub_writer_tests
    PRIVATE
        ${CMAKE_SOURCE_DIR}/source
        ${CMAKE_SOURCE_DIR}/source/common
        ${CMAKE_SOURCE_DIR}/source/data_storage
        ${CMAKE_SOURCE_DIR}/source/queries
        ${SQL_SCHEMA_BINARY_DIR}
)

target_compile_features(profiler-hub_writer_tests PRIVATE cxx_std_20)

if(PROFILER_HUB_ENABLE_COVERAGE)
    profiler_hub_add_coverage_flags(profiler-hub_writer_tests)
endif()

gtest_discover_tests(
    profiler-hub_writer_tests
    DISCOVERY_MODE PRE_TEST
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    PROPERTIES LABELS "writer"
)

add_subdirectory(users)
