# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.24)
project(rocprofiler-sdk-samples-thread-trace-marker LANGUAGES CXX)

option(ROCPROFILER_BUILD_THREAD_TRACE_MARKER_SAMPLE
       "Build the continuous SQTT marker sample and its integration tests when supported"
       ON)
if(NOT ROCPROFILER_BUILD_THREAD_TRACE_MARKER_SAMPLE)
    return()
endif()

# An SDK build may already have selected the decoder used by the other thread-trace tools.
set(marker_decoder_min_version 0.3.0)
if(NOT TARGET rocprof-trace-decoder::rocprof-trace-decoder)
    find_package(
        rocprof-trace-decoder
        ${marker_decoder_min_version}
        QUIET
        CONFIG
        HINTS
        ${ROCPROFILER_SDK_TRACE_DECODER_ROOT}
        PATH_SUFFIXES
        source)
endif()
if(NOT TARGET rocprof-trace-decoder::rocprof-trace-decoder
   OR NOT rocprof-trace-decoder_VERSION VERSION_GREATER_EQUAL marker_decoder_min_version)
    message(
        STATUS
            "Skipping the SQTT marker sample (requires rocprof-trace-decoder ${marker_decoder_min_version} or later)"
        )
    return()
endif()

find_package(rocprofiler-sdk REQUIRED)
if(NOT TARGET nlohmann_json::nlohmann_json)
    set(json_source "${CMAKE_CURRENT_SOURCE_DIR}/../../../external/json")
    if(EXISTS "${json_source}/CMakeLists.txt")
        add_subdirectory("${json_source}" nlohmann_json EXCLUDE_FROM_ALL)
    elseif(PROJECT_IS_TOP_LEVEL)
        find_package(nlohmann_json 3.9 REQUIRED CONFIG)
    else()
        # The installed samples do not include the SDK's submodules.
        find_package(nlohmann_json 3.9 QUIET CONFIG)
    endif()
    if(NOT TARGET nlohmann_json::nlohmann_json)
        message(
            STATUS
                "Skipping the SQTT marker sample (requires nlohmann_json 3.9 or later)"
            )
        return()
    endif()
endif()
find_package(Threads REQUIRED)

add_library(rocprof-marker-trace SHARED tool.cpp)
target_compile_features(rocprof-marker-trace PRIVATE cxx_std_17)
target_link_libraries(
    rocprof-marker-trace PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                 nlohmann_json::nlohmann_json Threads::Threads)
set_target_properties(rocprof-marker-trace PROPERTIES CXX_VISIBILITY_PRESET hidden
                                                      VISIBILITY_INLINES_HIDDEN ON)

add_executable(marker-trace-decode decode.cpp)
target_compile_features(marker-trace-decode PRIVATE cxx_std_17)
target_link_libraries(
    marker-trace-decode PRIVATE rocprof-trace-decoder::rocprof-trace-decoder
                                nlohmann_json::nlohmann_json)

include(examples.cmake)

if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()
if(BUILD_TESTING
   AND (NOT DEFINED ROCPROFILER_BUILD_TESTS OR ROCPROFILER_BUILD_TESTS)
   AND (NOT DEFINED ROCPROFILER_BUILD_INTEGRATION_TESTS OR ROCPROFILER_BUILD_INTEGRATION_TESTS))
    include(tests.cmake)
endif()
