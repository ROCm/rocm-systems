cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

# The workload and its tool use the range replay API, which only releases of
# rocprofiler-sdk that ship rocprofiler-sdk/experimental/range_replay.h provide. Against
# an older install this directory configures to nothing instead of failing the benchmark
# build.
find_package(rocprofiler-sdk QUIET COMPONENTS headers shared-library)

if(NOT rocprofiler-sdk_FOUND)
    message(STATUS "range-replay-perf: rocprofiler-sdk not found, not building")
    return()
endif()

include(CheckIncludeFileCXX)
include(CheckCXXSourceCompiles)

get_target_property(_RR_SDK_INCLUDES rocprofiler-sdk::rocprofiler-sdk-headers
                    INTERFACE_INCLUDE_DIRECTORIES)
set(CMAKE_REQUIRED_INCLUDES ${_RR_SDK_INCLUDES})
check_include_file_cxx("rocprofiler-sdk/experimental/range_replay.h"
                       ROCPROFILER_BENCHMARK_HAS_RANGE_REPLAY)
unset(CMAKE_REQUIRED_INCLUDES)

if(NOT ROCPROFILER_BENCHMARK_HAS_RANGE_REPLAY)
    message(
        STATUS "range-replay-perf: this rocprofiler-sdk has no range replay, not building"
        )
    return()
endif()

if(NOT CMAKE_HIP_COMPILER)
    find_program(
        amdclangpp_EXECUTABLE
        NAMES amdclang++
        HINTS ${ROCM_PATH} ENV ROCM_PATH /opt/rocm
        PATHS ${ROCM_PATH} ENV ROCM_PATH /opt/rocm
        PATH_SUFFIXES bin llvm/bin NO_CACHE)
    mark_as_advanced(amdclangpp_EXECUTABLE)

    if(amdclangpp_EXECUTABLE)
        set(CMAKE_HIP_COMPILER "${amdclangpp_EXECUTABLE}")
    endif()
endif()

project(rocprofiler-sdk-benchmark-bin-range-replay-perf LANGUAGES CXX HIP)

foreach(_TYPE DEBUG MINSIZEREL RELEASE RELWITHDEBINFO)
    if("${CMAKE_HIP_FLAGS_${_TYPE}}" STREQUAL "")
        set(CMAKE_HIP_FLAGS_${_TYPE} "${CMAKE_CXX_FLAGS_${_TYPE}}")
    endif()
endforeach()

find_package(Threads REQUIRED)

# Detect optional rocprofiler-sdk-roctx and whether roctx.h provides the replay-aware
# function-based range replay API (roctxRangePushAReplayable + roctxTrackHostMemory).
# Compilation succeeds against both current and updated roctx.h.
find_package(rocprofiler-sdk-roctx QUIET)
set(ROCPROFILER_BENCHMARK_HAS_ROCTX 0)
set(ROCPROFILER_BENCHMARK_HAS_ROCTX_RANGE_REPLAY 0)

if(rocprofiler-sdk-roctx_FOUND AND TARGET rocprofiler-sdk-roctx::rocprofiler-sdk-roctx)
    set(ROCPROFILER_BENCHMARK_HAS_ROCTX 1)
    set(_RR_ROCTX_INCLUDES "")
    foreach(_TGT rocprofiler-sdk-roctx::rocprofiler-sdk-roctx-headers
                 rocprofiler-sdk-roctx::rocprofiler-sdk-roctx)
        if(TARGET ${_TGT})
            get_target_property(_INC ${_TGT} INTERFACE_INCLUDE_DIRECTORIES)
            if(_INC)
                list(APPEND _RR_ROCTX_INCLUDES ${_INC})
            endif()
        endif()
    endforeach()

    set(CMAKE_REQUIRED_INCLUDES ${_RR_ROCTX_INCLUDES})
    set(_RR_SAVED_TRY_COMPILE_TYPE "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    check_cxx_source_compiles(
        "
        #include <rocprofiler-sdk-roctx/roctx.h>
        void check_roctx_range_replay()
        {
            int x = 0;
            roctxTrackHostMemory(&x, sizeof(x));
            (void) roctxRangePushA(\"check\");
            (void) roctxRangePop();
        }
        "
        _RR_HAS_ROCTX_RANGE_REPLAY)
    if(_RR_SAVED_TRY_COMPILE_TYPE)
        set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_RR_SAVED_TRY_COMPILE_TYPE}")
    else()
        unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
    endif()
    unset(CMAKE_REQUIRED_INCLUDES)

    if(_RR_HAS_ROCTX_RANGE_REPLAY)
        set(ROCPROFILER_BENCHMARK_HAS_ROCTX_RANGE_REPLAY 1)
    endif()
endif()

# The tool that asks for the passes. Loaded through ROCP_TOOL_LIBRARIES by the benchmark
# spec.
add_library(range-replay-perf-client SHARED)
target_sources(range-replay-perf-client PRIVATE client.cpp client.hpp)
target_include_directories(range-replay-perf-client PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(range-replay-perf-client PRIVATE rocprofiler-sdk::rocprofiler-sdk)

# The application links rocprofiler-sdk-roctx directly for the primary function-based
# frontend when available, and resolves the macro comparison entry points with dlsym while
# linking only SDK headers (see main.cpp for why it does not link librocprofiler-sdk).
set_source_files_properties(main.cpp PROPERTIES LANGUAGE HIP)
set_source_files_properties(roctx_plain_helper.cpp PROPERTIES COMPILE_DEFINITIONS
                                                              ROCTX_DISABLE_RANGE_REPLAY)

add_executable(range-replay-perf)
target_sources(range-replay-perf PRIVATE main.cpp roctx_plain_helper.cpp
                                         roctx_plain_helper.hpp client.hpp)
target_include_directories(range-replay-perf PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(
    range-replay-perf
    PRIVATE
        ROCPROFILER_BENCHMARK_HAS_ROCTX=${ROCPROFILER_BENCHMARK_HAS_ROCTX}
        ROCPROFILER_BENCHMARK_HAS_ROCTX_RANGE_REPLAY=${ROCPROFILER_BENCHMARK_HAS_ROCTX_RANGE_REPLAY}
    )
target_link_libraries(range-replay-perf PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
                                                Threads::Threads ${CMAKE_DL_LIBS})
if(ROCPROFILER_BENCHMARK_HAS_ROCTX)
    target_link_libraries(range-replay-perf
                          PRIVATE rocprofiler-sdk-roctx::rocprofiler-sdk-roctx)
endif()
add_dependencies(range-replay-perf range-replay-perf-client)

install(
    TARGETS range-replay-perf range-replay-perf-client
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT benchmark)
