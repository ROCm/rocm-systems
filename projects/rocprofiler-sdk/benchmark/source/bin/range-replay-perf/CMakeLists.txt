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

# The tool that asks for the passes. Loaded through ROCP_TOOL_LIBRARIES by the benchmark
# spec.
add_library(range-replay-perf-client SHARED)
target_sources(range-replay-perf-client PRIVATE client.cpp client.hpp)
target_include_directories(range-replay-perf-client PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(range-replay-perf-client PRIVATE rocprofiler-sdk::rocprofiler-sdk)

# The application resolves the range entry points with dlsym and links only the headers;
# see the comment at the top of main.cpp for why it does not link the SDK.
set_source_files_properties(main.cpp PROPERTIES LANGUAGE HIP)
add_executable(range-replay-perf)
target_sources(range-replay-perf PRIVATE main.cpp client.hpp)
target_include_directories(range-replay-perf PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(range-replay-perf PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
                                                Threads::Threads ${CMAKE_DL_LIBS})
add_dependencies(range-replay-perf range-replay-perf-client)

install(
    TARGETS range-replay-perf range-replay-perf-client
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT benchmark)
