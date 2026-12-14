#
#
#
cmake_minimum_required(VERSION 3.21.0 FATAL_ERROR)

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

project(rocprofiler-sdk-tests-bin-kernel-replay LANGUAGES CXX HIP)

foreach(_TYPE DEBUG MINSIZEREL RELEASE RELWITHDEBINFO)
    if("${CMAKE_HIP_FLAGS_${_TYPE}}" STREQUAL "")
        set(CMAKE_HIP_FLAGS_${_TYPE} "${CMAKE_CXX_FLAGS_${_TYPE}}")
    endif()
endforeach()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

set_source_files_properties(kernel_replay.cpp PROPERTIES LANGUAGE HIP)
add_executable(kernel-replay)
target_sources(kernel-replay PRIVATE kernel_replay.cpp)
target_link_libraries(kernel-replay PRIVATE rocprofiler-sdk::tests-build-flags)

find_package(Threads REQUIRED)
target_link_libraries(kernel-replay PRIVATE Threads::Threads)

set_source_files_properties(kernel_replay_regions.cpp PROPERTIES LANGUAGE HIP)
add_executable(kernel-replay-regions)
target_sources(kernel-replay-regions PRIVATE kernel_replay_regions.cpp)

find_package(rocprofiler-sdk-roctx REQUIRED)
target_link_libraries(
    kernel-replay-regions PRIVATE rocprofiler-sdk::tests-build-flags
                                  rocprofiler-sdk-roctx::rocprofiler-sdk-roctx)

# The application of the kernel replay worked example in the documentation. Its source is
# the sample samples/kernel_replay/stream.cpp. It is built here as well, under another
# target name, so that the rocprofv3 kernel replay tests can run it.
get_filename_component(
    KERNEL_REPLAY_STREAM_SOURCE
    "${CMAKE_CURRENT_LIST_DIR}/../../../samples/kernel_replay/stream.cpp" ABSOLUTE)
if(EXISTS "${KERNEL_REPLAY_STREAM_SOURCE}")
    set_source_files_properties("${KERNEL_REPLAY_STREAM_SOURCE}" PROPERTIES LANGUAGE HIP)
    add_executable(kernel-replay-stream-app)
    target_sources(kernel-replay-stream-app PRIVATE "${KERNEL_REPLAY_STREAM_SOURCE}")
    target_link_libraries(kernel-replay-stream-app
                          PRIVATE rocprofiler-sdk::tests-build-flags)
endif()
