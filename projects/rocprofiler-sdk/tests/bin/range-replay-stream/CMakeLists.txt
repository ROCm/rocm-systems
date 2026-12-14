#
# range-replay-stream: a HIP application in the style of the BabelStream benchmark, whose
# time-step loop is marked as one replay range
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

project(rocprofiler-sdk-tests-bin-range-replay-stream LANGUAGES CXX HIP)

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

find_package(rocprofiler-sdk REQUIRED COMPONENTS headers)

# The application uses the declarations in range_replay.h and looks the functions up with
# dlsym, so it links the SDK's headers and not the SDK. The other range replay
# applications in this repository (samples/range_replay, tests/range-replay-host) do the
# same.
set_source_files_properties(range_replay_stream.cpp PROPERTIES LANGUAGE HIP)
add_executable(range-replay-stream)
target_sources(range-replay-stream PRIVATE range_replay_stream.cpp)
target_link_libraries(
    range-replay-stream PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
                                rocprofiler-sdk::tests-build-flags ${CMAKE_DL_LIBS})
