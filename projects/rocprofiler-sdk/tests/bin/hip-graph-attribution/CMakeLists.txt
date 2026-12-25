#
#
#
cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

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

project(rocprofiler-sdk-tests-bin-hip-graph-attribution LANGUAGES CXX HIP)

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

set_source_files_properties(hip-graph-attribution_test.cpp PROPERTIES LANGUAGE HIP)
add_executable(hip-graph-attribution)
target_sources(hip-graph-attribution PRIVATE hip-graph-attribution_test.cpp)
target_compile_options(hip-graph-attribution PRIVATE -Wpedantic)

find_package(Threads REQUIRED)
target_link_libraries(hip-graph-attribution PRIVATE Threads::Threads
                                                    rocprofiler-sdk::tests-build-flags)

# find_package(rocprofiler-sdk-roctx REQUIRED) target_link_libraries(hip-graph-attribution
# PRIVATE rocprofiler-sdk-roctx::rocprofiler-sdk-roctx)

add_executable(hip-graph-completion-lifecycle completion-lifecycle.hip)
set_target_properties(hip-graph-completion-lifecycle PROPERTIES ENABLE_EXPORTS ON)
target_link_libraries(
    hip-graph-completion-lifecycle PRIVATE rocprofiler-sdk::rocprofiler-sdk-shared-library
                                           Threads::Threads)
foreach(mode callback teardown)
    add_test(NAME hip-graph-completion-${mode} COMMAND hip-graph-completion-lifecycle
                                                       ${mode})
endforeach()
