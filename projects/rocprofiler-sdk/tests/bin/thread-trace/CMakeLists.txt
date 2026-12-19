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

project(rocprofiler-sdk-tests-bin-thread-trace LANGUAGES CXX HIP)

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

set_source_files_properties(
    kernel_branch.cpp kernel_lds.cpp
    PROPERTIES LANGUAGE HIP COMPILE_FLAGS "${CMAKE_HIP_FLAGS_RELWITHDEBINFO}")
set_source_files_properties(main.cpp PROPERTIES LANGUAGE HIP)

add_executable(thread-trace-test-app)
target_sources(thread-trace-test-app PRIVATE main.cpp kernel_branch.cpp kernel_lds.cpp)

find_package(rocprofiler-sdk-roctx REQUIRED)
target_link_libraries(
    thread-trace-test-app PRIVATE rocprofiler-sdk-roctx::rocprofiler-sdk-roctx
                                  rocprofiler-sdk::tests-build-flags)

if(NOT ROCPROFILER_HAS_ATT_MARKERS)
    return()
endif()

# The pass must match the LLVM that compiles the kernels.
file(REAL_PATH "${CMAKE_HIP_COMPILER}" compiler)
get_filename_component(compiler_bin "${compiler}" DIRECTORY)
find_library(
    ATT_TEST_MARKER_PLUGIN sqtt-marker
    HINTS "${compiler_bin}/../lib"
    NO_DEFAULT_PATH NO_CACHE)
find_path(
    ATT_TEST_MARKER_PLUGIN_INCLUDE amd_sqtt_marker/sqtt_marker.h
    HINTS "${compiler_bin}/../include"
    NO_DEFAULT_PATH NO_CACHE)
if(NOT ATT_TEST_MARKER_PLUGIN OR NOT ATT_TEST_MARKER_PLUGIN_INCLUDE)
    message(
        STATUS
            "Skipping the SQTT marker test workload (marker compiler pass or headers unavailable)"
        )
    return()
endif()

set(marker_options -O2 "-fpass-plugin=${ATT_TEST_MARKER_PLUGIN}" -Xclang=-mllvm
                   -Xclang=-sqtt-marker-scope-cu=-1)
# A pass from a different LLVM build can exist on disk but fail to load. Compile and link
# the small marker kernel with the selected HIP compiler, including on build hosts.
try_compile(
    marker_compiler_supported "${CMAKE_CURRENT_BINARY_DIR}/compiler-check"
    "${CMAKE_CURRENT_SOURCE_DIR}/markers.hip"
    CMAKE_FLAGS "-DINCLUDE_DIRECTORIES:STRING=${ATT_TEST_MARKER_PLUGIN_INCLUDE}"
                "-DCMAKE_HIP_STANDARD=17"
    COMPILE_DEFINITIONS -DAMD_SQTT_MARKER_ENABLE=1 ${marker_options})
if(NOT marker_compiler_supported)
    message(
        STATUS
            "Skipping the SQTT marker test workload (HIP compiler cannot build with the marker pass)"
        )
    return()
endif()

add_executable(thread-trace-marker-test-app markers.hip)
target_include_directories(thread-trace-marker-test-app PRIVATE "${ATT_TEST_MARKER_PLUGIN_INCLUDE}")
target_compile_definitions(thread-trace-marker-test-app PRIVATE AMD_SQTT_MARKER_ENABLE=1)
target_compile_options(thread-trace-marker-test-app PRIVATE ${marker_options})
set_source_files_properties(markers.hip PROPERTIES OBJECT_DEPENDS "${ATT_TEST_MARKER_PLUGIN}")
