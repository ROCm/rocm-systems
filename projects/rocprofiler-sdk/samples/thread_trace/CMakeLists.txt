#
#
#
cmake_minimum_required(VERSION 3.24 FATAL_ERROR)

project(rocprofiler-sdk-samples-thread-trace LANGUAGES CXX)
find_package(rocprofiler-sdk REQUIRED)
if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
endif()
add_subdirectory(marker)

# The capture library and offline decoder can also build on a host without a HIP compiler.
if(PROJECT_IS_TOP_LEVEL)
    include(CheckLanguage)
    check_language(HIP)
    find_package(rocprofiler-sdk-roctx QUIET CONFIG)
    if(NOT CMAKE_HIP_COMPILER OR NOT rocprofiler-sdk-roctx_FOUND)
        message(STATUS "Skipping thread-trace-sample (requires a HIP compiler and ROCTx)")
        return()
    endif()
    add_subdirectory(../common common)
else()
    find_package(rocprofiler-sdk-roctx REQUIRED)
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

enable_language(HIP)

find_package(
    amd_comgr
    REQUIRED
    CONFIG
    HINTS
    ${rocm_version_DIR}
    ${ROCM_PATH}
    PATHS
    ${rocm_version_DIR}
    ${ROCM_PATH})

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

foreach(_TYPE DEBUG MINSIZEREL RELEASE RELWITHDEBINFO)
    if("${CMAKE_HIP_FLAGS_${_TYPE}}" STREQUAL "")
        set(CMAKE_HIP_FLAGS_${_TYPE} "${CMAKE_CXX_FLAGS_${_TYPE}}")
    endif()
endforeach()

set_source_files_properties(
    main.cpp PROPERTIES LANGUAGE HIP COMPILE_FLAGS "${CMAKE_HIP_FLAGS_RELWITHDEBINFO}")

add_executable(thread-trace-sample)
target_sources(thread-trace-sample PRIVATE main.cpp agent.cpp)

target_link_libraries(
    thread-trace-sample
    PUBLIC rocprofiler-sdk::samples-build-flags
    PRIVATE rocprofiler-sdk::rocprofiler-sdk rocprofiler-sdk::samples-common-library
            rocprofiler-sdk-roctx::rocprofiler-sdk-roctx amd_comgr)

add_test(NAME thread-trace-sample COMMAND $<TARGET_FILE:thread-trace-sample>)

rocprofiler_sdk_find_trace_decoder()

set(IS_DISABLED ON)
if(attdecoder_FOUND)
    set(IS_DISABLED OFF)
endif()

rocprofiler_samples_get_preload_env(PRELOAD_ENV)
list(APPEND PRELOAD_ENV "ROCPROFILER_TRACE_DECODER_LIB_PATH=${attdecoder_LIB_DIR}")

set_tests_properties(
    thread-trace-sample
    PROPERTIES TIMEOUT
               60
               ENVIRONMENT
               "${PRELOAD_ENV}"
               LABELS
               "samples;thread-trace"
               RUN_SERIAL
               ON
               DISABLED
               ${IS_DISABLED})
