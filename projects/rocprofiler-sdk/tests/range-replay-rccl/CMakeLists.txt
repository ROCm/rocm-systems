#
# Host range replay with RCCL collectives integration test.
#
# Built only when RCCL is available (gated by if(rccl_FOUND) in tests/CMakeLists.txt).
# Exercises both the primary function-based ROCTx API (roctxRangePushA / roctxRangePop /
# roctxTrackHostMemory) and the macro/sigsetjmp side option around multi-GPU grouped
# ncclAllReduce collectives with ROCPROFILER_RANGE_REPLAY_VERIFY=1.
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

project(rocprofiler-sdk-tests-range-replay-rccl LANGUAGES CXX HIP)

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

find_package(rocprofiler-sdk REQUIRED COMPONENTS headers shared-library)
find_package(rocprofiler-sdk-roctx REQUIRED)
find_package(rccl REQUIRED CONFIG)
find_package(Threads REQUIRED)

add_library(range-replay-rccl-client SHARED)
target_sources(range-replay-rccl-client PRIVATE client.cpp range.hpp)
target_include_directories(range-replay-rccl-client PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(range-replay-rccl-client PRIVATE rocprofiler-sdk::rocprofiler-sdk
                                                       rocprofiler-sdk::tests-build-flags)

set_source_files_properties(main.cpp PROPERTIES LANGUAGE HIP)
add_executable(range-replay-rccl-testapp)
target_sources(range-replay-rccl-testapp PRIVATE main.cpp range.hpp)
target_include_directories(range-replay-rccl-testapp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
    range-replay-rccl-testapp
    PRIVATE rocprofiler-sdk::rocprofiler-sdk-headers
            rocprofiler-sdk-roctx::rocprofiler-sdk-roctx roc::rccl
            rocprofiler-sdk::tests-build-flags Threads::Threads ${CMAKE_DL_LIBS})
add_dependencies(range-replay-rccl-testapp range-replay-rccl-client)

if(ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE)
    set(PRELOAD_ENV
        "${ROCPROFILER_MEMCHECK_PRELOAD_ENV_VALUE}:$<TARGET_FILE:range-replay-rccl-client>"
        )
else()
    set(PRELOAD_ENV "$<TARGET_FILE:range-replay-rccl-client>")
endif()

rocprofiler_add_integration_execute_test(
    test-range-replay-rccl-roctx
    COMMAND $<TARGET_FILE:range-replay-rccl-testapp>
    DEPENDS range-replay-rccl-client
    TIMEOUT 180
    LABELS "integration-tests;range-replay;rccl"
    PRELOAD "${PRELOAD_ENV}"
    ENVIRONMENT "ROCPROFILER_RANGE_REPLAY_VERIFY=1" "RR_RCCL_PASSES=4"
                "NCCL_CUMEM_ENABLE=0"
    PASS_REGULAR_EXPRESSION "\\[rr-rccl\\] PASS"
    FAIL_REGULAR_EXPRESSION
        "\\[rr-rccl\\] FAIL|\\[app\\] FAIL|${ROCPROFILER_DEFAULT_FAIL_REGEX}")
