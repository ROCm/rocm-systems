# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# Standalone host-only CMakeLists.txt for HIP copy-tracing unit tests. Both tests link the real
# projects/clr/hipamd/src/trace/hip_copy_trace.cpp against stub TraceLogging and
# HipToolsDispatchTable headers (unit/stubs):
#   test_roccopytrace    - the real rocclr/device/rocm/roccopytrace.hpp tracker bookkeeping
#   test_copy_trace_tool - unit/test_copy_trace_*.cpp: the copy tool, and the public header's
#                          layout as seen by a strict C99 build

cmake_minimum_required(VERSION 3.16)
project(hip_copy_tracing_unit_tests LANGUAGES C CXX)

set(ROCM_SYSTEMS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")
set(CLR_ROOT "${ROCM_SYSTEMS_ROOT}/projects/clr")
set(HIPAMD_INCLUDE_DIR "${CLR_ROOT}/hipamd/include")

enable_testing()

# Stubs precede hipamd/include so <hip/amd_detail/hip_api_trace.hpp> and
# <tracelogging/TraceLoggingProvider.h> resolve locally, while hip_tools_copy.h, hip_trace.hpp
# and <rocm/trace/trace.h> resolve to the real headers.
function(add_copy_trace_test target test_name)
    add_executable(
        ${target}
        ${ARGN}
        "${CLR_ROOT}/hipamd/src/trace/hip_copy_trace.cpp"
    )
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_include_directories(
        ${target}
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/unit"
            "${CMAKE_CURRENT_SOURCE_DIR}/unit/stubs"
            "${CLR_ROOT}"
            "${HIPAMD_INCLUDE_DIR}"
            "${ROCM_SYSTEMS_ROOT}/shared/rocm-trace/include"
    )
    target_compile_options(${target} PRIVATE -Wall -Wextra -Werror)
    target_link_libraries(${target} PRIVATE pthread dl)
    add_test(NAME ${test_name} COMMAND ${target})
endfunction()

add_copy_trace_test(test_roccopytrace roccopytrace_unit unit/test_roccopytrace.cpp)

add_library(hip_tools_copy_c_abi OBJECT unit/test_hip_tools_copy_c.c)
set_target_properties(
    hip_tools_copy_c_abi
    PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
)
target_include_directories(
    hip_tools_copy_c_abi
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/unit" "${HIPAMD_INCLUDE_DIR}"
)
target_compile_options(
    hip_tools_copy_c_abi
    PRIVATE -Wall -Wextra -Wpedantic -Werror
)

file(GLOB COPY_TRACE_TOOL_TESTS CONFIGURE_DEPENDS unit/test_copy_trace_*.cpp)
if(COPY_TRACE_TOOL_TESTS)
    add_copy_trace_test(
        test_copy_trace_tool
        copy_trace_tool_unit
        ${COPY_TRACE_TOOL_TESTS}
        $<TARGET_OBJECTS:hip_tools_copy_c_abi>
    )
endif()
