# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

include(rj_configure_target)

# Host capabilities are independent of consumers and their compiled backends.
add_library(rj_cpu_headers INTERFACE)
target_include_directories(
    rj_cpu_headers
    INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include
)
add_library(rj_cpu STATIC src/cpu.cpp src/cpu_decode.cpp)
target_link_libraries(rj_cpu PUBLIC rj_cpu_headers)
rj_configure_target(rj_cpu WARNINGS)

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" rj_cpu_processor)
if(
    CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$"
    AND rj_cpu_processor MATCHES "^(x86_64|amd64|x64|x86-64)$"
    AND CMAKE_SIZEOF_VOID_P EQUAL 8
)
    target_compile_options(rj_cpu PRIVATE -march=x86-64)
    target_compile_definitions(rj_cpu PRIVATE RJ_CPU_X86_64_QUERY=1)
endif()

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
