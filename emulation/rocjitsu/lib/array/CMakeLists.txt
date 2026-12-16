# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Separate target-specific kernels from the baseline C dispatcher.
include(rj_configure_target)
add_library(
    rj_array
    STATIC
    src/stride.cpp
    src/stride_baseline.cpp
    src/transport.cpp
    src/transport_baseline.cpp
    src/count.cpp
    src/count_baseline.cpp
    src/liveness.cpp
    src/liveness_baseline.cpp
    src/search.cpp
    src/search_baseline.cpp
    src/scan.cpp
    src/scan_baseline.cpp
    src/writeback.cpp
    src/writeback_baseline.cpp
    src/lane_address.cpp
    src/lane_address_baseline.cpp
)
target_include_directories(rj_array PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rj_array PUBLIC rj_cpu)
rj_configure_target(rj_array WARNINGS)

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" rj_array_processor)
if(
    CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$"
    AND rj_array_processor MATCHES "^(x86_64|amd64|x64|x86-64)$"
    AND CMAKE_SIZEOF_VOID_P EQUAL 8
)
    target_compile_options(rj_array PRIVATE -march=x86-64)
    include(CheckCXXCompilerFlag)
    foreach(tier IN ITEMS v3 v4)
        check_cxx_compiler_flag(
            "-march=x86-64-${tier}"
            RJ_ARRAY_COMPILER_${tier}
        )
        if(RJ_ARRAY_COMPILER_${tier})
            string(TOUPPER "${tier}" tier_upper)
            set(sources
                src/stride_x86_64_${tier}.cpp
                src/transport_x86_64_${tier}.cpp
                src/scan_x86_64_${tier}.cpp
                src/search_x86_64_${tier}.cpp
                src/liveness_x86_64_${tier}.cpp
                src/writeback_x86_64_${tier}.cpp
                src/lane_address_x86_64_${tier}.cpp
            )
            if(tier STREQUAL v3)
                list(APPEND sources src/count_x86_64_v3.cpp)
            endif()
            target_sources(rj_array PRIVATE ${sources})
            set_source_files_properties(
                ${sources}
                PROPERTIES COMPILE_OPTIONS "-march=x86-64-${tier}"
            )
            target_compile_definitions(
                rj_array
                PRIVATE RJ_ARRAY_HAVE_X86_64_${tier_upper}=1
            )
        endif()
    endforeach()
    check_cxx_compiler_flag(
        "-march=x86-64-v4 -mavx512vpopcntdq"
        RJ_ARRAY_COMPILER_ZEN4
    )
    if(RJ_ARRAY_COMPILER_ZEN4)
        target_sources(rj_array PRIVATE src/count_x86_64_zen4.cpp)
        set_source_files_properties(
            src/count_x86_64_zen4.cpp
            PROPERTIES COMPILE_OPTIONS "-march=x86-64-v4;-mavx512vpopcntdq"
        )
        target_compile_definitions(rj_array PRIVATE RJ_ARRAY_HAVE_X86_64_ZEN4=1)
    endif()
endif()
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
