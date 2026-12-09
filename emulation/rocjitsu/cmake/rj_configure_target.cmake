# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Configure common properties on any rocjitsu target (library, executable, test).
#
# Sets include directories, compile flags, schema dependencies, and optionally
# device kernel definitions. Call after add_executable/add_library and
# target_link_libraries.
#
# Usage: rj_configure_target(<target> [OPTIONS...])
#   Options:
#     PRIVATE_INCLUDES  - add rocjitsu include/src dirs as PRIVATE (default)
#     GENERATED         - add the generated FlatBuffers header dir
#     DEVICE_KERNELS    - add HAS_DEVICE_KERNELS definition and dependency if available
#     SCHEMAS           - add dependency on flatbuffers_schemas target
#     WARNINGS          - add warning flags (-Wall/-Wextra/-Werror on GCC/Clang, /W4/WX on MSVC)
#     HIDDEN            - add -fvisibility=hidden (GCC/Clang only; MSVC hides by default)
#     CONFIG_DIRS       - add a cache-independent CONFIG_DIR runtime path
#
# Shorthand presets:
#     LIB     = PRIVATE_INCLUDES GENERATED WARNINGS HIDDEN SCHEMAS
#     TEST    = PRIVATE_INCLUDES GENERATED WARNINGS SCHEMAS CONFIG_DIRS DEVICE_KERNELS
#     TOOL    = PRIVATE_INCLUDES GENERATED WARNINGS SCHEMAS
include(rj_add_test_path)

function(rj_configure_target target)
    set(options
        PRIVATE_INCLUDES
        GENERATED
        DEVICE_KERNELS
        SCHEMAS
        WARNINGS
        HIDDEN
        CONFIG_DIRS
        LIB
        TEST
        TOOL
    )
    cmake_parse_arguments(ARG "${options}" "" "" ${ARGN})

    # Expand presets.
    if(ARG_LIB)
        set(ARG_PRIVATE_INCLUDES TRUE)
        set(ARG_GENERATED TRUE)
        set(ARG_WARNINGS TRUE)
        set(ARG_HIDDEN TRUE)
        set(ARG_SCHEMAS TRUE)
    endif()
    if(ARG_TEST)
        set(ARG_PRIVATE_INCLUDES TRUE)
        set(ARG_GENERATED TRUE)
        set(ARG_WARNINGS TRUE)
        set(ARG_SCHEMAS TRUE)
        set(ARG_CONFIG_DIRS TRUE)
        set(ARG_DEVICE_KERNELS TRUE)
    endif()
    if(ARG_TOOL)
        set(ARG_PRIVATE_INCLUDES TRUE)
        set(ARG_GENERATED TRUE)
        set(ARG_WARNINGS TRUE)
        set(ARG_SCHEMAS TRUE)
    endif()

    # Include directories.
    if(ARG_PRIVATE_INCLUDES)
        target_include_directories(
            ${target}
            PRIVATE
                ${PROJECT_SOURCE_DIR}/lib/rocjitsu/include
                ${PROJECT_SOURCE_DIR}/lib/rocjitsu/src
        )
        target_link_libraries(
            ${target}
            PRIVATE rocm_runtime::runtime_headers rocjitsu_host_arrays
        )
    endif()
    if(ARG_GENERATED)
        target_include_directories(${target} PRIVATE ${GENERATED_DIR})
    endif()

    # Compile flags.
    if(ARG_WARNINGS)
        if(MSVC)
            target_compile_options(${target} PRIVATE /W4 /WX)
        elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
            target_compile_options(
                ${target}
                PRIVATE -Wall -Wextra -Wpedantic -Werror
            )
            if(
                CMAKE_CXX_COMPILER_ID MATCHES "GNU"
                AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15
            )
                target_compile_options(
                    ${target}
                    PRIVATE -Wno-error=maybe-uninitialized
                )
            endif()
            # ppc64le only: GCC 14/15 array-bounds analysis trips a false
            # positive in libstdc++ std::uninitialized_* inlining of rocjitsu's
            # SIMD/vector code (util::native<T>), which x86_64 does not hit.
            # Demote from error on ppc64 targets only; the warning stays
            # visible. maybe-uninitialized is left at GCC >= 15: the top-level
            # CMake already disables it on ppc64 for GCC >= 14, and it should
            # stay a hard error on x86_64.
            if(
                CMAKE_CXX_COMPILER_ID MATCHES "GNU"
                AND CMAKE_SYSTEM_PROCESSOR MATCHES "ppc64"
                AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 14
            )
                target_compile_options(
                    ${target}
                    PRIVATE -Wno-error=array-bounds
                )
            endif()
        endif()
    endif()
    if(ARG_HIDDEN)
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
            target_compile_options(${target} PRIVATE -fvisibility=hidden)
        endif()
        # MSVC hides all symbols by default; no flag needed.
    endif()

    # Configuration fixture path.
    if(ARG_CONFIG_DIRS)
        rj_add_test_path(${target} CONFIG_DIR "${PROJECT_SOURCE_DIR}/configs")
    endif()

    # Schema dependency.
    if(ARG_SCHEMAS)
        add_dependencies(${target} flatbuffers_schemas)
    endif()

    # Device kernel support.
    if(ARG_DEVICE_KERNELS AND HAS_DEVICE_KERNELS)
        target_compile_definitions(${target} PRIVATE HAS_DEVICE_KERNELS=1)
        rj_add_test_path(${target} KERNEL_DIR "${KERNEL_OUTPUT_DIR}")
        add_dependencies(${target} device_kernels)
    endif()
endfunction()
