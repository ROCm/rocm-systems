# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

# Standalone project: builds rocjpeg_coverage_extended against an instrumented librocjpeg and registers one ctest per section.
# It includes headers from src/, so it is not part of the installed test suite. Normally built by
# .claude/skills/code-coverage/scripts/01_build.sh:
#   cmake -S test/coverage_extended -B <build> -DROCM_PATH=<rocm> -DROCJPEG_LIB_DIR=<prefix>/lib [options below]
cmake_minimum_required(VERSION 3.16)
set(ROCM_PATH "/opt/rocm" CACHE PATH "ROCm installation (compiler, HIP, libva)")
if(NOT CMAKE_CXX_COMPILER)
    find_program(
        CMAKE_CXX_COMPILER
        NAMES amdclang++ clang++
        PATHS ${ROCM_PATH}/lib/llvm/bin ${ROCM_PATH}/llvm/bin
        NO_DEFAULT_PATH
        REQUIRED
    )
endif()
project(rocjpeg_coverage_extended CXX)

set(ROCJPEG_LIB_DIR "" CACHE PATH "directory holding the librocjpeg under test")
option(
    COVERAGE
    "instrument the test as well (needed for header functions compiled into it)"
    ON
)
set(IMAGE_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/../../data/images"
    CACHE STRING
    "directories with .jpg files (; separated)"
)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
get_filename_component(PROJ ${CMAKE_CURRENT_SOURCE_DIR}/../.. ABSOLUTE)
find_library(
    LIB_UNDER_TEST
    rocjpeg
    PATHS ${ROCJPEG_LIB_DIR}
    NO_DEFAULT_PATH
    REQUIRED
)
find_library(HIP_LIB amdhip64 PATHS ${ROCM_PATH}/lib NO_DEFAULT_PATH REQUIRED)

add_executable(
    ${PROJECT_NAME}
    coverage_extended.cpp
    section_batch_groups.cpp
    section_commons.cpp
    section_decoder.cpp
    section_kernel_wrappers.cpp
    section_loader.cpp
    section_memory_pool.cpp
    section_parser.cpp
    section_vaapi_decoder.cpp
)
target_link_libraries(
    ${PROJECT_NAME}
    PRIVATE ${LIB_UNDER_TEST} ${HIP_LIB} ${CMAKE_DL_LIBS}
)
target_include_directories(${PROJECT_NAME} PRIVATE ${PROJ}/api ${PROJ}/src)
target_include_directories(
    ${PROJECT_NAME}
    SYSTEM
    PRIVATE ${ROCM_PATH}/lib/rocm_sysdeps/include
)
target_include_directories(${PROJECT_NAME} SYSTEM PRIVATE ${ROCM_PATH}/include)
target_compile_definitions(
    ${PROJECT_NAME}
    PRIVATE __HIP_PLATFORM_AMD__=1 USE_PROF_API=1
)
# internals.h opens private members, so accesses the library never makes itself are expected
target_compile_options(${PROJECT_NAME} PRIVATE -O0 -g -Wno-unused-result)
if(COVERAGE)
    target_compile_options(
        ${PROJECT_NAME}
        PRIVATE -fprofile-instr-generate -fcoverage-mapping
    )
    target_link_options(${PROJECT_NAME} PRIVATE -fprofile-instr-generate)
endif()
set_target_properties(
    ${PROJECT_NAME}
    PROPERTIES
        BUILD_RPATH
            "${ROCJPEG_LIB_DIR};${ROCM_PATH}/lib;${ROCM_PATH}/lib/rocm_sysdeps/lib"
)

enable_testing()
set(IMAGE_ARGS)
foreach(dir ${IMAGE_DIRS})
    list(APPEND IMAGE_ARGS --images ${dir})
endforeach()
foreach(
    section
    commons
    kernel_wrappers
    memory_pool
    vaapi_decoder
    loader
    parser
    decoder
    batch_groups
)
    add_test(
        NAME coverage_extended-${section}
        COMMAND ${PROJECT_NAME} ${IMAGE_ARGS} ${section}
    )
endforeach()
