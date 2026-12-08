# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Explicitly test each supported implementation, not only the production choice.
include(GoogleTest)
add_executable(rj_array_stride_test stride_test.cpp)
target_link_libraries(rj_array_stride_test PRIVATE rj_array GTest::gtest_main)
target_compile_definitions(
    rj_array_stride_test
    PRIVATE
        "$<FILTER:$<TARGET_PROPERTY:rj_array,COMPILE_DEFINITIONS>,INCLUDE,^RJ_ARRAY_HAVE_>"
)
rj_configure_target(rj_array_stride_test WARNINGS)
rj_add_gtest_tests(rj_array_stride_test TEST_PREFIX "rj_array.")
if(RJ_INSTALL_TESTS)
    file(
        APPEND "${RJ_INSTALL_CTEST_FILE}"
        "include(\"rj_array_stride_test.cmake\")\n"
    )
endif()
if(
    CMAKE_SYSTEM_NAME STREQUAL Linux
    AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
)
    # --wrap observes unresolved calls. Keep a test-only copy of the dispatcher
    # opaque to LTO on both sides of that boundary.
    add_library(rj_array_test_dispatch OBJECT ../src/stride.cpp)
    target_link_libraries(rj_array_test_dispatch PRIVATE rj_array)
    target_compile_definitions(
        rj_array_test_dispatch
        PRIVATE "$<TARGET_PROPERTY:rj_array,COMPILE_DEFINITIONS>"
    )
    target_compile_options(
        rj_array_test_dispatch
        PRIVATE "$<TARGET_PROPERTY:rj_array,COMPILE_OPTIONS>" -fno-lto
    )
    target_link_libraries(rj_array_stride_test PRIVATE rj_array_test_dispatch)
    target_compile_definitions(
        rj_array_stride_test
        PRIVATE RJ_ARRAY_TEST_WRAP=1
    )
    target_link_options(
        rj_array_stride_test
        PRIVATE -Wl,--wrap=rj_array_stride_baseline
    )
    foreach(tier IN ITEMS v3 v4)
        if(RJ_ARRAY_COMPILER_${tier})
            target_link_options(
                rj_array_stride_test
                PRIVATE -Wl,--wrap=rj_array_stride_x86_64_${tier}
            )
        endif()
    endforeach()
endif()
include(rj_public_header_checks)
rj_public_header_checks(rj_array_header rj_array/rj_array.h rj_array)

if(UNIX AND CMAKE_NM)
    add_test(
        NAME rj_array.isa_symbols
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM} -DARCHIVE=$<TARGET_FILE:rj_array>
            -DNAMESPACE=rocjitsu::array -DPREFIX=rj_array -P
            ${PROJECT_SOURCE_DIR}/cmake/rj_check_isa_symbols.cmake
    )
endif()

add_executable(rj_array_benchmark benchmark.cpp)
target_link_libraries(rj_array_benchmark PRIVATE rj_array)
rj_configure_target(rj_array_benchmark WARNINGS)
rj_add_test(NAME rj_array.benchmark COMMAND rj_array_benchmark --min-ms 0
    INSTALL_COMMAND bin/rj_array_benchmark --min-ms 0
)
if(RJ_INSTALL_TESTS)
    rj_install_test_target(rj_array_benchmark)
endif()
