# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Explicitly test each supported implementation, not only the production choice.
include(GoogleTest)
# Each suite exercises every runnable tier. Linker wrappers additionally witness
# which compiled backend the dispatcher actually called.
if(
    CMAKE_SYSTEM_NAME STREQUAL Linux
    AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
)
    # --wrap observes unresolved calls. Keep a test-only copy of the dispatcher
    # opaque to LTO on both sides of that boundary.
    add_library(
        rj_array_test_dispatch
        OBJECT
        ../src/stride.cpp
        ../src/transport.cpp
        ../src/count.cpp
        ../src/liveness.cpp
        ../src/search.cpp
        ../src/scan.cpp
        ../src/writeback.cpp
        ../src/lane_address.cpp
    )
    target_link_libraries(rj_array_test_dispatch PRIVATE rj_array)
    target_compile_definitions(
        rj_array_test_dispatch
        PRIVATE "$<TARGET_PROPERTY:rj_array,COMPILE_DEFINITIONS>"
    )
    target_compile_options(
        rj_array_test_dispatch
        PRIVATE "$<TARGET_PROPERTY:rj_array,COMPILE_OPTIONS>" -fno-lto
    )
endif()

function(rj_array_test name)
    set(target rj_array_${name}_test)
    add_executable(${target} ${name}_test.cpp)
    target_link_libraries(${target} PRIVATE rj_array GTest::gtest_main)
    if(TARGET rj_array_test_dispatch)
        target_link_libraries(${target} PRIVATE rj_array_test_dispatch)
    endif()
    target_compile_definitions(
        ${target}
        PRIVATE
            "$<FILTER:$<TARGET_PROPERTY:rj_array,COMPILE_DEFINITIONS>,INCLUDE,^RJ_ARRAY_HAVE_>"
    )
    rj_configure_target(${target} WARNINGS)
    rj_add_gtest_tests(${target} TEST_PREFIX "rj_array.")
    if(RJ_INSTALL_TESTS)
        file(APPEND "${RJ_INSTALL_CTEST_FILE}" "include(\"${target}.cmake\")\n")
    endif()
endfunction()

function(rj_array_wrap suite operation)
    if(
        CMAKE_SYSTEM_NAME STREQUAL Linux
        AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
    )
        set(target rj_array_${suite}_test)
        target_compile_definitions(${target} PRIVATE RJ_ARRAY_TEST_WRAP=1)
        foreach(tier IN LISTS ARGN)
            if(tier STREQUAL baseline)
                set(suffix baseline)
            elseif(RJ_ARRAY_COMPILER_${tier})
                string(TOLOWER "${tier}" tier_name)
                set(suffix x86_64_${tier_name})
            else()
                continue()
            endif()
            target_link_options(
                ${target}
                PRIVATE -Wl,--wrap=rj_array_${operation}_${suffix}
            )
        endforeach()
    endif()
endfunction()

rj_array_test(stride)
rj_array_wrap(stride stride baseline v3 v4)
rj_array_test(transport)
rj_array_wrap(transport copy_u32 baseline v3 v4)
rj_array_wrap(transport copy_masked_u32 baseline v3 v4)
rj_array_test(count)
rj_array_wrap(count count_bits baseline v3 ZEN4)
rj_array_test(liveness)
rj_array_wrap(liveness update_liveness baseline v3 v4)
rj_array_test(bitset)
rj_array_wrap(bitset first_intersection baseline v3 v4)
rj_array_wrap(bitset first_difference baseline v3)
rj_array_wrap(bitset find_zero_run baseline v3 v4)
rj_array_test(writeback)
rj_array_wrap(writeback writeback_lanes baseline v3 v4)
rj_array_wrap(writeback gather_b128 baseline v3)
rj_array_test(lane_address)
rj_array_wrap(lane_address lane_addresses_u32 baseline v3 v4)
rj_array_wrap(lane_address lane_addresses_s32 baseline v3 v4)
rj_array_wrap(lane_address lane_addresses_u64 baseline v3 v4)
rj_array_wrap(lane_address lanes_in_window_u64 baseline v3 v4)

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
