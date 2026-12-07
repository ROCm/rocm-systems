# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Build the CSV microbenchmark and its sampling/output regression checks.

add_executable(
    rj_arith_benchmark
    benchmark.cpp
    sampling.cpp
    workloads.cpp
    wmma.cpp
    dot.cpp
    fp.cpp
    math.cpp
    graphics.cpp
)
target_include_directories(
    rj_arith_benchmark
    PRIVATE ${rj_arith_source_dir}/tests
)
target_link_libraries(rj_arith_benchmark PRIVATE rj_arith rocjitsu_cli)
rj_configure_target(rj_arith_benchmark WARNINGS)

# Smoke checks have no minimum duration and use fixed repetitions, never asserting speed.
if(RJ_INSTALL_TESTS)
    rj_install_test_target(rj_arith_benchmark)
endif()
rj_add_test(
    NAME "rj_arith.benchmark"
    COMMAND rj_arith_benchmark --min-ms 0 --repetitions 5
    INSTALL_COMMAND bin/rj_arith_benchmark --min-ms 0 --repetitions 5
)
rj_add_test(
    NAME "rj_arith.benchmark_output"
    COMMAND
        ${CMAKE_COMMAND}
        -DBENCHMARK=$<TARGET_FILE:rj_arith_benchmark>
        -DRJ_ARITH_INCLUDE=${rj_arith_source_dir}/include/rj_arith/detail
        -P
        ${CMAKE_CURRENT_SOURCE_DIR}/check_benchmark_output.cmake
    INSTALL_COMMAND
        ${CMAKE_COMMAND}
        -DBENCHMARK=bin/rj_arith_benchmark
        -DRJ_ARITH_INCLUDE=arith/include
        -P
        arith/check_benchmark_output.cmake
)

# Measurement-only target for FP exception-status cost. Separate from
# rj_arith_benchmark so its CSV coverage check stays exact; it adds the
# Compatibility, sparse-EXEC and operand-population axes that one cannot express.
add_executable(rj_arith_fp_status_bench fp_status_bench.cpp sampling.cpp)
target_include_directories(
    rj_arith_fp_status_bench
    PRIVATE ${rj_arith_source_dir}/tests ${rj_arith_source_dir}/src
)
target_compile_definitions(
    rj_arith_fp_status_bench
    PRIVATE RJ_ARITH_IMPL_NAMESPACE=fp_status_bench
)
target_link_libraries(rj_arith_fp_status_bench PRIVATE rj_arith util)
rj_configure_target(rj_arith_fp_status_bench WARNINGS)

# Differential gate for the FP32 status paths. Built, so it cannot rot against
# the APIs it calls; not a ctest, because on its own it asserts nothing -- it
# prints one hash over every observable output, and the check is that two
# builds agree. Uses only public entry points, so it needs no ISA options.
add_executable(rj_arith_gfx1150_status_gate gfx1150_status_gate.cpp)
target_include_directories(
    rj_arith_gfx1150_status_gate
    PRIVATE ${rj_arith_source_dir}/tests
)
target_link_libraries(rj_arith_gfx1150_status_gate PRIVATE rj_arith)
rj_configure_target(rj_arith_gfx1150_status_gate WARNINGS)

add_executable(
    rj_arith_benchmark_sampling_test
    benchmark_test.cpp
    sampling.cpp
    workloads.cpp
)
target_include_directories(
    rj_arith_benchmark_sampling_test
    PRIVATE ${rj_arith_source_dir}/tests
)
target_link_libraries(
    rj_arith_benchmark_sampling_test
    PRIVATE GTest::gtest_main rj_arith util
)
rj_configure_target(rj_arith_benchmark_sampling_test WARNINGS)
rj_add_gtest_tests(
    rj_arith_benchmark_sampling_test
    TEST_FILTER "*"
    TEST_PREFIX "rj_arith."
)

if(RJ_INSTALL_TESTS)
    file(
        APPEND "${RJ_INSTALL_CTEST_FILE}"
        "include(\"rj_arith_benchmark_sampling_test.cmake\")\n"
    )
    install(
        FILES check_benchmark_output.cmake
        DESTINATION ${RJ_INSTALL_TEST_DIR}/arith
    )
    foreach(
        category
        IN
        ITEMS wmma dot fp math graphics
    )
        install(
            FILES
                ${rj_arith_source_dir}/include/rj_arith/detail/rj_arith_${category}.h
            DESTINATION ${RJ_INSTALL_TEST_DIR}/arith/include
        )
    endforeach()
endif()
