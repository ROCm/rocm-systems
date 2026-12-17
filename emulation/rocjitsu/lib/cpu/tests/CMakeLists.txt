# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# CPU tests use synthetic feature state and need no arithmetic backend.
include(GoogleTest)
add_executable(rj_cpu_test cpu_test.cpp)
target_link_libraries(rj_cpu_test PRIVATE rj_cpu GTest::gtest_main)
target_include_directories(rj_cpu_test PRIVATE ../src)
# Corpus CI independently verifies that its runner supports the configured baseline.
if(ROCJITSU_HOST_CPU_BASELINE STREQUAL "x86-64-v4")
    target_compile_definitions(
        rj_cpu_test
        PRIVATE RJ_TEST_MIN_CPU_LEVEL=RJ_INTERNAL_CPU_X86_64_V4
    )
elseif(ROCJITSU_HOST_CPU_BASELINE STREQUAL "x86-64-v3")
    target_compile_definitions(
        rj_cpu_test
        PRIVATE RJ_TEST_MIN_CPU_LEVEL=RJ_INTERNAL_CPU_X86_64_V3
    )
endif()
rj_configure_target(rj_cpu_test WARNINGS)
rj_add_gtest_tests(rj_cpu_test TEST_PREFIX "rj_cpu.")
if(RJ_INSTALL_TESTS)
    file(APPEND "${RJ_INSTALL_CTEST_FILE}" "include(\"rj_cpu_test.cmake\")\n")
endif()

add_executable(rj_cpuinfo cpuinfo.cpp)
target_link_libraries(rj_cpuinfo PRIVATE rj_cpu)
rj_configure_target(rj_cpuinfo WARNINGS)
if(RJ_INSTALL_TESTS)
    rj_install_test_target(rj_cpuinfo)
endif()
rj_add_test(NAME rj_cpu.cpuinfo COMMAND rj_cpuinfo INSTALL_COMMAND bin/rj_cpuinfo)

include(rj_public_header_checks)
rj_public_header_checks(rj_cpu_header rj_cpu/rj_cpu.h rj_cpu_headers)
