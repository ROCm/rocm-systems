# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

option(INSTALL_GTEST "Install GTest" OFF)

# Help tests find libraries at runtime
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--enable-new-dtags")
set(CMAKE_INSTALL_RPATH
    "\$ORIGIN:\$ORIGIN/../../../lib"
    CACHE STRING
    "RUNPATH for tests. Helps find libgtest.so and libamd_smi.so"
)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

# Use system GTest if available, otherwise fetch and build
find_package(GTest)
if(NOT GTest_FOUND)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        # Originally mirrored from: https://github.com/google/googletest/releases/download/v1.16.0/googletest-1.16.0.tar.gz
        URL https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/googletest-1.16.0.tar.gz
        URL_HASH SHA256=78c676fc63881529bf97bf9d45948d905a66833fbfa5318ea2cd7478cb98f399
    )
    FetchContent_MakeAvailable(googletest)
endif()

enable_testing()

if(WIN32)
    message("amd_smi library test suite is not supported on Windows platform")
    return()
endif()

#
# Print out the build configuration being used:
#
#   Build Src directory
#   Build Binary directory
#   Build Type: Debug Vs Release
#   Compiler Version, etc
#
message("")
message("Build Configuration:")
message("-----------BuildType: " ${CMAKE_BUILD_TYPE})
message("------------Compiler: " ${CMAKE_CXX_COMPILER})
message("-------------Version: " ${CMAKE_CXX_COMPILER_VERSION})
message("--------Proj Src Dir: " ${PROJECT_SOURCE_DIR})
message("--------Proj Bld Dir: " ${PROJECT_BINARY_DIR})
message("--------Proj Lib Dir: " ${PROJECT_BINARY_DIR}/lib)
message("--------Proj Exe Dir: " ${PROJECT_BINARY_DIR}/bin)
message("")

# Collect all sources under unit/ and functional/ recursively. CONFIGURE_DEPENDS
# re-globs at build time, so a newly added test .cc is picked up without manually
# re-running cmake.
file(GLOB_RECURSE unitSources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/unit/*.cc)
file(GLOB_RECURSE functSources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/functional/*.cc)
if(NOT ENABLE_WSL_BACKEND)
    list(FILTER unitSources EXCLUDE REGEX "/unit/wsl/")
    list(FILTER functSources EXCLUDE REGEX "/functional/wsl/")
elseif(ENABLE_WSL_BACKEND)
    # functional/wsl/smi tests directly link rocdxg_smi_* symbols and require
    # librocdxg at build time. Drop them when librocdxg is not staged yet (e.g.
    # TheRock CI compiler-runtime stage, which builds before wsl-rocdxg).
    # unit/wsl tests only use the amdsmi API and are kept regardless.
    find_library(ROCDXG_LIB rocdxg)
    if(NOT ROCDXG_LIB)
        list(FILTER functSources EXCLUDE REGEX "/functional/wsl/")
    endif()
endif()

set(TEST "amdsmitst")

# Harness sources at the root of this directory. Listed explicitly (rather than
# aux_source_directory) so the set is stable and obvious; test sources live under
# unit/ and functional/ and are globbed above.
set(tstSources
    ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/test_base.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/test_common.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/test_utils.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/test_fixture_utils.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/test_seccomp_utils.cc
)

# Build rules
add_executable(${TEST} ${tstSources} ${unitSources} ${functSources})

# Header include paths, scoped to the test target (consistent with the
# target_* calls below). ${CMAKE_CURRENT_SOURCE_DIR} (= tests/amd_smi_test/) lets
# test_base.h, test_common.h, and test_utils.h be included as "test_base.h" from
# any subdirectory depth.
target_include_directories(
    ${TEST}
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${ROCM_INC_DIR}/..
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/amd_smi
)

# Absolute path to the committed mock CPER fixtures (unit/gpu/mock_cper).
target_compile_definitions(${TEST} PRIVATE AMDSMI_TEST_MOCK_DIR="${CMAKE_CURRENT_SOURCE_DIR}/unit/gpu/mock_cper")

# The ESMI status map test checks every esmi_status_t enumerator. Embed the enum text from the
# e_smi.h the library is built against into a generated header, so the installed test does not
# need the source tree at run time.
set(ESMI_ENUM_HEADER "${CMAKE_CURRENT_BINARY_DIR}/esmi_status_enum_text.h")
set(ESMI_ENUM_TEXT "")
if(ESMI_INC_DIR AND EXISTS "${ESMI_INC_DIR}/e_smi/e_smi.h")
    file(READ "${ESMI_INC_DIR}/e_smi/e_smi.h" ESMI_H_CONTENT)
    string(FIND "${ESMI_H_CONTENT}" "} esmi_status_t;" ESMI_ENUM_END)
    if(NOT ESMI_ENUM_END EQUAL -1)
        string(SUBSTRING "${ESMI_H_CONTENT}" 0 ${ESMI_ENUM_END} ESMI_H_HEAD)
        string(FIND "${ESMI_H_HEAD}" "typedef enum {" ESMI_ENUM_BEGIN REVERSE)
        if(NOT ESMI_ENUM_BEGIN EQUAL -1)
            math(EXPR ESMI_ENUM_LEN "${ESMI_ENUM_END} + 16 - ${ESMI_ENUM_BEGIN}")
            string(SUBSTRING "${ESMI_H_CONTENT}" ${ESMI_ENUM_BEGIN} ${ESMI_ENUM_LEN} ESMI_ENUM_TEXT)
        endif()
    endif()
endif()
file(
    GENERATE OUTPUT "${ESMI_ENUM_HEADER}"
    CONTENT
        "// Generated by CMake from e_smi.h. Empty when the header was not found.\n#pragma once\nstatic const char kEsmiStatusEnumText[] = R\"ESMI(${ESMI_ENUM_TEXT})ESMI\";\n"
)
target_include_directories(${TEST} PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

# This directory is only added when BUILD_TESTS is ON (see top-level
# CMakeLists.txt), so the test-only amdsmi_test_register_node_handle()
# declaration (amd_smi_test_internal.h) is always needed here.
target_compile_definitions(${TEST} PRIVATE BUILD_TESTS)

# The ABI is identical either way, so without this the tests cannot tell a build
# without libamdcuid from one where the library has nothing to say for this
# device, and they skip on AMDSMI_STATUS_NOT_SUPPORTED in both cases. The cached
# BUILD_CUID is the request (AUTO is truthy); src/ publishes the outcome.
if(AMDSMI_WITH_CUID)
    target_compile_definitions(${TEST} PRIVATE BUILD_CUID)
    if(AMDSMI_CUID_TEST_SYSFS_OVERRIDE)
        target_compile_definitions(${TEST} PRIVATE AMDSMI_CUID_TEST_SYSFS_OVERRIDE)
    endif()
endif()

if(ENABLE_WSL_BACKEND)
    target_compile_definitions(${TEST} PRIVATE ENABLE_WSL_BACKEND)
    target_include_directories(${TEST} PRIVATE ${PROJECT_SOURCE_DIR}/../rocr-runtime/libhsakmt/include)
    if(ROCDXG_LIB)
        target_link_libraries(${TEST} ${ROCDXG_LIB})
    endif()
endif()
target_link_libraries(
    ${TEST}
    ${AMD_SMI_TARGET}
    GTest::gtest
    c
    stdc++
    pthread
    amdsminic
    ${FILESYSTEM_LIB}
)

# NIC telemetry suite: injected fakes and a tmpdir hwmon tree, so it needs no NIC or root. The
# tools that need a live interface stay in tests/nic/build_tests.sh. -fno-rtti matches amdsminic.
add_executable(test_nic_telemetry_suite ${CMAKE_CURRENT_SOURCE_DIR}/../nic/test_nic_telemetry_suite.cpp)
target_compile_options(test_nic_telemetry_suite PRIVATE -fno-rtti)
target_link_libraries(test_nic_telemetry_suite amdsminic Threads::Threads ${FILESYSTEM_LIB})
add_test(NAME nic_telemetry_suite COMMAND test_nic_telemetry_suite)

# Self-contained NIC discovery suite. Redirects vendor driver sysfs lookups to a
# tmpdir tree, so it needs no live NIC and no root and is safe to run in CI.
add_executable(test_nic_discovery_suite ${CMAKE_CURRENT_SOURCE_DIR}/../nic/test_nic_discovery_suite.cpp)
target_compile_options(test_nic_discovery_suite PRIVATE -fno-rtti)
# Vendor subsystem headers live under the NIC src tree (a PRIVATE include of
# amdsminic), so expose it here for the direct vendor include this suite needs.
target_include_directories(test_nic_discovery_suite PRIVATE ${PROJECT_SOURCE_DIR}/src/nic/ai-nic/amdsmi_unified/src)
target_link_libraries(test_nic_discovery_suite amdsminic ${FILESYSTEM_LIB})
add_test(NAME nic_discovery_suite COMMAND test_nic_discovery_suite)

add_executable(test_nic_stats_suite ${CMAKE_CURRENT_SOURCE_DIR}/../nic/test_nic_stats_suite.cpp)
target_compile_options(test_nic_stats_suite PRIVATE -fno-rtti)
target_include_directories(test_nic_stats_suite PRIVATE ${PROJECT_SOURCE_DIR}/src/nic/ai-nic/amdsmi_unified/src)
target_link_libraries(test_nic_stats_suite amdsminic ${FILESYSTEM_LIB})
add_test(NAME nic_stats_suite COMMAND test_nic_stats_suite)

# Debug-log seam and read-chokepoint logging (real tmpdir files, capture sink).
add_executable(test_nic_log_suite ${CMAKE_CURRENT_SOURCE_DIR}/../nic/test_nic_log_suite.cpp)
target_compile_options(test_nic_log_suite PRIVATE -fno-rtti)
target_include_directories(test_nic_log_suite PRIVATE ${PROJECT_SOURCE_DIR}/src/nic/ai-nic/amdsmi_unified/src)
# Follow how amdsminic was built, so the suite sees the same netlink code the library has.
get_target_property(_nic_definitions amdsminic COMPILE_DEFINITIONS)
if(HAVE_LIBNL3 IN_LIST _nic_definitions)
    target_compile_definitions(test_nic_log_suite PRIVATE HAVE_LIBNL3)
    if(USING_BUNDLED_NETLINK)
        target_link_libraries(test_nic_log_suite PRIVATE libnl::genl)
    else()
        target_include_directories(test_nic_log_suite PRIVATE ${LIBNL3_INCLUDE_DIRS})
    endif()
endif()
target_link_libraries(test_nic_log_suite PRIVATE amdsminic ${FILESYSTEM_LIB})
add_test(NAME nic_log_suite COMMAND test_nic_log_suite)

# PCI VPD parser, fed synthetic images.
add_executable(test_nic_vpd_suite ${CMAKE_CURRENT_SOURCE_DIR}/../nic/test_nic_vpd_suite.cpp)
target_compile_options(test_nic_vpd_suite PRIVATE -fno-rtti)
target_link_libraries(test_nic_vpd_suite amdsminic ${FILESYSTEM_LIB})
add_test(NAME nic_vpd_suite COMMAND test_nic_vpd_suite)

# The pass/fail harness every NIC suite reports through. Needs no library.
add_executable(test_nic_check_suite ${CMAKE_CURRENT_SOURCE_DIR}/../nic/test_nic_check_suite.cpp)
add_test(NAME nic_check_suite COMMAND test_nic_check_suite)

# Install tests
install(
    TARGETS
        ${TEST}
        test_nic_telemetry_suite
        test_nic_discovery_suite
        test_nic_stats_suite
        test_nic_log_suite
        test_nic_vpd_suite
        test_nic_check_suite
    DESTINATION ${SHARE_INSTALL_PREFIX}/tests
    COMPONENT ${TESTS_COMPONENT}
)

install(
    FILES amdsmitst.exclude detect_asic_filter.sh
    DESTINATION ${SHARE_INSTALL_PREFIX}/tests
    COMPONENT ${TESTS_COMPONENT}
)

# CPER mock fixtures, installed next to the test binary so the packaged tests
# locate them at runtime instead of relying on the build-machine source path.
# Exclude __pycache__ so a locally-run sanitize_cper.py never leaks a stray .pyc
# into the package.
install(
    DIRECTORY unit/gpu/mock_cper
    DESTINATION ${SHARE_INSTALL_PREFIX}/tests
    COMPONENT ${TESTS_COMPONENT}
    PATTERN "__pycache__" EXCLUDE
)
