# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

include(HipFileAddExecutable)

# Check that hipfile.h is valid C11 and C++11
if(HIPFILE_BUILD_AMD_DETAIL)
    add_subdirectory(header)
endif()

set(SHARED_SOURCE_FILES
    common/magic-word.cpp
)

# These tests do not require a HIP capable GPU.
# They should pass on a CPU-only system.
set(UNIT_TEST_SOURCE_FILES
)

# These tests call into the GPU Driver.
# They will not pass if a HIP capable GPU is not present
# and configured on the system.
set(SYSTEM_TEST_SOURCE_FILES
    system/async.cpp
    system/batch.cpp
    system/buffer.cpp
    system/config.cpp
    system/driver.cpp
    system/main.cpp
    system/version.cpp
)

set(TEST_INCLS
    ${HIPFILE_INCLUDE_PATH}
    ${HIPFILE_TEST_COMMON_PATH}
)
set(TEST_SYSINCLS
    ${HIPFILE_THIRD_PARTY_PATH}
)

if(HIPFILE_BUILD_NVIDIA_DETAIL)
    list(APPEND UNIT_TEST_SOURCE_FILES nvidia_detail/cufile-api-compat.cpp)
    list(APPEND TEST_INCLS ${HIPFILE_NVIDIA_SOURCE_PATH})
else()
    list(APPEND SYSTEM_TEST_SOURCE_FILES
        system/amd/fd-limit.cpp
        system/amd/file-type.cpp
        system/amd/io.cpp
        system/amd/io-data-modification.cpp
        system/amd/io-data-modification-kernel.hip
        system/amd/open-flags.cpp
    )
    list(APPEND SHARED_SOURCE_FILES common/ais-capability.cpp)
    list(APPEND TEST_INCLS ${HIPFILE_AMD_SOURCE_PATH} ${HIPFILE_AMD_TEST_PATH})
endif()

# hipfile_tests holds the platform-portable unit tests. Today those sources only
# exist for NVIDIA (cufile-api-compat); on AMD the unit tests live entirely in
# test/amd_detail (internal_tests), so this target would have zero gtest cases.
# Only define it when it will actually contain tests -- gating on the source list
# (rather than the platform) means the target reappears automatically if a
# portable unit test is later added to UNIT_TEST_SOURCE_FILES.
if(UNIT_TEST_SOURCE_FILES)
    hipfile_add_test_executable(
        NAME hipfile_tests
        DEPS hipfile
        SRCS ${UNIT_TEST_SOURCE_FILES} ${SHARED_SOURCE_FILES}
        INCLS    ${TEST_INCLS}
        SYSINCLS ${TEST_SYSINCLS}
    )
    target_link_libraries(hipfile_tests PRIVATE GTest::gtest)
    target_link_libraries(hipfile_tests PRIVATE GTest::gtest_main)
    # -pthread is critical for sanitizer builds via TheRock
    # NEVER REMOVE IT
    target_compile_options(hipfile_tests PRIVATE -pthread)
    target_link_options(hipfile_tests PRIVATE -pthread)

    hipfile_gtest_discover_tests(
        hipfile_tests
        PROPERTIES "LABELS;unit;LABELS;hipfile"
        TEST_LIST hipfile_unit_tests
    )
endif()

hipfile_add_test_executable(
    NAME hipfile_system_tests
    DEPS hipfile
    SRCS ${SYSTEM_TEST_SOURCE_FILES} ${SHARED_SOURCE_FILES}
    INCLS    ${TEST_INCLS}
    SYSINCLS ${TEST_SYSINCLS}
)
target_link_libraries(hipfile_system_tests PRIVATE GTest::gtest)
target_link_libraries(hipfile_system_tests PRIVATE GTest::gmock)
# -pthread is critical for sanitizer builds via TheRock
# NEVER REMOVE IT
target_compile_options(hipfile_system_tests PRIVATE -pthread)
target_link_options(hipfile_system_tests PRIVATE -pthread)

set(_allow_skip_arg "")
if(HIPFILE_ALLOW_SKIP_FASTPATH_TESTS)
    set(_allow_skip_arg --allow-skip-fastpath)
endif()

hipfile_gtest_discover_tests(
    hipfile_system_tests
    EXTRA_ARGS --ais-capable-dir ${HIPFILE_CAPABLE_DIR} ${_allow_skip_arg}
    # Keep this marker synchronized with the GTEST_SKIP message in system/amd/io.cpp.
    PROPERTIES "LABELS;system;LABELS;hipfile;SKIP_REGULAR_EXPRESSION;fastpath not available"
    TEST_LIST hipfile_system_tests
)

# Deprecated AIS_* CMake options
#
# Configures a small project with every deprecated AIS_* option set and checks
# that each one was mapped to its HIPFILE_* replacement. Remove these tests
# along with the AIS_* section of cmake/HipFileDeprecatedOptions.cmake.
# ----------------------------------------
set(_ais_compat_build_dir "${CMAKE_CURRENT_BINARY_DIR}/ais-compat")
set(_ais_compat_args)
foreach(old_name IN LISTS HIPFILE_DEPRECATED_AIS_OPTIONS)
    list(APPEND _ais_compat_args "-D${old_name}=ais-compat-${old_name}")
endforeach()

# Start from an empty build directory each time so values left in the cache
# by an earlier run can't hide a failure
add_test(NAME hipfile_ais_compat_clean
    COMMAND ${CMAKE_COMMAND} -E rm -rf "${_ais_compat_build_dir}"
)
add_test(NAME hipfile_ais_compat
    COMMAND ${CMAKE_COMMAND}
        -G "${CMAKE_GENERATOR}"
        -S "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ais-compat"
        -B "${_ais_compat_build_dir}"
        ${_ais_compat_args}
)
set_tests_properties(hipfile_ais_compat_clean PROPERTIES
    FIXTURES_SETUP hipfile_ais_compat
    LABELS "unit;hipfile"
)
set_tests_properties(hipfile_ais_compat PROPERTIES
    FIXTURES_REQUIRED hipfile_ais_compat
    LABELS "unit;hipfile"
)
# ----------------------------------------

# Removed safe buffer options
#
# Configures a small project with HIPFILE_WARN_UNSAFE_BUFFER_OPS and
# AIS_WARN_UNSAFE_BUFFER_OPS set, and checks that each one gets a deprecation
# warning and is removed from the cache. PASS_REGULAR_EXPRESSION ignores the
# exit code, so FAIL_REGULAR_EXPRESSION catches a failed configure. --fresh
# discards the cache from an earlier run. Remove this test along with the
# removed options section of cmake/HipFileDeprecatedOptions.cmake.
# ----------------------------------------
add_test(NAME hipfile_safe_buffers_compat
    COMMAND ${CMAKE_COMMAND} --fresh -Wdeprecated
        -G "${CMAKE_GENERATOR}"
        -S "${CMAKE_CURRENT_SOURCE_DIR}/cmake/safe-buffers-compat"
        -B "${CMAKE_CURRENT_BINARY_DIR}/safe-buffers-compat"
        -D HIPFILE_WARN_UNSAFE_BUFFER_OPS=ON
        -D AIS_WARN_UNSAFE_BUFFER_OPS=ON
)
set_tests_properties(hipfile_safe_buffers_compat PROPERTIES
    PASS_REGULAR_EXPRESSION
        "HIPFILE_WARN_UNSAFE_BUFFER_OPS is deprecated and has no effect.*AIS_WARN_UNSAFE_BUFFER_OPS is deprecated and has no effect"
    FAIL_REGULAR_EXPRESSION "CMake Error"
    LABELS "unit;hipfile"
)
# ----------------------------------------

# _FORTIFY_SOURCE flags
#
# Configures a small project that checks which configurations
# hipfile_get_fortify_flags() fortifies. Single-config and multi-config
# generators take different paths, so the project is configured with the
# build's own generator and, if Ninja is available, with the Ninja generator
# of the other kind. --fresh discards the cache from an earlier run.
# ----------------------------------------
add_test(NAME hipfile_fortify_source
    COMMAND ${CMAKE_COMMAND} --fresh
        -G "${CMAKE_GENERATOR}"
        -S "${CMAKE_CURRENT_SOURCE_DIR}/cmake/fortify-source"
        -B "${CMAKE_CURRENT_BINARY_DIR}/fortify-source"
)
set_tests_properties(hipfile_fortify_source PROPERTIES
    LABELS "unit;hipfile"
)

if(CMAKE_GENERATOR MATCHES "^Ninja")
    set(_ninja "${CMAKE_MAKE_PROGRAM}")
else()
    find_program(_ninja NAMES ninja ninja-build NO_CACHE)
endif()
if(_ninja)
    get_property(_is_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(_is_multi_config)
        set(_other_generator "Ninja")
    else()
        set(_other_generator "Ninja Multi-Config")
    endif()
    add_test(NAME hipfile_fortify_source_other_generator
        COMMAND ${CMAKE_COMMAND} --fresh
            -G "${_other_generator}"
            -D "CMAKE_MAKE_PROGRAM=${_ninja}"
            -S "${CMAKE_CURRENT_SOURCE_DIR}/cmake/fortify-source"
            -B "${CMAKE_CURRENT_BINARY_DIR}/fortify-source-other-generator"
    )
    set_tests_properties(hipfile_fortify_source_other_generator PROPERTIES
        LABELS "unit;hipfile"
    )
endif()
# ----------------------------------------

# Installed package
#
# Installs hipFile into a scratch prefix, then configures, builds, and runs
# the C program in cmake/install-consumer against it, which uses nothing
# but the installed hipfile package. CMAKE_PREFIX_PATH is this build's, so
# the package's dependencies are found where this build found them, with
# the scratch prefix first. Each run starts from an empty prefix and build
# directory, so files left by an earlier run can't hide a failure. Like any
# install, it replaces install_manifest.txt in the build directory.
#
# The program runs with the scratch prefix's library directory first in
# LD_LIBRARY_PATH. The library finds rocprofiler-register next to itself,
# where it's installed with ROCm, so that library's directory is added too,
# and it can hold another hipFile library, which mustn't be found first.
#
# Static libraries and sanitizer builds are left out. The static library's
# package doesn't bring in everything the library needs, such as
# rocprofiler-register and the C++ runtime, and a program that links a
# sanitized library has to be linked with the sanitizer too.
# ----------------------------------------
if(HIPFILE_BUILD_AMD_DETAIL
    AND BUILD_SHARED_LIBS
    AND NOT HIPFILE_USE_SANITIZERS
    AND NOT HIPFILE_USE_THREAD_SANITIZER)
    set(_install_prefix "${CMAKE_CURRENT_BINARY_DIR}/install-prefix")
    set(_install_consumer_dir "${CMAKE_CURRENT_BINARY_DIR}/install-consumer")

    # A ; would split the argument, so it's put back by a generator
    # expression when the test runs
    set(_install_prefix_path "${_install_prefix}" ${CMAKE_PREFIX_PATH})
    list(JOIN _install_prefix_path "$<SEMICOLON>" _install_prefix_path)

    add_test(NAME hipfile_install_clean
        COMMAND ${CMAKE_COMMAND} -E rm -rf
            "${_install_prefix}"
            "${_install_consumer_dir}"
    )
    add_test(NAME hipfile_install
        COMMAND ${CMAKE_COMMAND}
            --install "${PROJECT_BINARY_DIR}"
            --prefix "${_install_prefix}"
            --config $<CONFIG>
    )
    add_test(NAME hipfile_install_consumer
        COMMAND ${CMAKE_CTEST_COMMAND}
            --build-and-test
                "${CMAKE_CURRENT_SOURCE_DIR}/cmake/install-consumer"
                "${_install_consumer_dir}"
            --build-generator "${CMAKE_GENERATOR}"
            --build-makeprogram "${CMAKE_MAKE_PROGRAM}"
            --build-config $<CONFIG>
            --build-noclean
            --build-options
                "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
                "-DCMAKE_PREFIX_PATH=${_install_prefix_path}"
                "-DHIPFILE_TEST_INSTALL_PREFIX=${_install_prefix}"
            --test-command hipfile-install-consumer
    )

    # Prepended in reverse order, so the scratch prefix's comes first
    set(_install_library_path)
    if(HIPFILE_ROCPROFILER_REGISTER)
        list(APPEND _install_library_path
            "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:rocprofiler-register::rocprofiler-register>"
        )
    endif()
    list(APPEND _install_library_path
        "LD_LIBRARY_PATH=path_list_prepend:${_install_prefix}/${CMAKE_INSTALL_LIBDIR}"
    )

    set_tests_properties(hipfile_install_clean PROPERTIES
        FIXTURES_SETUP hipfile_install_clean
        LABELS "unit;hipfile"
    )
    set_tests_properties(hipfile_install PROPERTIES
        FIXTURES_REQUIRED hipfile_install_clean
        FIXTURES_SETUP hipfile_install
        LABELS "unit;hipfile"
    )
    set_tests_properties(hipfile_install_consumer PROPERTIES
        FIXTURES_REQUIRED hipfile_install
        ENVIRONMENT_MODIFICATION "${_install_library_path}"
        LABELS "unit;hipfile"
    )
endif()
# ----------------------------------------

# Temporary Test Files
# Can be deleted once proper testing added
# ----------------------------------------
hipfile_add_test_executable(
    NAME test_hipfile_basic
    SRCS legacy/test-hipfile.cpp
    DEPS hipfile
)
hipfile_add_test_executable(
    NAME test_hipfile_batch
    SRCS legacy/test-hipfile-batch.cpp
    DEPS hipfile
)
# ----------------------------------------

# These need setup and command-line options (TBD)
#add_test(NAME test_hipfile_basic COMMAND test_hipfile_basic)
#add_test(NAME test_hipfile_batch COMMAND test_hipfile_batch)
# ----------------------------------------
