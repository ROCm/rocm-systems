# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# This module sets up GoogleTest and applies settings to its targets, so it must
# run exactly once.
include_guard(GLOBAL)

include(HipFileSanitizers)
include(FetchContent)

# GoogleTest's ThreadLocal<T> implementation uses POSIX thread-key APIs
# (pthread_key_create, pthread_setspecific, etc.). These must be linked
# explicitly: lld (used by the sanitizer toolchain) errors on the undefined
# symbols in libgtest.a / libgmock.a, whereas GNU ld resolves them
# transitively and masks the missing dependency.
find_package(Threads REQUIRED)

# Decide whether to check for a system GoogleTest install first. When building
# with the sanitizers, we HAVE to build GoogleTest from source.
if(HIPFILE_USE_SANITIZERS OR HIPFILE_USE_THREAD_SANITIZER)
    set(HIPFILE_GTEST_TRY_SYSTEM FALSE)
else()
    set(HIPFILE_GTEST_TRY_SYSTEM TRUE)
endif()

set(INSTALL_GTEST OFF CACHE BOOL "Don't install GoogleTest")
set(GTEST_HAS_ABSL OFF CACHE BOOL "Don't use Abseil for GoogleTest")

# We call find_package() ourselves instead of passing FIND_PACKAGE_ARGS to
# FetchContent_Declare, so that sanitizer builds skip a system GoogleTest
# and always fetch it.
if(HIPFILE_GTEST_TRY_SYSTEM)
    find_package(GTest QUIET)
endif()

if(NOT GTest_FOUND)
    # CMAKE_CXX_CLANG_TIDY and CMAKE_<LANG>_INCLUDE_WHAT_YOU_USE run on all CMake
    # targets after they are set, including those fetched via FetchContent.
    # clang-tidy and include-what-you-use should not run on 3rd party code at all.
    # Set them to empty rather than unset() them: unset() would expose a cache
    # entry of the same name, such as one set with -D on the command line.
    set(_hipfile_saved_cxx_clang_tidy "${CMAKE_CXX_CLANG_TIDY}")
    set(CMAKE_CXX_CLANG_TIDY "")
    set(_hipfile_saved_c_iwyu "${CMAKE_C_INCLUDE_WHAT_YOU_USE}")
    set(_hipfile_saved_cxx_iwyu "${CMAKE_CXX_INCLUDE_WHAT_YOU_USE}")
    set(CMAKE_C_INCLUDE_WHAT_YOU_USE "")
    set(CMAKE_CXX_INCLUDE_WHAT_YOU_USE "")
# lint_cmake: -readability/wonkycase
    FetchContent_Declare(
      googletest
      URL https://github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz
      URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
      DOWNLOAD_EXTRACT_TIMESTAMP true
      SYSTEM
    )
    FetchContent_MakeAvailable(googletest)
# lint_cmake: +readability/wonkycase
    set(CMAKE_CXX_CLANG_TIDY "${_hipfile_saved_cxx_clang_tidy}")
    unset(_hipfile_saved_cxx_clang_tidy)
    set(CMAKE_C_INCLUDE_WHAT_YOU_USE "${_hipfile_saved_c_iwyu}")
    set(CMAKE_CXX_INCLUDE_WHAT_YOU_USE "${_hipfile_saved_cxx_iwyu}")
    unset(_hipfile_saved_c_iwyu)
    unset(_hipfile_saved_cxx_iwyu)
endif()

if(googletest_SOURCE_DIR)
    message(STATUS "Using fetched GoogleTest")
else()
    message(STATUS "Using system GoogleTest")
endif()

if(HIPFILE_USE_SANITIZERS OR HIPFILE_USE_THREAD_SANITIZER)
    hipfile_add_sanitizers(GTest::gtest)
    hipfile_add_sanitizers(GTest::gmock)
endif()

# Propagate pthread linkage to anything that links a GTest target, so the
# individual test CMakeLists files don't each have to add Threads::Threads.
# Fetched GoogleTest exposes GTest::gtest/GTest::gmock as ALIAS targets, which
# cannot be modified directly, so resolve to the underlying target first. We
# use set_property(... APPEND ...) rather than target_link_libraries() so this
# works uniformly for the IMPORTED targets that a system find_package(GTest)
# produces as well as the normal targets from a fetched build. A system GTest
# install may provide gtest without gmock, so only touch targets that exist.
#
# A from-source GoogleTest already links Threads::Threads on its targets, so
# check before appending to avoid a duplicate entry in the link interface.
foreach(gtest_target GTest::gtest GTest::gmock)
    if(NOT TARGET ${gtest_target})
        continue()
    endif()
    get_target_property(aliased ${gtest_target} ALIASED_TARGET)
    if(aliased)
        set(gtest_target ${aliased})
    endif()
    get_target_property(existing_libs ${gtest_target} INTERFACE_LINK_LIBRARIES)
    if(NOT existing_libs MATCHES "Threads::Threads")
        set_property(TARGET ${gtest_target} APPEND PROPERTY
            INTERFACE_LINK_LIBRARIES Threads::Threads)
    endif()

    # Mark GoogleTest's headers as system includes so consumers pull them in
    # via -isystem. clang-tidy suppresses diagnostics from system headers by
    # default, which keeps GoogleTest's macros and templates from polluting our
    # test builds with warnings we can't fix. The SYSTEM keyword passed to
    # FetchContent_Declare marks a fetched GoogleTest's headers, but a system
    # find_package(GTest) is not guaranteed to, so set the property here
    # directly to cover every path.
    set_target_properties(${gtest_target} PROPERTIES
        INTERFACE_SYSTEM_INCLUDE_DIRECTORIES
            "$<TARGET_PROPERTY:${gtest_target},INTERFACE_INCLUDE_DIRECTORIES>")
endforeach()

include(GoogleTest)

# Absolute path to the LeakSanitizer suppression file. Only applied when
# building with the (non-TSAN) sanitizers.
set(HIPFILE_LSAN_SUPPRESSIONS_FILE "${HIPFILE_ROOT_PATH}/cmake/lsan-suppressions.supp")

# Absolute path to the ThreadSanitizer suppression file. Only applied when
# building with the thread sanitizer.
set(HIPFILE_TSAN_SUPPRESSIONS_FILE "${HIPFILE_ROOT_PATH}/cmake/tsan-suppressions.supp")

function(hipfile_gtest_discover_tests target)
    set(forwarded_args ${ARGV})

    # When the address sanitizer is on, force every discovered test to load the
    # LSan suppression file via LSAN_OPTIONS. We splice an ENVIRONMENT entry into
    # the PROPERTIES list that gtest_discover_tests applies to each test case, so
    # the suppression travels with the test regardless of how ctest is invoked.
    if(HIPFILE_USE_SANITIZERS)
        set(lsan_env "LSAN_OPTIONS=suppressions=${HIPFILE_LSAN_SUPPRESSIONS_FILE}")
        list(FIND forwarded_args "PROPERTIES" props_idx)
        if(props_idx EQUAL -1)
            list(APPEND forwarded_args PROPERTIES ENVIRONMENT "${lsan_env}")
        else()
            # Insert ENVIRONMENT right after the PROPERTIES keyword so it joins
            # the existing property name/value pairs the caller passed.
            math(EXPR insert_idx "${props_idx} + 1")
            list(INSERT forwarded_args ${insert_idx} ENVIRONMENT "${lsan_env}")
        endif()
    endif()

    cmake_language(CALL gtest_discover_tests ${forwarded_args})

    if(HIPFILE_USE_CODE_COVERAGE)
        set(options)
        set(oneValueArgs TEST_LIST)
        set(multiValueArgs)
        cmake_parse_arguments(PARSE_ARGV 0 arg "${options}" "${oneValueArgs}" "${multiValueArgs}")
        if(NOT arg_TEST_LIST)
            # Set to target name if not specified. This will result in collisions
            # if we run the same test binary in different configurations without
            # specifying a test list.
            set(arg_TEST_LIST ${target})
        endif()

        set(coverage_include_file "${CMAKE_CURRENT_BINARY_DIR}/${arg_TEST_LIST}_coverage_include.cmake")
        set_property(
            DIRECTORY APPEND PROPERTY
            TEST_INCLUDE_FILES
            "${HIPFILE_ROOT_PATH}/cmake/HipFileSetCoverageFile.cmake"
            "${coverage_include_file}"
        )

        file(WRITE "${coverage_include_file}"
            "hipfile_set_coverage_file(\"${arg_TEST_LIST}\" \"${CMAKE_CURRENT_BINARY_DIR}\")"
        )
    endif()
endfunction()
