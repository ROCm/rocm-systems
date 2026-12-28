# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# Configure-only test for the removed options in
# cmake/HipFileDeprecatedOptions.cmake
#
# The hipfile_safe_buffers_compat test in test/CMakeLists.txt configures this
# project with HIPFILE_WARN_UNSAFE_BUFFER_OPS and AIS_WARN_UNSAFE_BUFFER_OPS
# set, and checks the output for a deprecation warning about each one. This
# project checks that both were removed from the cache.

cmake_minimum_required(VERSION 3.25.2)

project(hipfile_safe_buffers_compat_test LANGUAGES NONE)

include("${CMAKE_CURRENT_LIST_DIR}/../../../cmake/HipFileDeprecatedOptions.cmake")

foreach(removed_option IN ITEMS HIPFILE_WARN_UNSAFE_BUFFER_OPS AIS_WARN_UNSAFE_BUFFER_OPS)
    if(DEFINED CACHE{${removed_option}})
        message(FATAL_ERROR "${removed_option} was not removed from the cache")
    endif()
endforeach()
