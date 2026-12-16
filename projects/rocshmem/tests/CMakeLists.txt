###############################################################################
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to
# deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
# sell copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
# IN THE SOFTWARE.
###############################################################################

# Enable testing at the top level
if(BUILD_CTESTS)
    enable_testing()
endif()

IF (BUILD_FUNCTIONAL_TESTS)
    add_subdirectory(functional_tests)
ENDIF()

IF (BUILD_UNIT_TESTS)
    add_subdirectory(unit_tests)
ENDIF()

# Regression test for rocprofiler-register integration: verifies ROCSHMEM_ROCPROFILER_REGISTER was
# defined at compile time. Catches the regression at both link time and runtime. No MPI or GPU required.
if(USE_ROCPROFILER_REGISTER AND TARGET rocprofiler-register::rocprofiler-register)
    add_subdirectory(rocprofiler_register)
endif()

# Print top-level test summary if CTest is enabled
if(BUILD_CTESTS AND (BUILD_FUNCTIONAL_TESTS OR BUILD_UNIT_TESTS))
    # Count tests registered in subdirectories (get_directory_property TESTS
    # only returns tests from the current directory scope, not subdirs).
    set(all_tests "")
    if(BUILD_FUNCTIONAL_TESTS)
        get_directory_property(_ft_tests DIRECTORY functional_tests TESTS)
        list(APPEND all_tests ${_ft_tests})
    endif()
    if(BUILD_UNIT_TESTS)
        get_directory_property(_ut_tests DIRECTORY unit_tests TESTS)
        list(APPEND all_tests ${_ut_tests})
    endif()
    list(LENGTH all_tests total_tests)

    message(STATUS "")
    message(STATUS "====================================================================")
    message(STATUS "ROCshmem CTest Summary")
    message(STATUS "====================================================================")
    message(STATUS "Total tests registered: ${total_tests}")
    message(STATUS "")
    message(STATUS "CI Test Tiers:")
    message(STATUS "  ctest -L quick           # Quick smoke test")
    message(STATUS "  ctest -L standard        # Standard suite")
    message(STATUS "  ctest -L comprehensive   # Comprehensive suite")
    message(STATUS "  ctest -L full            # Full suite")
    message(STATUS "")
    message(STATUS "Test Category Filters:")
    message(STATUS "  ctest -L functional      # Functional tests")
    message(STATUS "  ctest -L unit            # Unit tests")
    message(STATUS "  ctest -L RMA             # RMA functional tests")
    message(STATUS "  ctest -L AMO             # Atomic operations")
    message(STATUS "  ctest -L COLLECTIVE      # Collective operations")
    message(STATUS "  ctest -L HEATMAP         # Performance/heatmap tests")
    message(STATUS "")
    message(STATUS "Backend-Specific Testing:")
    message(STATUS "  ROCSHMEM_BACKEND_TYPE=ipc ctest -L quick")
    message(STATUS "  ROCSHMEM_BACKEND_TYPE=ro ctest -L standard")
    message(STATUS "  ROCSHMEM_BACKEND_TYPE=gda ctest -L comprehensive")
    message(STATUS "")
    if(BUILD_FUNCTIONAL_TEST_TYPES)
        message(STATUS "Type Coverage (quick/standard run minimal types, comprehensive/full run all types):")
        message(STATUS "  ROCSHMEM_TEST_TYPES=full ctest -L standard        # all types on standard tests")
        message(STATUS "  ROCSHMEM_TEST_TYPES=int:half ctest -R teamreduction")
        message(STATUS "  ctest -L types_full      # only the full-type (_typesfull) tests")
    else()
        message(STATUS "Type Coverage: minimal types only; reconfigure with")
        message(STATUS "  -DBUILD_FUNCTIONAL_TEST_TYPES=ON to build every type selectable by -types")
    endif()
    message(STATUS "")
    message(STATUS "Or run from subdirectories:")
    if(BUILD_FUNCTIONAL_TESTS)
        message(STATUS "  cd tests/functional_tests && ctest -L functional")
    endif()
    if(BUILD_UNIT_TESTS)
        message(STATUS "  cd tests/unit_tests && ctest -L unit")
    endif()
    message(STATUS "====================================================================")
    message(STATUS "")
endif()

# Install CTest infrastructure for running tests from installation directory
if(BUILD_CTESTS AND (BUILD_FUNCTIONAL_TESTS OR BUILD_UNIT_TESTS))
    # Set subdirs() calls based on what's built
    if(BUILD_FUNCTIONAL_TESTS)
        set(BUILD_FUNCTIONAL_TESTS_SUBDIRS "subdirs(\"tests/functional\")")
    else()
        set(BUILD_FUNCTIONAL_TESTS_SUBDIRS "# Functional tests not built")
    endif()

    if(BUILD_UNIT_TESTS)
        set(BUILD_UNIT_TESTS_SUBDIRS "subdirs(\"tests/unit\")")
    else()
        set(BUILD_UNIT_TESTS_SUBDIRS "# Unit tests not built")
    endif()

    # Ensure USE_SLR_LAUNCHER has a default value if not set by functional_tests
    if(NOT DEFINED USE_SLR_LAUNCHER)
        set(USE_SLR_LAUNCHER OFF)
    endif()

    # Generate and install top-level CTestTestfile.cmake
    configure_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/CTestInstallRoot.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/CTestInstallRoot.cmake
        @ONLY)

    rocm_install(FILES ${CMAKE_CURRENT_BINARY_DIR}/CTestInstallRoot.cmake
                 COMPONENT tests
                 DESTINATION ${CMAKE_INSTALL_BINDIR}/rocshmem
                 RENAME CTestTestfile.cmake)
endif()

# NOTE: rocshmem4py Python test assets are no longer packaged from this C++
# test tree. The Python binding and its tests now live in the standalone
# project at rocm-systems/python/rocshmem and are exercised there (pytest).
