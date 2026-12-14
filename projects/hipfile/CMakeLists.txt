# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# Top-level CMake file for hipFile

# TheRock requires 3.25. 3.25.0 and 3.25.1 pass FetchContent_Declare()'s
# SYSTEM on to ExternalProject_Add() as part of the previous option's
# value, which breaks the download.
cmake_minimum_required(VERSION 3.25.2)

# The version is set only in include/hipfile.h, by the
# HIPFILE_VERSION_* macros, and read from there. docs/conf.py reads the
# same lines.
set(HIPFILE_VERSION_HEADER "${CMAKE_CURRENT_SOURCE_DIR}/include/hipfile.h")
file(STRINGS "${HIPFILE_VERSION_HEADER}" HIPFILE_VERSION_LINES
    REGEX "^#define[ \t]+HIPFILE_VERSION_(MAJOR|MINOR|PATCH)[ \t]")
foreach(part IN ITEMS MAJOR MINOR PATCH)
    string(REGEX MATCH
        "#define[ \t]+HIPFILE_VERSION_${part}[ \t]+([0-9]+)[ \t]*(;|$)"
        match "${HIPFILE_VERSION_LINES}")
    # Not if(NOT CMAKE_MATCH_1): CMake treats a version number of 0 as false
    if(match STREQUAL "")
        message(FATAL_ERROR
            "HIPFILE_VERSION_${part} isn't defined as a number in "
            "${HIPFILE_VERSION_HEADER}")
    endif()
    set(HIPFILE_VERSION_${part} "${CMAKE_MATCH_1}")
endforeach()
# Reconfigure when the header changes, so that a new version takes
# effect without anyone having to rerun CMake
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${HIPFILE_VERSION_HEADER}")
set(HIPFILE_LIBRARY_VERSION
    "${HIPFILE_VERSION_MAJOR}.${HIPFILE_VERSION_MINOR}.${HIPFILE_VERSION_PATCH}")

# Set the SOVERSION to the major library version (this is the default
# but we set it explicitly to convey intent).
#
# Changes to minor and patch releases must NEVER break the ABI. This
# includes things like reordering struct fields that don't break the API.
set(HIPFILE_LIBRARY_SOVERSION "${HIPFILE_VERSION_MAJOR}")

project("hipfile"
    VERSION ${HIPFILE_LIBRARY_VERSION}
    DESCRIPTION "Direct-to-GPU IO for AMD's ROCm platform"
    LANGUAGES C CXX HIP
)

# Default to a RelWithDebInfo build, and set the list of build types for
# ccmake/CMake GUI, which turns the build type box into a multi-select so
# you don't have to enter the names manually. "None" sets nothing, so it's
# easier to override -O flags, etc.
#
# This has to come after project(), since that's where CMake decides
# whether the generator is multi-config. Multi-config generators (Ninja
# Multi-Config, etc.) pick the configuration at build time and don't use
# CMAKE_BUILD_TYPE. For single-config generators, project() creates an
# empty cache entry, so FORCE is needed to replace it. When hipFile is a
# subproject, the build type is the superproject's to choose.
get_property(HIPFILE_IS_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(PROJECT_IS_TOP_LEVEL AND NOT HIPFILE_IS_MULTI_CONFIG)
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
    endif()
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "RelWithDebInfo" "MinSizeRel" "None")
endif()

# Switch between building static and shared libraries
option(BUILD_SHARED_LIBS "Build using shared libraries" ON)

# Set the path to the include directories for later use
# Do this early so we can use these later, in functions, etc.
set(HIPFILE_ROOT_PATH "${CMAKE_CURRENT_SOURCE_DIR}")
set(HIPFILE_INCLUDE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(HIPFILE_AMD_SOURCE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/src/amd_detail")
set(HIPFILE_NVIDIA_SOURCE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/src/nvidia_detail")
set(HIPFILE_SRC_COMMON_PATH "${CMAKE_CURRENT_SOURCE_DIR}/src/common")
set(HIPFILE_TEST_COMMON_PATH "${CMAKE_CURRENT_SOURCE_DIR}/test/common")
set(HIPFILE_AMD_TEST_PATH "${CMAKE_CURRENT_SOURCE_DIR}/test/amd_detail")
set(HIPFILE_THIRD_PARTY_PATH "${CMAKE_CURRENT_SOURCE_DIR}/third-party")

# Map the deprecated AIS_* options to their HIPFILE_* replacements
#
# NOTE: This has to be done BEFORE any of the HIPFILE_* options are declared!
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/HipFileDeprecatedAISOptions.cmake")

set(HIPFILE_CXX_STANDARD "20" CACHE STRING "C++ standard to build with")
set_property(CACHE HIPFILE_CXX_STANDARD PROPERTY STRINGS "20" "23" "26")

# The cxx_std_26 compile feature, which the hipfile_add_* helpers ask for,
# only works from CMake 3.30 on, with both GCC and Clang. Older versions
# fail with an error about the feature that doesn't mention
# HIPFILE_CXX_STANDARD, so check here and say what's needed.
if(HIPFILE_CXX_STANDARD STREQUAL "26" AND CMAKE_VERSION VERSION_LESS 3.30)
    message(FATAL_ERROR
        "HIPFILE_CXX_STANDARD=26 needs CMake 3.30 or later, but this is "
        "CMake ${CMAKE_VERSION}")
endif()

# Enable CTest (the include line automatically calls enable_testing())
include(CTest)

# Enable options with dependencies
include(CMakeDependentOption)

# Ensure compile_commands.json has implicit header paths
if(CMAKE_EXPORT_COMPILE_COMMANDS)
    set(CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES ${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
endif()

#-----------------------------------------------------------------------------
# Get the HIP platform
#-----------------------------------------------------------------------------
# The default is "amd" if CMAKE_HIP_PLATFORM hasn't been set
if(NOT CMAKE_HIP_PLATFORM)
    set(CMAKE_HIP_PLATFORM "amd" CACHE STRING "HIP platform to build with")
endif()
set_property(CACHE CMAKE_HIP_PLATFORM PROPERTY STRINGS "amd" "nvidia")

# Set the HIP_PLATFORM environment variable so that HIP headers are
# parsed correctly
set(ENV{HIP_PLATFORM} ${CMAKE_HIP_PLATFORM})

# Make sure the HIP platform is valid
if(NOT CMAKE_HIP_PLATFORM STREQUAL "amd" AND NOT CMAKE_HIP_PLATFORM STREQUAL "nvidia")
    message(FATAL_ERROR "Invalid CMAKE_HIP_PLATFORM: '${CMAKE_HIP_PLATFORM}'. Allowed values are 'amd' or 'nvidia'.")
endif()

# Set the platform variables (internal only)
if(CMAKE_HIP_PLATFORM STREQUAL "nvidia")
    set(HIPFILE_BUILD_AMD_DETAIL OFF)
    set(HIPFILE_BUILD_NVIDIA_DETAIL ON)
else()
    set(HIPFILE_BUILD_AMD_DETAIL ON)
    set(HIPFILE_BUILD_NVIDIA_DETAIL OFF)
endif()

#-----------------------------------------------------------------------------
# Include our custom CMake code in the module path
#-----------------------------------------------------------------------------
set(CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake" ${CMAKE_MODULE_PATH})

#-----------------------------------------------------------------------------
# Set ROCm Version and Install Path
#
# Values are set with the following prioritization in case of redundant declarations:
# 1) CMake Argument
# 2) Environment Variables
# 3) Default Values
#
# An empty ROCM_VERSION, in either the cache or the environment, counts as
# unset.
#
# Note: project(... LANGUAGES HIP) only looks at $ENV{ROCM_PATH} and will ignore
#       ROCM_PATH set as a CMake Argument.
#-----------------------------------------------------------------------------

# Split a ROCm version into its major and minor numbers
#
# Fails if the version isn't in MAJOR.MINOR[.PATCH] form.
#
# Parameters:
#   version     The ROCm version
#   major_var   Variable to set to the major number
#   minor_var   Variable to set to the minor number
function(hipfile_split_rocm_version version major_var minor_var)
    if(NOT version MATCHES "^([0-9]+)\\.([0-9]+)(\\.[0-9]+)?$")
        message(FATAL_ERROR
            "ROCM_VERSION='${version}' does not match the expected "
            "MAJOR.MINOR[.PATCH] form (e.g., 7.13.0).")
    endif()
    set(${major_var} "${CMAKE_MATCH_1}" PARENT_SCOPE)
    set(${minor_var} "${CMAKE_MATCH_2}" PARENT_SCOPE)
endfunction()

if("${ROCM_VERSION}" STREQUAL "")
    unset(ROCM_VERSION CACHE)
    unset(ROCM_VERSION)
endif()

# If ROCM_VERSION was set in the environment, seed it with that
if(NOT DEFINED ROCM_VERSION AND NOT "$ENV{ROCM_VERSION}" STREQUAL "")
    set(ROCM_VERSION "$ENV{ROCM_VERSION}")
endif()

# If ROCM_PATH was set in the environment, seed it with that
if(DEFINED ENV{ROCM_PATH})
    set(ROCM_INITIAL_PATH "$ENV{ROCM_PATH}")
elseif(DEFINED ROCM_VERSION)
    # ROCm 7.11+ installs to /opt/rocm/core-MAJOR.MINOR (new repo.amd.com layout);
    # earlier releases install to /opt/rocm-MAJOR.MINOR.PATCH.
    hipfile_split_rocm_version("${ROCM_VERSION}" _rocm_major _rocm_minor)
    if(ROCM_VERSION VERSION_GREATER_EQUAL 7.11)
        set(ROCM_INITIAL_PATH "/opt/rocm/core-${_rocm_major}.${_rocm_minor}")
    else()
        set(ROCM_INITIAL_PATH "/opt/rocm-${ROCM_VERSION}")
    endif()
else()
    # No ROCM_PATH env or ROCM_VERSION given. Find correct Initial Path
    if(EXISTS "/opt/rocm/core/.info/version")
        set(ROCM_INITIAL_PATH "/opt/rocm/core")
    else()
        set(ROCM_INITIAL_PATH "/opt/rocm")
    endif()
endif()
set(ROCM_PATH "${ROCM_INITIAL_PATH}" CACHE PATH "The path to the ROCm installation")

# Fallback if ROCM_VERSION not specified. Get from version file in ROCM_PATH
if(NOT DEFINED ROCM_VERSION)
    # In the ROCm 7.11+ layout, /opt/rocm only holds links into the installed
    # versions and has no .info directory. The version file is in
    # /opt/rocm/core, which links to the selected version.
    if(EXISTS "${ROCM_PATH}/.info/version")
        set(_rocm_version_path "${ROCM_PATH}/.info/version")
    elseif(EXISTS "${ROCM_PATH}/core/.info/version")
        set(_rocm_version_path "${ROCM_PATH}/core/.info/version")
    else()
        message(FATAL_ERROR
            "Can't determine the ROCm version: neither "
            "${ROCM_PATH}/.info/version nor ${ROCM_PATH}/core/.info/version "
            "exists. Set ROCM_PATH to the ROCm installation, or set "
            "ROCM_VERSION.")
    endif()
    file(READ "${_rocm_version_path}" _rocm_version_file)
    string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" ROCM_VERSION "${_rocm_version_file}")
    if("${ROCM_VERSION}" STREQUAL "")
        message(FATAL_ERROR
            "Can't determine the ROCm version: ${_rocm_version_path} doesn't "
            "start with a MAJOR.MINOR.PATCH version. Set ROCM_VERSION.")
    endif()
endif()
set(ROCM_VERSION "${ROCM_VERSION}" CACHE STRING "The version of ROCm to build with")

# HipFileInstall.cmake picks the package dependencies with these
hipfile_split_rocm_version("${ROCM_VERSION}" HIPFILE_ROCM_VERSION_MAJOR HIPFILE_ROCM_VERSION_MINOR)

message(STATUS "Using ROCM_VERSION: ${ROCM_VERSION}")
message(STATUS "ROCM_PATH set to: ${ROCM_PATH}")

# Report the GCC installation supplying libstdc++.
#
# Clang has no C++ standard library of its own: it scans for GCC installations
# and compiles against that GCC's libstdc++. Which one it selects depends on the
# clang build, so the C++ library in use is not obvious from the compiler name
# alone. Print it so the choice is visible in build logs.
# See `clang -v` ("Found candidate"/"Selected GCC installation").
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" -v -x c++ /dev/null -fsyntax-only
        ERROR_VARIABLE _hipfile_cxx_verbose
        OUTPUT_QUIET
        ERROR_STRIP_TRAILING_WHITESPACE
    )
    if(_hipfile_cxx_verbose MATCHES "Selected GCC installation: ([^\n]+)")
        message(STATUS "Selected GCC installation (libstdc++): ${CMAKE_MATCH_1}")
    else()
        message(STATUS "Selected GCC installation (libstdc++): <not reported>")
    endif()
    unset(_hipfile_cxx_verbose)
endif()

# Add ROCm search paths
list(APPEND CMAKE_PREFIX_PATH
    ${ROCM_PATH}/llvm
    ${ROCM_PATH}
)

# Set hipFile Install Path to the ROCm directory
# Note: CMAKE_INSTALL_PREFIX is set to a default by project().
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${ROCM_PATH}" CACHE PATH "The path where hipFile should be installed" FORCE)
endif()

# Fix library install directory to "lib" to be inline with the rest of ROCm
# Note: If testing is enabled, installing GTest calls GNUInstallDirs which will
#       set this before ROCMInstallTargets can set it.
set(CMAKE_INSTALL_LIBDIR "lib" CACHE STRING "Directory name for installed ROCm libraries")

#-----------------------------------------------------------------------------
# Import useful things for later
#-----------------------------------------------------------------------------
include(HipFileAddLibraries)

#-----------------------------------------------------------------------------
# Options
#-----------------------------------------------------------------------------

#-----------------------------------------------------------------------------
# Code coverage (via llvm-cov)
#
# Configure with Clang and HIPFILE_USE_CODE_COVERAGE set to ON, and run the
# tests. Each test writes its own .profraw file under the build directory.
# Then run `util/llvm-coverage.sh -b <build dir>`, with ROCm's llvm-profdata
# and llvm-cov (in /opt/rocm/llvm/bin) on PATH. It merges the .profraw files
# and writes coverage-report.txt (per file) and coverage-lines.txt (per
# line) in the build directory.
#-----------------------------------------------------------------------------
option(HIPFILE_USE_CODE_COVERAGE "Build with code coverage flags (llvm C++ only)" OFF)

if(HIPFILE_USE_CODE_COVERAGE AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR
        "HIPFILE_USE_CODE_COVERAGE requires Clang as the C++ compiler (CMAKE_CXX_COMPILER)")
endif()

#----------------------------------------------
# Clang "safe buffer" warnings and suggestions
#----------------------------------------------
include(HipFileClangSafeBuffers)

#----------------
# Run clang-tidy
#----------------
include(HipFileClangTidy)

#---------------------------------
# Run include-what-you-use (IWYU)
#---------------------------------
include(HipFileIWYU)

#-------------------
# Sanitizer options
#-------------------
include(HipFileSanitizers)

#------------------
# Example programs
#------------------
option(HIPFILE_INSTALL_EXAMPLES "Install example programs" ON)

#------------------
# Tool programs
#------------------
option(HIPFILE_INSTALL_TOOLS "Install tool programs" ON)

#------------------
# rocprofiler-register integration
#------------------
option(HIPFILE_ROCPROFILER_REGISTER "Enable rocprofiler-register API table registration" ON)


#------------------
# Test programs
#------------------
# Whether to install the relocatable unit-test assets (binaries + ctest files)
# so the suite can run from an installed/packaged tree. Default OFF, separate
# from the build of the tests, matching the convention used by sibling projects
# (e.g. rocprofiler-systems' ROCPROFSYS_INSTALL_TESTING). Installing the tests
# requires building them, so enabling this forces BUILD_TESTING on.
option(HIPFILE_INSTALL_TESTS "Install unit-test programs" OFF)
if(HIPFILE_INSTALL_TESTS)
    set(BUILD_TESTING ON CACHE BOOL "Build testing (forced on by HIPFILE_INSTALL_TESTS)" FORCE)
endif()

#------
# docs
#------
include(HipFileDocumentation)

#-----------------------------------------------------------------------------
# Find important packages for building the software
#-----------------------------------------------------------------------------

find_package(hsa-runtime64 CONFIG REQUIRED)
if(${hsa-runtime64_FOUND})
    message(STATUS "hsa-runtime64 found @  ${hsa-runtime64_DIR} ")
else()
    message(NOTICE "find_package did NOT find hsa-runtime64")
endif()

find_package(hip CONFIG REQUIRED)
if(${hip_FOUND})
    message(STATUS "hip found @  ${hip_DIR} ")
else()
    message(NOTICE "find_package did NOT find hip")
endif()

if(HIPFILE_ROCPROFILER_REGISTER AND HIPFILE_BUILD_AMD_DETAIL)
  find_package(
    rocprofiler-register
    REQUIRED
    HINTS
      $ENV{rocprofiler_register_ROOT}
      $ENV{ROCPROFILER_REGISTER_ROOT}
      ${CMAKE_INSTALL_PREFIX}
    PATHS
      ${ROCM_PATH})
endif()

# Find the cuFile library and headers on NVIDIA
if(HIPFILE_BUILD_NVIDIA_DETAIL)
    find_package(CUDAToolkit REQUIRED)

    if(CMAKE_VERSION VERSION_LESS "3.28")
        enable_language(CUDA)
        # Set a default architecture if not provided.
        if(NOT CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 80)
        endif()
    endif()

    find_library(CUFILE_LIBRARY cufile PATHS ${CUDAToolkit_LIBRARY_DIR})

    if(NOT CUFILE_LIBRARY)
        message(FATAL_ERROR "cuFile library not found")
    endif()
endif()

if(NOT HIPFILE_CAPABLE_DIR)
    set(HIPFILE_CAPABLE_DIR "/tmp" CACHE STRING "Directory to use for e2e tests.")
endif()

option(HIPFILE_ALLOW_SKIP_FASTPATH_TESTS
  "Skip (instead of fail) fastpath-only tests when fastpath is unavailable" OFF)

#-----------------------------------------------------------------------------
# Configure hipFile
#-----------------------------------------------------------------------------

# Add the src directory depending on the HIP platform
if(HIPFILE_BUILD_NVIDIA_DETAIL)
    add_subdirectory(src/nvidia_detail)
else()
    add_subdirectory(src/amd_detail)
endif()

# Add the testing directories
if(BUILD_TESTING)
    include(HipFileUseGTest)
    add_subdirectory(test)
endif()
if(BUILD_TESTING AND HIPFILE_BUILD_AMD_DETAIL)
    add_subdirectory(test/amd_detail)
endif()

# Add the example directory
if(HIPFILE_INSTALL_EXAMPLES)
    add_subdirectory(examples/aiscp)
    add_subdirectory(examples/api)
    add_subdirectory(examples/common)
    add_subdirectory(examples/basics)
    add_subdirectory(examples/batch)
    add_subdirectory(examples/async)
endif()

# Add tools directory
if(HIPFILE_INSTALL_TOOLS AND HIPFILE_BUILD_AMD_DETAIL)
    add_subdirectory(tools/ais-stats)
endif()


#-----------------------------------------------------------------------------
# Set up installs (must come AFTER target creation)
#-----------------------------------------------------------------------------
include(HipFileUseROCmCMake)
# Install the relocatable unit-test assets (binaries + a self-locating
# CTestTestfile.cmake) so the suite can run from an installed/packaged tree.
# Gated on HIPFILE_INSTALL_TESTS (which forces BUILD_TESTING on above, so the test
# targets exist). Must come after the test targets are created
# (add_subdirectory(test) above).
if(HIPFILE_INSTALL_TESTS)
    include(HipFileInstallTests)
endif()
include(HipFileInstall)
