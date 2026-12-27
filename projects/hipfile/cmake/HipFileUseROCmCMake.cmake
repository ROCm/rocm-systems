# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# rocm-cmake's package file adds its modules to CMAKE_MODULE_PATH, which is
# directory-scoped, so the guard can't be GLOBAL.
include_guard(DIRECTORY)

include(FetchContent)

# Use the rocm-cmake that comes with ROCm, or fetch it if there isn't
# one. The package is found as ROCmCMakeBuildTools, the name a
# superproject such as TheRock provides it under.
#
# FetchContent_Declare's FIND_PACKAGE_ARGS wouldn't help. The package
# file FetchContent_MakeAvailable() writes for fetched content, in
# CMAKE_FIND_PACKAGE_REDIRECTS_DIR, only says the package was found; it
# doesn't load rocm-cmake's modules. Instead, when rocm-cmake is
# fetched, the second find_package() below loads the fetched copy's own
# package file. That also caches ROCmCMakeBuildTools_DIR, so every
# later find_package() for it finds the same copy.
find_package(ROCmCMakeBuildTools CONFIG QUIET)
if(NOT ROCmCMakeBuildTools_FOUND)
# lint_cmake: -readability/wonkycase
    FetchContent_Declare(
        rocm-cmake
        GIT_REPOSITORY https://github.com/ROCm/rocm-cmake.git
        GIT_TAG ecc716b97c2239cff00422ed7a43cd52a0839a0e  # rocm-6.4.3
        SOURCE_SUBDIR "DISABLE ADDING TO BUILD"
        SYSTEM
    )
    FetchContent_MakeAvailable(rocm-cmake)
# lint_cmake: +readability/wonkycase
endif()

if(rocm-cmake_SOURCE_DIR)
    message(STATUS "Using fetched rocm-cmake.")
    find_package(ROCmCMakeBuildTools CONFIG REQUIRED NO_DEFAULT_PATH PATHS "${rocm-cmake_SOURCE_DIR}")
else()
    message(STATUS "Using system rocm-cmake.")
endif()
