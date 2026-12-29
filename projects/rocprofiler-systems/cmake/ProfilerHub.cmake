# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

include_guard(GLOBAL)

# ------------------------------------------------------------------------------
# Options
# ------------------------------------------------------------------------------

set(ROCPROFSYS_PROFILER_HUB_GIT_REPOSITORY
    "https://github.com/ROCm/rocm-systems.git"
    CACHE STRING
    "Git repository URL for profiler-hub fallback sparse checkout"
)

set(ROCPROFSYS_PROFILER_HUB_GIT_TAG
    "develop"
    CACHE STRING
    "Git ref (branch, tag or commit) for profiler-hub fallback sparse checkout; the default 'develop' is re-fetched on every configure"
)

set(ROCPROFSYS_PROFILER_HUB_GIT_SUBDIR
    "profilers/profiler-hub"
    CACHE STRING
    "Subdirectory inside the repository that contains profiler-hub"
)

option(ROCPROFSYS_PROFILER_HUB_ENABLE_LOGGING "Enable profiler-hub logging" OFF)
option(ROCPROFSYS_PROFILER_HUB_LINK_STATIC "Link profiler-hub statically" OFF)

# ------------------------------------------------------------------------------
# Resolution order:
#   1. find_package(profiler-hub) - use installed package if present
#   2. in-tree: ../../profilers/profiler-hub of this source checkout, if present
#   3. fallback: sparse checkout of ROCPROFSYS_PROFILER_HUB_GIT_SUBDIR from
#      ROCPROFSYS_PROFILER_HUB_GIT_REPOSITORY at ROCPROFSYS_PROFILER_HUB_GIT_TAG
# ------------------------------------------------------------------------------
# 1.0.0 is the first release guaranteed to contain writer API v1. Installed 0.3.0 packages
# exist without it, so they must not be accepted.
set(_PROFILER_HUB_MIN_VERSION_FLOOR "1.0.0")
set(ROCPROFSYS_PROFILER_HUB_MIN_VERSION
    "${_PROFILER_HUB_MIN_VERSION_FLOOR}"
    CACHE STRING
    "Minimum profiler-hub package version; older installs fall back to in-tree or git sources"
)

# A new default does not replace a cached value, so an existing build directory can still
# hold an older minimum. Raise it to the floor; higher values are kept.
if(ROCPROFSYS_PROFILER_HUB_MIN_VERSION VERSION_LESS _PROFILER_HUB_MIN_VERSION_FLOOR)
    message(
        STATUS
        "[profiler-hub] Raising ROCPROFSYS_PROFILER_HUB_MIN_VERSION from "
        "'${ROCPROFSYS_PROFILER_HUB_MIN_VERSION}' to ${_PROFILER_HUB_MIN_VERSION_FLOOR}"
    )
    set_property(
        CACHE ROCPROFSYS_PROFILER_HUB_MIN_VERSION
        PROPERTY VALUE "${_PROFILER_HUB_MIN_VERSION_FLOOR}"
    )
endif()

set(_PROFILER_HUB_IS_EXTERNAL FALSE)
set(_PROFILER_HUB_SOURCE_DIR "")
get_filename_component(
    _PROFILER_HUB_IN_TREE_DIR
    "${PROJECT_SOURCE_DIR}/../../profilers/profiler-hub"
    ABSOLUTE
)

# Pass the min version into find_package so an old install is skipped, not loaded.
# Not REQUIRED: we fall back to git. NO_CMAKE_PACKAGE_REGISTRY: profiler-hub's build
# trees register themselves in ~/.cmake/packages, and a stale one must not be accepted.
find_package(
    profiler-hub
    ${ROCPROFSYS_PROFILER_HUB_MIN_VERSION}
    QUIET
    NO_CMAKE_PACKAGE_REGISTRY
)

if(profiler-hub_FOUND)
    message(
        STATUS
        "[profiler-hub] Using installed package version ${profiler-hub_VERSION} from "
        "${profiler-hub_DIR}"
    )
    set(_PROFILER_HUB_IS_EXTERNAL TRUE)
elseif(EXISTS "${_PROFILER_HUB_IN_TREE_DIR}/CMakeLists.txt")
    message(STATUS "[profiler-hub] Using in-tree sources at ${_PROFILER_HUB_IN_TREE_DIR}")
    set(_PROFILER_HUB_SOURCE_DIR "${_PROFILER_HUB_IN_TREE_DIR}")
else()
    message(
        STATUS
        "[profiler-hub] find_package failed for required version ${ROCPROFSYS_PROFILER_HUB_MIN_VERSION}; "
        "therefore building from source"
    )

    find_package(Git REQUIRED)

    set(_PROFILER_HUB_ROOT "${PROJECT_BINARY_DIR}/external/profiler-hub")
    set(_PROFILER_HUB_CHECKOUT "${_PROFILER_HUB_ROOT}/src")
    set(_PROFILER_HUB_SOURCE_DIR
        "${_PROFILER_HUB_CHECKOUT}/${ROCPROFSYS_PROFILER_HUB_GIT_SUBDIR}"
    )
    set(_PROFILER_HUB_STAMP "${_PROFILER_HUB_ROOT}/.checkout.stamp")

    set(_PROFILER_HUB_TAG "${ROCPROFSYS_PROFILER_HUB_GIT_TAG}")

    set(_PROFILER_HUB_NEEDS_CHECKOUT TRUE)
    if(NOT _PROFILER_HUB_TAG STREQUAL "develop" AND EXISTS "${_PROFILER_HUB_STAMP}")
        file(READ "${_PROFILER_HUB_STAMP}" _stamp_contents)
        if(
            _stamp_contents
                STREQUAL
                "${ROCPROFSYS_PROFILER_HUB_GIT_REPOSITORY}@${_PROFILER_HUB_TAG}:${ROCPROFSYS_PROFILER_HUB_GIT_SUBDIR}"
        )
            set(_PROFILER_HUB_NEEDS_CHECKOUT FALSE)
        endif()
    endif()

    if(_PROFILER_HUB_NEEDS_CHECKOUT)
        message(
            STATUS
            "[profiler-hub] Fetching ${ROCPROFSYS_PROFILER_HUB_GIT_SUBDIR} "
            "@ ${_PROFILER_HUB_TAG} into ${_PROFILER_HUB_CHECKOUT}"
        )

        if(EXISTS "${_PROFILER_HUB_CHECKOUT}")
            file(REMOVE_RECURSE "${_PROFILER_HUB_CHECKOUT}")
        endif()
        file(MAKE_DIRECTORY "${_PROFILER_HUB_CHECKOUT}")

        execute_process(
            COMMAND ${GIT_EXECUTABLE} init ${_PROFILER_HUB_CHECKOUT}
            RESULT_VARIABLE _git_result
            ERROR_VARIABLE _git_error
        )
        if(NOT _git_result EQUAL 0)
            message(FATAL_ERROR "[profiler-hub] git init failed: ${_git_error}")
        endif()

        execute_process(
            COMMAND
                ${GIT_EXECUTABLE} remote add origin
                ${ROCPROFSYS_PROFILER_HUB_GIT_REPOSITORY}
            WORKING_DIRECTORY ${_PROFILER_HUB_CHECKOUT}
            RESULT_VARIABLE _git_result
            ERROR_VARIABLE _git_error
        )
        if(NOT _git_result EQUAL 0)
            message(FATAL_ERROR "[profiler-hub] git remote add failed: ${_git_error}")
        endif()

        # fetch (rather than clone --branch) so ROCPROFSYS_PROFILER_HUB_GIT_TAG can be
        # a branch, a tag, or a raw commit SHA; GitHub's smart-HTTP transport allows
        # fetching any reachable commit, not just named refs.
        execute_process(
            COMMAND
                ${GIT_EXECUTABLE} fetch --filter=blob:none --depth 1 origin
                ${_PROFILER_HUB_TAG}
            WORKING_DIRECTORY ${_PROFILER_HUB_CHECKOUT}
            RESULT_VARIABLE _git_result
            OUTPUT_VARIABLE _git_output
            ERROR_VARIABLE _git_error
        )
        if(NOT _git_result EQUAL 0)
            message(
                FATAL_ERROR
                "[profiler-hub] git fetch failed (${_git_result}): ${_git_error}\n${_git_output}"
            )
        endif()

        execute_process(
            COMMAND ${GIT_EXECUTABLE} sparse-checkout init --cone
            WORKING_DIRECTORY ${_PROFILER_HUB_CHECKOUT}
            RESULT_VARIABLE _git_result
            ERROR_VARIABLE _git_error
        )
        if(NOT _git_result EQUAL 0)
            message(
                FATAL_ERROR
                "[profiler-hub] sparse-checkout init failed: ${_git_error}"
            )
        endif()

        execute_process(
            COMMAND
                ${GIT_EXECUTABLE} sparse-checkout set
                ${ROCPROFSYS_PROFILER_HUB_GIT_SUBDIR}
            WORKING_DIRECTORY ${_PROFILER_HUB_CHECKOUT}
            RESULT_VARIABLE _git_result
            ERROR_VARIABLE _git_error
        )
        if(NOT _git_result EQUAL 0)
            message(
                FATAL_ERROR
                "[profiler-hub] sparse-checkout set failed: ${_git_error}"
            )
        endif()

        execute_process(
            COMMAND ${GIT_EXECUTABLE} checkout FETCH_HEAD
            WORKING_DIRECTORY ${_PROFILER_HUB_CHECKOUT}
            RESULT_VARIABLE _git_result
            ERROR_VARIABLE _git_error
        )
        if(NOT _git_result EQUAL 0)
            message(FATAL_ERROR "[profiler-hub] git checkout failed: ${_git_error}")
        endif()

        if(NOT EXISTS "${_PROFILER_HUB_SOURCE_DIR}/CMakeLists.txt")
            message(
                FATAL_ERROR
                "[profiler-hub] Sparse checkout completed but CMakeLists.txt missing at "
                "${_PROFILER_HUB_SOURCE_DIR}"
            )
        endif()

        file(
            WRITE "${_PROFILER_HUB_STAMP}"
            "${ROCPROFSYS_PROFILER_HUB_GIT_REPOSITORY}@${_PROFILER_HUB_TAG}:${ROCPROFSYS_PROFILER_HUB_GIT_SUBDIR}"
        )
    else()
        message(
            STATUS
            "[profiler-hub] Already have pin ${_PROFILER_HUB_TAG} at "
            "${_PROFILER_HUB_SOURCE_DIR}"
        )
    endif()
endif()

if(NOT _PROFILER_HUB_IS_EXTERNAL)
    set(PROFILER_HUB_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(PROFILER_HUB_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(PROFILER_HUB_ENABLE_LOGGING
        ${ROCPROFSYS_PROFILER_HUB_ENABLE_LOGGING}
        CACHE BOOL
        ""
        FORCE
    )

    add_subdirectory(
        ${_PROFILER_HUB_SOURCE_DIR}
        ${PROJECT_BINARY_DIR}/external/profiler-hub/build
    )
endif()

# Version consumed by defines.h.in. An installed package exposes it through
# find_package; a source build sets it as the VERSION property of the target
# (the project() variables stay local to profiler-hub's directory scope).
if(_PROFILER_HUB_IS_EXTERNAL)
    set(ROCPROFSYS_PROFILER_HUB_VERSION "${profiler-hub_VERSION}")
else()
    get_target_property(ROCPROFSYS_PROFILER_HUB_VERSION profiler-hub VERSION)
endif()

if(NOT ROCPROFSYS_PROFILER_HUB_VERSION MATCHES "^([0-9]+)\\.([0-9]+)\\.([0-9]+)")
    message(
        FATAL_ERROR
        "[profiler-hub] Cannot determine MAJOR.MINOR.PATCH version "
        "(found '${ROCPROFSYS_PROFILER_HUB_VERSION}')"
    )
endif()
set(ROCPROFSYS_PROFILER_HUB_VERSION_MAJOR ${CMAKE_MATCH_1})
set(ROCPROFSYS_PROFILER_HUB_VERSION_MINOR ${CMAKE_MATCH_2})
set(ROCPROFSYS_PROFILER_HUB_VERSION_PATCH ${CMAKE_MATCH_3})
message(
    STATUS
    "[profiler-hub] Building against version ${ROCPROFSYS_PROFILER_HUB_VERSION}"
)

if(ROCPROFSYS_PROFILER_HUB_LINK_STATIC)
    set(_PROFILER_HUB_SUFFIX "-static")
    message(STATUS "[profiler-hub] Linking statically")
else()
    set(_PROFILER_HUB_SUFFIX "")
endif()

if(_PROFILER_HUB_IS_EXTERNAL)
    set(_PROFILER_HUB_TARGET profiler-hub::profiler-hub${_PROFILER_HUB_SUFFIX})
else()
    set(_PROFILER_HUB_TARGET profiler-hub${_PROFILER_HUB_SUFFIX})
endif()

# ------------------------------------------------------------------------------
# Interface target
# ------------------------------------------------------------------------------

add_library(rocprofiler-systems-profiler-hub INTERFACE)
add_library(
    rocprofiler-systems::rocprofiler-systems-profiler-hub
    ALIAS rocprofiler-systems-profiler-hub
)
target_link_libraries(rocprofiler-systems-profiler-hub INTERFACE ${_PROFILER_HUB_TARGET})
target_compile_definitions(
    rocprofiler-systems-profiler-hub
    INTERFACE PROFILER_HUB_WRITER_API_VERSION=1
)

if(NOT _PROFILER_HUB_IS_EXTERNAL)
    target_include_directories(
        rocprofiler-systems-profiler-hub
        SYSTEM
        INTERFACE $<TARGET_PROPERTY:profiler-hub,INTERFACE_INCLUDE_DIRECTORIES>
    )
endif()
