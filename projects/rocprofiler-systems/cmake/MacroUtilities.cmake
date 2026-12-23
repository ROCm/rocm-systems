# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# include guard
include_guard(DIRECTORY)

# MacroUtilities - useful macros and functions for generic tasks
#

cmake_policy(PUSH)
cmake_policy(SET CMP0054 NEW)
cmake_policy(SET CMP0057 NEW)

include(CMakeDependentOption)
include(CMakeParseArguments)

# -----------------------------------------------------------------------
# message which handles ROCPROFSYS_QUIET_CONFIG settings
# -----------------------------------------------------------------------
#
function(ROCPROFILER_SYSTEMS_MESSAGE TYPE)
    if(NOT ROCPROFSYS_QUIET_CONFIG)
        message(${TYPE} "[rocprofiler-systems] ${ARGN}")
    endif()
endfunction()

# -----------------------------------------------------------------------
# Save a set of variables with the given prefix
# -----------------------------------------------------------------------
macro(ROCPROFILER_SYSTEMS_SAVE_VARIABLES _PREFIX)
    # parse args
    cmake_parse_arguments(
        SAVE
        "" # options
        "CONDITION" # single value args
        "VARIABLES" # multiple value args
        ${ARGN}
    )
    if(DEFINED SAVE_CONDITION AND NOT "${SAVE_CONDITION}" STREQUAL "")
        if(${SAVE_CONDITION})
            foreach(_VAR ${SAVE_VARIABLES})
                if(DEFINED ${_VAR})
                    set(${_PREFIX}_${_VAR} "${${_VAR}}")
                else()
                    message(AUTHOR_WARNING "${_VAR} is not defined")
                endif()
            endforeach()
        endif()
    else()
        foreach(_VAR ${SAVE_VARIABLES})
            if(DEFINED ${_VAR})
                set(${_PREFIX}_${_VAR} "${${_VAR}}")
            else()
                message(AUTHOR_WARNING "${_VAR} is not defined")
            endif()
        endforeach()
    endif()
    unset(SAVE_CONDITION)
    unset(SAVE_VARIABLES)
endmacro()

# -----------------------------------------------------------------------
# Restore a set of variables with the given prefix
# -----------------------------------------------------------------------
macro(ROCPROFILER_SYSTEMS_RESTORE_VARIABLES _PREFIX)
    # parse args
    cmake_parse_arguments(
        RESTORE
        "" # options
        "CONDITION" # single value args
        "VARIABLES" # multiple value args
        ${ARGN}
    )
    if(DEFINED RESTORE_CONDITION AND NOT "${RESTORE_CONDITION}" STREQUAL "")
        if(${RESTORE_CONDITION})
            foreach(_VAR ${RESTORE_VARIABLES})
                if(DEFINED ${_PREFIX}_${_VAR})
                    set(${_VAR} ${${_PREFIX}_${_VAR}})
                    unset(${_PREFIX}_${_VAR})
                else()
                    message(AUTHOR_WARNING "${_PREFIX}_${_VAR} is not defined")
                endif()
            endforeach()
        endif()
    else()
        foreach(_VAR ${RESTORE_VARIABLES})
            if(DEFINED ${_PREFIX}_${_VAR})
                set(${_VAR} ${${_PREFIX}_${_VAR}})
                unset(${_PREFIX}_${_VAR})
            else()
                message(AUTHOR_WARNING "${_PREFIX}_${_VAR} is not defined")
            endif()
        endforeach()
    endif()
    unset(RESTORE_CONDITION)
    unset(RESTORE_VARIABLES)
endmacro()

# -----------------------------------------------------------------------
# function - rocprofiler_systems_capitalize - make a string capitalized (first letter is
# capital) usage: capitalize("SHARED" CShared) message(STATUS "-- CShared is
# \"${CShared}\"") $ -- CShared is "Shared"
function(ROCPROFILER_SYSTEMS_CAPITALIZE str var)
    # make string lower
    string(TOLOWER "${str}" str)
    string(SUBSTRING "${str}" 0 1 _first)
    string(TOUPPER "${_first}" _first)
    string(SUBSTRING "${str}" 1 -1 _remainder)
    string(CONCAT str "${_first}" "${_remainder}")
    set(${var} "${str}" PARENT_SCOPE)
endfunction()

# ------------------------------------------------------------------------------#
# function rocprofiler_systems_strip_target(<TARGET> [FORCE] [EXPLICIT])
#
# Creates a post-build command which strips a binary. FORCE flag will override
#
function(ROCPROFILER_SYSTEMS_STRIP_TARGET)
    cmake_parse_arguments(STRIP "FORCE;EXPLICIT" "" "ARGS" ${ARGN})

    list(LENGTH STRIP_UNPARSED_ARGUMENTS NUM_UNPARSED)

    if(NUM_UNPARSED EQUAL 1)
        set(_TARGET "${STRIP_UNPARSED_ARGUMENTS}")
    else()
        rocprofiler_systems_message(
            FATAL_ERROR
            "rocprofiler_systems_strip_target cannot deduce target from \"${ARGN}\""
        )
    endif()

    if(NOT TARGET "${_TARGET}")
        rocprofiler_systems_message(
            FATAL_ERROR
            "rocprofiler_systems_strip_target not provided valid target: \"${_TARGET}\""
        )
    endif()

    if(CMAKE_STRIP AND (STRIP_FORCE OR ROCPROFSYS_STRIP_LIBRARIES))
        if(STRIP_EXPLICIT)
            add_custom_command(
                TARGET ${_TARGET}
                POST_BUILD
                COMMAND ${CMAKE_STRIP} ${STRIP_ARGS} $<TARGET_FILE:${_TARGET}>
                WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
                COMMENT "Stripping ${_TARGET}..."
            )
        else()
            add_custom_command(
                TARGET ${_TARGET}
                POST_BUILD
                COMMAND
                    ${CMAKE_STRIP} -w --keep-symbol="rocprofsys_init"
                    --keep-symbol="rocprofsys_finalize"
                    --keep-symbol="rocprofsys_push_trace"
                    --keep-symbol="rocprofsys_push_trace_with_args"
                    --keep-symbol="rocprofsys_pop_trace"
                    --keep-symbol="rocprofsys_push_region"
                    --keep-symbol="rocprofsys_pop_region"
                    --keep-symbol="rocprofsys_set_env" --keep-symbol="rocprofsys_set_mpi"
                    --keep-symbol="rocprofsys_reset_preload"
                    --keep-symbol="rocprofsys_set_instrumented"
                    --keep-symbol="rocprofsys_causal_*" --keep-symbol="ompt_start_tool"
                    --keep-symbol="kokkosp_*" --keep-symbol="OnLoad"
                    --keep-symbol="OnUnload" --keep-symbol="OnLoadToolProp"
                    --keep-symbol="OnUnloadTool" --keep-symbol="__libc_start_main"
                    ${STRIP_ARGS} $<TARGET_FILE:${_TARGET}>
                WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
                COMMENT "Stripping ${_TARGET}..."
            )
        endif()
    endif()
endfunction()

# ----------------------------------------------------------------------------------------#
# function rocprofiler_systems_checkout_git_submodule()
#
# Ensures a git submodule (or external repo) is checked out. If TEST_FILE exists in the
# submodule directory, returns immediately. Otherwise:
#
#   - If .gitmodules exists: runs "git submodule update --init" for the submodule.
#   - If REPO_URL is provided: clones the repo with "git clone -b REPO_BRANCH", then
#     optionally runs "git submodule update --init --recursive" when RECURSIVE is set.
#
# ARGS:
#   RECURSIVE (option)       -- add "--recursive" to git submodule update
#   RELATIVE_PATH (one)      -- path to submodule, relative to WORKING_DIRECTORY
#   WORKING_DIRECTORY (one)  -- base directory (default: PROJECT_SOURCE_DIR)
#   TEST_FILE (one)         -- file whose existence indicates checkout (default: CMakeLists.txt)
#   REPO_URL (one)          -- fallback: clone this URL when submodule dir missing
#   REPO_BRANCH (one)       -- branch for REPO_URL clone (default: master)
#   ADDITIONAL_CMDS (many)  -- extra args passed to git submodule update or clone
#
function(ROCPROFILER_SYSTEMS_CHECKOUT_GIT_SUBMODULE)
    # parse args
    cmake_parse_arguments(
        CHECKOUT
        "RECURSIVE"
        "RELATIVE_PATH;WORKING_DIRECTORY;TEST_FILE;REPO_URL;REPO_BRANCH"
        "ADDITIONAL_CMDS"
        ${ARGN}
    )

    if(NOT CHECKOUT_WORKING_DIRECTORY)
        set(CHECKOUT_WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    endif()

    if(NOT CHECKOUT_TEST_FILE)
        set(CHECKOUT_TEST_FILE "CMakeLists.txt")
    endif()

    # default assumption
    if(NOT CHECKOUT_REPO_BRANCH)
        set(CHECKOUT_REPO_BRANCH "master")
    endif()

    find_package(Git)
    set(_DIR "${CHECKOUT_WORKING_DIRECTORY}/${CHECKOUT_RELATIVE_PATH}")
    # ensure the (possibly empty) directory exists
    if(NOT EXISTS "${_DIR}")
        if(NOT CHECKOUT_REPO_URL)
            message(FATAL_ERROR "submodule directory does not exist")
        endif()
    endif()

    # if this file exists --> project has been checked out if not exists --> not been
    # checked out
    set(_TEST_FILE "${_DIR}/${CHECKOUT_TEST_FILE}")

    set(_TEST_FILE_EXISTS OFF)
    if(EXISTS "${_TEST_FILE}" AND NOT IS_DIRECTORY "${_TEST_FILE}")
        set(_TEST_FILE_EXISTS ON)
    endif()

    if(_TEST_FILE_EXISTS)
        return()
    endif()

    find_package(Git REQUIRED)

    # .gitmodules lives at the monorepo root, not under PROJECT_SOURCE_DIR, because
    # rocprofiler-systems was moved into the rocm-systems monorepo. Use git rev-parse
    # to locate the root (result cached in CMakeCache.txt after first configure run).
    if(NOT DEFINED CACHE{ROCPROFILER_SYSTEMS_GIT_TOPLEVEL})
        execute_process(
            COMMAND ${GIT_EXECUTABLE} rev-parse --show-toplevel
            WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
            OUTPUT_VARIABLE _GIT_TOPLEVEL
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _GIT_TOPLEVEL_RET
        )
        if(NOT _GIT_TOPLEVEL_RET EQUAL 0)
            message(
                FATAL_ERROR
                "Failed to determine git top-level directory. "
                "Ensure this project is inside a git repository."
            )
        endif()
        set(ROCPROFILER_SYSTEMS_GIT_TOPLEVEL
            "${_GIT_TOPLEVEL}"
            CACHE INTERNAL
            "Git top-level directory"
        )
    endif()
    set(_SUBMODULE "${ROCPROFILER_SYSTEMS_GIT_TOPLEVEL}/.gitmodules")

    set(_SUBMODULE_EXISTS OFF)
    if(EXISTS "${_SUBMODULE}" AND NOT IS_DIRECTORY "${_SUBMODULE}")
        set(_SUBMODULE_EXISTS ON)
    endif()

    set(_HAS_REPO_URL OFF)
    if(NOT "${CHECKOUT_REPO_URL}" STREQUAL "")
        set(_HAS_REPO_URL ON)
    endif()

    set(_RECURSE "")
    if(CHECKOUT_RECURSIVE)
        set(_RECURSE "--recursive")
    endif()

    # Shallow fetch: download only the pinned commit (--depth=1) instead of full
    # history. Falls back to a full fetch if shallow fails (happens when the recorded
    # SHA is not advertised by the remote, e.g. not a branch/tag tip and the server
    # has not enabled uploadpack.allowReachableSHA1InWant).
    option(
        ROCPROFSYS_GIT_SHALLOW
        "Use --depth=1 when fetching git submodules / external repos"
        ON
    )
    set(_DEPTH "")
    if(ROCPROFSYS_GIT_SHALLOW)
        set(_DEPTH "--depth=1")
    endif()

    # if the module has not been checked out
    if(NOT _TEST_FILE_EXISTS AND _SUBMODULE_EXISTS)
        # perform the checkout (shallow first; --filter is only valid for git clone)
        execute_process(
            COMMAND
                ${GIT_EXECUTABLE} submodule update --init ${_DEPTH} ${_RECURSE}
                ${CHECKOUT_ADDITIONAL_CMDS} ${CHECKOUT_RELATIVE_PATH}
            WORKING_DIRECTORY ${CHECKOUT_WORKING_DIRECTORY}
            RESULT_VARIABLE RET
        )

        # retry without --depth=1 if shallow fetch failed
        # (pinned SHA may not be reachable)
        if(RET GREATER 0 AND ROCPROFSYS_GIT_SHALLOW)
            message(
                STATUS
                "Optimized fetch of '${CHECKOUT_RELATIVE_PATH}' failed; retrying full fetch"
            )
            execute_process(
                COMMAND
                    ${GIT_EXECUTABLE} submodule update --init ${_RECURSE}
                    ${CHECKOUT_ADDITIONAL_CMDS} ${CHECKOUT_RELATIVE_PATH}
                WORKING_DIRECTORY ${CHECKOUT_WORKING_DIRECTORY}
                RESULT_VARIABLE RET
            )
        endif()

        # check the return code
        if(RET GREATER 0)
            set(_CMD
                "${GIT_EXECUTABLE} submodule update --init ${_RECURSE}
                ${CHECKOUT_ADDITIONAL_CMDS} ${CHECKOUT_RELATIVE_PATH}"
            )
            message(STATUS "function(rocprofiler_systems_checkout_git_submodule) failed.")
            message(FATAL_ERROR "Command: \"${_CMD}\"")
        else()
            set(_TEST_FILE_EXISTS ON)
        endif()
    endif()

    if(NOT _TEST_FILE_EXISTS AND _HAS_REPO_URL)
        message(
            STATUS
            "Checking out '${CHECKOUT_REPO_URL}' @ '${CHECKOUT_REPO_BRANCH}'..."
        )

        # remove the existing directory
        if(EXISTS "${_DIR}")
            execute_process(COMMAND ${CMAKE_COMMAND} -E remove_directory ${_DIR})
        endif()

        # perform the checkout (shallow first)
        execute_process(
            COMMAND
                ${GIT_EXECUTABLE} clone ${_DEPTH} -b ${CHECKOUT_REPO_BRANCH}
                ${CHECKOUT_ADDITIONAL_CMDS} ${CHECKOUT_REPO_URL} ${CHECKOUT_RELATIVE_PATH}
            WORKING_DIRECTORY ${CHECKOUT_WORKING_DIRECTORY}
            RESULT_VARIABLE RET
        )

        # retry without --depth=1 if shallow clone failed
        if(RET GREATER 0 AND ROCPROFSYS_GIT_SHALLOW)
            message(
                STATUS
                "Optimized clone of '${CHECKOUT_REPO_URL}' failed; retrying full clone"
            )
            if(EXISTS "${_DIR}")
                execute_process(COMMAND ${CMAKE_COMMAND} -E remove_directory ${_DIR})
            endif()
            execute_process(
                COMMAND
                    ${GIT_EXECUTABLE} clone -b ${CHECKOUT_REPO_BRANCH}
                    ${CHECKOUT_ADDITIONAL_CMDS} ${CHECKOUT_REPO_URL}
                    ${CHECKOUT_RELATIVE_PATH}
                WORKING_DIRECTORY ${CHECKOUT_WORKING_DIRECTORY}
                RESULT_VARIABLE RET
            )
        endif()

        # perform the submodule update (shallow; --filter is only valid for git clone)
        if(CHECKOUT_RECURSIVE AND EXISTS "${_DIR}" AND IS_DIRECTORY "${_DIR}")
            execute_process(
                COMMAND ${GIT_EXECUTABLE} submodule update --init ${_DEPTH} ${_RECURSE}
                WORKING_DIRECTORY ${_DIR}
                RESULT_VARIABLE RET
            )
            if(RET GREATER 0 AND ROCPROFSYS_GIT_SHALLOW)
                execute_process(
                    COMMAND ${GIT_EXECUTABLE} submodule update --init ${_RECURSE}
                    WORKING_DIRECTORY ${_DIR}
                    RESULT_VARIABLE RET
                )
            endif()
        endif()

        # check the return code
        if(RET GREATER 0)
            set(_CMD
                "${GIT_EXECUTABLE} clone -b ${CHECKOUT_REPO_BRANCH}
                ${CHECKOUT_ADDITIONAL_CMDS} ${CHECKOUT_REPO_URL} ${CHECKOUT_RELATIVE_PATH}"
            )
            message(STATUS "function(rocprofiler_systems_checkout_git_submodule) failed.")
            message(FATAL_ERROR "Command: \"${_CMD}\"")
        else()
            set(_TEST_FILE_EXISTS ON)
        endif()
    endif()

    if(NOT EXISTS "${_TEST_FILE}" OR NOT _TEST_FILE_EXISTS)
        message(
            FATAL_ERROR
            "Error checking out submodule: '${CHECKOUT_RELATIVE_PATH}' to '${_DIR}'"
        )
    endif()
endfunction()

# ----------------------------------------------------------------------------------------#
# try to find a package quietly
#
function(ROCPROFILER_SYSTEMS_TEST_FIND_PACKAGE PACKAGE_NAME OUTPUT_VAR)
    cmake_parse_arguments(PACKAGE "" "" "UNSET" ${ARGN})
    find_package(${PROJECT_NAME} QUIET ${PACKAGE_UNPARSED_ARGUMENTS})
    if(NOT ${PROJECT_NAME}_FOUND)
        set(${OUTPUT_VAR} OFF PARENT_SCOPE)
    else()
        set(${OUTPUT_VAR} ON PARENT_SCOPE)
    endif()
    foreach(_ARG ${PACKAGE_UNSET} FIND_PACKAGE_MESSAGE_DETAILS_${PROJECT_NAME})
        unset(${_ARG} CACHE)
    endforeach()
endfunction()

# ----------------------------------------------------------------------------------------#
# macro to add an interface lib
#
macro(ROCPROFILER_SYSTEMS_ADD_INTERFACE_LIBRARY _TARGET)
    add_library(${_TARGET} INTERFACE)
    add_library(${PROJECT_NAME}::${_TARGET} ALIAS ${_TARGET})
    install(
        TARGETS ${_TARGET}
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
        COMPONENT core
        EXPORT ${PROJECT_NAME}-interface-targets
        OPTIONAL
    )
    if(NOT "${ARGN}" STREQUAL "")
        set_property(
            GLOBAL
            APPEND
            PROPERTY
                ${PROJECT_NAME}_CMAKE_INTERFACE_DOC
                    "${PROJECT_NAME}::${_TARGET}` | ${ARGN} |"
        )
    endif()
endmacro()

# ----------------------------------------------------------------------------------------#
# function install_public_headers(<header>...) stage public headers into the build tree and
# install them.
#
# Each header is copied to ${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_INCLUDEDIR}/, keeping its
# path relative to the calling directory, so an uninstalled build tree presents the same
# include layout as an install. The same headers are then installed.
#
function(ROCPROFILER_SYSTEMS_INSTALL_PUBLIC_HEADERS)
    foreach(_HEADER ${ARGN})
        string(
            REPLACE
            "${CMAKE_CURRENT_SOURCE_DIR}/"
            "${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_INCLUDEDIR}/"
            _DEST
            "${_HEADER}"
        )
        configure_file("${_HEADER}" "${_DEST}" COPYONLY)
    endforeach()

    install(
        FILES ${ARGN}
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME}
        COMPONENT core
    )
endfunction()

# -----------------------------------------------------------------------
# function add_feature(<NAME> <DOCSTRING>) Add a project feature, whose activation is
# specified by the existence of the variable <NAME>, to the list of enabled/disabled
# features, plus a docstring describing the feature
#
function(ROCPROFILER_SYSTEMS_ADD_FEATURE _var _description)
    set(EXTRA_DESC "")
    foreach(currentArg ${ARGN})
        if(
            NOT "${currentArg}" STREQUAL "${_var}"
            AND NOT "${currentArg}" STREQUAL "${_description}"
            AND NOT "${currentArg}" STREQUAL "CMAKE_DEFINE"
            AND NOT "${currentArg}" STREQUAL "DOC"
        )
            set(EXTRA_DESC "${EXTA_DESC}${currentArg}")
        endif()
    endforeach()

    set_property(GLOBAL APPEND PROPERTY ${PROJECT_NAME}_FEATURES ${_var})
    set_property(GLOBAL PROPERTY ${_var}_DESCRIPTION "${_description}${EXTRA_DESC}")

    if("CMAKE_DEFINE" IN_LIST ARGN)
        set_property(
            GLOBAL
            APPEND
            PROPERTY ${PROJECT_NAME}_CMAKE_DEFINES "${_var} @${_var}@"
        )
        if(ROCPROFSYS_BUILD_DOCS)
            set_property(
                GLOBAL
                APPEND
                PROPERTY
                    ${PROJECT_NAME}_CMAKE_OPTIONS_DOC
                        "${_var}` | ${_description}${EXTRA_DESC} |"
            )
        endif()
    elseif("DOC" IN_LIST ARGN AND ROCPROFSYS_BUILD_DOCS)
        set_property(
            GLOBAL
            APPEND
            PROPERTY
                ${PROJECT_NAME}_CMAKE_OPTIONS_DOC
                    "${_var}` | ${_description}${EXTRA_DESC} |"
        )
    endif()
endfunction()

# ----------------------------------------------------------------------------------------#
# function add_option(<OPTION_NAME> <DOCSRING> <DEFAULT_SETTING> [NO_FEATURE]) Add an
# option and add as a feature if NO_FEATURE is not provided
#
function(ROCPROFILER_SYSTEMS_ADD_OPTION _NAME _MESSAGE _DEFAULT)
    option(${_NAME} "${_MESSAGE}" ${_DEFAULT})
    if("NO_FEATURE" IN_LIST ARGN)
        mark_as_advanced(${_NAME})
    else()
        rocprofiler_systems_add_feature(${_NAME} "${_MESSAGE}")
        if(ROCPROFSYS_BUILD_DOCS)
            set_property(
                GLOBAL
                APPEND
                PROPERTY ${PROJECT_NAME}_CMAKE_OPTIONS_DOC "${_NAME}` | ${_MESSAGE} |"
            )
        endif()
    endif()
    if("ADVANCED" IN_LIST ARGN)
        mark_as_advanced(${_NAME})
    endif()
    if("CMAKE_DEFINE" IN_LIST ARGN)
        set_property(GLOBAL APPEND PROPERTY ${PROJECT_NAME}_CMAKE_DEFINES ${_NAME})
    endif()
endfunction()

# ----------------------------------------------------------------------------------------#
# function rocprofiler_systems_add_cache_option(<OPTION_NAME> <DOCSRING> <TYPE>
# <DEFAULT_VALUE> [NO_FEATURE] [ADVANCED] [CMAKE_DEFINE])
#
function(ROCPROFILER_SYSTEMS_ADD_CACHE_OPTION _NAME _MESSAGE _TYPE _DEFAULT)
    set(_FORCE)
    if("FORCE" IN_LIST ARGN)
        set(_FORCE FORCE)
    endif()

    set(${_NAME} "${_DEFAULT}" CACHE ${_TYPE} "${_MESSAGE}" ${_FORCE})

    if("NO_FEATURE" IN_LIST ARGN)
        mark_as_advanced(${_NAME})
    else()
        rocprofiler_systems_add_feature(${_NAME} "${_MESSAGE}")

        if(ROCPROFSYS_BUILD_DOCS)
            set_property(
                GLOBAL
                APPEND
                PROPERTY ${PROJECT_NAME}_CMAKE_OPTIONS_DOC "${_NAME}` | ${_MESSAGE} |"
            )
        endif()
    endif()

    if("ADVANCED" IN_LIST ARGN)
        mark_as_advanced(${_NAME})
    endif()

    if("CMAKE_DEFINE" IN_LIST ARGN)
        set_property(GLOBAL APPEND PROPERTY ${PROJECT_NAME}_CMAKE_DEFINES ${_NAME})
    endif()
endfunction()

# ----------------------------------------------------------------------------------------#
# function rocprofiler_systems_add_tristate_option(<OPTION_NAME> <DOCSRING>
# <DEFAULT_VALUE> [NO_FEATURE] [ADVANCED] [CMAKE_DEFINE])
#
# Add an option whose value is ON, OFF, or AUTO, where AUTO means "enable when the
# dependency is available, otherwise skip quietly" and ON means "enable, and fail
# configure when the dependency is missing". Pair with
# rocprofiler_systems_resolve_tristate_option() where the value is consumed; the cache
# entry itself is left holding whatever the user passed.
#
function(ROCPROFILER_SYSTEMS_ADD_TRISTATE_OPTION _NAME _MESSAGE _DEFAULT)
    rocprofiler_systems_add_cache_option(
        ${_NAME}
        "${_MESSAGE}"
        STRING
        "${_DEFAULT}"
        ${ARGN}
    )
    set_property(CACHE ${_NAME} PROPERTY STRINGS ON OFF AUTO)
endfunction()

# ----------------------------------------------------------------------------------------#
# function rocprofiler_systems_resolve_tristate_option(<OPTION_NAME> <OUTPUT_VARIABLE>)
#
# Normalize a tri-state option into exactly ON, OFF, or AUTO and store it in
# <OUTPUT_VARIABLE>, so callers can compare with STREQUAL instead of repeating the
# boolean spellings CMake accepts. Anything outside the three states is a hard error:
# a typo such as -DROCPROFSYS_USE_XYZ=AUTOO would otherwise silently behave like OFF.
#
function(ROCPROFILER_SYSTEMS_RESOLVE_TRISTATE_OPTION _NAME _OUTPUT_VARIABLE)
    string(TOUPPER "${${_NAME}}" _value)

    if(_value STREQUAL "TRUE" OR _value STREQUAL "1")
        set(_value "ON")
    elseif(_value STREQUAL "FALSE" OR _value STREQUAL "0")
        set(_value "OFF")
    endif()

    if(
        NOT _value STREQUAL "ON"
        AND NOT _value STREQUAL "OFF"
        AND NOT _value STREQUAL "AUTO"
    )
        message(FATAL_ERROR "${_NAME} must be ON, OFF, or AUTO, got '${${_NAME}}'")
    endif()

    set(${_OUTPUT_VARIABLE} "${_value}" PARENT_SCOPE)
endfunction()

# ----------------------------------------------------------------------------------------#
# function rocprofiler_systems_report_feature_changes() :: print changes in features
#
function(ROCPROFILER_SYSTEMS_REPORT_FEATURE_CHANGES)
    get_property(_features GLOBAL PROPERTY ${PROJECT_NAME}_FEATURES)
    if(NOT "${_features}" STREQUAL "")
        list(REMOVE_DUPLICATES _features)
        list(SORT _features)
    endif()
    foreach(_feature ${_features})
        if("${ARGN}" STREQUAL "")
            rocprofiler_systems_watch_for_change(${_feature})
        elseif("${_feature}" IN_LIST ARGN)
            rocprofiler_systems_watch_for_change(${_feature})
        endif()
    endforeach()
endfunction()

# ----------------------------------------------------------------------------------------#
# function print_enabled_features() Print enabled  features plus their docstrings.
#
function(ROCPROFILER_SYSTEMS_PRINT_ENABLED_FEATURES)
    set(_basemsg "The following features are defined/enabled (+):")
    set(_currentFeatureText "${_basemsg}")
    get_property(_features GLOBAL PROPERTY ${PROJECT_NAME}_FEATURES)
    if(NOT "${_features}" STREQUAL "")
        list(REMOVE_DUPLICATES _features)
        list(SORT _features)
    endif()
    foreach(_feature ${_features})
        if(${_feature})
            # add feature to text
            set(_currentFeatureText "${_currentFeatureText}\n     ${_feature}")
            # get description
            get_property(_desc GLOBAL PROPERTY ${_feature}_DESCRIPTION)
            # print description, if not standard ON/OFF, print what is set to
            if(_desc)
                if(
                    NOT "${${_feature}}" STREQUAL "ON"
                    AND NOT "${${_feature}}" STREQUAL "TRUE"
                )
                    set(_currentFeatureText
                        "${_currentFeatureText}: ${_desc} -- [\"${${_feature}}\"]"
                    )
                else()
                    string(
                        REGEX REPLACE
                        "^${PROJECT_NAME}_USE_"
                        ""
                        _feature_tmp
                        "${_feature}"
                    )
                    string(TOLOWER "${_feature_tmp}" _feature_tmp_l)
                    rocprofiler_systems_capitalize("${_feature_tmp}" _feature_tmp_c)
                    foreach(_var _feature _feature_tmp _feature_tmp_l _feature_tmp_c)
                        set(_ver "${${${_var}}_VERSION}")
                        if(NOT "${_ver}" STREQUAL "")
                            set(_desc "${_desc} -- [found version ${_ver}]")
                            break()
                        endif()
                        unset(_ver)
                    endforeach()
                    set(_currentFeatureText "${_currentFeatureText}: ${_desc}")
                endif()
                set(_desc NOTFOUND)
            endif()
        endif()
    endforeach()

    if(NOT "${_currentFeatureText}" STREQUAL "${_basemsg}")
        message(STATUS "${_currentFeatureText}\n")
    endif()
endfunction()

# ----------------------------------------------------------------------------------------#
# function print_disabled_features() Print disabled features plus their docstrings.
#
function(ROCPROFILER_SYSTEMS_PRINT_DISABLED_FEATURES)
    set(_basemsg "The following features are NOT defined/enabled (-):")
    set(_currentFeatureText "${_basemsg}")
    get_property(_features GLOBAL PROPERTY ${PROJECT_NAME}_FEATURES)
    if(NOT "${_features}" STREQUAL "")
        list(REMOVE_DUPLICATES _features)
        list(SORT _features)
    endif()
    foreach(_feature ${_features})
        if(NOT ${_feature})
            set(_currentFeatureText "${_currentFeatureText}\n     ${_feature}")

            get_property(_desc GLOBAL PROPERTY ${_feature}_DESCRIPTION)

            if(_desc)
                set(_currentFeatureText "${_currentFeatureText}: ${_desc}")
                set(_desc NOTFOUND)
            endif(_desc)
        endif()
    endforeach(_feature)

    if(NOT "${_currentFeatureText}" STREQUAL "${_basemsg}")
        message(STATUS "${_currentFeatureText}\n")
    endif()
endfunction()

# ----------------------------------------------------------------------------------------#
# function print_features() Print all features plus their docstrings.
#
function(ROCPROFILER_SYSTEMS_PRINT_FEATURES)
    rocprofiler_systems_report_feature_changes()
    rocprofiler_systems_print_enabled_features()
    rocprofiler_systems_print_disabled_features()
endfunction()

# ----------------------------------------------------------------------------
# function check_rocminfo()
# Searches for a given regex in the output of rocminfo, returns true if found, false otherwise.
# By default, returns a boolean, but if GET_OUTPUT is present, returns the output of rocminfo with the regex applied
#
# ARGS:
#   _REGEX: The regex to search for
#   _RESULT_VARIABLE: The variable to store the result
#   GET_OUTPUT: If present, return the output of rocminfo
#
# Returns:
#   Default: true if the regex is found, false otherwise
#   GET_OUTPUT: output of rocminfo is returned in _RESULT_VARIABLE (empty string if error)
#       Note: If regex empty, it is ignored
#
function(CHECK_ROCMINFO _REGEX _RESULT_VARIABLE)
    cmake_parse_arguments(ARG "GET_OUTPUT" "" "" ${ARGN})
    find_program(
        rocminfo_EXECUTABLE
        NAMES rocminfo
        HINTS ${ROCM_PATH} ${ROCmVersion_DIR} /opt/rocm
        PATHS ${ROCM_PATH} ${ROCmVersion_DIR} /opt/rocm
        PATH_SUFFIXES bin
    )

    if(NOT DEFINED ARG_GET_OUTPUT AND _REGEX STREQUAL "")
        message(FATAL_ERROR "Regex is empty, but GET_OUTPUT is not defined")
    endif()

    set(_result FALSE)
    set(_failure FALSE)

    if(rocminfo_EXECUTABLE)
        execute_process(
            COMMAND ${rocminfo_EXECUTABLE}
            RESULT_VARIABLE rocminfo_RET
            OUTPUT_VARIABLE rocminfo_OUTPUT
            ERROR_VARIABLE rocminfo_ERROR
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_STRIP_TRAILING_WHITESPACE
        )

        if(rocminfo_RET EQUAL 0)
            if(NOT _REGEX STREQUAL "")
                string(REGEX MATCHALL "${_REGEX}" rocminfo_OUTPUT "${rocminfo_OUTPUT}")
                if(rocminfo_OUTPUT)
                    set(_result TRUE)
                endif()
            endif()
        else()
            message(
                AUTHOR_WARNING
                "${rocminfo_EXECUTABLE} failed with error code ${rocminfo_RET}\nstderr:\n${rocminfo_ERROR}\nstdout:\n${rocminfo_OUTPUT}"
            )
            set(_failure TRUE)
        endif()
    else()
        message(AUTHOR_WARNING "rocminfo not found")
        set(_failure TRUE)
    endif()

    if(ARG_GET_OUTPUT)
        if(NOT _failure)
            set(${_RESULT_VARIABLE} "${rocminfo_OUTPUT}" PARENT_SCOPE)
        else()
            set(${_RESULT_VARIABLE} "" PARENT_SCOPE)
        endif()
        return()
    endif()

    set(${_RESULT_VARIABLE} ${_result} PARENT_SCOPE)
endfunction()

# ----------------------------------------------------------------------------------------#
# function rocprofiler_systems_get_gfx_archs()
# If a regex is provided, it will be used to filter the architectures.
# Otherwise, all architectures will be returned.
#
# Arguments:
#   _VAR      - Output variable to store detected architectures
#   ECHO      - If present, print detected architectures to console
#   PREFIX    - Prefix for echo message (default: [${PROJECT_NAME}])
#   DELIM     - Delimiter between architectures (default: ", ")
#   GFX_MATCH - Regex to filter architectures
#
function(ROCPROFILER_SYSTEMS_GET_GFX_ARCHS _VAR)
    cmake_parse_arguments(ARG "ECHO" "PREFIX;DELIM;GFX_MATCH" "" ${ARGN})

    if(NOT DEFINED ARG_DELIM)
        set(ARG_DELIM ", ")
    endif()

    if(NOT DEFINED ARG_PREFIX)
        set(ARG_PREFIX "[${PROJECT_NAME}] ")
    endif()

    # Match only "Name:" lines to avoid matching gfx in marketing names/descriptions.
    check_rocminfo("Name:[ \t]+gfx[0-9A-Fa-f]+(-[A-Za-z]+)?" _RAW_GFXINFO GET_OUTPUT)
    if(NOT _RAW_GFXINFO)
        message(AUTHOR_WARNING "Could not get system architectures")
        return()
    endif()

    # Extract just the gfx architecture from each "Name: gfxXXXX" match
    set(_GFXINFO "")
    foreach(_match IN LISTS _RAW_GFXINFO)
        string(REGEX MATCH "gfx[0-9A-Fa-f]+(-[A-Za-z]+)?" _arch "${_match}")
        if(_arch)
            list(APPEND _GFXINFO "${_arch}")
        endif()
    endforeach()

    list(REMOVE_ITEM _GFXINFO "gfx000")
    list(REMOVE_DUPLICATES _GFXINFO)

    # Filter architectures if GFX_MATCH regex is provided
    if(DEFINED ARG_GFX_MATCH)
        set(_FILTERED_GFXINFO "")
        foreach(_arch IN LISTS _GFXINFO)
            if(_arch MATCHES "${ARG_GFX_MATCH}")
                list(APPEND _FILTERED_GFXINFO "${_arch}")
            endif()
        endforeach()
        set(_GFXINFO "${_FILTERED_GFXINFO}")
    endif()

    # Echo detected architectures if requested
    if(ARG_ECHO)
        string(REPLACE ";" "${ARG_DELIM}" _GFXINFO_ECHO "${_GFXINFO}")
        if(DEFINED ARG_GFX_MATCH)
            message(
                STATUS
                "${ARG_PREFIX}System architectures (filtered: ${ARG_GFX_MATCH}): ${_GFXINFO_ECHO}"
            )
        else()
            message(STATUS "${ARG_PREFIX}System architectures: ${_GFXINFO_ECHO}")
        endif()
    endif()

    set(${_VAR} "${_GFXINFO}" PARENT_SCOPE)
endfunction()

# ----------------------------------------------------------------------------------------#
# this function is provided to easily select which files use alternative compiler:
#
# GLOBAL      --> all files TARGET      --> all files in a target SOURCE      --> specific
# source files DIRECTORY   --> all files in directory PROJECT     --> all files/targets in
# a project/subproject
#
function(rocprofiler_systems_custom_compilation)
    cmake_parse_arguments(
        COMP
        "GLOBAL;PROJECT"
        "COMPILER"
        "DIRECTORY;TARGET;SOURCE"
        ${ARGN}
    )

    # find rocprof-sys-launch-compiler
    find_program(
        ROCPROFSYS_COMPILE_LAUNCHER
        NAMES rocprof-sys-launch-compiler
        HINTS ${PROJECT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}
        PATHS ${PROJECT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}
        PATH_SUFFIXES scripts bin
    )

    message(STATUS "rocprof_sys_compile_launcher: ${ROCPROFSYS_COMPILE_LAUNCHER}")

    if(NOT COMP_COMPILER)
        message(
            FATAL_ERROR
            "rocprof_sys_custom_compilation not provided COMPILER argument"
        )
    endif()

    if(NOT ROCPROFSYS_COMPILE_LAUNCHER)
        message(
            FATAL_ERROR
            "rocprofiler-systems could not find 'rocprof-sys-launch-compiler'. Please set '-DROCPROFSYS_COMPILE_LAUNCHER=/path/to/launcher'"
        )
    endif()

    if(COMP_GLOBAL)
        # if global, don't bother setting others
        set_property(
            GLOBAL
            PROPERTY
                RULE_LAUNCH_COMPILE
                    "${ROCPROFSYS_COMPILE_LAUNCHER} ${COMP_COMPILER} ${CMAKE_CXX_COMPILER}"
        )
        set_property(
            GLOBAL
            PROPERTY
                RULE_LAUNCH_LINK
                    "${ROCPROFSYS_COMPILE_LAUNCHER} ${COMP_COMPILER} ${CMAKE_CXX_COMPILER}"
        )
    else()
        foreach(_TYPE PROJECT DIRECTORY TARGET SOURCE)
            # make project/subproject scoping easy, e.g.
            # rocprofiler_systems_custom_compilation(PROJECT) after project(...)
            if("${_TYPE}" STREQUAL "PROJECT" AND COMP_${_TYPE})
                list(APPEND COMP_DIRECTORY ${PROJECT_SOURCE_DIR})
                unset(COMP_${_TYPE})
            endif()
            # set the properties if defined
            if(COMP_${_TYPE})
                foreach(_VAL ${COMP_${_TYPE}})
                    set_property(
                        ${_TYPE}
                        ${_VAL}
                        PROPERTY
                            RULE_LAUNCH_COMPILE
                                "${ROCPROFSYS_COMPILE_LAUNCHER} ${COMP_COMPILER} ${CMAKE_CXX_COMPILER}"
                    )
                    set_property(
                        ${_TYPE}
                        ${_VAL}
                        PROPERTY
                            RULE_LAUNCH_LINK
                                "${ROCPROFSYS_COMPILE_LAUNCHER} ${COMP_COMPILER} ${CMAKE_CXX_COMPILER}"
                    )
                endforeach()
            endif()
        endforeach()
    endif()
endfunction()

function(ROCPROFILER_SYSTEMS_WATCH_FOR_CHANGE _var)
    list(LENGTH ARGN _NUM_EXTRA_ARGS)
    if(_NUM_EXTRA_ARGS EQUAL 1)
        set(_VAR ${ARGN})
    else()
        set(_VAR)
    endif()

    macro(update_var _VAL)
        if(_VAR)
            set(${_VAR} ${_VAL} PARENT_SCOPE)
        endif()
    endmacro()

    update_var(OFF)

    set(_rocprofiler_systems_watch_var_name ROCPROFSYS_WATCH_VALUE_${_var})
    if(DEFINED ${_rocprofiler_systems_watch_var_name})
        if("${${_var}}" STREQUAL "${${_rocprofiler_systems_watch_var_name}}")
            return()
        else()
            rocprofiler_systems_message(
                STATUS
                "${_var} changed :: ${${_rocprofiler_systems_watch_var_name}} --> ${${_var}}"
            )
            update_var(ON)
        endif()
    else()
        if(NOT "${${_var}}" STREQUAL "")
            rocprofiler_systems_message(STATUS "${_var} :: ${${_var}}")
            update_var(ON)
        endif()
    endif()

    # store the value for the next run
    set(${_rocprofiler_systems_watch_var_name}
        "${${_var}}"
        CACHE INTERNAL
        "Last value of ${_var}"
        FORCE
    )
endfunction()

function(ROCPROFILER_SYSTEMS_DIRECTORY)
    cmake_parse_arguments(
        F
        "MKDIR;FAIL;FORCE"
        "PREFIX;OUTPUT_VARIABLE;WORKING_DIRECTORY"
        "PATHS"
        ${ARGN}
    )

    if(F_PREFIX AND NOT IS_ABSOLUTE "${F_PREFIX}")
        if(F_WORKING_DIRECTORY)
            rocprofiler_systems_message(
                STATUS
                "PREFIX was specified as a relative path, using working directory + prefix :: '${F_WORKING_DIRECTORY}/${F_PREFIX}'..."
            )
            set(F_PREFIX ${F_WORKING_DIRECTORY}/${F_PREFIX})
        else()
            rocprofiler_systems_message(
                FATAL_ERROR
                "PREFIX was specified but it is not an absolute path: ${F_PREFIX}"
            )
        endif()
    endif()

    if(NOT F_WORKING_DIRECTORY)
        set(F_WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
    endif()

    foreach(_PATH ${F_PREFIX} ${F_PATHS})
        if(F_PREFIX AND NOT "${_PATH}" STREQUAL "${F_PREFIX}")
            # if path is relative, set to prefix + path
            if(NOT IS_ABSOLUTE "${_PATH}")
                set(_PATH ${F_PREFIX}/${_PATH})
            endif()
            list(APPEND _OUTPUT_VAR ${_PATH})
        elseif(NOT F_PREFIX)
            list(APPEND _OUTPUT_VAR ${_PATH})
        endif()

        if(NOT EXISTS "${_PATH}" AND F_FAIL)
            rocprofiler_systems_message(FATAL_ERROR "Directory '${_PATH}' does not exist")
        elseif(NOT IS_DIRECTORY "${_PATH}" AND F_FAIL)
            rocprofiler_systems_message(FATAL_ERROR
                "'${_PATH}' exists but is not a directory"
            )
        elseif(NOT EXISTS "${_PATH}" AND F_MKDIR)
            execute_process(
                COMMAND ${CMAKE_COMMAND} -E make_directory ${_PATH}
                WORKING_DIRECTORY ${F_WORKING_DIRECTORY}
            )
        elseif(EXISTS "${_PATH}" AND NOT IS_DIRECTORY "${_PATH}" AND F_MKDIR)
            if(F_FORCE)
                execute_process(
                    COMMAND ${CMAKE_COMMAND} -E rm ${_PATH}
                    WORKING_DIRECTORY ${F_WORKING_DIRECTORY}
                )
            endif()
            execute_process(
                COMMAND ${CMAKE_COMMAND} -E make_directory ${_PATH}
                WORKING_DIRECTORY ${F_WORKING_DIRECTORY}
            )
        endif()
    endforeach()

    if(F_OUTPUT_VARIABLE)
        set(${F_OUTPUT_VARIABLE} "${_OUTPUT_VAR}" PARENT_SCOPE)
    endif()
endfunction()

function(ROCPROFILER_SYSTEMS_CHECK_PYTHON_DIRS_AND_VERSIONS)
    cmake_parse_arguments(F "FAIL;UNSET" "RESULT_VARIABLE;OUTPUT_VARIABLE" "" ${ARGN})

    list(LENGTH ROCPROFSYS_PYTHON_VERSIONS _NUM_PYTHON_VERSIONS)
    list(LENGTH ROCPROFSYS_PYTHON_ROOT_DIRS _NUM_PYTHON_ROOT_DIRS)

    if(NOT _NUM_PYTHON_VERSIONS EQUAL _NUM_PYTHON_ROOT_DIRS)
        set(_RET 1)
    else()
        set(_RET 0)
        if(F_OUTPUT_VARIABLE)
            set(${F_OUTPUT_VARIABLE} ${_NUM_PYTHON_VERSIONS} PARENT_SCOPE)
        endif()
    endif()

    if(F_RESULT_VARIABLE)
        set(${F_RESULT_VARIABLE} ${_RET} PARENT_SCOPE)
    endif()

    if(NOT ${_RET} EQUAL 0)
        if(F_FAIL)
            rocprofiler_systems_message(
                WARNING
                "Error! Number of python versions  : ${_NUM_PYTHON_VERSIONS}. VERSIONS :: ${ROCPROFSYS_PYTHON_VERSIONS}"
            )
            rocprofiler_systems_message(
                WARNING
                "Error! Number of python root directories : ${_NUM_PYTHON_ROOT_DIRS}. ROOT DIRS :: ${ROCPROFSYS_PYTHON_ROOT_DIRS}"
            )
            rocprofiler_systems_message(
                FATAL_ERROR
                "Error! Number of python versions != number of python root directories"
            )
        elseif(F_UNSET)
            unset(ROCPROFSYS_PYTHON_VERSIONS CACHE)
            unset(ROCPROFSYS_PYTHON_ROOT_DIRS CACHE)
            if(F_OUTPUT_VARIABLE)
                set(${F_OUTPUT_VARIABLE} 0)
            endif()
        endif()
    endif()
endfunction()

# ----------------------------------------------------------------------------
# Console scripts
#
function(ROCPROFILER_SYSTEMS_PYTHON_CONSOLE_SCRIPT SCRIPT_NAME SCRIPT_SUBMODULE)
    set(options)
    set(args VERSION ROOT_DIR)
    set(kwargs)
    cmake_parse_arguments(ARG "${options}" "${args}" "${kwargs}" ${ARGN})

    if(ARG_VERSION AND ARG_ROOT_DIR)
        set(Python3_ROOT_DIR "${ARG_ROOT_DIR}")
        find_package(Python3 ${ARG_VERSION} EXACT QUIET MODULE COMPONENTS Interpreter)
        set(PYTHON_EXECUTABLE "${Python3_EXECUTABLE}")
        configure_file(
            ${PROJECT_SOURCE_DIR}/cmake/Templates/console-script.in
            ${PROJECT_BINARY_DIR}/bin/${SCRIPT_NAME}-${ARG_VERSION}
            @ONLY
        )

        if(CMAKE_INSTALL_PYTHONDIR)
            install(
                PROGRAMS ${PROJECT_BINARY_DIR}/bin/${SCRIPT_NAME}-${ARG_VERSION}
                DESTINATION ${CMAKE_INSTALL_BINDIR}
                COMPONENT python
                OPTIONAL
            )
        endif()

        if(ROCPROFSYS_BUILD_TESTING OR ROCPROFSYS_BUILD_PYTHON)
            add_test(
                NAME ${SCRIPT_NAME}-console-script-test-${ARG_VERSION}
                COMMAND ${PROJECT_BINARY_DIR}/bin/${SCRIPT_NAME}-${ARG_VERSION} --help
                WORKING_DIRECTORY ${PROJECT_BINARY_DIR}
            )
            set_tests_properties(
                ${SCRIPT_NAME}-console-script-test-${ARG_VERSION}
                PROPERTIES LABELS "python;python-${ARG_VERSION};console-script"
            )
            add_test(
                NAME ${SCRIPT_NAME}-generic-console-script-test-${ARG_VERSION}
                COMMAND ${PROJECT_BINARY_DIR}/bin/${SCRIPT_NAME} --help
                WORKING_DIRECTORY ${PROJECT_BINARY_DIR}
            )
            set_tests_properties(
                ${SCRIPT_NAME}-generic-console-script-test-${ARG_VERSION}
                PROPERTIES
                    ENVIRONMENT "PYTHON_EXECUTABLE=${PYTHON_EXECUTABLE}"
                    LABELS "python;python-${ARG_VERSION};console-script"
            )
        endif()
    else()
        set(PYTHON_EXECUTABLE "python3")

        configure_file(
            ${PROJECT_SOURCE_DIR}/cmake/Templates/console-script.in
            ${PROJECT_BINARY_DIR}/bin/${SCRIPT_NAME}
            @ONLY
        )

        if(CMAKE_INSTALL_PYTHONDIR)
            install(
                PROGRAMS ${PROJECT_BINARY_DIR}/bin/${SCRIPT_NAME}
                DESTINATION ${CMAKE_INSTALL_BINDIR}
                COMPONENT python
                OPTIONAL
            )
        endif()
    endif()
endfunction()

function(ROCPROFILER_SYSTEMS_FIND_STATIC_LIBRARY)
    set(CMAKE_FIND_LIBRARY_SUFFIXES ${CMAKE_STATIC_LIBRARY_SUFFIX})
    find_library(${ARGN})
endfunction()

function(ROCPROFILER_SYSTEMS_FIND_SHARED_LIBRARY)
    set(CMAKE_FIND_LIBRARY_SUFFIXES ${CMAKE_SHARED_LIBRARY_SUFFIX})
    find_library(${ARGN})
endfunction()

function(ROCPROFILER_SYSTEMS_BUILDTREE_TPL _TPL_TARGET _NEW_NAME _BUILD_TREE_DIR)
    get_target_property(_TPL_VERSION ${_TPL_TARGET} VERSION)
    get_target_property(_TPL_SOVERSION ${_TPL_TARGET} SOVERSION)
    get_target_property(_TPL_NAME ${_TPL_TARGET} OUTPUT_NAME)
    set(_TPL_PREFIX ${CMAKE_SHARED_LIBRARY_PREFIX})
    set(_TPL_SUFFIX ${CMAKE_SHARED_LIBRARY_SUFFIX})

    foreach(
        _TAIL
        ${_TPL_SUFFIX}
        ${_TPL_SUFFIX}.${_TPL_SOVERSION}
        ${_TPL_SUFFIX}.${_TPL_VERSION}
    )
        set(_INP ${_TPL_PREFIX}${_TPL_NAME}${_TAIL})
        set(_OUT ${_TPL_PREFIX}${_NEW_NAME}${_TAIL})
    endforeach()

    string(REPLACE " " "-" _TAIL "${ARGN}")

    # build tree symbolic links
    add_custom_target(
        ${_NEW_NAME}-build-tree-library${_TAIL}
        ALL
        ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE:${_TPL_TARGET}>
        ${_TPL_PREFIX}${_NEW_NAME}${_TPL_SUFFIX}.${_TPL_VERSION}
        COMMAND
            ${CMAKE_COMMAND} -E create_symlink
            ${_TPL_PREFIX}${_NEW_NAME}${_TPL_SUFFIX}.${_TPL_VERSION}
            ${_BUILD_TREE_DIR}/${_TPL_PREFIX}${_NEW_NAME}${_TPL_SUFFIX}.${_TPL_SOVERSION}
        COMMAND
            ${CMAKE_COMMAND} -E create_symlink
            ${_TPL_PREFIX}${_NEW_NAME}${_TPL_SUFFIX}.${_TPL_SOVERSION}
            ${_BUILD_TREE_DIR}/${_TPL_PREFIX}${_NEW_NAME}${_TPL_SUFFIX}
        WORKING_DIRECTORY ${_BUILD_TREE_DIR}
        DEPENDS ${_TPL_TARGET}
        COMMENT "Creating ${_NEW_NAME} from ${_TPL_TARGET}..."
    )
endfunction()

function(ROCPROFILER_SYSTEMS_INSTALL_TPL _TPL_TARGET _NEW_NAME _BUILD_TREE_DIR _COMPONENT)
    get_target_property(_TPL_VERSION ${_TPL_TARGET} VERSION)
    get_target_property(_TPL_SOVERSION ${_TPL_TARGET} SOVERSION)
    get_target_property(_TPL_NAME ${_TPL_TARGET} OUTPUT_NAME)
    set(_TPL_PREFIX ${CMAKE_SHARED_LIBRARY_PREFIX})
    set(_TPL_SUFFIX ${CMAKE_SHARED_LIBRARY_SUFFIX})

    foreach(
        _TAIL
        ${_TPL_SUFFIX}
        ${_TPL_SUFFIX}.${_TPL_SOVERSION}
        ${_TPL_SUFFIX}.${_TPL_VERSION}
    )
        set(_INP ${_TPL_PREFIX}${_TPL_NAME}${_TAIL})
        set(_OUT ${_TPL_PREFIX}${_NEW_NAME}${_TAIL})
    endforeach()

    # build tree symbolic links
    rocprofiler_systems_buildtree_tpl("${_TPL_TARGET}" "${_NEW_NAME}"
        "${_BUILD_TREE_DIR}" ${ARGN}
    )

    install(
        FILES $<TARGET_FILE:${_TPL_TARGET}>
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
        COMPONENT ${_COMPONENT}
        RENAME ${_TPL_PREFIX}${_NEW_NAME}${_TPL_SUFFIX}.${_TPL_VERSION}
    )

    install(
        FILES
            ${_BUILD_TREE_DIR}/${_TPL_PREFIX}${_NEW_NAME}${_TPL_SUFFIX}.${_TPL_SOVERSION}
            ${_BUILD_TREE_DIR}/${_TPL_PREFIX}${_NEW_NAME}${_TPL_SUFFIX}
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
        COMPONENT ${_COMPONENT}
    )
endfunction()

function(COMPUTE_POW2_CEIL _OUTPUT _VALUE)
    find_package(Python3 COMPONENTS Interpreter)

    if(Python3_FOUND)
        execute_process(
            COMMAND
                ${Python3_EXECUTABLE} -c
                "VALUE = ${_VALUE}; ispow2 = lambda x: x if (x and (not(x & (x - 1)))) else None; v = list(filter(ispow2, [x for x in range(VALUE, VALUE**2)])); print(v[0])"
            RESULT_VARIABLE _POW2_RET
            OUTPUT_VARIABLE _POW2_OUT
            ERROR_VARIABLE _POW2_ERR
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )

        if(_POW2_RET EQUAL 0)
            set(${_OUTPUT} ${_POW2_OUT} PARENT_SCOPE)
        else()
            set(${_OUTPUT} "-1" PARENT_SCOPE)
        endif()
    else()
        set(${_OUTPUT} "-1" PARENT_SCOPE)
    endif()
endfunction()

# ----------------------------------------------------------------------------
# function rocprofiler_systems_lookup_gfx()
# Classifies AMD GPU architectures (gfx IDs) into instinct, radeon, and apu.
#
# ARGS:
#   _TARGET: The gfx ID to classify
#   _OUTPUT_LIST: The list of categories the target belongs to
#                 (instinct, radeon, apu)
#
# Note: If architecture is unknown, defaults to instinct
#
function(ROCPROFILER_SYSTEMS_LOOKUP_GFX _TARGET _OUTPUT_LIST)
    set(INSTINCT_LIST
        "gfx900"
        "gfx906" # MI50/MI60
        "gfx908"
        "gfx90a"
        "gfx942"
        "gfx950"
    )

    # Also includes PRO GPUs
    # We ignore Radeon VII (gfx906)
    set(RADEON_LIST
        "gfx1012"
        "gfx1011"
        "gfx1010"
        "gfx1032"
        "gfx1031"
        "gfx1030"
        "gfx1102"
        "gfx1101"
        "gfx1100"
        "gfx1200"
        "gfx1201"
        "gfx1202"
    )

    set(APU_LIST
        "gfx1035"
        "gfx1036"
        "gfx1103"
        "gfx1151"
        "gfx1152"
        "gfx1153"
        "gfx1170"
        "gfx1171"
    )

    set(_CATEGORIES "")

    if(_TARGET IN_LIST INSTINCT_LIST)
        list(APPEND _CATEGORIES "instinct")
        # Some instinct GPUs may also be an APU (ex: MI300A)
        check_rocminfo("APU" _is_apu)
        if(_is_apu)
            list(APPEND _CATEGORIES "apu")
        endif()
    endif()
    if(_TARGET IN_LIST RADEON_LIST)
        list(APPEND _CATEGORIES "radeon")
    endif()
    if(_TARGET IN_LIST APU_LIST)
        list(APPEND _CATEGORIES "apu")
    endif()

    if(_CATEGORIES STREQUAL "")
        rocprofiler_systems_message(
            AUTHOR_WARNING
            "Unknown GFX target: ${_TARGET}. Defaulting to instinct"
        )
        list(APPEND _CATEGORIES "instinct")
    endif()

    set(${_OUTPUT_LIST} "${_CATEGORIES}" PARENT_SCOPE)
endfunction()

cmake_policy(POP)

# Compiler command for autotools externals: the compiler prefixed with the configured
# compiler launcher (e.g. ccache), as one string suitable for CC= / CXX=.
function(rocprofiler_systems_launcher_command _out _lang _compiler)
    string(JOIN " " _command ${CMAKE_${_lang}_COMPILER_LAUNCHER} "${_compiler}")
    set(${_out} "${_command}" PARENT_SCOPE)
endfunction()
