# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Run every CTest process against the shared libraries of this build.
#
# A ROCm SDK on LD_LIBRARY_PATH ships libraries with the same names as ours
# (librocjitsu.so, the gfx1250 translator, the HotSwap hook). Our binaries link
# with RUNPATH (the SDK compiler's driver config forces it, and GCC on Ubuntu
# defaults to it), which LD_LIBRARY_PATH overrides. The top-level CTest file
# therefore prepends the output directory of every shared and module library
# defined outside a tests/ directory to CTest's own LD_LIBRARY_PATH before it
# discovers or runs any test, so every test and every child process inherits
# it. This holds only when ctest starts at the build root.
include_guard(GLOBAL)

function(_rj_collect_library_targets out dir)
    set(_found)
    get_property(_targets DIRECTORY "${dir}" PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_target IN LISTS _targets)
        get_target_property(_type ${_target} TYPE)
        if(_type STREQUAL "SHARED_LIBRARY" OR _type STREQUAL "MODULE_LIBRARY")
            list(APPEND _found ${_target})
        endif()
    endforeach()
    get_property(_subdirs DIRECTORY "${dir}" PROPERTY SUBDIRECTORIES)
    foreach(_subdir IN LISTS _subdirs)
        cmake_path(IS_PREFIX PROJECT_SOURCE_DIR "${_subdir}" NORMALIZE _inside)
        cmake_path(GET _subdir FILENAME _name)
        if(_inside AND NOT _name STREQUAL "tests")
            _rj_collect_library_targets(_nested "${_subdir}")
            list(APPEND _found ${_nested})
        endif()
    endforeach()
    set(${out} ${_found} PARENT_SCOPE)
endfunction()

# Call once, after every subdirectory has been added.
function(rj_set_test_library_path)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        return()
    endif()
    _rj_collect_library_targets(_targets "${PROJECT_SOURCE_DIR}")
    if(NOT _targets)
        return()
    endif()
    set(_dirs)
    set(_libraries)
    foreach(_target IN LISTS _targets)
        list(APPEND _dirs "$<TARGET_FILE_DIR:${_target}>")
        get_target_property(_type ${_target} TYPE)
        get_target_property(_no_soname ${_target} NO_SONAME)
        if(_type STREQUAL "MODULE_LIBRARY" OR _no_soname)
            set(_name "$<TARGET_FILE_NAME:${_target}>")
        else()
            set(_name "$<TARGET_SONAME_FILE_NAME:${_target}>")
        endif()
        list(APPEND _libraries "${_name}=$<TARGET_FILE_DIR:${_target}>")
    endforeach()

    set(_path "$<JOIN:$<REMOVE_DUPLICATES:${_dirs}>,:>")
    set(_content
        "if(\"\$ENV{LD_LIBRARY_PATH}\" STREQUAL \"\")
    set(ENV{LD_LIBRARY_PATH} \"${_path}\")
else()
    set(ENV{LD_LIBRARY_PATH} \"${_path}:\$ENV{LD_LIBRARY_PATH}\")
endif()
"
    )
    set(_script "${PROJECT_BINARY_DIR}/rj_test_library_path.cmake")
    get_property(_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if(_multi_config)
        # Each configuration has its own output directories, so write one
        # script per configuration and let ctest -C select it, as
        # GoogleTest's PRE_TEST discovery does.
        set(_script_prefix "${PROJECT_BINARY_DIR}/rj_test_library_path-")
        file(
            GENERATE OUTPUT "${_script_prefix}$<CONFIG>.cmake"
            CONTENT "${_content}"
        )
        file(
            WRITE "${_script}"
            "include(\"${_script_prefix}\${CTEST_CONFIGURATION_TYPE}.cmake\")\n"
        )
    else()
        file(GENERATE OUTPUT "${_script}" CONTENT "${_content}")
    endif()
    set_property(
        DIRECTORY "${PROJECT_SOURCE_DIR}"
        APPEND
        PROPERTY TEST_INCLUDE_FILES "${_script}"
    )

    add_test(
        NAME TestLibraryPath.BuildTreeFirst
        COMMAND
            ${CMAKE_COMMAND} "-DLIBRARIES=$<JOIN:${_libraries},:>" -P
            ${PROJECT_SOURCE_DIR}/tests/check_test_library_path.cmake
    )
endfunction()
