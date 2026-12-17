# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

foreach(
    _required
    IN
    ITEMS
        TEST_EXECUTABLE
        TEST_ROOT
        TEST_HELPER_RELPATH
        TEST_DECOY_PLUGIN
        TEST_PLUGIN_NAME
)
    if(NOT DEFINED ${_required})
        message(FATAL_ERROR "${_required} is required")
    endif()
endforeach()

cmake_path(GET TEST_EXECUTABLE PARENT_PATH _executable_directory)
set(_path "${_executable_directory}:$ENV{PATH}")
set(_working_directory "${TEST_ROOT}/bin")
set(_install_marker "${TEST_ROOT}/install-decoy-helper-ran")
set(_working_marker "${TEST_ROOT}/working-decoy-helper-ran")
string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef _runtime_suffix)
set(_runtime_root "/tmp/rocjitsu-cli-origin-${_runtime_suffix}")
cmake_path(
    ABSOLUTE_PATH TEST_HELPER_RELPATH
    BASE_DIRECTORY "${_executable_directory}"
    NORMALIZE
    OUTPUT_VARIABLE _install_relative_helper
)
cmake_path(
    ABSOLUTE_PATH TEST_HELPER_RELPATH
    BASE_DIRECTORY "${_working_directory}"
    NORMALIZE
    OUTPUT_VARIABLE _working_relative_helper
)

function(_write_decoy_helper path marker)
    cmake_path(GET path PARENT_PATH _directory)
    file(MAKE_DIRECTORY "${_directory}")
    file(WRITE "${path}" "#!/bin/sh\n: > '${marker}'\nexit 91\n")
    file(
        CHMOD
        "${path}"
        PERMISSIONS
            OWNER_READ
            OWNER_WRITE
            OWNER_EXECUTE
            GROUP_READ
            GROUP_EXECUTE
            WORLD_READ
            WORLD_EXECUTE
    )
endfunction()

file(REMOVE_RECURSE "${TEST_ROOT}")
file(MAKE_DIRECTORY "${_working_directory}")
file(
    WRITE "${_working_directory}/rocjitsu"
    "not the PATH-selected executable\n"
)

if(EXISTS "${_install_relative_helper}")
    message(
        FATAL_ERROR
        "test helper candidate already exists: ${_install_relative_helper}"
    )
endif()
_write_decoy_helper("${_install_relative_helper}" "${_install_marker}")
_write_decoy_helper("${_working_relative_helper}" "${_working_marker}")

set(_topology_check "${TEST_ROOT}/check-generated-topology.cmake")
file(
    WRITE "${_topology_check}"
    [=[
file(
    GLOB _generation_ids
    LIST_DIRECTORIES false
    "$ENV{ROCJITSU_RUNTIME_DIR}/rocjitsu_topology_*/generation_id"
)
set(_has_nonempty_generation_id false)
foreach(_generation_id IN LISTS _generation_ids)
    file(SIZE "${_generation_id}" _generation_id_size)
    if(_generation_id_size GREATER 0)
        set(_has_nonempty_generation_id true)
        break()
    endif()
endforeach()
if(NOT _has_nonempty_generation_id)
    message(
        FATAL_ERROR
        "rocjitsu did not generate a nonempty topology under $ENV{ROCJITSU_RUNTIME_DIR}"
    )
endif()
]=]
)

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env --unset=LD_LIBRARY_PATH "PATH=${_path}"
        "ROCJITSU_RUNTIME_DIR=${_runtime_root}/helper" rocjitsu --daemon
        --profile mi350x -- "${CMAKE_COMMAND}" -P "${_topology_check}"
    WORKING_DIRECTORY "${_working_directory}"
    RESULT_VARIABLE _helper_status
    OUTPUT_VARIABLE _helper_output
    ERROR_VARIABLE _helper_error
)
file(REMOVE "${_install_relative_helper}")
if(EXISTS "${_install_marker}")
    set(_install_decoy_ran yes)
else()
    set(_install_decoy_ran no)
endif()
if(EXISTS "${_working_marker}")
    set(_working_decoy_ran yes)
else()
    set(_working_decoy_ran no)
endif()
if(NOT _helper_status EQUAL 0 OR _install_decoy_ran OR _working_decoy_ran)
    file(REMOVE_RECURSE "${_runtime_root}" "${TEST_ROOT}")
    message(
        FATAL_ERROR
        "PATH launch did not use the configured build helper\n"
        "install-relative decoy ran: ${_install_decoy_ran}\n"
        "working-directory decoy ran: ${_working_decoy_ran}\n"
        "status: ${_helper_status}\nstdout:\n${_helper_output}\nstderr:\n${_helper_error}"
    )
endif()

file(
    COPY_FILE "${TEST_DECOY_PLUGIN}"
    "${_working_directory}/${TEST_PLUGIN_NAME}"
)
execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -E env --unset=LD_LIBRARY_PATH "PATH=${_path}"
        "ROCJITSU_RUNTIME_DIR=${_runtime_root}/plugin" rocjitsu --daemon
        --profile mi350x --plugin instruction-mix -- /usr/bin/true
    WORKING_DIRECTORY "${_working_directory}"
    RESULT_VARIABLE _plugin_status
    OUTPUT_VARIABLE _plugin_output
    ERROR_VARIABLE _plugin_error
)
file(REMOVE_RECURSE "${_runtime_root}" "${TEST_ROOT}")
if(NOT _plugin_status EQUAL 0)
    message(
        FATAL_ERROR
        "PATH launch selected the working-directory plugin instead of the configured build plugin\n"
        "status: ${_plugin_status}\nstdout:\n${_plugin_output}\nstderr:\n${_plugin_error}"
    )
endif()
