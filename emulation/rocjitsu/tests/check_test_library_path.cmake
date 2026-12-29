# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Checks that each library in LIBRARIES (<file name>=<build dir>, joined by
# ':') resolves through LD_LIBRARY_PATH to its build dir, before any other
# directory that holds a file of the same name. See rj_test_library_path.cmake.

if(NOT LIBRARIES)
    message(FATAL_ERROR "LIBRARIES is required")
endif()

string(REPLACE ":" ";" _search "$ENV{LD_LIBRARY_PATH}")
string(REPLACE ":" ";" _libraries "${LIBRARIES}")
set(_checked 0)
set(_failures)
foreach(_library IN LISTS _libraries)
    string(FIND "${_library}" "=" _split)
    string(SUBSTRING "${_library}" 0 ${_split} _name)
    math(EXPR _dir_start "${_split} + 1")
    string(SUBSTRING "${_library}" ${_dir_start} -1 _expected)
    # Skip libraries that have not been built yet.
    if(NOT EXISTS "${_expected}/${_name}")
        continue()
    endif()
    math(EXPR _checked "${_checked} + 1")

    set(_resolved)
    foreach(_dir IN LISTS _search)
        if(NOT _dir STREQUAL "" AND EXISTS "${_dir}/${_name}")
            set(_resolved "${_dir}")
            break()
        endif()
    endforeach()
    if(NOT _resolved)
        list(
            APPEND _failures
            "${_name}: ${_expected} is not on LD_LIBRARY_PATH"
        )
        continue()
    endif()
    file(REAL_PATH "${_resolved}" _resolved_real)
    file(REAL_PATH "${_expected}" _expected_real)
    if(NOT _resolved_real STREQUAL _expected_real)
        list(
            APPEND _failures
            "${_name}: ${_resolved} comes before ${_expected}"
        )
    endif()
endforeach()

if(_checked EQUAL 0)
    message(FATAL_ERROR "None of LIBRARIES exists: ${LIBRARIES}")
endif()
if(_failures)
    list(JOIN _failures "\n  " _report)
    message(
        FATAL_ERROR
        "LD_LIBRARY_PATH does not select this build's libraries:\n  ${_report}"
    )
endif()
message(STATUS "Checked ${_checked} libraries")
