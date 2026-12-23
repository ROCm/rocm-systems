# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
#
# Runs one collector execute step and records whether it was skipped, for the validate step:
#   cmake -DOUTPUT_DIR=<dir> -DSKIP_REGEX=<regex> [-DREQUIRED=ON] [-DEXPECT_STATUS=<n>]
#         -P run_collector.cmake -- <command...>
# Prints the command's output (CTest's SKIP_REGULAR_EXPRESSION applies to it) and saves it in
# <dir>/.collector-output.txt. When the output matches SKIP_REGEX (the collector's
# prerequisites are missing), writes <dir>/.collector-skipped with the matching text, or
# fails with REQUIRED. Otherwise fails when the command's exit status is not EXPECT_STATUS
# (default 0).

set(_command)
set(_after_separator OFF)
math(EXPR _last "${CMAKE_ARGC} - 1")
foreach(_index RANGE 1 ${_last})
    set(_arg "${CMAKE_ARGV${_index}}")
    if(_after_separator)
        list(APPEND _command "${_arg}")
    elseif(_arg STREQUAL "--")
        set(_after_separator ON)
    endif()
endforeach()
if(NOT _command)
    message(FATAL_ERROR "run_collector.cmake: no command after --")
endif()

execute_process(
    COMMAND ${_command}
    OUTPUT_VARIABLE _out
    ERROR_VARIABLE _out
    RESULT_VARIABLE _status)
message("${_out}")

if(NOT DEFINED EXPECT_STATUS)
    set(EXPECT_STATUS 0)
endif()

file(MAKE_DIRECTORY "${OUTPUT_DIR}")
file(WRITE "${OUTPUT_DIR}/.collector-output.txt" "${_out}")
file(REMOVE "${OUTPUT_DIR}/.collector-skipped")
if(_out MATCHES "${SKIP_REGEX}")
    if(REQUIRED)
        message(
            FATAL_ERROR "the collector run was skipped, but is required: ${CMAKE_MATCH_0}"
            )
    endif()
    file(WRITE "${OUTPUT_DIR}/.collector-skipped" "${CMAKE_MATCH_0}\n")
elseif(NOT _status EQUAL EXPECT_STATUS)
    message(FATAL_ERROR "exit status ${_status}, expected ${EXPECT_STATUS}")
endif()
