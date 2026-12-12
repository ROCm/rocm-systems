# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Compiles one snippet of compile_errors/ and checks what the compiler says.
#
# The snippet starts with lines of the form `// error: <regex>`:
#   - `// error: none`  the snippet compiles
#   - otherwise         the snippet does not compile, and the compiler output matches
#                       every regex
#
# Arguments: -DCXX=<compiler> -DINCLUDE_DIR=<include dir> -DSOURCE=<snippet>

file(STRINGS "${SOURCE}" snippet_lines)
set(expected "")
foreach(line IN LISTS snippet_lines)
    if(line MATCHES "^// error: (.*)$")
        list(APPEND expected "${CMAKE_MATCH_1}")
    endif()
endforeach()
if(NOT expected)
    message(FATAL_ERROR "${SOURCE} has no '// error:' line")
endif()

execute_process(
    COMMAND ${CXX} -std=c++20 -fsyntax-only -I${INCLUDE_DIR} ${SOURCE}
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE messages
)

if(expected STREQUAL "none")
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "${SOURCE} must compile, but it did not:\n${messages}")
    endif()
    return()
endif()

if(result EQUAL 0)
    message(FATAL_ERROR "${SOURCE} compiled, but the compiler must reject it")
endif()
foreach(pattern IN LISTS expected)
    if(NOT messages MATCHES "${pattern}")
        message(
            FATAL_ERROR
            "${SOURCE}: the compiler output does not match '${pattern}':\n${messages}"
        )
    endif()
endforeach()
