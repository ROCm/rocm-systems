# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Exercise defining identities with real symbols, including misleading parameter names.
file(MAKE_DIRECTORY "${WORK}")
foreach(
    case
    IN
    ITEMS allowed allocator array_good array_bad cpu_parameter
)
    set(file "${case}")
    set(ns rocjitsu::arith)
    set(prefix rj_arith)
    if(case STREQUAL allowed)
        set(source
            "#include <type_traits>\nvoid helper(std::conditional<true, int, float>) {}\n"
        )
    elseif(case STREQUAL allocator)
        set(source
            "extern \"C\" void helper() asm(\"_ZNSaIiEaSERKS_\");\nvoid helper() {}\n"
        )
    elseif(case STREQUAL cpu_parameter)
        set(file "${case}_x86_64_v3.cpp")
        set(source
            "namespace rocjitsu { namespace arith { namespace x86_64_v3 { struct Dummy {}; } } }\nvoid helper(rocjitsu::arith::x86_64_v3::Dummy) {}\n"
        )
    else()
        set(file "${case}_x86_64_v4.cpp")
        set(ns rocjitsu::array)
        set(prefix rj_array)
        if(case STREQUAL array_good)
            set(source "extern \"C\" void rj_array_probe_x86_64_v4() {}\n")
        else()
            set(source "extern \"C\" void helper() {}\n")
        endif()
    endif()
    file(WRITE "${WORK}/${file}.cpp" "${source}")
    execute_process(
        COMMAND "${CXX}" -c "${WORK}/${file}.cpp" -o "${WORK}/${file}.o"
        COMMAND_ERROR_IS_FATAL ANY
    )
    execute_process(
        COMMAND
            ${CMAKE_COMMAND} -DNM=${NM} -DARCHIVE=${WORK}/${file}.o
            -DNAMESPACE=${ns} -DPREFIX=${prefix} -P ${AUDIT}
        RESULT_VARIABLE status
        OUTPUT_VARIABLE output
        ERROR_VARIABLE error
    )
    if(case STREQUAL allowed OR case STREQUAL array_good)
        if(NOT status EQUAL 0)
            message(FATAL_ERROR "Valid defining identity rejected: ${error}")
        endif()
    elseif(case STREQUAL allocator)
        if(
            status EQUAL 0
            OR NOT error MATCHES "Runtime standard-library definition"
        )
            message(
                FATAL_ERROR
                "Allocator definition escaped the audit: ${error}"
            )
        endif()
    elseif(
        status EQUAL 0
        OR NOT error MATCHES "Callable definition lacks its ISA identity"
    )
        message(FATAL_ERROR "Wrong ISA identity escaped the audit: ${error}")
    endif()
endforeach()
