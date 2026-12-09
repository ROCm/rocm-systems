# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Audit defining mangled names, not CPU/std names occurring in parameter types.
# NAMESPACE/PREFIX identify a library; ARCHIVE may be a list for aggregate links.
if(NOT DEFINED NAMESPACE)
    set(NAMESPACE "rocjitsu::arith")
endif()
if(NOT DEFINED PREFIX)
    set(PREFIX "rj_arith")
endif()
execute_process(
    COMMAND "${NM}" -A --defined-only ${ARCHIVE}
    OUTPUT_VARIABLE symbols
    COMMAND_ERROR_IS_FATAL ANY
)
string(REPLACE "\n" ";" lines "${symbols}")
foreach(line IN LISTS lines)
    if(NOT line MATCHES "[ ]([TW])[ ]([^ ]+)$")
        continue()
    endif()
    set(symbol "${CMAKE_MATCH_2}")
    # Mach-O adds an extra C-level underscore.
    if(symbol MATCHES "^__Z")
        string(SUBSTRING "${symbol}" 1 -1 symbol)
    endif()
    if(symbol MATCHES "^(_Z+St|_Z+N[KVRrO]*S[tabsiod])")
        message(
            FATAL_ERROR
            "Runtime standard-library definition in ISA object: ${line}"
        )
    endif()
    set(domain baseline)
    set(entry_suffix "")
    if(line MATCHES "_(x86_64_(v[34](_bf16)?|zen4))[.]cpp[.]o:")
        set(domain ${CMAKE_MATCH_1})
        set(entry_suffix ${domain})
    elseif(line MATCHES "_avx512vnni[.]cpp[.]o:")
        set(domain x86_64_v4_vnni)
        set(entry_suffix avx512vnni)
    endif()
    if(NOT domain STREQUAL baseline)
        set(identity_ok OFF)
        string(LENGTH "${domain}" domain_length)
        foreach(ns IN LISTS NAMESPACE)
            string(REPLACE "::" ";" components "${ns}")
            set(mangled_namespace "")
            foreach(component IN LISTS components)
                string(LENGTH "${component}" length)
                string(APPEND mangled_namespace "${length}${component}")
            endforeach()
            if(
                symbol
                    MATCHES
                    "^_Z+N[KVRrO]*${mangled_namespace}${domain_length}${domain}"
                OR symbol
                    MATCHES
                    "^_Z+N[KVRrO]*${mangled_namespace}[0-9]+[A-Za-z0-9_]+_${entry_suffix}[EI]"
            )
                set(identity_ok ON)
            endif()
        endforeach()
        foreach(prefix IN LISTS PREFIX)
            if(symbol MATCHES "^_?${prefix}_[A-Za-z0-9_]+_${entry_suffix}$")
                set(identity_ok ON)
            endif()
        endforeach()
        if(NOT identity_ok)
            message(
                FATAL_ERROR
                "Callable definition lacks its ISA identity: ${line}"
            )
        endif()
    endif()
    string(SHA256 key "${symbol}")
    if(DEFINED owner_${key} AND NOT "${owner_${key}}" STREQUAL "${domain}")
        message(
            FATAL_ERROR
            "Callable defined in incompatible ISA domains: ${line}"
        )
    endif()
    set(owner_${key} "${domain}")
endforeach()
