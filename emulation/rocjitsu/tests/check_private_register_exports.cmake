# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

execute_process(
    COMMAND "${NM}" --dynamic --defined-only --demangle "${LIBRARY}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE exports
    ERROR_VARIABLE failure
)
if(NOT result EQUAL 0)
    message(
        FATAL_ERROR
        "Could not read dynamic symbols in ${LIBRARY}: ${failure}"
    )
endif()
if(
    exports
        MATCHES
        "ScopedOperandDelegate::active_count|ComputeUnitCore::observe_(scalar_register|vgpr)_(read|write)"
)
    message(
        FATAL_ERROR
        "Private accessor exported by ${LIBRARY}: ${CMAKE_MATCH_0}"
    )
endif()
