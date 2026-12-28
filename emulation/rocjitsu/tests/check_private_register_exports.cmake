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
    NOT VPTR
    AND exports
        MATCHES
        "(typeinfo for rocjitsu::amdgpu::ComputeUnitCore\n|ComputeUnitCore::tick_pipelines\\()"
)
    message(FATAL_ERROR "Unexpected ComputeUnitCore export: ${CMAKE_MATCH_0}")
endif()
if(
    exports
        MATCHES
        "ScopedOperandDelegate::active_count|ComputeUnitCore::observe_(scalar_register|vgpr)_write"
)
    message(
        FATAL_ERROR
        "Private accessor exported by ${LIBRARY}: ${CMAKE_MATCH_0}"
    )
endif()
