# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set(AMDGPU "${ROCJITSU_SOURCE_DIR}/lib/rocjitsu/src/rocjitsu/vm/amdgpu")
file(
    GLOB_RECURSE SOURCES
    RELATIVE "${AMDGPU}"
    "${AMDGPU}/*.h"
    "${AMDGPU}/*.cpp"
)
foreach(SOURCE IN LISTS SOURCES)
    if(SOURCE MATCHES [[(^|/)gfx[0-9]+/]])
        continue()
    endif()
    file(
        STRINGS "${AMDGPU}/${SOURCE}"
        CONCRETE_LAYOUT
        REGEX
            [[constexpr[ 	]+SdmaRingLayout[ 	]+|namespace .*::(mes|mqd)_v[0-9]+]]
    )
    if(CONCRETE_LAYOUT)
        message(FATAL_ERROR "${SOURCE} defines a target-specific queue layout")
    endif()
endforeach()

# Common engines consume the selected formats. Only the registry binds a
# device to concrete families.
foreach(
    SOURCE
    IN
    ITEMS
        gpu_vm.cpp
        gpu_vm.h
        mes/mes_engine.cpp
        mes/mes_engine.h
        pm4/pm4_packet_processor.cpp
        sdma_packet_processor.cpp
        ../soc.cpp
)
    file(
        STRINGS "${AMDGPU}/${SOURCE}"
        FAMILY_INCLUDE
        REGEX [[^[ 	]*#[ 	]*include[ 	]+[<"][^>"]*/gfx[0-9]+/]]
    )
    if(FAMILY_INCLUDE)
        message(FATAL_ERROR "${SOURCE} includes a concrete family layout")
    endif()
endforeach()
