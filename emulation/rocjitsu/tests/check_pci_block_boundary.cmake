# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

set(PCI_DIR "${ROCJITSU_SOURCE_DIR}/lib/rocjitsu/src/rocjitsu/vm/amdgpu/pci")
file(
    GLOB BLOCK_SOURCES
    "${PCI_DIR}/*_block_model.cpp"
    "${PCI_DIR}/*_block_model.h"
)
list(
    APPEND BLOCK_SOURCES
    "${PCI_DIR}/gpu_pci_device.cpp"
    "${PCI_DIR}/gpu_pci_device.h"
)
foreach(SOURCE_FILE IN LISTS BLOCK_SOURCES)
    file(
        STRINGS "${SOURCE_FILE}"
        TARGET_INCLUDES
        REGEX "^[ \t]*#[ \t]*include[ \t]+[<\"][^>\"]*gfx[0-9]+/"
    )
    if(TARGET_INCLUDES)
        message(
            FATAL_ERROR
            "${SOURCE_FILE} includes a target implementation: ${TARGET_INCLUDES}"
        )
    endif()
endforeach()

# The registry enumerates target profiles. Each profile owns its target headers.
file(
    STRINGS "${PCI_DIR}/block_model_registry.cpp"
    REGISTRY_TARGET_INCLUDES
    REGEX "^[ \t]*#[ \t]*include[ \t]+[<\"][^>\"]*gfx[0-9]+/"
)
list(
    FILTER REGISTRY_TARGET_INCLUDES
    EXCLUDE
    REGEX [[/gfx[0-9]+/block_profile\.h[>"]$]]
)
if(REGISTRY_TARGET_INCLUDES)
    message(
        FATAL_ERROR
        "PCI registry bypasses a target profile: ${REGISTRY_TARGET_INCLUDES}"
    )
endif()
