# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Device-side model of a PCI-attached GPU: the bus surface a guest driver sees,
# and the diagnostics for the registers it touches. Free of any VMM dependency,
# so every transport under vmm/ shares it.
set(RJ_IP_DISCOVERY_SOURCES
    ip_discovery.cpp
    ip_discovery_profile.cpp
    gpu_generation_registry.cpp
)

rj_add_object_library(rocjitsu_ip_discovery ${RJ_IP_DISCOVERY_SOURCES})

set(RJ_PCI_SOURCES
    register_symbols.cpp
    gpu_pci_device_spec.cpp
    bar_access_trace.cpp
    scratch_pci_device.cpp
    graphics_block_model.cpp
    register_aperture.cpp
    ip_block_model.cpp
    interrupt_block_model.cpp
    mes_block_model.cpp
    memory_hub_block_model.cpp
    nbif_hdp_block_model.cpp
    physical_memory_access.cpp
    sdma_block_model.cpp
    smu_block_model.cpp
)

# The GPU model shares its video memory with a guest through a file descriptor,
# which is a POSIX shared-memory facility with no portable equivalent, so it
# builds only where a transport could use it. Everything else here is portable.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND RJ_PCI_SOURCES gpu_pci_device.cpp vram_store.cpp)
endif()

rj_add_object_library(rocjitsu_pci ${RJ_PCI_SOURCES})
target_link_libraries(rocjitsu_pci PUBLIC rocjitsu_ip_discovery)
