# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Device-side model of a PCI-attached GPU: the bus surface a guest driver sees,
# and the diagnostics for the registers it touches. Free of any VMM dependency,
# so every transport under vmm/ shares it.
set(RJ_IP_DISCOVERY_SOURCES
    gpu_generation_registry.cpp
    ip_discovery.cpp
    ip_discovery_profile.cpp
    gfx1250/discovery_profile.cpp
    gfx9/atom_bios.cpp
    gfx9/discovery_profile.cpp
    gfx942/discovery_profile.cpp
    gfx950/discovery_profile.cpp
)

rj_add_object_library(rocjitsu_ip_discovery ${RJ_IP_DISCOVERY_SOURCES})

set(RJ_PCI_SOURCES
    bar_access_trace.cpp
    block_model_registry.cpp
    gpu_pci_device_spec.cpp
    graphics_block_model.cpp
    interrupt_block_model.cpp
    ip_block_model.cpp
    memory_hub_block_model.cpp
    mes_block_model.cpp
    nbif_hdp_block_model.cpp
    physical_memory_access.cpp
    register_aperture.cpp
    register_symbols.cpp
    scratch_pci_device.cpp
    sdma_block_model.cpp
    smu_block_model.cpp
    gfx1250/smu.cpp
    at_hub_block_model.cpp
    gfx9/nbif_partition_registers.cpp
    hqd_block_model.cpp
    sdma_user_queue_block_model.cpp
    gfx942/smuio.cpp
)

# The GPU model shares its video memory with a guest through a file descriptor,
# which is a POSIX shared-memory facility with no portable equivalent, so it
# builds only where a transport could use it. Everything else here is portable.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND RJ_PCI_SOURCES gpu_pci_device.cpp vram_store.cpp)
endif()

rj_add_object_library(rocjitsu_pci ${RJ_PCI_SOURCES})
target_link_libraries(rocjitsu_pci PUBLIC rocjitsu_ip_discovery)
