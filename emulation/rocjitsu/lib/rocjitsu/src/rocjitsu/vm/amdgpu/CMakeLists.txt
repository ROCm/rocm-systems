# Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

rj_add_object_library(rocjitsu_amdgpu_memory
    ../../stats/component_statistics.cpp
    coalesced_lane_runs.cpp
    device_cache_coherence.cpp
    gpu_memory_access.cpp
    gpu_vm.cpp
    l1_scalar_cache.cpp
    l1_vector_cache.cpp
    l2_cache.cpp
    memory_side_cache.cpp
)

add_subdirectory(cu)

rj_add_object_library(rocjitsu_vm_amdgpu
    aql/aql_packet_processor.cpp
    compute_queue_binding_factory.cpp
    circular_ring_reader.cpp
    command_processor.cpp
    completion_tracker.cpp
    consumer_cursor_journal.cpp
    gpu_queue_registry.cpp
    legacy_address_space.cpp
    iod.cpp
    mes/mes_engine.cpp
    named_barrier_plan.cpp
    named_barrier_protocol.cpp
    pm4/pm4_data_transfer.cpp
    pm4/pm4_packet_processor.cpp
    sdma_packet_processor.cpp
    sdma_queue_binding_factory.cpp
    sdma_queue_scheduler.cpp
    sdma_ring_consumer.cpp
    target_profile.cpp
    xcd.cpp
)

target_link_libraries(rocjitsu_vm_amdgpu PUBLIC util)

add_subdirectory(pci)
