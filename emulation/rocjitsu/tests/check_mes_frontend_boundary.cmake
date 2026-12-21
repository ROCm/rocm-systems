# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

if(NOT DEFINED ROCJITSU_SOURCE_DIR)
    message(FATAL_ERROR "ROCJITSU_SOURCE_DIR is required")
endif()

set(QUEUE_ENGINE_SOURCES
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/compute_queue_binding_factory.h
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/compute_queue_binding_factory.cpp
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/queue_registers.h
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/gfx12/mqd_v12.h
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/mes/mes_command.h
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/gfx12/mes_v12.h
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/gfx12/mes_protocol.h
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/mes/mes_protocol.h
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/mes/mes_engine.h
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/mes/mes_engine.cpp
)
foreach(SOURCE_FILE IN LISTS QUEUE_ENGINE_SOURCES)
    file(READ "${ROCJITSU_SOURCE_DIR}/${SOURCE_FILE}" SOURCE_CONTENT)
    foreach(
        FORBIDDEN_TOKEN
        IN
        ITEMS "pci/" "PciMemoryAccess" "PciTransportSession"
    )
        string(FIND "${SOURCE_CONTENT}" "${FORBIDDEN_TOKEN}" TOKEN_POSITION)
        if(NOT TOKEN_POSITION EQUAL -1)
            message(
                FATAL_ERROR
                "${SOURCE_FILE} contains frontend dependency ${FORBIDDEN_TOKEN}"
            )
        endif()
    endforeach()
endforeach()

set(QUEUE_FRONTEND_SOURCES
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/pci/hqd_block_model.h
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/pci/hqd_block_model.cpp
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/pci/gfx1250/mes_registers.h
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/pci/mes_block_model.h
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/pci/mes_block_model.cpp
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/pci/sdma_user_queue_block_model.h
    lib/rocjitsu/src/rocjitsu/vm/amdgpu/pci/sdma_user_queue_block_model.cpp
)
foreach(SOURCE_FILE IN LISTS QUEUE_FRONTEND_SOURCES)
    file(READ "${ROCJITSU_SOURCE_DIR}/${SOURCE_FILE}" SOURCE_CONTENT)
    foreach(
        FORBIDDEN_TOKEN
        IN
        ITEMS
            "GpuQueueRegistry"
            "AqlPacketProcessor"
            "process_pm4_packets"
            "Pm4ExecutionContext"
            "SdmaPacketProcessor"
            "PacketProcessResult"
            "SdmaRingConsumer"
            "CircularRingReader"
            "ConsumerCursorJournal"
            "SdmaExecutor"
            "SdmaQueueRunner"
            "SdmaQueueBackend"
            "CommandProcessorQueueBackend"
            "assign_queue_owner_cp"
            "make_compute_queue_binding_factory"
            "register_gfx_address_space"
            "register_unrouted_gfx_address_space"
            "replace_gfx_address_space_root"
            "pending_mes_frames_"
            "pending_compute_runs_"
    )
        string(FIND "${SOURCE_CONTENT}" "${FORBIDDEN_TOKEN}" TOKEN_POSITION)
        if(NOT TOKEN_POSITION EQUAL -1)
            message(
                FATAL_ERROR
                "${SOURCE_FILE} contains core queue operation ${FORBIDDEN_TOKEN}"
            )
        endif()
    endforeach()
endforeach()
