// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/mes_block_model.h"
#include "rocjitsu/vm/amdgpu/queue_registers.h"

#include <array>

namespace rocjitsu {

inline constexpr uint32_t kMesQueueActive = 0x1fab;
inline constexpr uint32_t kMesReadPointer = 0x1fb3;
inline constexpr uint32_t kMesWritePointerLow = 0x1fdf;

// GC 12.1.0 programs the kernel HQD in segment 0 and MES control in segment 1.
inline constexpr auto kMesWritableRegisters = std::to_array<RegisterClaim>({
    {0, kMesQueueActive},
    {0, 0x1fa9}, // CP_MQD_BASE_ADDR
    {0, 0x1faa}, // CP_MQD_BASE_ADDR_HI
    {0, kMesQueueActive + amdgpu::kHqdVmid},
    {0, 0x1fad}, // CP_HQD_PERSISTENT_STATE
    {0, kMesQueueActive + amdgpu::kHqdBase},
    {0, kMesQueueActive + amdgpu::kHqdBase + 1},
    {0, kMesReadPointer},
    {0, kMesQueueActive + amdgpu::kHqdReadPointerAddress},
    {0, kMesQueueActive + amdgpu::kHqdReadPointerAddress + 1},
    {0, kMesQueueActive + amdgpu::kHqdPollAddress},
    {0, kMesQueueActive + amdgpu::kHqdPollAddress + 1},
    {0, kMesQueueActive + amdgpu::kHqdDoorbell},
    {0, kMesQueueActive + amdgpu::kHqdControl},
    {0, 0x1fcb}, // CP_MQD_CONTROL
    {0, kMesWritePointerLow, 2},
    {1, 0x2807}, // CP_MES_CNTL
    {1, 0x2200}, // GRBM_GFX_INDEX
    {1, 0x098a}, // RLC_CP_SCHEDULERS
});

inline constexpr MesRegisterLayout kGc121Mes = {
    .queue_segment = 0,
    .queue_active = kMesQueueActive,
    .read_pointer = kMesReadPointer,
    .write_pointer_low = kMesWritePointerLow,
    .writable = kMesWritableRegisters,
    .compute_vmid = 1,
    .fault_vmid = 3, // GC 12.1 KFD reserves the lower VMIDs for faults.
    .interrupt_node = 2,
};

} // namespace rocjitsu
