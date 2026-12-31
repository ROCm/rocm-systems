// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/queue_registers.h"

namespace rocjitsu::amdgpu {

// Offsets from RB_CNTL shared by SDMA 7.0/7.1 registers and the v12 SDMA MQD.
inline constexpr SdmaRingLayout kSdmaV7Ring{
    .read_address_low = 7, .read_address_high = 8, .doorbell = 0xf, .doorbell_offset = 0x11};

} // namespace rocjitsu::amdgpu
