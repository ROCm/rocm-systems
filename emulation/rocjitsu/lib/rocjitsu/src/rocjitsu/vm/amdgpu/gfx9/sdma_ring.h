// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/queue_registers.h"

namespace rocjitsu::amdgpu {

// SDMA 4.4 stores the upper consumer writeback address before the lower.
inline constexpr SdmaRingLayout kSdmaV44Ring{
    .read_address_low = 9, .read_address_high = 8, .doorbell = 0x12, .doorbell_offset = 0x2b};

} // namespace rocjitsu::amdgpu
