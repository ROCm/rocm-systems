// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/gfx9/block_profile.h"
#include "rocjitsu/vm/amdgpu/pci/gfx950/profile.h"

namespace rocjitsu {

inline constexpr auto kGfx950Blocks =
    gfx9_block_profile(IsaFamily::Cdna4, kGc950Ip, kAtHub210Ip, kSdma445Ip, 5, kGfx950BootFirmware);

} // namespace rocjitsu
