// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/gfx9/block_profile.h"
#include "rocjitsu/vm/amdgpu/pci/gfx942/profile.h"
#include "rocjitsu/vm/amdgpu/pci/gfx942/smuio.h"

namespace rocjitsu {

inline constexpr ManagementBlockProfile kGfx942Management[] = {{kSmuIo1303Ip, gfx942_make_smuio}};

inline constexpr auto kGfx942Blocks = gfx9_block_profile(
    IsaFamily::Cdna3, kGc943Ip, kAtHub180Ip, kSdma442Ip, 2, kGfx942BootFirmware, kGfx942Management);

} // namespace rocjitsu
