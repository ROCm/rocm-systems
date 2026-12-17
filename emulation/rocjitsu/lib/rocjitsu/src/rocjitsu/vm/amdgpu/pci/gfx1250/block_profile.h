// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/block_model_registry.h"
#include "rocjitsu/vm/amdgpu/pci/gfx1250/profile.h"
#include "rocjitsu/vm/amdgpu/pci/gfx1250/register_layouts.h"
#include "rocjitsu/vm/amdgpu/pci/gfx1250/smu.h"
#include "rocjitsu/vm/amdgpu/pci/mes_block_model.h"

namespace rocjitsu {

inline constexpr ManagementBlockProfile kGfx1250Management[] = {
    {kMp11508Ip, make_gfx1250_smu},
};

inline constexpr PciBlockProfile kGfx1250Blocks = {
    .gc =
        {
            .version = kGc1210Ip,
            .isa = IsaFamily::Cdna5,
            .graphics = kGc121,
            .make_queue = [](const IpBlock &block,
                             IpRegisterWindow registers) -> std::unique_ptr<IpBlockModel> {
              return MesBlockModel::create(block, std::move(registers));
            },
            .firmware = nullptr,
        },
    .at_hub =
        {
            .version = kAtHub410Ip,
        },
    .sdma =
        {
            .version = kSdma710Ip,
            .driver_rings = kSdma71,
        },
    .gc_hub = kGc121Hub,
    .mm_hub = kMmHub41,
    .interrupts = kOss710,
    .nbif = {has_nbif711_registers, kGfx1250HdpFlushDword, make_gfx1250_smn_window},
    .management = kGfx1250Management,
};

} // namespace rocjitsu
