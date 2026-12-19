// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/block_model_registry.h"
#include "rocjitsu/vm/amdgpu/pci/gfx1250/mes_registers.h"
#include "rocjitsu/vm/amdgpu/pci/gfx1250/profile.h"
#include "rocjitsu/vm/amdgpu/pci/gfx1250/register_layouts.h"
#include "rocjitsu/vm/amdgpu/pci/gfx1250/smu.h"

namespace rocjitsu {

inline constexpr ManagementBlockProfile kGfx1250Management[] = {
    {kSmuIo1508Ip, gfx1250_make_smuio},
    {kMp11508Ip, make_gfx1250_smu},
};

inline constexpr PciBlockProfile kGfx1250Blocks = {
    .gc =
        {
            .version = kGc1210Ip,
            .isa = IsaFamily::Cdna5,
            .graphics = kGc121,
            .make_queue = make_queue_block<MesBlockModel, kGc121Mes>,
            .firmware = nullptr,
        },
    .at_hub =
        {
            .version = kAtHub410Ip,
            .vmid_mapping = nullptr,
        },
    .sdma =
        {
            .version = kSdma710Ip,
            .driver_rings = kSdma71,
            .direct_user_queues = nullptr,
        },
    .gc_hub = kGc121Hub,
    .mm_hub = kMmHub41,
    .interrupts = kOss710,
    .nbif = {has_nbif711_registers, kGfx1250HdpFlushDword, make_gfx1250_smn_window},
    .management = kGfx1250Management,
};

} // namespace rocjitsu
