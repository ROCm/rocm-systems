// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/block_model_registry.h"
#include "rocjitsu/vm/amdgpu/pci/gfx9/nbif_partition_registers.h"
#include "rocjitsu/vm/amdgpu/pci/gfx9/register_layouts.h"
#include "rocjitsu/vm/amdgpu/pci/hqd_block_model.h"

namespace rocjitsu {

constexpr PciBlockProfile
gfx9_block_profile(IsaFamily isa, IpBlockVersion gc, IpBlockVersion at_hub, IpBlockVersion sdma,
                   uint8_t oss_revision, const PciBootFirmware &firmware,
                   std::span<const ManagementBlockProfile> management = {}) {
  return {
      .gc = {gc, isa, gc9_layout(isa), make_queue_block<HqdBlockModel, kGc9Hqd>, &firmware},
      .at_hub = {at_hub, &kGfx9AtHub},
      .sdma = {sdma, kSdma44, &kSdma44UserQueues},
      .gc_hub = gc9_hub_layout(gc),
      .mm_hub = kMmHub18,
      .interrupts = oss4_ring_layout(oss_revision),
      .nbif = {has_nbif79_registers, kGfx9HdpFlushDword, make_nbio79_partition_registers,
               sdma44_hdp_registers},
      .management = management,
  };
}

} // namespace rocjitsu
