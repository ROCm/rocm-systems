// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/block_model_registry.h"

#include "rocjitsu/vm/amdgpu/pci/at_hub_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/gfx1250/block_profile.h"
#include "rocjitsu/vm/amdgpu/pci/gfx942/block_profile.h"
#include "rocjitsu/vm/amdgpu/pci/gfx950/block_profile.h"
#include "rocjitsu/vm/amdgpu/pci/gpu_pci_device.h"
#include "rocjitsu/vm/amdgpu/pci/graphics_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/interrupt_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/memory_hub_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/nbif_hdp_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/sdma_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/sdma_user_queue_block_model.h"

#include "util/log.h"

#include <algorithm>
#include <format>

namespace rocjitsu {
namespace {

constexpr PciBlockProfile kBlockProfiles[] = {kGfx942Blocks, kGfx950Blocks, kGfx1250Blocks};

static_assert(std::ranges::all_of(kBlockProfiles,
                                  [](const auto &target) {
                                    return std::ranges::count_if(
                                               kBlockProfiles, [&](const auto &other) {
                                                 return other.gc.version == target.gc.version;
                                               }) == 1;
                                  }),
              "Each GC revision must select a unique PCI block profile");

std::unique_ptr<IpBlockModel> make_management_model(const PciBlockProfile &target,
                                                    const IpBlock &block, const GpuPciDeviceSpec &,
                                                    IpRegisterWindow registers) {
  for (const ManagementBlockProfile &profile : target.management) {
    if (profile.version.matches(block)) {
      return profile.make(block, std::move(registers));
    }
  }
  return nullptr;
}

/// @details The hubs are required because a device whose flush handshakes
/// cannot be answered looks correct right up until the driver waits on one, and
/// then stalls with every register it read beforehand reporting success. The
/// interrupt block is not: a device without one boots and stays quiet, which is
/// worth having and is diagnosable from the message its factory leaves.
///
/// Graphics and memory hubs share the invalidation engine model. Each
/// discovery record selects its own register layout.
const BlockModelBinding kBlockModels[] = {
    {IpHardwareId::SmuIo, make_management_model, true},
    {IpHardwareId::Mp1, make_management_model, false},
    {IpHardwareId::Nbif,
     [](const PciBlockProfile &target, const IpBlock &block, const GpuPciDeviceSpec &spec,
        IpRegisterWindow registers) {
       return target.nbif.supports(block) ? target.nbif.make_registers(spec, std::move(registers))
                                          : nullptr;
     },
     false},
    {IpHardwareId::Gc,
     [](const PciBlockProfile &target, const IpBlock &block, const GpuPciDeviceSpec &,
        IpRegisterWindow registers) -> std::unique_ptr<IpBlockModel> {
       return MemoryHubBlockModel::create(block, target.gc_hub, std::move(registers));
     },
     true},
    {IpHardwareId::Gc,
     [](const PciBlockProfile &target, const IpBlock &, const GpuPciDeviceSpec &spec,
        IpRegisterWindow registers) -> std::unique_ptr<IpBlockModel> {
       return GraphicsBlockModel::create(target.gc.graphics, spec.discovery.graphics,
                                         std::move(registers));
     },
     true},
    {IpHardwareId::Gc,
     [](const PciBlockProfile &target, const IpBlock &, const GpuPciDeviceSpec &,
        IpRegisterWindow registers) -> std::unique_ptr<IpBlockModel> {
       return target.gc.make_queue(std::move(registers));
     },
     true},
    {IpHardwareId::AtHub,
     [](const PciBlockProfile &target, const IpBlock &, const GpuPciDeviceSpec &,
        IpRegisterWindow registers) -> std::unique_ptr<IpBlockModel> {
       if (target.at_hub.vmid_mapping) {
         return std::make_unique<AtHubBlockModel>(std::move(registers),
                                                  *target.at_hub.vmid_mapping);
       }
       return nullptr;
     },
     false},
    {IpHardwareId::MmHub,
     [](const PciBlockProfile &target, const IpBlock &block, const GpuPciDeviceSpec &,
        IpRegisterWindow registers) -> std::unique_ptr<IpBlockModel> {
       return MemoryHubBlockModel::create(block, target.mm_hub, std::move(registers));
     },
     true},
    {IpHardwareId::Nbif,
     [](const PciBlockProfile &target, const IpBlock &block, const GpuPciDeviceSpec &,
        IpRegisterWindow registers) -> std::unique_ptr<IpBlockModel> {
       return target.nbif.supports(block)
                  ? std::make_unique<NbifHdpBlockModel>(std::move(registers), target.nbif.hdp_flush)
                  : nullptr;
     },
     false},
    {IpHardwareId::OssSys,
     [](const PciBlockProfile &target, const IpBlock &block, const GpuPciDeviceSpec &,
        IpRegisterWindow registers) -> std::unique_ptr<IpBlockModel> {
       return InterruptBlockModel::create(block, target.interrupts, std::move(registers));
     },
     false},
    {IpHardwareId::Sdma0,
     [](const PciBlockProfile &target, const IpBlock &block, const GpuPciDeviceSpec &,
        IpRegisterWindow registers) -> std::unique_ptr<IpBlockModel> {
       if (target.sdma.version.matches(block) && target.sdma.direct_user_queues) {
         return std::make_unique<SdmaUserQueueBlockModel>(std::move(registers),
                                                          *target.sdma.direct_user_queues);
       }
       return nullptr;
     },
     false},
    {IpHardwareId::Sdma0,
     [](const PciBlockProfile &target, const IpBlock &block, const GpuPciDeviceSpec &spec,
        IpRegisterWindow registers) -> std::unique_ptr<IpBlockModel> {
       if (!target.sdma.version.matches(block)) {
         util::Logger::warn(std::format("{}: no driver-ring layout for SDMA {}.{}.{}",
                                        registers.owner(), block.major, block.minor,
                                        block.revision));
         return nullptr;
       }
       return SdmaBlockModel::create(target.sdma.driver_rings, block, spec.discovery,
                                     std::move(registers));
     },
     true},
};

} // namespace

std::span<const BlockModelBinding> pci_block_models() { return kBlockModels; }

const PciBlockProfile *pci_block_profile(const IpBlock *gc) {
  if (gc) {
    for (const PciBlockProfile &target : kBlockProfiles) {
      if (target.gc.version.matches(*gc)) {
        return &target;
      }
    }
  }
  return nullptr;
}

} // namespace rocjitsu
