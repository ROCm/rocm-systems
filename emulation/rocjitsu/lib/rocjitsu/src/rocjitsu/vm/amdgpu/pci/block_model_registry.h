// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/register_layouts.h"
#include "rocjitsu/vm/amdgpu/sdma/packet_dialect.h"

namespace rocjitsu {

class GpuPciDeviceSpec;

struct PciBootFirmware;

/// A supported GC revision binds its ISA, graphics registers, queue protocol and firmware.
struct GraphicsCoreProfile {
  IpBlockVersion version;
  IsaFamily isa;
  GraphicsRegisterLayout graphics;
  std::unique_ptr<IpBlockModel> (*make_queue)(IpRegisterWindow);
  const PciBootFirmware *firmware;
};

/// A published AT hub may have no register-programmed VMID mapping interface.
struct AtHubProfile {
  IpBlockVersion version;
  const AtHubRegisterLayout *vmid_mapping;
};

/// Driver rings and direct KFD user queues have separate register banks.
struct SdmaProfile {
  IpBlockVersion version;
  const SdmaRegisterLayout &driver_rings;
  const SdmaUserQueueRegisterLayout *direct_user_queues;
};

struct NbifProfile {
  bool (*supports)(const IpBlock &);
  uint32_t hdp_flush;
  std::unique_ptr<IpBlockModel> (*make_registers)(const GpuPciDeviceSpec &, IpRegisterWindow);
  std::optional<amdgpu::SdmaHdpRegisters> (*sdma_hdp)(const IpRegisterWindow &) = nullptr;
};

struct ManagementBlockProfile {
  IpBlockVersion version;
  std::unique_ptr<IpBlockModel> (*make)(const IpBlock &, IpRegisterWindow);
};

struct PciBlockProfile {
  GraphicsCoreProfile gc;
  AtHubProfile at_hub;
  SdmaProfile sdma;
  HubInvalidationLayout gc_hub;
  HubInvalidationLayout mm_hub;
  InterruptRingLayout interrupts;
  NbifProfile nbif;
  std::span<const ManagementBlockProfile> management;
};

template <typename Model, const auto &Layout>
std::unique_ptr<IpBlockModel> make_queue_block(IpRegisterWindow registers) {
  return std::make_unique<Model>(std::move(registers), Layout);
}

/// @brief A block the device knows how to model, and what to do without it.
///
/// @details Bound by hardware id here and by version inside the factory, which
/// is how the driver arranges it: `amdgpu_discovery_set_ih_ip_blocks` is
/// reached because the table names an OSSSYS block at all, and it then picks an
/// implementation by that block's version. Keeping the two separate is what
/// lets a version table live beside the registers it describes rather than in
/// the device.
struct BlockModelBinding {
  /// @brief Builds the model for one published record, or reports nullptr.
  using Factory = std::unique_ptr<IpBlockModel> (*)(const PciBlockProfile &, const IpBlock &,
                                                    const GpuPciDeviceSpec &, IpRegisterWindow);

  IpHardwareId id; ///< Which published block this models.
  Factory make;    ///< How to build it. Never null.
  bool required;   ///< Whether being unable to model it makes the device unusable.
};

[[nodiscard]] std::span<const BlockModelBinding> pci_block_models();

[[nodiscard]] const PciBlockProfile *pci_block_profile(const IpBlock *gc);

} // namespace rocjitsu
