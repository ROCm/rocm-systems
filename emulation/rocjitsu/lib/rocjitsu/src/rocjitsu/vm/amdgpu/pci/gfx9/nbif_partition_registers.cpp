// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/gfx9/nbif_partition_registers.h"

#include "rocjitsu/vm/amdgpu/pci/gpu_pci_device.h"

#include <utility>

namespace rocjitsu {
namespace {

// nbio_7_9_0_offset.h. Partition registers use the discovered BIF
// segment. Only the HDP flush goes through an absolute BAR remap.
class NbifPartitionRegisters final : public IpBlockModel {
public:
  NbifPartitionRegisters(IpRegisterWindow registers, uint32_t asic_revision)
      : IpBlockModel("NBIF device registers", std::move(registers)), asic_revision_(asic_revision) {
  }

  std::vector<RegisterClaim> claims() const override {
    return {{kSegment, kDeviceStrap, 1}, {kSegment, kMemoryCapability, 3}};
  }
  bool reset() override {
    // The modeled device exposes a single compute and memory partition.
    return registers_.define_read_only(kSegment, kDeviceStrap, (asic_revision_ & 0xfu) << 24) &&
           registers_.define_read_only(kSegment, kMemoryCapability, 1) &&
           registers_.define_read_only(kSegment, kComputeStatus, 0) &&
           registers_.define_read_only(kSegment, kMemoryStatus, 1u << 4);
  }

private:
  static constexpr uint32_t kSegment = 2;
  uint32_t asic_revision_;
  static constexpr uint32_t kDeviceStrap = 0x0016; // RCC_STRAP0_RCC_DEV0_EPF0_STRAP0.
  static constexpr uint32_t kMemoryCapability = 0x0162;
  static constexpr uint32_t kComputeStatus = 0x0163;
  static constexpr uint32_t kMemoryStatus = 0x0164;
};

} // namespace

std::unique_ptr<IpBlockModel> make_nbio79_partition_registers(const GpuPciDeviceSpec &spec,
                                                              IpRegisterWindow registers) {
  return std::make_unique<NbifPartitionRegisters>(std::move(registers), spec.asic_revision);
}

} // namespace rocjitsu
