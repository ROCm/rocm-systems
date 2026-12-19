// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"
#include "rocjitsu/vm/amdgpu/sdma/packet_dialect.h"

namespace rocjitsu {
class GpuPciDeviceSpec;

// NBIO 7.9 BIF_BX_PF0_GPU_HDP_FLUSH_{DONE,REQ} in discovery segment two.
inline std::optional<amdgpu::SdmaHdpRegisters>
sdma44_hdp_registers(const IpRegisterWindow &window) {
  const auto done = window.resolve(2, 0x107);
  const auto request = window.resolve(2, 0x106);
  if (!done || !request) {
    return std::nullopt;
  }
  return amdgpu::SdmaHdpRegisters{*done, *request};
}

std::unique_ptr<IpBlockModel> make_nbio79_partition_registers(const GpuPciDeviceSpec &spec,
                                                              IpRegisterWindow registers);
} // namespace rocjitsu
