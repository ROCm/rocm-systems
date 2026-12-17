// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"
#include "rocjitsu/vm/amdgpu/sdma/packet_dialect.h"

namespace rocjitsu {
class GpuPciDeviceSpec;

std::unique_ptr<IpBlockModel> make_nbio79_partition_registers(const GpuPciDeviceSpec &spec,
                                                              IpRegisterWindow registers);
} // namespace rocjitsu
