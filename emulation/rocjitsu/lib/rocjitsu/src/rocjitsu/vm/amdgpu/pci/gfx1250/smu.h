// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/ip_discovery.h"

namespace rocjitsu {
class GpuPciDeviceSpec;

std::unique_ptr<IpBlockModel> make_gfx1250_smu(const IpBlock &block, IpRegisterWindow registers);
std::unique_ptr<IpBlockModel> gfx1250_make_smuio(const IpBlock &, IpRegisterWindow registers);
std::unique_ptr<IpBlockModel> make_gfx1250_smn_window(const GpuPciDeviceSpec &spec,
                                                      IpRegisterWindow registers);

} // namespace rocjitsu
