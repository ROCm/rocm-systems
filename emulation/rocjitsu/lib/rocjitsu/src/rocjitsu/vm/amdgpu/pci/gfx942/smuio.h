// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/pci/ip_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/ip_discovery.h"

namespace rocjitsu {

[[nodiscard]] std::unique_ptr<IpBlockModel> gfx942_make_smuio(const IpBlock &,
                                                              IpRegisterWindow registers);

} // namespace rocjitsu
