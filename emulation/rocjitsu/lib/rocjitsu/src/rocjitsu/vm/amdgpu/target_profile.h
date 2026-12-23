// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/gpu_vm_config.h"
#include "rocjitsu/vm/amdgpu/sdma/packet_dialect.h"

#include <optional>

namespace rocjitsu::amdgpu {

struct MesProtocol;

/// @brief Device interfaces selected together for a SoC.
struct GpuTargetProfile {
  SdmaPacketDialect sdma;
  std::optional<GfxVmConfig> page_tables;
  const MesProtocol *mes;
};

[[nodiscard]] GpuTargetProfile gpu_target_profile(IsaFamily arch);

} // namespace rocjitsu::amdgpu
