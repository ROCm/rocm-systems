// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/target_registry.h"

#include <array>

namespace rocjitsu::rdna4 {

inline constexpr std::array<std::string_view, 2> kTargetAliases{"gfx1200", "gfx1201"};
constexpr std::array<IsaTargetBinding, 2> gpu_targets(bool supports_execution) {
  return {{
      {ROCJITSU_CODE_TARGET_GFX1200,
       "gfx1200",
       EF_AMDGPU_MACH_AMDGCN_GFX1200,
       120000,
       {.execution_implemented = supports_execution}},
      {ROCJITSU_CODE_TARGET_GFX1201,
       "gfx1201",
       EF_AMDGPU_MACH_AMDGCN_GFX1201,
       120001,
       {.execution_implemented = supports_execution}},
  }};
}

inline constexpr auto kModelGpuTargets = gpu_targets(false);
inline constexpr auto kExecutionGpuTargets = gpu_targets(true);

constexpr IsaTargetDescriptor
make_target_descriptor(std::span<const IsaTargetBinding> bindings, bool supports_execution,
                       IsaTargetDescriptor::DecoderFactory decoder_factory) {
  return {
      .id = "rdna4",
      .aliases = kTargetAliases,
      .family = rocjitsu::IsaFamily::Rdna4,
      .bindings = bindings,
      .decoder_factory = decoder_factory,
      .supports_execution = supports_execution,
  };
}

} // namespace rocjitsu::rdna4
