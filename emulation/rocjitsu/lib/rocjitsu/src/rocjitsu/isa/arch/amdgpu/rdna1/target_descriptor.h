// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna1/isa_features.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/target_registry.h"

namespace rocjitsu::rdna1 {

inline constexpr std::array<IsaTargetBinding, 4> kExecutionTargets{{
    {ROCJITSU_CODE_TARGET_GFX1010,
     "gfx1010",
     EF_AMDGPU_MACH_AMDGCN_GFX1010,
     100100,
     {.instruction_features = kGfx1010IsaFeatures, .execution_implemented = true}},
    {ROCJITSU_CODE_TARGET_GFX1011,
     "gfx1011",
     EF_AMDGPU_MACH_AMDGCN_GFX1011,
     100101,
     {.instruction_features = kGfx1011IsaFeatures, .execution_implemented = true}},
    {ROCJITSU_CODE_TARGET_GFX1012,
     "gfx1012",
     EF_AMDGPU_MACH_AMDGCN_GFX1012,
     100102,
     {.instruction_features = kGfx1012IsaFeatures, .execution_implemented = true}},
    {ROCJITSU_CODE_TARGET_GFX1013,
     "gfx1013",
     EF_AMDGPU_MACH_AMDGCN_GFX1013,
     100103,
     {.instruction_features = kGfx1013IsaFeatures}},
}};

inline constexpr auto kTargetAliases = [] {
  std::array<std::string_view, kExecutionTargets.size()> aliases{};
  for (size_t index = 0; index < aliases.size(); ++index) {
    aliases[index] = kExecutionTargets[index].id;
  }
  return aliases;
}();

inline constexpr auto kModelTargets = [] {
  auto targets = kExecutionTargets;
  for (auto &target : targets) {
    target.capabilities.execution_implemented = false;
  }
  return targets;
}();

constexpr IsaTargetDescriptor
make_target_descriptor(bool supports_execution, IsaTargetDescriptor::DecoderFactory decoder_factory,
                       IsaTargetDescriptor::VariantDecoderFactory variant_decoder_factory) {
  return {
      .id = "rdna1",
      .aliases = kTargetAliases,
      .family = rocjitsu::IsaFamily::Rdna1,
      .bindings = supports_execution ? kExecutionTargets : kModelTargets,
      .default_target = ROCJITSU_CODE_TARGET_GFX1010,
      .decoder_factory = decoder_factory,
      .variant_decoder_factory = variant_decoder_factory,
      .supports_execution = supports_execution,
  };
}

} // namespace rocjitsu::rdna1
