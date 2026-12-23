// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"

#include <algorithm>
#include <array>
#include <string_view>

namespace rocjitsu::consan {

inline constexpr bool supports_code_object_version(uint32_t version) {
  return version == 3 || version == 4 || version == 5 || version == 6;
}

/// @brief Declarative identities for the native LDS lowering implemented here.
/// @details Compiler consumers additionally resolve the selected registry binding;
/// runtime and offline readers do not link a decoder or execution provider.
class TargetProfile {
public:
  uint32_t id;
  std::string_view name;
  rocjitsu::IsaFamily arch;
  rj_code_target_id_t public_id;
  uint32_t elf_machine;
  uint32_t default_wave_size;
  bool wave64;
  bool execution_trace = false;

  bool operator==(const TargetProfile &) const = default;
};

inline constexpr std::array kNativeLdsTargets = {
    TargetProfile{.id = 942,
                  .name = "gfx942",
                  .arch = rocjitsu::IsaFamily::Cdna3,
                  .public_id = ROCJITSU_CODE_TARGET_GFX942,
                  .elf_machine = EF_AMDGPU_MACH_AMDGCN_GFX942,
                  .default_wave_size = 64,
                  .wave64 = true,
                  .execution_trace = true},
    TargetProfile{.id = 950,
                  .name = "gfx950",
                  .arch = rocjitsu::IsaFamily::Cdna4,
                  .public_id = ROCJITSU_CODE_TARGET_GFX950,
                  .elf_machine = EF_AMDGPU_MACH_AMDGCN_GFX950,
                  .default_wave_size = 64,
                  .wave64 = true,
                  .execution_trace = true},
    TargetProfile{.id = 1100,
                  .name = "gfx1100",
                  .arch = rocjitsu::IsaFamily::Rdna3,
                  .public_id = ROCJITSU_CODE_TARGET_GFX1100,
                  .elf_machine = EF_AMDGPU_MACH_AMDGCN_GFX1100,
                  .default_wave_size = 32,
                  .wave64 = true,
                  .execution_trace = true},
    TargetProfile{.id = 1201,
                  .name = "gfx1201",
                  .arch = rocjitsu::IsaFamily::Rdna4,
                  .public_id = ROCJITSU_CODE_TARGET_GFX1201,
                  .elf_machine = EF_AMDGPU_MACH_AMDGCN_GFX1201,
                  .default_wave_size = 32,
                  .wave64 = true,
                  .execution_trace = true},
    TargetProfile{.id = 1250,
                  .name = "gfx1250",
                  .arch = rocjitsu::IsaFamily::Cdna5,
                  .public_id = ROCJITSU_CODE_TARGET_GFX1250,
                  .elf_machine = EF_AMDGPU_MACH_AMDGCN_GFX1250,
                  .default_wave_size = 32,
                  .wave64 = false,
                  .execution_trace = true},
};

static_assert(std::ranges::none_of(kNativeLdsTargets, [](const TargetProfile &target) {
  return target.public_id == ROCJITSU_CODE_TARGET_INVALID;
}));

inline constexpr const TargetProfile *target_profile(uint32_t id) {
  for (const TargetProfile &target : kNativeLdsTargets) {
    if (target.id == id) {
      return &target;
    }
  }
  return nullptr;
}

inline constexpr const TargetProfile *target_profile(std::string_view name) {
  for (const TargetProfile &target : kNativeLdsTargets) {
    if (target.name == name) {
      return &target;
    }
  }
  return nullptr;
}

inline constexpr bool publication_uses_cdna_recipe(uint32_t target) {
  return target == 942 || target == 950;
}

inline constexpr bool supports_publication(uint32_t target, uint32_t wave_size) {
  return (publication_uses_cdna_recipe(target) && wave_size == 64) ||
         (target == 1250 && wave_size == 32) ||
         ((target == 1100 || target == 1201) && (wave_size == 32 || wave_size == 64));
}

inline constexpr bool supports_wave(const TargetProfile &target, uint32_t wave_size) {
  return wave_size == target.default_wave_size || (target.wave64 && wave_size == 64);
}

inline constexpr bool supports_execution_trace(const TargetProfile &target, uint32_t wave_size) {
  return target.execution_trace && supports_wave(target, wave_size);
}

inline constexpr bool uses_split_workgroup_barrier(rocjitsu::IsaFamily arch) {
  return arch == rocjitsu::IsaFamily::Rdna4 || arch == rocjitsu::IsaFamily::Cdna5;
}

} // namespace rocjitsu::consan
