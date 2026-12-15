// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <array>

namespace rocjitsu::waitcheck_detail {

// Related device ELFs analyzed with a common family decoder. Only the
// waitcheck composition exposes these identities. Neither translation nor
// simulator admission should infer compatibility from this table.
// Machine values come from llvm/BinaryFormat/ELF.h.
template <IsaFamily Family>
inline constexpr auto kRelatedTargets = std::array<IsaTargetBinding, 0>{};

template <>
inline constexpr auto kRelatedTargets<IsaFamily::Cdna1> = std::array{
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX900, "gfx900", 0x2c},
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX906, "gfx906", 0x2f},
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX90C, "gfx90c", 0x32},
};

template <>
inline constexpr auto kRelatedTargets<IsaFamily::Rdna1> = std::array{
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1011, "gfx1011", 0x34},
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1012, "gfx1012", 0x35},
};

template <>
inline constexpr auto kRelatedTargets<IsaFamily::Rdna2> = std::array{
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1031, "gfx1031", 0x37},
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1032, "gfx1032", 0x38},
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1033, "gfx1033", 0x39},
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1034, "gfx1034", 0x3e},
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1035, "gfx1035", 0x3d},
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1036, "gfx1036", 0x45},
};

template <>
inline constexpr auto kRelatedTargets<IsaFamily::Rdna3> = std::array{
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1101, "gfx1101", 0x46},
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1102, "gfx1102", 0x47},
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1103, "gfx1103", 0x44},
};

template <>
inline constexpr auto kRelatedTargets<IsaFamily::Rdna3_5> = std::array{
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1152, "gfx1152", 0x55},
    IsaTargetBinding{ROCJITSU_CODE_TARGET_GFX1153, "gfx1153", 0x58},
};

template <const IsaTargetDescriptor &Provider> struct ModelTargets {
  static constexpr auto &related = kRelatedTargets<Provider.family>;
  static constexpr auto bindings = [] {
    std::array<IsaTargetBinding, Provider.bindings.size() + related.size()> out;
    auto next = std::ranges::copy(Provider.bindings, out.begin()).out;
    std::ranges::copy(related, next);
    return out;
  }();
  static constexpr auto aliases = [] {
    std::array<std::string_view, Provider.aliases.size() + related.size()> out;
    auto next = std::ranges::copy(Provider.aliases, out.begin()).out;
    for (const auto &t : related)
      *next++ = t.id;
    return out;
  }();

  static constexpr IsaTargetDescriptor descriptor() {
    static_assert(!Provider.supports_execution);
    auto target = Provider;
    target.bindings = bindings;
    target.aliases = aliases;
    return target;
  }
};

} // namespace rocjitsu::waitcheck_detail

#define ROCJITSU_GET_ISA_TARGET_DESCRIPTOR(provider)                                               \
  ::rocjitsu::waitcheck_detail::ModelTargets<provider>::descriptor(),
