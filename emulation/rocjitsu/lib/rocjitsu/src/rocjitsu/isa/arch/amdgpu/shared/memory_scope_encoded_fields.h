// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/shared/vmem_encoding_format.h"
#include "util/bit.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>

namespace rocjitsu::amdgpu {

/// @brief Read the raw two-bit scope from a gfx1201 or gfx1250 VFLAT/VGLOBAL/VBUFFER encoding.
/// @details Checks the concrete target, three-word extent and format prefix. Callers
/// qualify the decoded operation and its modifiers separately.
[[nodiscard]] inline std::optional<uint32_t> read_vmem_raw_scope(rj_code_target_id_t target,
                                                                 std::span<const uint32_t> source) {
  if ((target != ROCJITSU_CODE_TARGET_GFX1201 && target != ROCJITSU_CODE_TARGET_GFX1250) ||
      !detail::has_vflat_vglobal_vbuffer_format(source)) {
    return std::nullopt;
  }
  return util::bits(source[1], 18, 19);
}

/// @brief Return all three source words with only the raw scope field replaced.
/// @details Accepts values 0..3, including the current value, on the formats supported by
/// read_vmem_raw_scope. An invalid value or encoding yields an empty result.
[[nodiscard]] inline std::optional<std::array<uint32_t, 3>>
replace_vmem_raw_scope(rj_code_target_id_t target, std::span<const uint32_t> source,
                       uint64_t raw_scope) {
  if (raw_scope > 3 || !read_vmem_raw_scope(target, source)) {
    return std::nullopt;
  }
  return std::array<uint32_t, 3>{
      source[0], util::insert_bits(source[1], static_cast<uint32_t>(raw_scope), 18, 19), source[2]};
}

} // namespace rocjitsu::amdgpu
