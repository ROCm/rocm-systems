// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file wmma_hazard_policy.h
/// @brief Instruction spacing required after a gfx1250 XDL WMMA or SWMMAC.

#pragma once

#include "rocjitsu/isa/arch/amdgpu/generated/shared/operations.h"
#include "rocjitsu/isa/instruction.h"

#include <cstdint>
#include <optional>
#include <string_view>

namespace rocjitsu::amdgpu {

/// @brief Spacing after one XDL WMMA or SWMMAC, from the CDNA5 ISA (27 July 2026)
/// section 7.12.1 table, with co-execution enabled.
/// @details Each slot is one V_NOP or one VALU independent of the WMMA. The
/// hardware does not detect these dependencies between co-executing instructions.
struct WmmaHazardRule {
  /// Slots before a VALU reads D, or writes D, A, B or the SWMMAC index.
  uint8_t valu_slots;
  /// Slots before a later XDL WMMA or SWMMAC reads D as its A, B or index.
  uint8_t matrix_slots;
  /// The producer row of the table.
  std::string_view producer;
};

/// @brief Return the gfx1250 rule for an XDL WMMA or SWMMAC.
/// @details The F32 and F64 16x16x4 WMMAs are ordinary VALU operations and have no rule.
inline std::optional<WmmaHazardRule> gfx1250_wmma_hazard_rule(const Instruction &inst) {
  constexpr WmmaHazardRule dense_16bit{4, 5, "F16/BF16 WMMA"};
  constexpr WmmaHazardRule fp8_k64{1, 2, "16x16x64 FP8/BF8 WMMA"};
  constexpr WmmaHazardRule fp4_pair{1, 2, "F8F6F4 WMMA with F4 A and B"};
  constexpr WmmaHazardRule fp8_k128{3, 4, "16x16x128 FP8/BF8 WMMA"};
  constexpr WmmaHazardRule f8f6f4{3, 4, "F8F6F4 WMMA"};
  constexpr WmmaHazardRule f4_32x16{3, 4, "32x16x128 F4 WMMA"};
  constexpr WmmaHazardRule iu8{8, 9, "IU8 WMMA"};
  constexpr WmmaHazardRule swmmac{2, 3, "F16/BF16/FP8/BF8 SWMMAC"};
  constexpr WmmaHazardRule swmmac_iu8{4, 5, "IU8 SWMMAC"};
  switch (inst.amdgpu_operation()) {
  case Operation::V_WMMA_F32_16X16X32_F16:
  case Operation::V_WMMA_F32_16X16X32_BF16:
  case Operation::V_WMMA_F16_16X16X32_F16:
  case Operation::V_WMMA_BF16_16X16X32_BF16:
  case Operation::V_WMMA_BF16F32_16X16X32_BF16:
    return dense_16bit;
  case Operation::V_WMMA_F32_16X16X64_FP8_FP8:
  case Operation::V_WMMA_F32_16X16X64_FP8_BF8:
  case Operation::V_WMMA_F32_16X16X64_BF8_FP8:
  case Operation::V_WMMA_F32_16X16X64_BF8_BF8:
  case Operation::V_WMMA_F16_16X16X64_FP8_FP8:
  case Operation::V_WMMA_F16_16X16X64_FP8_BF8:
  case Operation::V_WMMA_F16_16X16X64_BF8_FP8:
  case Operation::V_WMMA_F16_16X16X64_BF8_BF8:
    return fp8_k64;
  case Operation::V_WMMA_F32_16X16X128_FP8_FP8:
  case Operation::V_WMMA_F32_16X16X128_FP8_BF8:
  case Operation::V_WMMA_F32_16X16X128_BF8_FP8:
  case Operation::V_WMMA_F32_16X16X128_BF8_BF8:
  case Operation::V_WMMA_F16_16X16X128_FP8_FP8:
  case Operation::V_WMMA_F16_16X16X128_FP8_BF8:
  case Operation::V_WMMA_F16_16X16X128_BF8_FP8:
  case Operation::V_WMMA_F16_16X16X128_BF8_BF8:
    return fp8_k128;
  case Operation::V_WMMA_F32_16X16X128_F8F6F4:
  case Operation::V_WMMA_SCALE_F32_16X16X128_F8F6F4:
  case Operation::V_WMMA_SCALE16_F32_16X16X128_F8F6F4: {
    // The decoded A and B widths follow their formats; only F4 uses eight VGPRs.
    const auto f4 = [&](int index) { return inst.src_operand(index)->size_bits() == 8 * 32; };
    return f4(0) && f4(1) ? fp4_pair : f8f6f4;
  }
  case Operation::V_WMMA_F32_32X16X128_F4:
  case Operation::V_WMMA_SCALE_F32_32X16X128_F4:
  case Operation::V_WMMA_SCALE16_F32_32X16X128_F4:
    return f4_32x16;
  case Operation::V_WMMA_I32_16X16X64_IU8:
    return iu8;
  case Operation::V_SWMMAC_F32_16X16X64_F16:
  case Operation::V_SWMMAC_F32_16X16X64_BF16:
  case Operation::V_SWMMAC_F16_16X16X64_F16:
  case Operation::V_SWMMAC_BF16_16X16X64_BF16:
  case Operation::V_SWMMAC_BF16F32_16X16X64_BF16:
  case Operation::V_SWMMAC_F32_16X16X128_FP8_FP8:
  case Operation::V_SWMMAC_F32_16X16X128_FP8_BF8:
  case Operation::V_SWMMAC_F32_16X16X128_BF8_FP8:
  case Operation::V_SWMMAC_F32_16X16X128_BF8_BF8:
  case Operation::V_SWMMAC_F16_16X16X128_FP8_FP8:
  case Operation::V_SWMMAC_F16_16X16X128_FP8_BF8:
  case Operation::V_SWMMAC_F16_16X16X128_BF8_FP8:
  case Operation::V_SWMMAC_F16_16X16X128_BF8_BF8:
    return swmmac;
  case Operation::V_SWMMAC_I32_16X16X128_IU8:
    return swmmac_iu8;
  default:
    return std::nullopt;
  }
}

/// @brief Whether this XDL instruction is a SWMMAC, whose third source is its index.
inline bool is_swmmac(const Instruction &inst) {
  switch (inst.amdgpu_operation()) {
  case Operation::V_SWMMAC_F32_16X16X64_F16:
  case Operation::V_SWMMAC_F32_16X16X64_BF16:
  case Operation::V_SWMMAC_F16_16X16X64_F16:
  case Operation::V_SWMMAC_BF16_16X16X64_BF16:
  case Operation::V_SWMMAC_BF16F32_16X16X64_BF16:
  case Operation::V_SWMMAC_F32_16X16X128_FP8_FP8:
  case Operation::V_SWMMAC_F32_16X16X128_FP8_BF8:
  case Operation::V_SWMMAC_F32_16X16X128_BF8_FP8:
  case Operation::V_SWMMAC_F32_16X16X128_BF8_BF8:
  case Operation::V_SWMMAC_F16_16X16X128_FP8_FP8:
  case Operation::V_SWMMAC_F16_16X16X128_FP8_BF8:
  case Operation::V_SWMMAC_F16_16X16X128_BF8_FP8:
  case Operation::V_SWMMAC_F16_16X16X128_BF8_BF8:
  case Operation::V_SWMMAC_I32_16X16X128_IU8:
    return true;
  default:
    return false;
  }
}

} // namespace rocjitsu::amdgpu
