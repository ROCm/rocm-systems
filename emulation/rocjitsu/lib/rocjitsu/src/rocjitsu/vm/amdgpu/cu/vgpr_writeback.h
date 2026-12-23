// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file vgpr_writeback.h
/// @brief Lane-major load data into its destination VGPRs.
///
/// Shared by global, scratch, buffer, FLAT and DS loads and returning atomics
/// (memory_pipeline.cpp vector_complete()). What format_of() declines stays in
/// vector_complete()'s per-lane loop, and every path here writes the register
/// file that loop would, delegating SIMD writeback to rj_array.

#ifndef ROCJITSU_VM_AMDGPU_CU_VGPR_WRITEBACK_H_
#define ROCJITSU_VM_AMDGPU_CU_VGPR_WRITEBACK_H_

#include "rj_array/rj_array.h"

#include <cstdint>
#include <optional>

namespace rocjitsu {
namespace amdgpu {
namespace vgpr_writeback {

/// @brief What a load's data becomes in its destination VGPRs.
struct DstFormat {
  uint8_t elem_size = 4;
  uint8_t num_elems = 1;
  bool sign_extend = false; ///< i8 / i16.
  bool d16_hi = false;      ///< Writes the upper 16 bits.
  bool d16_lo = false;      ///< Writes the lower 16 bits.

  constexpr bool operator==(const DstFormat &) const = default;
};

/// Largest per-lane footprint of a format (b128).
inline constexpr uint32_t kMaxStride = 16;

/// EXEC with lanes 0 .. lanes - 1 active, for 1 <= lanes <= 64: Wave32 is
/// 0xFFFF'FFFF, Wave64 all 64 bits.
constexpr uint64_t prefix(uint32_t lanes) { return 0xFFFF'FFFF'FFFF'FFFFull >> (64 - lanes); }
static_assert(prefix(32) == 0xFFFF'FFFFull && prefix(64) == 0xFFFF'FFFF'FFFF'FFFFull);

/// @brief The format a load of @p elem_size x @p num_elems bytes per lane
/// writes back as, or none when only the per-lane loop takes it.
/// @details Whole dwords are one format per register count: lane-major data
/// of 8-byte elements and of twice as many 4-byte ones is the same bytes, and
/// sign_extend and d16 only act on 8- and 16-bit elements. Narrow elements
/// take one register; several of them per lane are left to the per-lane loop.
constexpr std::optional<DstFormat> format_of(uint32_t elem_size, uint32_t num_elems,
                                             bool sign_extend, bool d16_hi, bool d16_lo) {
  const uint32_t stride = elem_size * num_elems;
  if (elem_size >= 4) {
    if (elem_size % 4 != 0 || stride == 0 || stride > kMaxStride) {
      return std::nullopt;
    }
    return DstFormat{.elem_size = 4, .num_elems = static_cast<uint8_t>(stride / 4)};
  }
  if ((elem_size != 1 && elem_size != 2) || num_elems != 1 || (d16_hi && d16_lo)) {
    return std::nullopt;
  }
  return DstFormat{.elem_size = static_cast<uint8_t>(elem_size),
                   .num_elems = 1,
                   .sign_extend = sign_extend,
                   .d16_hi = d16_hi,
                   .d16_lo = d16_lo};
}

/// @brief Destination VGPRs @p f writes.
constexpr uint32_t regs(const DstFormat &f) { return (f.elem_size * f.num_elems + 3) / 4; }

/// @brief Map a validated DstFormat to its rj_array writeback format constant.
constexpr uint32_t array_format(const DstFormat &f) {
  if (f.elem_size == 4) {
    switch (f.num_elems) {
    case 1:
      return RJ_INTERNAL_ARRAY_WB_B32;
    case 2:
      return RJ_INTERNAL_ARRAY_WB_B64;
    case 3:
      return RJ_INTERNAL_ARRAY_WB_B96;
    default:
      return RJ_INTERNAL_ARRAY_WB_B128;
    }
  }
  if (f.elem_size == 1) {
    if (f.d16_hi) {
      return f.sign_extend ? RJ_INTERNAL_ARRAY_WB_D16_HI_I8 : RJ_INTERNAL_ARRAY_WB_D16_HI_U8;
    }
    if (f.d16_lo) {
      return f.sign_extend ? RJ_INTERNAL_ARRAY_WB_D16_LO_I8 : RJ_INTERNAL_ARRAY_WB_D16_LO_U8;
    }
    return f.sign_extend ? RJ_INTERNAL_ARRAY_WB_I8 : RJ_INTERNAL_ARRAY_WB_U8;
  }
  if (f.d16_hi) {
    return RJ_INTERNAL_ARRAY_WB_D16_HI_B16;
  }
  if (f.d16_lo) {
    return RJ_INTERNAL_ARRAY_WB_D16_LO_B16;
  }
  return f.sign_extend ? RJ_INTERNAL_ARRAY_WB_I16 : RJ_INTERNAL_ARRAY_WB_U16;
}

/// @brief Write the lanes in @p exec, lane-major, to their destination VGPRs.
/// @details @p f comes from format_of(). @p dst holds the raw lanes of
/// regs(@p f) registers, each at least @p wave lanes long; @p lanes holds
/// @p wave lanes; @p exec has no lanes past the wave. @p cpu_flags is the
/// simulation's host dispatch word (ComputeUnitCore::host_cpu_flags()).
void write_back(uint64_t cpu_flags, const DstFormat &f, uint32_t *const *dst, bool sram_ecc,
                uint32_t wave, uint64_t exec, const uint8_t *lanes);

} // namespace vgpr_writeback
} // namespace amdgpu
} // namespace rocjitsu

#endif // ROCJITSU_VM_AMDGPU_CU_VGPR_WRITEBACK_H_
