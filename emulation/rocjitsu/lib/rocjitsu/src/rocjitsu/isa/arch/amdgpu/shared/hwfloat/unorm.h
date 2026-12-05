// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>

namespace rocjitsu::amdgpu::hwfloat {

constexpr bool supports_unorm_width(uint32_t width) {
  return width == 2 || width == 8 || width == 10 || width == 16;
}

/// Clamp binary32 to [0, 1] and quantize to UNORM with nearest-even rounding.
/// NaNs and negative values map to zero. Uses no host FP operations or state.
/// Only the listed widths are supported; wider formats retain their FP path.
constexpr uint32_t unorm_from_f32(uint32_t bits, uint32_t width) {
  assert(supports_unorm_width(width));
  const uint32_t maximum = (uint32_t{1} << width) - 1;
  // Unsigned order puts negative inputs and NaNs above positive infinity.
  // 2^(-width-1) and the predecessor of 1 quantize to zero and maximum.
  const uint32_t clamped =
      std::clamp(bits > 0x7f800000u ? 0u : bits, (126 - width) << 23, 0x3f7fffffu);
  const uint32_t significand = (clamped & 0x7fffff) | 0x800000;
  const uint32_t shift = 150 - (clamped >> 23); // 24..(24+width).
  // Since maximum is odd, a halfway product requires shift-1 trailing
  // zeros in the 24-bit significand. The only such input is 0.5, whose
  // even result is 2^(width-1). Thus every tie rounds upward.
  // Drop width low bits of the product first so all operations fit 32 bits.
  // floor(s * (2^width - 1) / 2^width) = s - ceil(s / 2^width).
  const uint32_t high = significand - ((significand + maximum) >> width);
  return ((high >> (shift - width - 1)) + 1) >> 1;
}

} // namespace rocjitsu::amdgpu::hwfloat
