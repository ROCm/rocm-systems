// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace rocjitsu::amdgpu {
class Wavefront;
class ComputeUnitCore;
class VectorMemState;

/// Normalize a filtered integer channel using the texture unit's 34 fractional bits.
uint32_t encode_filtered_unorm(uint64_t units, uint32_t width, uint32_t fraction_bits = 13,
                               bool d16 = false);

/// Filter one four-texel footprint at the texture unit's shared-exponent precision.
double filter_image_float_texels(std::array<double, 4> channels,
                                 const std::array<double, 4> &weights, uint32_t unaligned,
                                 uint32_t precision);

/// Round interpolated hardware-filter results before the final FP32 conversion.
double round_image_filter_result(double filtered, int exponent, bool fp32);

/// Accumulate the weighted XY footprints of the selected mips and depth slices.
double blend_image_footprints(std::span<const double> terms, bool fixed);

/// Decode and filter prepared texel responses, then publish shader results.
void complete_image_load(Wavefront &wf, ComputeUnitCore &cu, const VectorMemState &state);
} // namespace rocjitsu::amdgpu
