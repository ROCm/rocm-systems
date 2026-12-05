// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#if defined(__x86_64__) && defined(__SSE4_1__)
#include <smmintrin.h>
#endif

namespace rocjitsu::amdgpu {

/// Nearest-even quantization for sampler, buffer and raster operations.
inline double graphics_round_even(double value) {
#if defined(__x86_64__) && defined(__SSE4_1__)
  // For finite magnitudes above 1/2 the floor subtraction and increment
  // are exact. Suppress precision exceptions just as floor does. Adding
  // positive zero retains the original result sign for negative zero.
  // Shift out the sign. Unsigned subtraction admits both zeros without
  // a separate branch for mixed zeros and ordinary samples.
  const auto magnitude = [](double x) { return std::bit_cast<uint64_t>(x) << 1; };
  const uint64_t bits = magnitude(value);
  if (bits - 1 >= magnitude(0.5) && bits < magnitude(std::numeric_limits<double>::infinity())) {
    const auto x = _mm_set_sd(value);
    return _mm_cvtsd_f64(_mm_round_sd(x, x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)) + 0.0;
  }
#endif
  // Preserve subtraction exceptions for tiny negatives and nonfinite inputs.
  const double lo = std::floor(value);
  const double fraction = value - lo;
  return lo + (fraction > 0.5 || (fraction == 0.5 && std::fmod(lo, 2.0) != 0));
}

} // namespace rocjitsu::amdgpu
