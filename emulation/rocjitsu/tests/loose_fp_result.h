// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Compare register results from Loose arithmetic while ignoring only NaN encodings.
#pragma once

#include <cstdint>

namespace rocjitsu::test {

enum class ResultFormat { Raw, F32, PackedF16, PackedBF16 };

inline uint32_t canonical_nan_word(uint32_t word, ResultFormat format) {
  if (format == ResultFormat::Raw) {
    return word;
  }
  if (format == ResultFormat::F32) {
    return (word & 0x7fffffffu) > 0x7f800000u ? 0x7fc00000u : word;
  }
  const uint32_t infinity = format == ResultFormat::PackedF16 ? 0x7c00u : 0x7f80u;
  const auto half = [infinity](uint32_t bits) {
    return (bits & 0x7fffu) > infinity ? infinity + 1 : bits;
  };
  return half(word & 0xffffu) | (half(word >> 16) << 16);
}

} // namespace rocjitsu::test
